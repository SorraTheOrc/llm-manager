# Benchmark Suite: KV Quantization and Configuration Changes

A repeatable benchmark suite for evaluating changes that affect KV cache
storage, quantization, batching, or concurrency. Produces objective metrics
for rollout decisions via A/B comparison.

## Quick Start

```bash
# 1. Record a baseline run
python -m proxy.benchmarks.run_benchmark --baseline

# 2. Apply your config change (e.g., update models.ini quant)

# 3. Record a candidate run
python -m proxy.benchmarks.run_benchmark --candidate --config models.ini

# 4. Compare results
python -m proxy.benchmarks.compare_results baseline_<timestamp>.json candidate_<timestamp>.json
```

## Files

| File | Purpose |
|------|---------|
| `run_benchmark.py` | Main benchmark runner — executes requests against the proxy and records metrics |
| `quality_smoke.py` | Objective quality smoke set (exact answers, JSON, executable Python, diff) |
| `compare_results.py` | Delta computation and gating policy checker |
| `prometheus_snapshot.sh` | Helper that polls `/admin/metrics` and GPU/system memory endpoints during runs |
| `slot_save_restore_benchmark.py` | Slot KV save/restore measurement core (native-token fixtures 38K/72K/100K/124K) |
| `README.md` | This file — gating policy and usage documentation |

## Requirements

- Python 3.10+ with `httpx`:
  ```bash
  pip install httpx
  ```
- A running llama-proxy instance (default: `http://localhost:8000`)
- llama-server serving at the proxy's backend port (default: `8080`)
- (Optional) `rocm-smi` for GPU VRAM metrics
- (Optional) `curl` for admin metrics polling

## Usage

### run_benchmark.py

```bash
# Record baseline
python -m proxy.benchmarks.run_benchmark --baseline

# Record candidate with custom config
python -m proxy.benchmarks.run_benchmark --candidate --config models.ini

# Custom parameters
python -m proxy.benchmarks.run_benchmark --candidate \
    --base-url http://localhost:8000 \
    --model plan \
    --num-requests 20 \
    --concurrency 4 \
    --max-tokens 256 \
    --output my_candidate.json

# With prometheus snapshot
python -m proxy.benchmarks.run_benchmark --candidate \
    --snapshot-script proxy/benchmarks/prometheus_snapshot.sh
```

**Options:**

| Flag | Default | Description |
|------|---------|-------------|
| `--baseline` | — | Record baseline metrics |
| `--candidate` | — | Record candidate metrics |
| `--config` | — | Path to `models.ini` (for quantization info) |
| `--output` | `<run_type>_<timestamp>.json` | Output file path |
| `--base-url` | `http://localhost:8000` | Proxy base URL |
| `--model` | `plan` | Model name to benchmark. Use a configured alias (`plan`, `author`, `code`) — `Qwen` does NOT resolve to a model config, so requests bypass `proxy_with_fallback` smart routing (no routing clamp, no remote fallback) and are dispatched directly to local. |
| `--num-requests` | `5` | Number of requests to send |
| `--concurrency` | `1` | Concurrent request count |
| `--max-tokens` | `128` | Max tokens per response |
| `--timeout` | `60.0` | Request timeout (seconds) |
| `--stream-ttft` | OFF | Measure first-byte latency from a streaming response (real first content delta). Without it TTFT is estimated from the total duration; every JSON records `ttft_mode` / `summary.ttft_source` so a run says how it was measured. |
| `--prompts` | — | JSON file with prompts array |
| `--snapshot-script` | — | Path to `prometheus_snapshot.sh` |

### compare_results.py

```bash
# Generate Markdown report
python -m proxy.benchmarks.compare_results baseline.json candidate.json

# Generate JSON output (for programmatic consumption)
python -m proxy.benchmarks.compare_results baseline.json candidate.json --json

# Custom thresholds
python -m proxy.benchmarks.compare_results baseline.json candidate.json \
    --memory-threshold 20 \
    --latency-threshold 15 \
    --tps-threshold 15
```

**Exit codes:**

| Code | Meaning |
|------|---------|
| 0 | All gates passed |
| 1 | One or more gates failed |
| 2 | Inconclusive (missing data) |

### quality_smoke.py

Objective before/after quality check for a model or quantisation change. Seven
deterministic (temperature 0, thinking off) cases cover arithmetic, JSON
validity, an executable Python function, instruction following, reasoning
suppression and a unified diff; each answer is checked mechanically, never judged
by another model. Replay the same set against the baseline and the candidate and
compare the artefacts.

```bash
python -m proxy.benchmarks.quality_smoke --base-url http://localhost:8000 \
    --model Qwen --output qwen4-smoke.json
```

Exit code 0 = every check passed, 1 = one or more failed (each failure carries
its objective reason), 2 = endpoint unusable. Results are written as JSON
(`config`, per-case `passed`/`reason`/`content`, `summary.pass_rate`).

### prometheus_snapshot.sh

```bash
# Collect 3 samples at 5s intervals
bash proxy/benchmarks/prometheus_snapshot.sh

# Write to file with 10s intervals
bash proxy/benchmarks/prometheus_snapshot.sh \
    --output /tmp/metrics.txt \
    --interval 10 \
    --admin-port 8080
```

## Large-prompt prefill validation (ctx-size evaluation)

The harness supports validating prefill at 30K–120K token prompt sizes before
any configuration evaluation is trusted (F1: LP-0MSC95VTC008GVR7).

### Fixtures

Large-prompt fixtures live in `proxy/benchmarks/large_prompts.json` — a JSON
dict of named prompts (`30k`, `60k`, `90k`, `120k`) generated deterministically
(seeded RNG, English prose ≈3 chars/token) by
`generate_large_prompt_fixture()`. Regenerate with:

```python
from benchmarks.slot_benchmark import generate_large_prompt_fixture, save_large_prompt_fixture
prompts = {f"{n//1000}k": generate_large_prompt_fixture(token_target=n) for n in (30000, 60000, 90000, 120000)}
save_large_prompt_fixture("proxy/benchmarks/large_prompts.json", prompts)
```

### Dry-run sweep (no requests sent)

Validates that all large prompts load, fit within the configured ctx-size, and
that the output JSON schema is consumable by `compare_results.py`:

```bash
python -m proxy.benchmarks.run_benchmark --baseline --dry-run \
    --prompts proxy/benchmarks/large_prompts.json \
    --output /tmp/dry_run_sweep.json --model plan
```

Completes in well under 15 minutes (typically <1s). `ctx_size` is read from
the per-model `ctx-size` in `models.ini`; prompts whose estimated token count
exceeds ctx-size produce a warning.

### Live prefill sweep with memory capture

Reproducible command sequence to drive real prefill at 30K–120K and capture
GPU/KV memory during the run:

```bash
# 1. (Optional) record GPU/system memory during the run in a background shell:
bash proxy/benchmarks/prometheus_snapshot.sh --output /tmp/metrics.txt --interval 10 &

# 2. Send one request per large prompt size (adjust --num-requests as needed):
python -m proxy.benchmarks.run_benchmark --baseline \
    --prompts proxy/benchmarks/large_prompts.json \
    --num-requests 4 --max-tokens 128 \
    --output /tmp/large_prompt_sweep.json --model plan

# 3. Inspect the summary (prefill throughput = t/s, TTFT, P95):
python -m proxy.benchmarks.compare_results /tmp/dry_run_sweep.json /tmp/large_prompt_sweep.json
```

Note: `prometheus_snapshot.sh` captures GPU VRAM (rocm-smi) and system memory
always; `llama_kv_cache_used_bytes`/`llama_kv_cache_capacity_bytes` from
`/metrics` require llama-server to be started with `--metrics`. The `/slots`
endpoint exposes per-slot `n_ctx`/`n_past` regardless.

### slot_benchmark.py cold vs warm phases

The slot-count benchmark (`slot_benchmark.py`) supports production-
representative measurements:

| Flag | Default | Purpose |
|------|---------|---------|
| `--clean-cache` | OFF | Clear slot cache before a run. Default OFF preserves production's warm `slot-save-path` persistence; use `--clean-cache` only for cold-start characterization. |
| `--phase cold\|warm` | `cold` | Records which measurement phase produced the JSON output. Warm = steady-state (≥30 min live traffic / ≥20 completed local turns); cold = first runs post-restart. |
| `--concurrency N` | `6` (`TOTAL_REQUESTS_PER_RUN`) | Number of concurrent requests per slot-count run. Default preserves existing behaviour; use `--concurrency 3` for the observed small-request concurrency (2–3 concurrent sessions plus queue depth). |
| `--prompt-tokens N` | `6000` (`TARGET_PROMPT_TOKENS`) | Target total prompt size in tokens, split ~50/50 shared/varied. Default preserves existing behaviour; use a small value (e.g. `--prompt-tokens 2000`) for the small-request workload. |
| `--log-dir PATH` | `/var/log/llama-proxy` | Proxy log directory scanned for queue-timeout metrics. |
| `--no-health-samples` | OFF (sampling ON) | By default `/health` is sampled during each run to count local quarantine episodes; pass this flag to disable sampling. |
| `--warm-start` / `--no-warm-start` | **ON for `--sweep`**, OFF otherwise | **Warm-start priming gate** (LP-0MVLHNEDO008FTBH): after each restart, one small single-turn "Say Hi" priming request (≤ `--warm-start-timeout` s, ≤ 20 completion tokens, **explicit `X-Session-Id`** so it goes through the same cold-capped local admission path as the measured requests) must complete on the **local** backend (`X-Resolved-Model` local — proving the first local prefill ran and `cold_start.mark_warm()` lifted the admission cap) before the measured set launches. Retried within `--warm-start-attempts`; persistent failure fails the run with an actionable `cold_start.is_cold()` / `local_dispatch_denied` / provider-cooldown diagnostic — never a silent remote fallback. Without this gate, `--concurrency N` launches into the post-restart cold window and measures 0 % local share (the 2026-10-23 INVALID sweep). |
| `--warm-start-attempts N` | `3` | Bounded retry budget for the priming request (default `WARM_START_MAX_ATTEMPTS`). |
| `--warm-start-timeout S` | `120` | Per-attempt client timeout for the priming request — the cold grace window. Must stay well under the 1 200 s client timeout. |
| `--stagger-seconds N` | `0` (all at once) | Seconds between **measured** request starts (`N × idx`); requests still run concurrently once started. Default `0` preserves the all-at-once launch; the historical hard-coded `INTER_REQUEST_GAP_S` 60 s gap is **removed**. |
| restart timestamps | — | `proxy_restart_time` and `llama_ready_time` ISO timestamps are recorded in each run's JSON `config` for reproducible measurement windows. |

Every run artefact records a `warm_start` block (the gate outcome),
`config.stagger_seconds` plan, and — via `contention` —
`max_concurrent_local_streams` (peak concurrent local streams), so a
`local_stream_share > 0` result is attributable to a proven-warm backend
and the "≥ 2 concurrent local streams" success evidence is auditable from
`slot_<N>.json` alone.

Both `--concurrency` and `--prompt-tokens` are recorded in the JSON
artefact (`runs[].config`) and in the summary report header, so a run is
reproducible from the artefact alone.

```bash
# Warm steady-state run, preserving the live slot cache:
python -m proxy.benchmarks.slot_benchmark --slots 6 --phase warm

# Cold-start run with a clean slate:
python -m proxy.benchmarks.slot_benchmark --slots 6 --phase cold --clean-cache

# Small-request contention run at the observed concurrency:
python -m proxy.benchmarks.slot_benchmark --slots 3 \
    --concurrency 3 --prompt-tokens 2000

# The N=2 then N=3 sweep with the warm-start gate (ON by default for --sweep)
# and an explicit all-at-once measured launch:
python -m proxy.benchmarks.slot_benchmark --sweep --resume 2 \
    --concurrency 3 --prompt-tokens 2000 --warm-start --stagger-seconds 0
# Staggered arrivals instead (production sessions arrive staggered):
python -m proxy.benchmarks.slot_benchmark --sweep --resume 2 \
    --concurrency 3 --prompt-tokens 2000 --stagger-seconds 30
```

### slot_benchmark.py warm-start gate: why it exists

The proxy's cold-start admission control (`proxy/proxy/cold_start.py`,
LP-0MUCEFCAT005NFNN) caps local dispatch at 1 concurrent request for the
first `cold_start.grace_seconds` after every restart (a post-restart GPU
must not receive a thundering herd of concurrent prefills). The cap lifts
only when the first local prefill completes (`mark_warm()`). The
2026-10-23 controlled N=2/N=3 sweep launched `--concurrency N` **inside** that
window; none of its requests ever completed a local prefill (`backend busy
(health check timeout)`), so the cap never lifted and every measured stream
fell back remote — local stream share 0.0 %. A fixed stagger (the then-60 s
`INTER_REQUEST_GAP_S`) cannot fix a first request that never lands; only a
gate that *proves* a local prefill completed before the measured set launches
can. The cold-state lives in-process and is not exposed via `/health`, so the
priming request's local `X-Resolved-Model` is the harness-visible proof of
`cold_start.is_cold() == False`. The priming request carries an explicit
`X-Session-Id` because the proxy applies the cap only to explicitly-sessioned
requests (`router.py`: `if session_id and session_explicit`) — the same path
every measured request takes. The production guard is never weakened — the
fix lives entirely in the harness.

### slot_benchmark.py quiet-window preflight (run this first)

The slot sweep restarts llama-server between slot counts, so it must only run
when no other session holds a local lease. A failed 2026-10-20 attempt ran the
sweep while five concurrent sessions were using the local backend and every
benchmark request stalled (LP-0MVGPEP3O000RKKD). Gate the host first
("scripts/slot_sweep_preflight.py", LP-0MVK0969J004MTG3):

```bash
# Fail-closed: exits 0 only when the host is quiet, else lists the failing clauses.
python3 scripts/slot_sweep_preflight.py --json
# Tighten the required idle window (default 120 s) if desired:
python3 scripts/slot_sweep_preflight.py --json --min-idle-seconds 300
```

The gate reads the existing `GET /llama/local/status` endpoint and requires:
`llama_server_running == true`, `local_owner_session_id` null, every slot
`lease_state == "free"` and `is_processing == false` (an `idle_leased` slot is
**not** free even when `available_slots` still counts it),
`available_slots == total_slots`, `local_idle_seconds >= --min-idle-seconds`,
and fresh per-slot detail (`slots_stale` not true). Exit codes: 0 = quiet,
1 = not quiet, 2 = status endpoint unreachable/non-200/unparsable.

Validate the sweep command forms without touching the config first
(`--dry-run` prints the resolved slot-count list and never writes
`proxy/config.yaml`):

```bash
# The 1/2/3 sweep minus N=1 (already measured) -> runs 2 and 3:
python -m proxy.benchmarks.slot_benchmark --sweep --resume 2 \
    --concurrency 3 --prompt-tokens 2000 --dry-run
# N=4 (memory permitting) -> runs 4:
python -m proxy.benchmarks.slot_benchmark --slots 4 \
    --concurrency 3 --prompt-tokens 2000 --dry-run
```

### slot_benchmark.py contention metrics

The harness reports the contention metrics the 1/2/3-slot verdict depends
on (parent AC1), derived from existing proxy observability — no new
production instrumentation:

| Metric | Source | JSON key |
|--------|--------|----------|
| Queue-timeout count / rate | Proxy log parsing of the `contention_queue_fallback_after_queue` and `contention_queue_dispatch` markers in the run window (reusing `contention_queue_simulation`). The rate is `timeout / (dispatch + timeout)`. | `contention.queue_timeout_count`, `contention.queue_timeout_rate` |
| Local stream share | Per-request `X-Resolved-Model` response header; the fraction of completed streams served by a local provider (`local/…`, `local-qwen/…`). | `contention.local_stream_share`, `contention.local_stream_count`, `contention.observed_stream_count` |
| Peak local concurrency | Per-request start/end windows (recorded on every request); the max number of local streams that ran at the same time. LP-0MVLHNEDO008FTBH AC3 requires ≥ 2 for a valid warm-concurrency sample. | `contention.max_concurrent_local_streams` |
| Local quarantine episodes | `/health` snapshots taken during the run (sampling is on by default; disable with `--no-health-samples`); a count of transitions from a known-available local backend into `self_healing_in_progress` / `gpu_wedge_detected` / `llama_server_running=false` / `backend_reachable=false`. | `contention.quarantine_episode_count`, `contention.health_samples` |

Every metric appears in both the JSON artefact (`contention` block plus the
flattened `summary.contention`) and the human-readable summary. **Absent
metrics are reported explicitly** — the value is `null` and the reason is
recorded under `contention.unavailable` (and printed in the summary's
"Metrics not measurable" section) rather than silently omitted. For example,
when no proxy logs match the run window the queue-timeout fields are `null`
with `unavailable.queue_timeout = "no proxy log files matched in run window"`;
when no queue-path events occurred the count is `0` but the rate is `null`
with an explicit reason (a rate is meaningless with no arrivals).

```bash
# Inspect the contention block of the report
python -c "import json; d=json.load(open('benchmark-results/slot_benchmark_report.json')); \
  [print(r['slot_count'], r['contention']) for r in d['runs']]"
```

### Measured findings (ctx-size eval F2/F3, 2026-08-04)

1. **Routing-estimate tokenizer mismatch**: the large-prompt fixtures (seeded
   prose, `large_prompts.json`) tokenize ~1.69x higher under Qwen's native
   tokenizer than tiktoken cl100k estimates (90930 chars → est 22732, actual
   38529). Prompts can pass the routing clamp yet exceed the KV slot → llama-server
   HTTP 400 → remote fallback. See `docs/llama-router.md`.
2. **Cold vs warm collapse**: a 30K local prefill takes 222.7s cold (re-prefill
   storm) vs 8.6s warm — measure both phases, report the warm (steady-state)
   number as production-representative.
3. **Large local prefills are slow**: a 60K prompt (~77K actual tokens) takes
   ~600s to prefill locally in cold AND warm; >2-min prefills can trip the proxy's
   dispatch-lease orphan_cleanup (restarting the prefill). Configs admitting
   >40K prompts expose this.
4. **KV memory is total-ctx-bound, not slot-bound** (q8_0, 10 layers): 131072
   total ctx → 1362.7 MiB KV; 262144 → ~2720 MiB, regardless of slot split.

#### Per-config per-slot KV headroom table (F4, LP-0MSC95W3T000CCYC)

Reproducible via `python3 proxy/benchmarks/kv_memory_table.py` (or `--json`).
Method: q8_0 KV per-token cost measured from llama-server logs
(1362.7 MiB / 131072 total ctx cells); model Qwen 35B Q5_K_M = 24.7 GiB;
~87 GiB available (124 GiB total, measured across F2/F3 run snapshots):

```
| Config | Slots | per-slot ctx | per-slot KV (MiB) | total KV (MiB) | Model+KV (GiB) | headroom (GiB) |
| --- | --- | --- | --- | --- | --- | --- |
| 8x32.8K | 8 | 32768 | 340.7 | 2725.4 | 27.36 | 59.64 |
| 6x43.7K | 6 | 43690 | 454.2 | 2725.4 | 27.36 | 59.64 |
| 4x65.5K | 4 | 65536 | 681.4 | 2725.4 | 27.36 | 59.64 |
| 3x87.4K | 3 | 87381 | 908.5 | 2725.4 | 27.36 | 59.64 |
| 2x131K | 2 | 131072 | 1362.7 | 2725.4 | 27.36 | 59.64 |
| 3x43.7K live baseline | 3 | 43690 | 454.2 | 1362.7 | 26.03 | 60.97 |
```

Memory is NOT a constraint for any candidate (≥59 GiB headroom at all
configs); the intake's "~71GB available" claim is confirmed upward.

#### Metric semantics (F1/F2/F3 variances, noted in the 2026-08-24 audit)

The ACs reference "prefill throughput (t/s)". In the recorded F2/F3 JSONs:

- `tokens_per_second` is **generation** throughput (`completion_tokens / elapsed`),
  not prefill throughput. Prefill t/s is derivable as `prompt_tokens /
  time_to_first_token_seconds` (e.g. ~125 tok/s documented in F3 comments).
- `time_to_first_token_seconds` is a **heuristic estimate** for non-streaming
  requests (`elapsed / (completion + 1) * 1.5`) rather than a server-reported
  TTFT (`run_benchmark.py` RequestResult).
- P95 fields are **aggregate** per run; each prompt size has 1 sample per run,
  so per-size P95 is not first-class in the JSON (derivable from `requests`).

These semantics are consistent across all F2/F3 JSONs and `compare_results.py`
consumes the same summary keys, so delta comparisons remain valid.

#### Run-window error taxonomy (F3 AC3, LP-0MSC95W0H0003JOL)

Candidate benchmark JSONs record errors whose root cause is external to the
original 503-protocol concern (`backend_unavailable` during llama-server
restarts). Triage of every recorded error in `benchmark-results/F3_candidates/`:

- **2× HTTP 500 `Router.Unavailable`** (`candidate_2x131K_q8_cold.json`,
  90K/120K fixtures): the remote provider (deepseek-v4-flash-free) was down
  during the run window — a remote-outage, not a local restart-window 503.
  The proxy correctly fell through local→remote per the routing clamp.
- **1× 1200s client timeout** (`candidate_3x87.4K_q8_warm.json`, 60K fixture):
  the ~77K-token local prefill exceeded the proxy's dispatch-lease
  `orphan_cleanup` and was restarted, never completing — a known large-prefill
  lease hazard tracked as follow-up LP-0MSEHMMBK0062ZPI.

The 503 `backend_unavailable` path itself is code-verified
(`proxy/proxy/backend_health.py`, `proxy/proxy/router_helpers.py`) and
test-covered (`proxy/tests/test_backend_resilience.py`).

### slot_save_restore_benchmark.py (slot save/restore measurement core)

The reusable measurement core behind the virtual-slot spike
(LP-0MVGD9ZKI004ETTE, slice LP-0MVKU0RG0002WWF2). Every later save/restore
measurement child drives this module instead of growing its own plumbing: it
builds native-token prompts, drives llama-server's slot endpoints directly,
issues a deterministic completion on the restored slot, and records failures as
measurement outcomes rather than retrying them away.

#### Fixtures (exact native token sizes)

Four bands — **38K, 72K, 100K, 124K** — sized with the project's own tokenizer
registry (`proxy.tokenizers.get_tokenizer` via the model's `tokenizer:` key in
`config.yaml`, the same resolution the request path uses), so a "38K" fixture
really is 38 000 Qwen tokens rather than a chars/4 guess. Each fixture leads
with a unique salt so two bands (or two runs) can never share a KV prefix. The
fitting loop measures, adjusts and refuses to undershoot: a band that cannot
reach its target makes `--dry-run` **fail loudly** (exit 1, naming the band).

```bash
# Offline: validate the four fixture sizes — no llama-server, no GPU, no proxy
python3 -m proxy.benchmarks.slot_save_restore_benchmark --dry-run
python3 -m proxy.benchmarks.slot_save_restore_benchmark --dry-run --json

# A subset, or explicit token counts
python3 -m proxy.benchmarks.slot_save_restore_benchmark --dry-run --bands 38k,100k
```

#### Live run

```bash
python3 -m proxy.benchmarks.slot_save_restore_benchmark \
    --base-url http://127.0.0.1:8080 --slot-id 0 --model Qwen \
    --run-label bands-2026-01-01
```

Per band the harness issues `POST /slots/{slot-id}?action=save`, then
`?action=restore`, then one `max_tokens: 1` completion pinned to the restored
slot (`id_slot`, `cache_prompt: true`). The save/restore payload is
`{"filename": <basename>}` (plus `model`), mirroring
`proxy/proxy/session.py::_call_slot_endpoint`; each request carries the live
adaptive timeout `min(3.0 + 0.0015 × tokens, 60)` from `config.yaml`.

#### Results and the hit signal

Results are append-only artifacts under `proxy/benchmarks/results/<run-label>/`:
`raw.json` (one row per attempt: `outcome`, `elapsed_s`, `timeout_s`, `slot_id`,
`filename`, and — when the completion ran — `prompt_n`, `prompt_total`,
`cached_tokens`, `cached_ratio`) plus a markdown `report.md`. Override the root
with `--output-dir`; the harness code can live in a worktree via
`LLAMA_PROXY_BENCHMARK_ROOT` while operating on the live checkout's config.

The hit signal is token based, never latency based:
`cached_tokens = prompt_total - timings.prompt_n`, where `prompt_total` is the
completion's `usage.prompt_tokens` (falling back to the fixture's native count)
and `prompt_n` is what llama-server actually reprocessed. A zero-prefill
completion (`prompt_n == 0`) is a full hit (`cached_ratio` 1.0). llama-server's
save/restore response echo (`n_saved` / `n_restored`, `timings.save_ms` /
`restore_ms`) is recorded as `server_tokens` / `server_ms` when present, so the
harness needs neither that echo nor wall-clock timing to decide a hit; the
llama-server log line (`prompt_save: ... length N`) remains a third check.

A failed attempt is recorded with its outcome (`ok | http_error | timeout |
exception | skipped`) and **never retried**: a retry would silently replace a
timeout with a success. A failed save skips its restore and completion; a
restore whose snapshot file is absent is `skipped` with
`error=snapshot_missing`, mirroring `_restore_slot_snapshot`. The run continues
to the next band. Save/restore requests are strictly serial per slot (llama-server
serialises KV copies anyway), so a run is always safe to abort.

#### Caveats inherited from the slot-count verdict

The validity caveats of `docs/slot-count-verdict-lp-0mv9ungeb009xuz5.md` apply
here: a live run only measures local behaviour when the local dispatch lease is
held by the benchmark itself (otherwise requests queue-timeout to a remote
provider), GPU memory capture on this host is unreliable (~0.2 GB readings) and
non-available values are reported rather than hidden, and per-slot KV memory is
read from the snapshot's own `n_written` echo, not inferred. The module is an
analysis tool: no production module imports it (guard test), and its import
graph stays stdlib + `httpx` (no request-path module is pulled in).

### Chunked cache reuse mode (`--mode cache-reuse`)

LP-0MXI5Z0FA005QQGE measures llama-server's per-request `n_cache_reuse`
chunked KV reuse on the hybrid build without changing launch config or
routing. The driver is the same harness; the pure arithmetic lives in
`proxy/benchmarks/cache_reuse.py`.

```bash
cd proxy
python3 -m benchmarks.slot_save_restore_benchmark --mode cache-reuse \
    --base-url http://127.0.0.1:8080 --slot-id 0 --second-slot-id 1 \
    --model Qwen --bands 4096 --thresholds 64,256,1024 \
    --llama-log /var/log/llama-proxy/llama-server.log \
    --run-label cache-reuse-2026-12-17
```

What it measures, in order:

1. **Correctness gate (AC1).** For every shape and threshold, a pinned
   completion (temperature 0, fixed seed, `max_tokens` > 1) is run with
   `n_cache_reuse=0` and with the threshold; the generated content and
   reasoning content must be identical. Any mismatch (or a comparison that
   could not be made) fails the run, exits non-zero and records the offending
   prompt plus its sha256 in the artifact.
2. **Reuse fraction (AC2).** Per `(shape, target_tokens, threshold)` cell,
   cached-token terms are reported against the reuse-off baseline measured in
   the same run (never across runs). The baseline is rebuilt from a clean slot
   state for every threshold.
3. **Shift cost (AC3).** Mean/median baseline prompt time (the re-prefill
   cost), reuse-on prompt time (shift + residual prefill), avoided re-prefill
   time, estimated shift overhead and net prompt time saved are reported side by
   side.
4. **Log-confirmed chunks (AC4).** Every replay records the llama-server log
   byte span around the request; `reusing chunk with size N, shifting KV
   cache ...` lines are parsed with their offsets and slot id and attributed to
   exactly one attempt. Unattributed markers are surfaced in the artifact.
5. **Go/no-go (AC5).** The recommendation names the chosen threshold and the
   evidence, or records the failure mode (`correctness_gate_failed`,
   `no_chunk_reuse_observed`, `shift_cost_exceeds_savings`) so it is not
   retried blindly.

Shapes: the invalidation item's `exact_replay`, `one_turn_extension`,
`prefix_drift`, `cold_control` and `cross_slot`, plus `removed_mid_block` — the
chunk-reuse-positive shape where the cached prompt carries an extra middle span
the new prompt omits, so llama-server advances past the span and shifts the
matching suffix into place. `prefix_drift` changes the head of the new prompt
(the new head's tokens are not in the cached prompt), so it tests whether
chunked reuse helps that shape at all rather than assuming it does.

Artifacts: `results/<run-label>/cache_reuse.json` and
`cache-reuse-report.md`; the llama-server `build_info` is read from `/props`
and recorded in the artifact. The run is read-only against
`/var/log/llama-proxy/` and changes no launch config or routing. The first
measured run (build `b13115-98c7da373`) returned NO-GO with failure mode
`cache_reuse_unsupported` (M-RoPE makes `get_can_shift()` false); see
`docs/dev/chunked-cache-reuse.md`.

## Gating Policy

The following thresholds define minimum acceptable criteria for candidate
configurations. All thresholds are configurable via CLI flags or by editing
`compare_results.py`.

### Memory Gate

| Threshold | Default | Description |
|-----------|---------|-------------|
| `memory_reduction_pct` | 25% | Minimum reduction in KV cache footprint (candidate vs baseline) |

A candidate must demonstrate at least a 25% reduction in memory (RSS or KV
cache bytes) to be considered for rollout. A reduction below this threshold
may still be acceptable if other gates pass strongly and the change brings
other benefits (e.g., improved quality).

### Latency Gate

| Threshold | Default | Description |
|-----------|---------|-------------|
| `max_latency_regression_pct` | 10% | Maximum allowed increase in average request duration |

A candidate must not regress average request latency by more than 10%.
Minor regressions (5–10%) may be acceptable if the memory savings are
significant (>30%).

### Throughput Gate (TPS)

| Threshold | Default | Description |
|-----------|---------|-------------|
| `max_tps_regression_pct` | 10% | Maximum allowed decrease in tokens-per-second throughput |

A candidate must not regress average tokens-per-second by more than 10%.
This prevents quantization changes that severely degrade generation speed.

### Time-to-First-Token Gate (TTFT)

| Threshold | Default | Description |
|-----------|---------|-------------|
| `max_ttft_regression_pct` | 10% | Maximum allowed increase in time-to-first-token |

A candidate must not regress average time-to-first-token by more than 10%.
This is especially important for interactive use-cases.

### Quality Considerations

While the benchmark suite focuses on performance metrics, quantization changes
can affect output quality. Operators should also evaluate:

- **Token-level divergence**: Compare generated tokens between baseline and
  candidate for identical prompts. High divergence may indicate quality loss.
- **Perplexity delta**: If available, measure perplexity on a held-out
  evaluation set. A small increase (< 5%) is generally acceptable.
- **Human evaluation**: For critical applications, run a blind A/B test with
  human raters before full rollout.

### Override Procedure

If a candidate fails one or more gates but provides other compelling benefits:

1. Document the specific gate failures and their magnitudes.
2. Provide a rationale for why the regression is acceptable in context.
3. Obtain sign-off from the team lead or designated reviewer.
4. Override thresholds via CLI for the specific comparison:

   ```bash
   python -m proxy.benchmarks.compare_results baseline.json candidate.json \
       --memory-threshold 15 \
       --latency-threshold 20
   ```

## Example Workflow

```bash
# Step 1: Ensure proxy is running
# Verify proxy is running (check /health endpoint)
curl -s http://127.0.0.1:8000/health

# Step 2: Record baseline with current config
python -m proxy.benchmarks.run_benchmark --baseline --output baseline.json

# Step 3: Modify config (e.g., change quantization in models.ini)
# Change hf-repo from Q5_K_M to Q4_K_M for Qwen

# Step 4: Restart proxy to pick up new config
# Restart proxy (kill and re-run start-proxy.sh)
pkill -f 'uvicorn proxy.server' && sleep 2 && bash proxy/scripts/start-proxy.sh

# Step 5: Record candidate
python -m proxy.benchmarks.run_benchmark --candidate --config models.ini --output candidate.json

# Step 6: Compare
python -m proxy.benchmarks.compare_results baseline.json candidate.json > report.md

# Step 7: Review report
cat report.md
```

## Output Format

### Benchmark result JSON

```json
{
  "config": {
    "run_type": "baseline",
    "model": "Qwen",
    "prompts": ["..."],
    "num_requests": 5,
    "quantization": "Q5_K_M",
    "ctx_size": 65000
  },
  "requests": [
    {
      "request_index": 0,
      "prompt": "Explain quantum computing...",
      "status": "completed",
      "total_duration_seconds": 2.345,
      "prompt_tokens": 15,
      "completion_tokens": 128,
      "tokens_per_second": 54.58,
      "time_to_first_token_seconds": 0.234,
      "error": null
    }
  ],
  "summary": {
    "total_requests": 5,
    "completed": 5,
    "errors": 0,
    "avg_total_duration_seconds": 2.345,
    "avg_tokens_per_second": 54.58,
    "avg_time_to_first_token_seconds": 0.234,
    "total_prompt_tokens": 75,
    "total_completion_tokens": 640,
    "memory_snapshot_bytes": 8000000000
  },
  "timestamp": "2026-07-13T00:00:00Z"
}
```

### Comparison report (Markdown)

The comparison tool generates a report with:

- Configuration comparison table
- Summary comparison with deltas
- Gating policy results (PASS/FAIL/SKIP per gate)
- Overall verdict
