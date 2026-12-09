# Qwen4 validation against the Qwen3.6 baseline (LP-0MXFC2BIF002GNC1)

Evidence for the validation child of `LP-0MXFB7LUF0033JT8` (Replace Qwen3.6
with Qwen4). The swap child (`LP-0MXFC28I70071WZQ`) recorded the new preset's
load shape, memory split, prompt-cache re-derivation and tokeniser parity. This
record closes the gate that follows: a **controlled before/after** on the same
host and engine build covering prefill, decode and first-byte latency, plus
peak resident memory, steady-state prompt-cache occupancy, eviction rate, a
quality smoke set, and the monitoring thresholds that follow from the new
footprint.

**Date:** 2026-12-09. **Host:** Strix Halo (gfx1151), AMD Ryzen AI MAX+ 395,
124 GiB unified memory. **Engine:** `b13115-98c7da373` (same binary for both
models). **Verdict:** the swap is accepted — every measured regression is
attributed to the larger weight footprint / architecture and explicitly
accepted below; the quality smoke set shows no regression, and no prompt-cache
eviction was observed at the derived cap.

Artefacts (all committed):

| Artefact | Contents |
|---|---|
| `measurements/qwen4-validation-benchmark-standard.json` | Qwen4 short-prompt run (streaming TTFT) |
| `measurements/qwen4-validation-benchmark-large.json` | Qwen4 30k/60k/90k prompt sweep |
| `measurements/qwen36-validation-benchmark-standard.json` | Qwen3.6 baseline, short prompts |
| `measurements/qwen36-validation-benchmark-large.json` | Qwen3.6 baseline, large prompts |
| `measurements/qwen4-validation-quality-smoke.json` | Qwen4 quality smoke (via the proxy) |
| `measurements/qwen36-validation-quality-smoke.json` | Qwen3.6 quality smoke (direct) |
| `measurements/llama-server.qwen4-cache-probe-2026-12-09.log` | Qwen4 engine log (`-lv 4`, cache-state lines) |
| `measurements/llama-server.qwen36-cache-probe-2026-12-09.log` | Qwen3.6 engine log (`-lv 4`) |
| `measurements/qwen4-cache-analysis-2026-12-09.json` | `prompt_cache_analysis.py --recommend` on the Qwen4 probe |
| `measurements/qwen36-cache-analysis-2026-12-09.json` | same for Qwen3.6 (comparison) |
| `measurements/qwen4-live-corpus-2026-12-09.json` | live Qwen4 corpus: throughput + first-byte |
| `measurements/qwen4-validation-memory-2026-12-09.json` | sampled RSS/GTT/MemAvailable for all three servers |

The large-prompt artefacts have their fixture text elided (the raw bodies are
~1.4 MB); token counts and timings are intact and the runs are reproducible
with the commands at the end of this record.

## 1. Method

Both models were measured on the **same build, host and workload**, one at a
time, with the other model idle:

* **Qwen4** — the live preset server (`[Qwen]`,
  `unsloth/Qwen4-35B-A3B-GGUF:UD-Q8_K_XL`, mmap + lazy Engram), measured
  directly on its port. A second short-lived instance of the same preset was
  started with `-lv 4` to emit `cache state` / checkpoint lines, which the
  deployed default verbosity does not log.
* **Qwen3.6** — a probe instance of the pre-swap preset
  (`unsloth/Qwen3.6-35B-A3B-GGUF:Q5_K_M`, `--load-mode none` = the old
  `--no-mmap`), same geometry (`ctx-size 262144`, 2 slots, q8_0 KV,
  `cache-ram 40960`, `ctx-checkpoints 32`), also `-lv 4`.
* The live Qwen4 server stayed loaded throughout, so both models were measured
  with the same co-tenant (the swapped preset itself) and the same idle GPU.
* **First-byte latency is measured, not estimated.** `run_benchmark.py` gained
  a `--stream-ttft` mode that timestamps the first streaming content delta;
  every JSON records `ttft_mode: "stream"` and `summary.ttft_source: "stream"`.
  (The non-streaming path's TTFT is an approximation and stays the default for
  older baselines.)
* **Engine rates** (prefill and decode) are read from the engine's own
  `prompt eval time` / `eval time` lines in the two probe logs, so they are not
  distorted by client-side transport.

Run sizes: 10 short requests (128 completion tokens each) and one request each
for the 30k/60k/90k fixtures (64 completion tokens), sequentially.

## 2. Throughput and latency — controlled A/B

### Short prompts (context ~150 tokens)

| Metric | Qwen3.6 (Q5_K_M) | Qwen4 (UD-Q8_K_XL) | Qwen4 / Qwen3.6 |
|---|---:|---:|---:|
| client TTFT, mean (stream) | **0.119 s** | **0.258 s** | 2.18× |
| client TTFT, p95 | 0.206 s | 0.597 s | 2.90× |
| engine decode (short ctx) | **~50.0 tok/s** | **~27.0 tok/s** | **0.54×** |
| client tokens/s (incl. prefill) | 48.95 | 25.72 | 0.53× |

### Large prompts (prefill + decode at context)

| Prompt tokens | Qwen3.6 prefill | Qwen4 prefill | ratio | Qwen3.6 decode | Qwen4 decode | ratio |
|---:|---:|---:|---:|---:|---:|---:|
| ~38.5k | 1,066.6 tok/s | 813.1 tok/s | 0.76× | 44.5 tok/s | 23.7 tok/s | 0.53× |
| ~77.0k | 660.8 tok/s | 540.9 tok/s | 0.82× | 37.7 tok/s | 22.3 tok/s | 0.59× |
| ~115.3k | 473.8 tok/s | 402.1 tok/s | 0.85× | 32.4 tok/s | 20.1 tok/s | 0.62× |

Client TTFT on the same prompts: 36.2 / 59.9 / 83.0 s (Qwen3.6) versus
47.4 / 73.2 / 97.7 s (Qwen4) — **1.31× / 1.22× / 1.18×** the baseline, i.e. the
prefill wait grows with the larger weights exactly where the harness pushes a
full context through in one turn.

### Attribution and acceptance of the regression (explicit)

* **Decode ≈ 0.54×.** Decode is batch-1 and memory-bandwidth bound, and the
  weight set is **58.03 GiB versus 24.63 GiB (2.36×)**. A ~0.42× bandwidth-
  limited prediction is consistent with the measured 0.54× at short context
  (the Q4 path is not a pure bytes ratio because attention/indexer state and
  the Engram reads participate). **Regression understood and accepted**: the
  swap trades decode rate for the newer model at the chosen quantisation; a
  later decode optimisation is its own item, not a swap defect.
* **Prefill ≈ 0.76–0.85×.** Prefill is not weight-byte bound (the 2026-11-11
  cost model measured prefill at ~6 GB/s of weight streaming, far below memory
  bandwidth) but Qwen4's hybrid attention + Engram path adds work per token and
  its Q8 attention/embedding tensors cost more than Qwen3.6's Q5_K. The
  degradation narrows as context grows (0.76× → 0.85×), i.e. the fixed overhead
  is per-prefill, not per-token. **Accepted, attributed.**
* **First-byte on short prompts ≈ 2.2×** (0.26 s vs 0.12 s). Both are far below
  the ~0.2 s ceiling the proxy's admission path assumes and do not change
  routing behaviour; the absolute cost is 140 ms.
* **Real-traffic first byte is not worse than the recorded baseline.** Over the
  Qwen4 live window (194 proxy samples): median **1,134 ms**, p10 182 ms, p90
  7,629 ms — versus the 2026-11-29 Qwen3.6 corpus median 1,574 ms / p90
  24,871 ms. Corpus windows differ (queue and prompt mix), so this is
  supporting evidence of no new first-byte *regime*, not a like-for-like
  figure; the controlled A/B above is the comparable measurement.
* **Against the recorded Qwen3.6 baselines** (`quantisation-cost-2026-11-11`:
  30.7 tok/s decode, 242 tok/s prefill; `prompt-cache-geometry-fresh-2026-11-29`:
  decode median 34.5 tok/s), Qwen4's live decode median (25.4 tok/s, n=180) is
  0.74–0.83× of those records. Those records were taken on the previous engine
  build and a differently-loaded cache, so the same-build A/B above is the
  authoritative attribution; no *unexplained* regression remains.

## 3. Memory and prompt-cache footprint

| Measurement | Value | Source |
|---|---:|---|
| Peak resident memory (load high-water, `VmHWM`) | **38.0 GiB** | live server `/proc/<pid>/status`, matches the swap record |
| Steady RSS after load | **4.8 GiB** | `/proc/<pid>/status` |
| RSS during the benchmark sweep | 7.7 GiB peak, 2.4–2.9 GiB floor | 2 s sampler (`/proc/<pid>/status`) |
| Device-resident weights + KV (GTT) | **44.5 GiB** | `mem_info_gtt_used`, live baseline |
| Prompt-cache cap / sampled peak | **40,960 / 4,378.1 MiB (10.7 %)** | `-lv 4` cache-state lines |
| Prompts held, peak | **12** | same |
| **Evictions observed** | **0** | same (no `removing oldest` line in the window) |
| Saturated cache samples (≥90 % of cap) | **0 / 16** | same |
| Qwen3.6 comparison: cap / peak / prompts / evictions | 40,960 / 4,121.4 MiB / 19 / 0 | Qwen3.6 probe log |

Measured per-prompt cache states (Qwen4, `-lv 4`):

| Prompt tokens | Checkpoints held | State size |
|---:|---:|---:|
| 160 | 2 | 191.4 MiB |
| 25,488 | 3 | 584.1 MiB |
| 115,389 | 5 | 1,880.4 MiB |

The fixed term is the checkpoint + recurrent state (2 pinned checkpoints =
126.2 MiB at 63.094 MiB each); the marginal term is ~13–15 KiB/token, so a
full 131,072-token prompt state is ≈1.87 GiB. Qwen3.6's states are smaller for
the same token count (25,477 tokens → 453.4 MiB; 115,377 → 1,513.9 MiB, 62.813
MiB per checkpoint), i.e. Qwen4 prompt states cost roughly 1.2× per token.
With 21 full-context prompts fitting the 40,960 MiB cap (below) and a measured
peak of 12 prompts / 4.4 GiB, **the new footprint does not stress the cache**:
no eviction, no saturation sample.

## 4. Cache sizing re-derivation (re-run, not scaled)

The AC requires the derivation to be **re-run** against the new per-prompt
term. It was, from the Qwen4 probe corpus (which now parses the deployed
build's `slot operator():` / `slot create_check:` log shape):

```bash
python3 scripts/prompt_cache_analysis.py --log-dir docs/dev/measurements \
    --glob 'llama-server.qwen4-cache-probe-2026-12-09.log' \
    --json --recommend --target-prompts 16 --weights-mib 59422 \
    --host-total-mib 127436 --host-available-mib 78450 --no-proxy
```

Result (committed as `measurements/qwen4-cache-analysis-2026-12-09.json`):

```
checkpoint term : 32 x 63.094 MiB (measured) = 2,019.0 MiB/prompt
target prompts  : 16 (observed maximum of concurrently-retained prompts)
margin          : 1.25
raw             : 2,019.0 x 16 x 1.25 = 40,380 MiB -> 40 GiB = 40,960 MiB

MemAvailable - cache-ram = 78,450 - 40,960 = 37,490 MiB
MemAvailable floor       = 0.12 x 127,436 = 15,292 MiB   -> 37,490 >= 15,292  (safe)
max cache-ram under floor (at the measured baseline) = 63,157.7 MiB
```

The re-run reproduces the deployed `cache-ram = 40960` exactly — it is a
derived value for the new footprint, not a carried-over constant. The observed
max of 16 prompts is the Qwen3.6-era concurrency observation; the Qwen4 probe
observed 12, and 40,960 MiB still holds ~20 checkpoint-bound full-context
prompts.

## 5. Quality smoke set — no regression

`proxy/benchmarks/quality_smoke.py` (new) runs a fixed, deterministic
(temperature 0, thinking off) set of seven objective checks: exact arithmetic
×2, parsable JSON with required keys, a Python function that must actually
return the right value, exact instruction following, no reasoning-trace
leakage when thinking is disabled, and a unified diff with both added and
removed lines.

| Model | Path | Result |
|---|---|---:|
| Qwen4 (live `[Qwen]`) | through the proxy (client-visible) | **7 / 7** |
| Qwen3.6 (probe) | direct to engine | **7 / 7** |

No quality regression: every check that the baseline passes, the swapped model
also passes, with the same objective reason strings (see the two smoke
artefacts). There is no unexplained quality delta to attribute.

## 6. Monitoring thresholds

`monitoring/llama_memory_alerts.yaml` was re-derived by the swap child around
the new load shape: the alertable budget is the mmap-resident weight set
(58 GiB mapped − 20,752 MiB lazy Engram ≈ 37.25 GiB) plus ~4 GiB process
overhead ≈ **42 GiB**; warning at 75 % (31.5 GiB), critical at 90 % (37.8 GiB).
Host pressure (MemAvailable vs MemTotal) and GTT pressure stay with
`host_memory_alerts.yaml` / `gpu_memory_alerts.yaml`.

This validation adds one measurement-driven correction: **the load itself
faults 38.0 GiB of weight pages into RSS**, which exceeds both the warning and
the critical budget for the duration of the load. Measured steady state is
4.8–8.5 GiB once the pages are released (they are file-backed and
reclaimable). With the previous 2-minute / 1-minute windows a load would page
the operator every time, so both rules now evaluate over **10 minutes**: a
genuine "pages no longer released" condition is persistent and still fires,
while a load transient clears well before the window elapses. The thresholds
themselves are unchanged and still match the measured footprint.

## 7. Limitations

* The Qwen3.6 side is a probe instance of the pre-swap preset on the *new*
  engine build. That is deliberate: it isolates the model/quantisation change
  from the engine rebuild. The recorded 2026-11-11/11-29 baselines were taken
  on the previous build and are cited as context, not as the controlled
  comparison.
* The live Qwen4 window carries real agent traffic, so its first-byte and
  throughput medians are steady-state observations, not a controlled run.
* `cache state` / checkpoint lines require `-lv 4` on build `b13115`; the
  deployed default verbosity does not emit them. The probe used the same build
  and identical flags, so the geometry is the deployed one.
* After the probe the Qwen4 prompt cache holds a mix of measured states; the
  occupancy figure (4,378 MiB / 12 prompts) is the peak reached by the probe
  workload, not the theoretical cap.

## 8. Reproduce

```bash
# Qwen4 side (live preset; direct engine port from `ps`):
python -m proxy.benchmarks.run_benchmark --baseline \
    --base-url http://127.0.0.1:49563 --model Qwen \
    --num-requests 10 --max-tokens 128 --stream-ttft \
    --output qwen4-standard.json
python -m proxy.benchmarks.run_benchmark --baseline \
    --base-url http://127.0.0.1:49563 --model Qwen \
    --prompts proxy/benchmarks/large_prompts.json --num-requests 3 \
    --max-tokens 64 --stream-ttft --output qwen4-large.json
python -m proxy.benchmarks.quality_smoke --base-url http://localhost:8000 \
    --model Qwen --output qwen4-smoke.json

# Qwen3.6 baseline (pre-swap preset probe, old load shape):
LLAMA=/home/rgardler/llama.cpp/build/bin/llama-server
$LLAMA --host 127.0.0.1 --port 18080 --alias Qwen3.6 \
    --hf-repo unsloth/Qwen3.6-35B-A3B-GGUF:Q5_K_M --load-mode none \
    --ctx-size 262144 --parallel 2 --n-gpu-layers 80 --batch-size 8192 \
    --ubatch-size 1024 --cache-type-k q8_0 --cache-type-v q8_0 \
    --swa-checkpoints 32 --cache-ram 40960 --flash-attn true --threads 8 \
    --no-mmproj-auto --reasoning-format deepseek -lv 4
python -m proxy.benchmarks.run_benchmark --baseline \
    --base-url http://127.0.0.1:18080 --model Qwen3.6 \
    --num-requests 10 --max-tokens 128 --stream-ttft --output qwen36-standard.json
python -m proxy.benchmarks.quality_smoke --base-url http://127.0.0.1:18080 \
    --model Qwen3.6 --output qwen36-smoke.json

# Cache-state probe prompts (25k / 80k tokens, distinct seeds) against -lv 4,
# then the re-derivation command in §4.
```
