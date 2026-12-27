# Qwen4 engine load gate — rebuilt llama.cpp on gfx1151 (LP-0MXFC27G0001OXK1)

Evidence for the blocking child of `LP-0MXFB7LUF0033JT8` (Replace Qwen3.6 with
Qwen4): the engine swap was gated on the rebuilt `llama-server` loading
`Qwen4-35B-A3B` and completing a generation on the gfx1151 HIP backend, without
breaking the presets that survive the parent item's drop (the chat preset and
`mxbai-embed`).

## Engine under test

| Fact | Value |
|---|---|
| llama.cpp commit | `98c7da3730c48714ded9bb79cc74da276cebf0a0` (`origin/master`, build `b13085` at pin time) |
| Build banner | `version: 1.1.1-dev (build 13115, commit 98c7da373)` |
| Deployment | `~/llama.cpp/build/bin` (production path, `scripts/rebuild-llama.sh --deploy-only`) |
| Build flags | `-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151 -DGGML_HIP_ROCWMMA_FATTN=ON -DLLAMA_OPENSSL=ON -DGGML_NATIVE=ON -DGGML_CPU_REPACK=OFF` |
| CPU-backend census | ok (arch-specific kernels present, repack path not registered) |
| Previous engine (rollback point) | `b8781` / `e97492369888f5311e4d1f3beb325a36bbed70e9`, snapshot at `~/llama-rollback/b8781-e97492369/` |

The pinned commit is an ancestor of both upstream landmarks the work item names:
`ggml-org/llama.cpp#33626` (`74e7f4465 model: qwen4`) and build `b13077`
(`ggml-org/llama.cpp#34117`, `9b2d8001a`, embedded MTP drafter).

## Model under test

`unsloth/Qwen4-35B-A3B-GGUF:UD-Q8_K_XL` — 58.0 GiB, two files. The last file is
the Engram (n-gram) table, not a plain second shard.

| File | Bytes | sha256 |
|---|---|---|
| `Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf` | 40 530 169 952 | `30782cc438e6bf541166a1794252426276413fcb038ad1acd742ebc543011ee8` |
| `Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf` | 21 760 487 616 | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |

Hashes match the Hugging Face cache blob ids for this revision and are recorded
in `~/models/qwen4/`. An earlier download interrupted mid-flight (a `timeout`
around `aria2c`, then the 03:00 model-cache cleanup deleting the un-preseted
cache entry) produced *constant-token* output (`333333…`) — the load gate must
verify artifact hashes before trusting a degenerate generation.

## Load and generation result

Invocation (the engram is read from SSD on demand and placed on CPU, per the
upstream model guide):

```bash
~/llama.cpp/build/bin/llama-server \
  -m ~/models/qwen4/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf \
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
  --host 127.0.0.1 --port 18081 -ngl 80 --threads 8 --parallel 1 \
  --ctx-size 8192 --batch-size 8192 --ubatch-size 1024 -fa 1 --no-webui
```

- `/health` → `{"status":"ok"}`; the load log carries **zero** `error`,
  `failed`, `allocation`, `out of memory` or `abort` lines.
- GPU: HIP offload active, `GTT used = 39 GiB` for the loaded model.
- `/props` reports `build_info: b13115-98c7da373` and the embedded Qwen4 chat
  template (`reasoning_effort` / `preserve_thinking`), so the architecture
  metadata (`qwen4exp.*`, including `qwen4exp.ple.*`) is parsed natively.
- Non-chat completion: prompt `The capital of France is` →
  ` Paris. The capital of France is not Lyon. Therefore, the capital of France`
  (16 tokens in 544 ms).
- Chat completion (`reasoning_effort=off`): `State the capital of France in one
  word.` → `Paris` (2 tokens in 39 ms).

The unused-tensor warnings on load are the MTP (`nextn`) head of `blk.40`,
which is only engaged with `--spec-type draft-mtp`; they are expected for a
plain serve and are not load failures.

Context geometry: the gate ran at `--ctx-size 8192` to bound the KV footprint.
The production geometry (262144 tokens / 2 slots) and the `cache-ram`
re-derivation are the swap child's own gate (`LP-0MXFC28I70071WZQ`).

## Preset regression on the rebuilt engine

The router was started from the production preset file with the rebuilt binary
and the updated `start-llama.sh` (which now emits `--load-mode none` for a
build that retired `--no-mmap`):

| Preset | Request | Result |
|---|---|---|
| `Qwen3` (`unsloth/Qwen3.6-35B-A3B-GGUF:Q5_K_M`) | `/v1/chat/completions`, thinking off | `preset-gate-ok` |
| `mxbai-embed` (`magicunicorn/mxbai-embed-large-v1-Q8_0-GGUF:Q8_0`) | `/v1/embeddings` | 1024-dim vector, L2 norm 1.0 |

## Upstream caveats (recorded, not worked around)

- `ggml-org/llama.cpp#34093` — open ROCm allocation-failure report for Qwen4.
  It did not reproduce here with `--load-mode mmap --lazy-mode on` and the
  Engram on CPU; a load failure that surfaces it must be recorded, never
  silently worked around by falling back to the pre-Qwen4 build.
- `ggml-org/llama.cpp#34069` — Vulkan/ROCm performance divergence (perf note,
  not a correctness gate).
- `--no-mmap` is retired in this engine generation: the flag pair became
  `-lm/--load-mode {auto,none,mmap,mlock,mmap+mlock,dio}`. `start-llama.sh`
  probes the binary so a rollback to the previous engine keeps its own
  spelling.

## Rollback

`~/llama-rollback/b8781-e97492369/` holds a byte-for-byte snapshot of the
pre-rebuild deployment (`build-bin/`, the `/usr/local` install copies, full
commit and `MANIFEST.sha256`). `scripts/rollback-llama.sh` stops
`llama-server`, restores the artifacts, sanity-runs `--version` and restarts the
stack through the start-proxy script. Restoring the old engine restores the
`--no-mmap` dialect — the `start-llama.sh` probe handles that automatically.
