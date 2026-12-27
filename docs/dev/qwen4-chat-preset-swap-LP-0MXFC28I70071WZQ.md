# Qwen4 chat preset swap — measurement record (LP-0MXFC28I70071WZQ)

Evidence for the preset swap child of `LP-0MXFB7LUF0033JT8` (Replace Qwen3.6
with Qwen4). The engine rebuild (`LP-0MXFC27G0001OXK1`) proved that the rebuilt
`llama-server` can load Qwen4 at all; this record covers the part that makes it
the **live chat preset**: the artefacts, the load shape the memory budget
forces, the prompt-cache re-derivation, and tokeniser/thinking verification
against the server's own encoding.

## What changed

| Surface | Before | After |
|---|---|---|
| `models.ini` `[Qwen3]` `hf-repo` | `unsloth/Qwen3.6-35B-A3B-GGUF:Q5_K_M` | `unsloth/Qwen4-35B-A3B-GGUF:UD-Q8_K_XL` |
| Load shape | `--no-mmap` / `--load-mode none` (fully resident) | `load-mode = mmap`, `lazy-mode = on`, `override-tensor = per_layer_token_embd=CPU` |
| `ctx-size` / slots | 262144 / 2 | unchanged (deliberate) |
| Prompt cache | `cache-ram = 40960`, `ctx-checkpoints = 32` | unchanged value, re-derived (below) |
| `start-llama.sh` `qwen3` case | Qwen3.6 repo, `Q8_0` | Qwen4 repo, `UD-Q8_K_XL`, lazy Engram flags |
| `start-llama.sh` mmap helper | `no_mmap_switch` → `--load-mode none` | `mmap_switch` → `--load-mode mmap` / `--mmap` (both *enable* mmap) |
| Proxy tokenizer binding | `tokenizer: qwen3` | `tokenizer: qwen4` (new vendored entry) |

The preset name stays `Qwen3` until the rename child (`LP-0MXFC2AGX003PAQV`)
retires the version number; the same child renames the tokenizer entry to
`qwen`.

## Model artefacts

`unsloth/Qwen4-35B-A3B-GGUF` at revision
`3260a77d6f04ad2a5b227b1915b6a1d148140fad`, `UD-Q8_K_XL`:

| File | Bytes | sha256 |
|---|---|---|
| `UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf` | 40,530,169,952 | `30782cc438e6bf541166a1794252426276413fcb038ad1acd742ebc543011ee8` |
| `UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf` | 21,760,487,616 | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |

58.03 GiB total. The second file is the Engram (per-layer-embedding / n-gram)
table, **not** a plain second shard; the loader reads it through the same
`hf-repo` resolution, and `override-tensor = per_layer_token_embd=CPU` +
`lazy-mode = on` keep it out of VRAM and off the resident set.

The files were seeded into the Hugging Face cache (symlinks under
`models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/<revision>/UD-Q8_K_XL/` plus
`refs/main`) so `-hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q8_K_XL` resolves offline
instead of re-downloading 58 GiB. The router lists the cached model as
`unsloth/Qwen4-35B-A3B-GGUF:Q8_K_XL`; the requested tag `UD-Q8_K_XL` still
matches it (tag matching is a token match on the file path).

## Measured load and memory

Engine `b13115-98c7da373`, `--ctx-size 262144 --parallel 2 --n-gpu-layers 80
--batch-size 8192 --ubatch-size 1024 --cache-type-k q8_0 --cache-type-v q8_0
--swa-checkpoints 32 --cache-ram 40960`, preset as above:

| Component | Size |
|---|---|
| `ROCm0 model buffer` (device weights) | 36,488.00 MiB |
| `CPU_Mapped model buffer` (Engram, lazy) | 20,752.42 MiB |
| `CPU_Mapped model buffer` (rest) | 515.31 MiB |
| `llama_kv_cache` K+V, q8_0, 10 layers, 2 seqs | 2,720.00 MiB (1,360 + 1,360) |
| indexer KV cache | 680.00 MiB |
| `llama_memory_recurrent` (40 layers) | 126.19 MiB |
| compute buffers | 1,331.87 + 172.01 MiB |
| context per slot | 131,072 tokens (262,144 / 2) |

Process view after load: **GTT 44,806 MiB**, `MemAvailable` 78,450 MiB,
process RSS 4.3 GiB steady (file-backed mapped pages, reclaimable) with a
38 GiB high-water mark while loading. `/props` reports
`build_info: b13115-98c7da373`, `n_ctx 131072`, `total_slots 2`, and the Qwen4
template's capabilities (`reasoning_effort_levels: low/high/xhigh`, `minimal`
/`medium`/`max` rejected).

The old preset needed `--no-mmap` because it was small enough to be fully
resident (24.6 GiB). Qwen4 cannot be: 58 GiB of weights plus the lazy-only
20.7 GiB Engram table plus the prompt cache would exceed the 124 GiB host. Both
`start-llama.sh` paths now request mmap, and the preset states it explicitly so
a copied preset cannot silently inherit `none`.

## Prompt cache and checkpoint re-derivation

The checkpoint geometry is unchanged: the engine logs
`created context checkpoint ... size = 63.094 MiB` (the Qwen3.6 build measured
62.813 MiB), 32 pinned per slot. The prompt states themselves are smaller per
token than the previous derivation assumed. Engine cache-state lines at
`--cache-ram 40960`:

| Prompt tokens | Cached state | Checkpoints held at save |
|---|---|---|
| 19,846 | 447.594 MiB | 2 |
| 61,760 | 993.136 MiB | 2 |
| 107,915 | 1,593.878 MiB | 2 |

That is ≈13 KiB/token + 2 × 63.094 MiB, so a full 131,072-token prompt state is
≈1,873 MiB. `cache-ram = 40960` therefore holds ≈21 full-context prompts
(≥ the observed max of 16), which is why the value is **re-derived, not
carried over**: the headroom rule (`MemAvailable − cache-ram ≥ 15,292 MiB floor`)
gives 78,450 − 40,960 = 37,490 MiB at the measured post-load baseline.

Prefix reuse was confirmed on a replay: `cache_n = 19,846` tokens were served
from the prompt cache instead of being re-prefilled.

## Tokeniser parity

New entry `qwen4` (`proxy/proxy/tokenizer_data/qwen4/tokenizer.json`,
`scripts/vendor_qwen4_tokenizer.sh`, sha256
`acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e`), taken from
`Qwen/Qwen4-35B-A3B` at `tokenizer-compat/tokenizer.json`. It reuses the
Qwen3.5 BPE vocabulary (248,044 entries, 247,587 merges — identical to the
vendored Qwen3.6 file) but drops the NFC normalizer and marks the
tool/thinking tokens `special: true`.

Counts measured against the server's own `/tokenize` (`add_special: false`):

| Corpus | server | `qwen3` file | `qwen4` file |
|---|---|---|---|
| English prose | 71 | 71 | 71 |
| Code | 59 | 59 | 59 |
| JSON | 56 | 56 | 56 |
| Unicode (accents, CJK, emoji, decomposed) | 30 | **29** | 30 |
| File paths | 81 | 81 | 81 |
| Chat template markers | 18 | 18 | 18 |
| Numbers | 689 | 689 | 689 |
| Long repeated prose | 801 | 801 | 801 |

The Qwen4 file is exact on the whole corpus; the Qwen3.6 file under-counts the
NFC-normalised text (its `normalizer: NFC` merges the decomposed sequence). The
tolerance is therefore zero for the new entry; the old entry stays registered
for the rollback preset.

## Thinking control and summariser

Qwen4's chat template keeps `enable_thinking` as a backward-compatible alias
for `reasoning_effort=off`, and also accepts `reasoning_effort`
(`low`/`high`/`xhigh`; `off` disables). Verified against the server:

| Request | `reasoning_content` | completion tokens |
|---|---|---|
| default | present | 22 |
| `chat_template_kwargs: {enable_thinking: false}` | absent | 2 |
| `reasoning_effort: "off"` | absent | 2 |
| `reasoning_effort: "low"` | present | 40 |

The local compaction summariser (`build_local_summarizer`, the only proxy code
that disables thinking) already sends `chat_template_kwargs.enable_thinking =
false`, so its thinking-off path is unchanged on Qwen4. Verified end-to-end
against the Qwen4 server: it returned a well-formed markdown summary with no
reasoning leakage and no token-budget exhaustion at `summarizer_max_tokens =
512`.

`models.compact` (the remote chain) still carries
`summarizer_reasoning_effort: minimal`, which is only sent to remote tiers — a
Qwen4 `reasoning_effort` of `minimal` would be rejected by the server, so no
local path may send that value.

## Reproduce

```bash
# 1. vendor the tokeniser (network required once)
scripts/vendor_qwen4_tokenizer.sh --force

# 2. seed the HF cache from the hash-verified files (one-off; keeps -hf offline)
#    (see "Model artefacts" for the revision and hashes)

# 3. start the preset exactly as the proxy does (router mode)
LLAMA_SERVER_BIN=~/llama.cpp/build/bin/llama-server \
LLAMA_PARALLEL=2 PORT=18080 bash start-llama.sh router

# 4. load and inspect
curl -X POST localhost:18080/models/load -d '{"model":"Qwen3"}'
curl localhost:18080/v1/models | jq '.data[] | select(.id=="Qwen3")'
```

Then check `/tokenize` parity (the corpus above), the thinking flags, the
cache-state lines (`created context checkpoint ... size = 63.094 MiB`,
`cache state: N prompts, ... MiB`), and `mem_info_gtt_used` plus `MemAvailable`.

## Rollback

Restore `hf-repo = unsloth/Qwen3.6-35B-A3B-GGUF:Q5_K_M`, drop the three load
keys, restore `tokenizer: qwen3`, and restart through the start-proxy skill.
The Qwen3.6 GGUF stays in the HF cache and the previous engine snapshot lives
under `~/llama-rollback/b8781-e97492369/` (`scripts/rollback-llama.sh`).

Cache retention is explicit: `models.retain` (read by the daily
`scripts/cleanup-model-cache.sh`) lists `unsloth/Qwen3.6-35B-A3B-GGUF` so the
rollback weights are not swept away now that no preset names them. Remove that
line once the rollback window closes.
