# Chunked cache reuse (`n_cache_reuse`) measurement

LP-0MXI5Z0FA005QQGE, cache-efficiency lever L2. The question was whether
llama-server's chunked KV reuse (`--cache-reuse N` / per-request
`n_cache_reuse`) is safe and useful on this hybrid build, measured on the build
`b13115-98c7da373`.

**Answer: NO-GO — unavailable on this build.** llama-server refuses the
per-request field outright:

```
W slot operator(): id 0 | task ... | cache reuse is not supported - ignoring n_cache_reuse = 64
```

No `reusing chunk with size ...` line was logged on any shape or threshold, no
tokens were recovered, and the measured reuse fraction is exactly the
reuse-off baseline. The failure mode is `cache_reuse_unsupported`, recorded in
the artifact so the lever is not retried until the engine or model geometry
changes.

## Why the architecture premise was wrong

The item expected `llama_memory_hybrid::get_can_shift()` to delegate to the
attention cache and return true (`src/llama-memory-hybrid.cpp:122`), so the
server would accept the flag. The server's gate is broader
(`tools/server/server-context.cpp:2279-2285`):

```cpp
const bool can_cache_reuse =
    llama_memory_can_shift(llama_get_memory(ctx)) &&
    !slot.prompt.tokens.has_mtmd;
```

On this Qwen35-MoE preset the attention cache is built with M-RoPE (the model
declares `rope_dimension_sections`), so `llama_hparams::n_pos_per_embd()` is 4
(`src/llama-hparams.cpp:204`). `llama_kv_cache::get_can_shift()` returns false
when `n_pos_per_embd() > 1` (`src/llama-kv-cache.cpp:1089-1095`), and the
hybrid wrapper inherits that verdict. The server therefore logs the
`cache reuse is not supported` warning and leaves `n_cache_reuse` ignored; the
engine cannot shift a K cache whose positional embeddings span four axes.

## Artifact and run

Committed artifact:
`proxy/benchmarks/results/cache_reuse_20261217_4096/cache_reuse.json` plus
`cache-reuse-report.md`.

```bash
python3 -m proxy.benchmarks.slot_save_restore_benchmark --mode cache-reuse \
    --base-url http://127.0.0.1:8080 --slot-id 0 --second-slot-id 1 \
    --model Qwen --bands 4096 --thresholds 64,256,1024 \
    --llama-log /var/log/llama-proxy/llama-server.log \
    --run-label cache_reuse_20261217_4096
```

- **Build:** `b13115-98c7da373` (read from `/props`, recorded in the artifact).
- **Run label:** `cache_reuse_20261217_4096`; one 4096-token band; thresholds
  `64 / 256 / 1024` plus the in-run reuse-off baseline (`n_cache_reuse=0`) for
  every shape. The baseline is rebuilt from a clean save/erase/restore state for
  every threshold; no cross-run comparison is used.
- **Shapes:** the invalidation item's `exact_replay`, `one_turn_extension`,
  `prefix_drift`, `cold_control`, `cross_slot`, plus `removed_mid_block` — the
  chunk-reuse-positive direction where the cached prompt has an extra middle
  span the new prompt omits (the only direction in which llama.cpp's
  `head_c`-scanning algorithm could shift).
- **Log attribution (AC4):** every replay recorded its llama-server log byte
  span; 0 markers were unattributed. All 15 reuse-on requests that reached the
  cache-reuse branch emitted the refusal warning (the 3 `cold_control`
  requests run with `cache_prompt=false`, so the server never enters the
  cache-reuse branch); 0 `reusing chunk` markers were logged.
- **Correctness gate (AC1):** 18 comparisons ran, 12 mismatched on the
  generated reasoning text. The gate failed the run and recorded the offending
  prompt + sha256 for each mismatch in `cache_reuse.json`. Because the server
  ignored `n_cache_reuse`, this divergence is not evidence of a bad shift — it
  is model/server non-determinism between otherwise identical requests (the
  cold control, which bypasses cache reuse entirely, diverged too) — but AC1
  requires any difference to fail the run, so the run exited non-zero.
- **Reuse fraction and shift cost (AC2/AC3):** zero delta for every shape and
  threshold; the tables still report the mean/median baseline prompt time,
  reuse-on prompt time, avoided re-prefill estimate, shift overhead and net
  saved time, all of which are noise around zero because the flag is ignored.
- **Read-only (AC6):** the run only reads `/var/log/llama-proxy/` and `/props`;
  no launch config, model geometry or proxy routing was changed, and
  `n_cache_reuse` is not sent by production code.

## Follow-up condition

Re-open this lever only if the engine/model geometry changes such that
`llama_memory_can_shift()` returns true (e.g. a non-M-RoPE positional layout or
a build where `llama_kv_cache::get_can_shift()` accepts `n_pos_per_embd() > 1`),
then re-run the same `--mode cache-reuse` command and re-check the artifact
build field. The measurement suite itself is in place: correctness gate first,
in-run baseline, shift-cost decomposition, log-confirmed chunks and a written
go/no-go with failure mode.
