# The context-ladder measurement harness (LP-0MXGHV3DB0040X1Z)

Instrument for the Qwen4 window ladder. F1
([LP-0MXGHV2KI005HGO5](context-budget-model-LP-0MXGHV2KI005HGO5.md)) predicts the
residency of each rung by arithmetic; this harness measures one rung at a time
and emits a record a reviewer can decide from, without re-reading prose. The
measurement child (LP-0MXGHV4620098YTL)
runs it over the ladder and commits the records.

- Harness: [`scripts/ctx_ladder_harness.py`](../../scripts/ctx_ladder_harness.py)
- Reporter: [`scripts/ctx_ladder_report.py`](../../scripts/ctx_ladder_report.py)
- Tests: [`tests/test_ctx_ladder_harness.py`](../../tests/test_ctx_ladder_harness.py),
  [`tests/test_ctx_ladder_report.py`](../../tests/test_ctx_ladder_report.py)
- Ladder and floor: [`context-budget-model-LP-0MXGHV2KI005HGO5.json`](context-budget-model-LP-0MXGHV2KI005HGO5.json)

## One command per increment

```bash
# One increment. The 262144 baseline is measured first automatically, so the
# cache-regression comparison is always against a fresh baseline.
python3 scripts/ctx_ladder_harness.py --size 524288

# On this host, point the launch at the build that has its shared libraries.
export LLAMA_SERVER_BIN=/home/rgardler/llama.cpp/build/bin/llama-server
python3 scripts/ctx_ladder_harness.py --size 524288

# The whole ladder (baseline, two smaller increments, candidate, finer step
# and the reject rungs) in one run.
python3 scripts/ctx_ladder_harness.py --all

# Reuse an already-committed baseline record instead of re-measuring it.
python3 scripts/ctx_ladder_harness.py --size 622592 \
    --baseline-record benchmark-results/ctx-ladder/262144-20261209T190000Z.json

# Render the committed records as the Markdown table.
python3 scripts/ctx_ladder_report.py --records benchmark-results/ctx-ladder/

# Show the plan without starting anything.
python3 scripts/ctx_ladder_harness.py --dry-run
```

Records land in `benchmark-results/ctx-ladder/<ctx>-<timestamp>.json`, one JSON
object per size. `--out-dir` changes the location; `--json` prints the same
records to stdout.

## Preconditions

- **A working `llama-server` on the launch path.** The rung launch inherits the
  harness environment, so `LLAMA_SERVER_BIN` selects the binary when the one on
  `PATH` is stale. On this host `/usr/local/bin/llama-server` is an older build
  that aborts at load with `libmtmd.so.0: cannot open shared object file`; run
  with
  `LLAMA_SERVER_BIN=/home/rgardler/llama.cpp/build/bin/llama-server`
  (measured 2026-12-09, LP-0MXGHV4620098YTL).
- **Readiness budget vs a cold load.** `start-llama.sh <model>` loads the 58 GiB
  preset at startup, which takes ~7–8 min here, so `/props` is awaited for
  `900 x 2 s = 30 min` (`--ready-attempts`). The original 6 min budget expired
  mid-load and the first rung never measured.
- **A quiet host.** The harness runs the project's existing quiet-window gate
  (`scripts/slot_sweep_preflight.py`, `GET /llama/local/status`): every slot
  free, no owner session, nothing in flight, and the local backend idle for
  `--min-idle-seconds` (default 120 s). A contended host is refused with every
  failing clause named (exit 3). An unreachable status endpoint is also a
  refusal — no payload cannot prove a quiet window. `--skip-quiet-check` is the
  documented opt-out for a host where the proxy is intentionally down.
- **Fixed geometry.** 2 slots and q8_0 KV are inputs, not variables
  (`SLOTS = 2`). Per-slot context is `ctx-size // 2`, and the prompt is capped
  at the 4,096-token output headroom, matching the proxy's routing clamp.
- **No committed preset edits.** `LLAMA_CTX_SIZE=<size>` is exported to
  `start-llama.sh`, which applies it as `--ctx-size`; the committed `models.ini`
  is read-only to the harness and its bytes are verified/restored on every exit
  path.

## What one run does

1. **Preflight** the quiet-window predicate (above).
2. **Snapshot** the pre-run state: the committed preset bytes, its `[Qwen]`
   `ctx-size`, and the running server's `/props` geometry.
3. **Stop the pre-run stack.** The proxy is signalled by its own PID (found by
   scanning `/proc`), so its graceful shutdown stops the backend and TTS with
   it. No process-name-wide kill is ever issued.
4. **Per rung:**
   - launch `start-llama.sh` in **router mode** (no model argument) with
     `PORT`, `LLAMA_CTX_SIZE=<rung>`, `LLAMA_PARALLEL=2` and the committed
     preset path, then send one one-token completion naming `Qwen` to force the
     load. Router mode is the production launch: llama-server applies every
     per-model key in `models.ini` (`flash-attn`, `cache-ram`,
     `ctx-checkpoints`, `cache-type-k/v`, load/lazy mode, `override-tensor`)
     plus the `[global] ngl`. The single-model branch of `start-llama.sh` is the
     *embeddings* launcher — it forces `--embeddings --pooling mean` and
     defaults `ngl` to 0 — so it measures a CPU-only embeddings server, not the
     live chat geometry (observed 2026-12-09, LP-0MXGHV4620098YTL). The load
     trigger makes `/props` report real slot geometry before the measurement
     prompts run;
   - wait for `/props` and **verify the geometry** — slot count and per-slot
     `n_ctx == ctx-size // 2`; a silently ignored override fails the run
     (`GeometryMismatch`) instead of producing a record for the wrong window;
   - send a full-length prompt to fill the prompt cache, then send it again and
     sample `MemAvailable` **while the warm prompt is in flight** — that sample
     is the headroom the verdict uses;
   - sample GTT total/used, RSS steady and high-water (`VmRSS`/`VmHWM`), and
     parse the run's llama-server log for per-buffer figures, prompt-eval/decode
     throughput, `cached_ratio` and cache-state counts;
   - emit the record and stop the ladder server.
5. **Restore** the pre-run state (below).

## The pass/fail rule

A rung **passes** only when all three criteria hold — there is no averaging:

| Criterion | Rule | Source |
|---|---|---|
| `headroom_floor` | warm `MemAvailable` >= 15,292.3 MiB (12 % of `MemTotal`) | F1 register `inputs.headroom_floor_mib` |
| `allocation` | no allocation failure in the loader log | llama-server log |
| `cached_ratio` | not more than **0.05 absolute** below the 262144 baseline | declared in the harness |

Because the sample is taken with the cache already warm, the measured figure is
already net of `cache-ram`; the floor is compared directly. The baseline rung is
its own cache reference; a non-baseline rung without a baseline ratio cannot
prove the rule and fails rather than passing by default.

The **0.05 absolute tolerance** is declared in the committed harness, not fitted
after a measurement. A rung measures a handful of full-length prompts, so a
sub-five-point difference is sample noise; the parent item's cache-thrash risk is
a coarse fall (0.98+ to ~0.90) that the band still catches. A later measurement
may lower it deliberately, but it must change the constant, not the data.

`verdict.failing` names every failed criterion, so the JSON alone answers "did
this increment pass, and if not, why".

## The record

```json
{
  "ctx_size": 524288,
  "role": "candidate",
  "server_mode": "router",
  "geometry": {"per_slot_ctx": 262144, "slots": 2, "verified": true},
  "measured_at": "2026-12-09T19:00:00Z",
  "harness_git_revision": "<commit>",
  "command_line": "python3 scripts/ctx_ladder_harness.py --size 524288",
  "memory": {
    "mem_available_warm_mib": 75050.0,
    "rss_steady_mib": 5600.0,
    "rss_high_water_mib": 41000.0,
    "gtt_total_mib": 127428.0,
    "gtt_used_mib": 47800.0,
    "buffers": [{"device": "ROCm0", "buffer": "KV", "mib": 5440.0}]
  },
  "throughput": {"prompt_eval_tok_s": {"median": 98.4}, "decode_tok_s": {"median": 23.1}},
  "cache": {"cached_ratio": 0.98, "cache_state_samples": 16, "cache_prompts_max": 11},
  "allocation": {"ok": true, "failures": 0},
  "verdict": {"passed": true, "failing": [], "criteria": ["..."]}
}
```

### What this build's log does and does not carry

The deployed engine (llama.cpp b13115) prints per-task timing
(`slot print_timing: id N | task M | prompt eval time = ...`) but **not** the
`new prompt, n_ctx_slot` / `prompt processing progress` vocabulary the shared
parser keys on, so the harness derives:

- `cached_ratio` from the eval lines: `1 - warm_evaluated / cold_evaluated` for
  the same full-length prompt (the cold send prefills all of it, the warm send
  only the uncached remainder). `cache.cached_ratio_source` names the path used
  (`task-progress` when the shared parser could attribute the warm task, else
  `eval-line-prefill`).
- `throughput.prompt_eval_tok_s` from the full-length prefill, and
  `throughput.decode_tok_s` from the generated tokens. Each measurement prompt
  asks for `DECODE_SAMPLE_TOKENS = 64` output tokens so decode is measurable at
  all (one token logs no `eval time` line).
- `throughput.first_byte_ms` as the cold and warm prefill durations — for a
  full-length prompt the first generated token arrives when prefill ends.

Two fields are **not available** at the server's default verbosity and are
reported as zero/empty rather than fabricated: the per-buffer loader lines
(`memory.buffers`; GTT/VRAM total and used plus RSS carry the buffer evidence)
and `cache state: N prompts` lines (`cache.cache_state_samples`,
`cache_prompts_max`, `evictions`). A run that needs them must raise the server's
log verbosity; the ladder's pass/fail rule does not depend on either.

Cache accounting reuses the project's existing parser
([`scripts/prompt_cache_analysis.py`](../../scripts/prompt_cache_analysis.py)) for
cache-state counts and throughput. ``cached_ratio`` is the ratio of the **last
full-length task** in the log — the warm prompt after the cold fill — so a warm
regression is not diluted by the cold request; ``aggregate_cached_ratio`` carries
the parser's cold+warm ``reuse_pct`` for transparency. Both use the parser's own
task regexes, so the two definitions cannot drift.

## Restore semantics

`RestoreGuard` runs on success, on exception and on `SIGINT`/`SIGTERM`, and is
idempotent:

1. stop the ladder server (exact PID/process group only);
2. rewrite the committed preset bytes if they changed (they should not — the
   override only ever adds `--ctx-size` to the launch, never writes the preset);
3. remove temporary `llama-models-ctx.*.ini` copies created by this run (the
   `start-llama.sh` router-mode patch path);
4. relaunch the pre-run stack at its **pre-run** window via
   `proxy/scripts/start-proxy.sh --restart` and wait for `/health`. The override
   is removed when the pre-run window equals the committed preset's window, and
   re-applied when the pre-run server was running at a different window (e.g. an
   active scheduler override). If no server was running before the run, restore
   leaves it stopped.

The success, failure and interrupt paths are pinned by
`tests/test_ctx_ladder_harness.py`; `--no-restore-server` restores the preset but
leaves the pre-run proxy stopped.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | measured — verdicts are in the records |
| 1 | harness/host error (or interrupted; restore still ran) |
| 2 | usage error |
| 3 | host not quiet — refused, nothing measured |

## Cost and scope

Each rung is a full model load (`~7–8 min` on this host) plus one cold and one
warm full-length prompt, so a single increment is roughly a 15–25 minute
operation, and the whole ladder is correspondingly longer. Run it as a background
job per the agent framework's shared background-job etiquette and await it
once. The proxy is stopped for the run and restored at the end, so
local sessions are unavailable while it runs — the quiet-window preflight is the
gate that makes that acceptable rather than disruptive.
