# Live verification: the 655,360-token window is real (LP-0MXGHV6O5003WRRT)

> **Historical record — superseded geometry.** This record verified the
> 655,360-token window at the then-shipped 2-slot geometry (327,680 per slot,
> clamp 323,584) on 2026-12-10. Since **LP-0MXXWGOKK004NA6U** (2026-12-22) the
> shipped geometry at the same 655,360-token window is **4 slots x 163,840**
> (clamp 159,744); the window itself is unchanged.

Closing verification for **LP-0MXFC2R2Q001QFV1** (raise the Qwen4 context
window). The window was adopted by measurement (child 3,
[`ctx-ladder-measurement-LP-0MXGHV4620098YTL.md`](ctx-ladder-measurement-LP-0MXGHV4620098YTL.md)),
written into the preset (child 4, `models.ini`) and propagated to every derived
constant (child 5). This page proves the shipped preset actually serves it on
the running host.

The machine-readable twin — every figure below, with its log evidence — is
[`ctx-window-live-verification-LP-0MXGHV6O5003WRRT.json`](ctx-window-live-verification-LP-0MXGHV6O5003WRRT.json).

## Headline

| Question | Answer |
|---|---|
| Window the preset serves | `models.ini` `[Qwen] ctx-size = 655360` (no override — the verifier starts nothing) |
| Live geometry | **n_ctx 327,680 × 2 slots = 655,360**, read from `/slots?model=Qwen`, verified against the preset |
| Full-length prompt | **323,584 tokens** (= 327,680 − 4,096 routing headroom) completed with **no allocation failure** |
| Prompt-eval on that prompt | **266 tok/s** (per-task log line; 291.6 tok/s on the cold first run) |
| Cache behaviour | prefix reused at this window (same prompt: **18.0 s cold → 6.8 s warm**); `cached_ratio` unchanged from the 262,144 baseline (1.000, ladder quiet-window measurement) |
| Memory at the window | warm `MemAvailable` 44,657.6 MiB and GTT 52,449.5 MiB while a co-tenant session also held a slot — still 2.9× the 15,292.3 MiB floor |

## How it was verified

The verifier is committed: `scripts/verify_ctx_window_live.py`. It is
**read-only by construction** — it starts nothing, stops nothing and edits
nothing; it reads the running proxy/llama-server and sends prompts.

```bash
python3 scripts/verify_ctx_window_live.py --json        # verdict + record
python3 scripts/verify_ctx_window_live.py --out-dir /tmp/ctxlive
```

1. **Geometry.** `[Qwen] ctx-size` is read from the committed preset, the slot
   count from `proxy/config.yaml`, and llama-server's own per-slot `n_ctx` from
   `/slots` (the router exposes each slot's `n_ctx`). The record stores
   `geometry.verified` only when `per_slot_ctx × slots == ctx-size`.
2. **Full-length prompt.** A prompt of `ctx-size / slots − 4,096` tokens is
   built with the server's own tokenizer and sent to `/completion` twice — once
   cold, once warm. A completion with no allocation failure is the AC's
   evidence; the prompt-eval figure is taken from *this task's* log lines
   (`slot print_timing ... prompt processing, n_tokens = …`), not from an
   aggregate that peers' traffic would contaminate.
3. **Cache behaviour.** `cached_ratio` and the cache-state counts come from
   llama-server's log; the comparison baseline is the committed 262,144 rung
   with the harness's declared 0.05 tolerance. The live pair's latency is
   recorded alongside as independent reuse evidence.

## The evidence

| Check | Recorded | Source |
|---|---|---|
| Preset window | 655,360 (`models.ini` `[Qwen]`) | `preset` block |
| Slot count | 2 | `proxy/config.yaml` `session_slot_pool_size` |
| Live per-slot `n_ctx` | 327,680 × 2 (verified) | `GET /slots?model=Qwen` |
| Prompt length sent | 323,584 tokens | `preset.prompt_tokens` |
| Allocation failures | 0 | llama-server loader log |
| Prompt-eval (this task) | 266 tok/s (2 samples, 294 k tokens matched) | `task_prompt_eval` |
| Cold run prompt-eval | 291.6 tok/s on 265,123 tokens at 90 % progress | llama-server log, run #1 |
| Prefix reuse | 18.0 s cold → 6.8 s warm for the same 323,584-token prompt | `cache.live_pair` |
| `cached_ratio` vs baseline | 1.000 vs 1.000 (tolerance 0.05) | ladder rung at this window |
| Warm `MemAvailable` | 44,657.6 MiB (2.9× the 15,292.3 MiB floor) | `/proc/meminfo` during the warm prompt |
| GTT used | 52,449.5 MiB of 127,436.5 MiB (41 %, under the 50 % alert) | `/sys/class/drm/…/mem_info_gtt_used` |

## What could not be done cleanly, and why

The host was **contended**: between 04:12Z and 05:10Z twelve consecutive
quiet-window attempts were refused because co-tenant agent sessions and audit
runners held one or both local slots continuously (`local_idle_seconds` never
reached the 120 s the gate requires). The record was therefore taken with
`--skip-quiet-check` and says so (`quiet_window.skipped = true`).

What that affects, and what it does not:

- **Unaffected:** the geometry proof, the allocation-failure check, and the
  prefix-reuse demonstration — none of them depend on the host being idle.
- **Contaminated, and labelled as such:** the aggregate `throughput` block
  mixes peer tasks; it is recorded for completeness and is **not** a benchmark.
  The per-task `task_prompt_eval` figure is this run's own completion.
- **Reported rather than hidden:** the live pair's `cached_ratio` metric reads
  0.0 because llama-server only emits that eval-line metric on the proxy path
  the ladder harness uses, not for a direct `/completion` request. The record
  keeps that 0.0 as `live_measured_cached_ratio`, explains it, and uses the
  committed quiet-window rung at the same window for the regression comparison.

No regression was observed in either reading: `cached_ratio` is unchanged at
1.000, the prefix is reused (18 s → 6.8 s), and the window's memory cost leaves
2.9× the host-pressure floor even with a co-tenant session resident.

## Documentation close-out

Every surface that stated the *current* window at the time stated 655,360
(327,680 per slot; the per-slot figure is 163,840 at the 4-slot geometry since
LP-0MXXWGOKK004NA6U):

| Surface | Change |
|---|---|
| `models.ini` | window, per-slot/clamp derivation, measured cost, cache caveat (child 4; re-read for accuracy here) |
| `proxy/config.yaml` | `local_model_ctx_size`, warm cap 300,000, ratio/`cold` commentary (child 5) |
| `proxy/README.md` | local-model context surfaces and the KV-limit note |
| `proxy/docs/routing.md` | routing threshold table and the unmeasured-cold rule's thresholds |
| `docs/llama-router.md` | warm-ceiling narrative and the clamp arithmetic |
| `proxy/MODEL_ADD.md` | the preset example (`ctx-size = 655360`) |
| `docs/dev/prompt-cache-tuning.md` | per-prompt checkpoint cost at the new window (~157.7 MiB/checkpoint, ~8 full-context prompts) |
| `docs/dev/single-slot-impact.md`, `docs/dev/slot-geometry-ab.md`, `docs/dev/quantisation-cost-2026-11-11.md`, `ctx-config-evaluation.md` | explicitly marked historical, with a dated supersede note pointing at the measurement |
| `.pi/skills/proxy-usage-analysis` | its config loader follows `proxy/config.yaml`, so bucketing attribution moved with the window (asserted in that skill's tests) |

`tests/test_docs_state_current_window.py` makes the close-out enforceable: it
pins the current-window surfaces to 655,360, fails on any *undated* document
that states 262,144 as current configuration, and checks that this record
describes the preset that ships.

## Reproduce

```bash
cd /home/rgardler/projects/llm
# the stack serves the committed preset (start-proxy skill; never kill by name)
bash proxy/scripts/start-proxy.sh --restart --reason "live window verification"
curl -s "http://127.0.0.1:8080/slots?model=Qwen" | jq '.[].n_ctx'   # 327680, 327680
python3 scripts/verify_ctx_window_live.py --json
```

Run it on a quiet host for benchmark-grade throughput: the verifier refuses a
contended host by default (`--skip-quiet-check` is the documented escape hatch,
and the record then says so).
