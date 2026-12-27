# Local slot count 2 -> 4 at the 655,360-token window (LP-0MXXWGOKK004NA6U)

**Status:** deployed and verified; post-change 24 h comparison window
**OPEN** — measurement and retain/rollback verdict **pending**.

## Change

One knob in `proxy/config.yaml`: `server.session_slot_pool_size` **2 -> 4**
(commit `0e09f2e57`). Total window and all threshold/queue knobs unchanged:
`local_model_ctx_size: 655360`, `local_large_context_warm_cache_threshold:
300000`, `local_large_context_cold_cache_threshold: 38000`,
`local_large_context_economic_ceiling_ratio: 0.4578`.

Derived geometry at 4 slots:

| Quantity | 2 slots (before) | 4 slots (after) |
|---|---:|---:|
| Total context | 655,360 | 655,360 |
| Per-slot context (`ctx // slots`) | 327,680 | **163,840** |
| Physical / routing clamp (`ctx // slots - 4096`) | 323,584 | **159,744** |
| Effective warm threshold (`min(clamp, economic 300,000)`) | 300,000 | **159,744** |
| Derived tenancy bound (`local_session_tenants` absent) | 2 | **4** |
| Compaction trigger at ratio 0.7 | 226,509 | 111,821 |

Startup log line confirms the live derivation:
`Large-context routing thresholds: cold=38000 warm=159744 (ctx=655360 slots=4
per_slot_cap=159744 economic_ceiling=300000)`.

## Attributed restart and live verification

- **Attribution:** `Proxy restart attribution: source=manual actor=unknown
  reason=LP-0MXXWGOKK004NA6U: change local slot count 2 -> 4 at the
  655,360-token window (4 x 163,840) - opens post-change 24 h window
  LP-0MXXWGOKK004NA6U` at **2026-12-22T00:52:50.937Z**.
- **Startup log:** `/tmp/proxy-startup-20261222T005243Z.log` (one attribution /
  `Application startup complete` pair).
- **Proxy:** pid `2702940` (started 2026-12-22T00:52:49Z), loaded build
  `0e09f2e57f9e4c952afc5f4736247b21a0e9ec2e`, main checkout clean at
  `0e09f2e57`.
- **llama-server:** restarted with the proxy (parallel count changed; warm KV
  not preserved): parent pid `2703042` started 2026-12-22T00:52:52Z, Qwen
  child pid `2703123` started 2026-12-22T00:52:55Z, `--parallel 4 --ctx-size
  655360`.
- **Health (verified after startup):** `status=healthy`,
  `llama_server_running=true`, `tts_server_running=true`,
  `tts_server_healthy=true`, `backend_reachable=true`.
- **Live geometry:** `/llama/local/status` `total_slots=4`,
  `available_slots=3`, `slots_stale=false`; Qwen child `/slots` returns 4 slots
  each `n_ctx=163840`; child `/props` `total_slots=4`,
  `default_generation_settings.n_ctx=163840`; `/health` reports the 4-slot child
  discovered.
- **Coordination:** `LP-0MXBDSTUG0075B2Z` (single-slot 24 h window
  `2026-12-21T06:00Z -> 2026-12-22T06:00Z`) was confirmed lapsed/never opened
  (live geometry stayed 2 slots, no deploy or restart in the span) and
  commented before this restart. The `LP-0MXBEU254002A78F` window
  `2026-12-22T04:50:00Z -> 2026-12-23T04:50:00Z` opens after this restart, so
  this restart does not invalidate it; note the geometry changed to 4 slots
  before that window opens.

## Measurement windows

| Window | UTC | Length | Notes |
|---|---|---|---|
| Pre-change baseline | `2026-12-21T00:52:00Z -> 2026-12-22T00:52:00Z` | 24.0 h | 2-slot regime; contains the attributed 2026-12-21T04:49:00.823Z free-slot-fix deploy restart (pid 2481995) — confounder declared; analyzer reports 2 proxy restarts in window |
| Post-change window | `2026-12-22T00:53:00Z -> 2026-12-23T00:53:00Z` | 24.0 h | 4-slot regime; starts at the first whole minute after the attribution; **must be restart-free** |

Both windows are measured with
`.pi/skills/proxy-usage-analysis/scripts/analyze_proxy_usage.py` over
`/var/log/llama-proxy`. Baseline evidence:
[`lp-0mxxwgokk004na6u-baseline-2026-12-21-to-22.json`](lp-0mxxwgokk004na6u-baseline-2026-12-21-to-22.json).

### Pre-change baseline figures (2 slots, 24 h)

- Requests **6,327**; local **2,463 (38.9 %)**, remote 3,864;
  `fallback_rate` **0.5247** (3,320 fallback events).
- Fallback reasons: `local_concurrency_limit` **1,863 (56.1 %)**,
  `resident_prefix_insufficient` 893 (26.9 %), `local_admission_guard` 205
  (6.2 %), `context_too_large` **147 (4.4 %)**, `large_context_bypass`
  **75 (2.3 %)**, `local_lease_active` 71, `tenant_limit` 33.
- Performance scorecard actuals: `fallback_rate` 52.5 %,
  `context_pressure` 11.1 %, `contention_denials_per_hour` 4.21,
  `decode_speed` 17.5 tok/s, `prompt_eval_speed` 408.7 tok/s,
  `time_to_first_token` 6,416.2 ms, `gpu_busy` 73.1 %,
  `prompt_cache_hit_ratio` 0.989, `stream_error_rate` 0.0 %,
  `prefill_eta_accuracy` 330.5.
- Residency/persistence health: decisions 2,971; measured 2,617 (100 % of
  measurable); resident admits 1,747; tenant-limit denials 80;
  evicted denials 1,069; unmeasured only `unavailable:no_slot` 354;
  post-acceptance evictions 30; prompt cache median `cached_ratio` 0.989.
- Local busy 75.6 % (avg concurrency 1.45, peak 2); GPU attributable busy
  73.1 %; TTFT total median 37 ms (p90 3,030 ms); 70 local-only vs 71
  remote-only sessions; dispatch denials 101.

Expected post-change direction to check: `local_concurrency_limit` down,
`context_too_large` / `large_context_bypass` not materially up (the per-slot
clamp halves 323,584 -> 159,744), latency/throughput, GPU utilisation and
residency health.

## Rollback (AC4)

Rollback is a config edit plus one attributed restart, followed by live
verification:

1. Set `server.session_slot_pool_size: 2` in `proxy/config.yaml` on `dev`
   (leave `local_model_ctx_size: 655360` and every threshold/queue knob
   unchanged) and commit.
2. Restart from the clean main checkout via the start-proxy skill (never kill
   the proxy or llama-server by hand):

   ```bash
   cd /home/rgardler/projects/llm/proxy
   bash scripts/start-proxy.sh --restart \
     --reason "LP-0MXXWGOKK004NA6U: rollback local slot count 4 -> 2 (retain/rollback verdict)"
   ```

3. Expected verification:

   ```bash
   curl -s http://127.0.0.1:8000/health | jq '{status,llama_server_running,tts_server_running,tts_server_healthy}'
   # status=healthy, llama_server_running=true, tts_server_running=true, tts_server_healthy=true
   grep 'Large-context routing thresholds' /var/log/llama-proxy/proxy.log | tail -1
   # cold=38000 warm=300000 (ctx=655360 slots=2 per_slot_cap=323584 economic_ceiling=300000)
   ps -eo args | grep llama-server | grep -- '--parallel 2'
   curl -s http://127.0.0.1:8000/llama/local/status | jq '{total_slots,slots_stale}'
   # total_slots=2, slots_stale=false
   curl -s http://127.0.0.1:<Qwen-child-port>/slots | jq '[.[].n_ctx]'
   # [327680, 327680]
   ```

   `llama-server` restarts with the proxy (the signature's parallel count
   changes); `local_session_tenants` stays absent so the tenancy bound returns
   to 2 automatically.

## Retain/rollback verdict

**Pending** — to be recorded on `LP-0MXXWGOKK004NA6U` after the post-change
window closes restart-free and is compared against the baseline above.
