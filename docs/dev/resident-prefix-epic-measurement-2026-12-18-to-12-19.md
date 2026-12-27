# Resident-prefix admission epic — post-deploy 24 h measurement (2026-12-18 → 2026-12-19)

**Work item:** LP-0MXRHBZN2001IRBE — *Epic: Reduce `resident_prefix_insufficient`
fallbacks — min-ratio tuning, warm-credit coverage and never-local recovery*
**Changes measured (loaded build `e1498d5b7`):**

1. `LP-0MXRHC70A0063RQW` (`d0987ed68`) — `local_resident_prefix_min_ratio`
   0.50 → 0.45.
2. `LP-0MXRHC78N009URL9` (`1f5fd9af6`) — warm-prefix credit coverage (slot
   save/seed/restore gaps, recorded-prefix ordering, cross-session index).
3. `LP-0MXRHC7HQ005FJGH` (`e1498d5b7`) — **no runtime change**: analysis and
   trade-off record only (no return path meets the queue gate), `docs/dev/never-local-return-path-tradeoffs-2026-12-18.md`.

**Deploy anchor:** proxy restart **2026-12-18T21:59:59.372Z** (pid 1287165,
`Logging initialised`, attributed `reason=operator-requested restart after
fresh post-fix 24 h window LP-0MXBECQ8Z001UGBO closed (2026-12-17T21:55Z ->
2026-12-18T21:55Z) — deploys dev e1498d5b7 (LP-0MXRHC70A0063RQW min-ratio 0.45
+ LP-0MXRHC78N009URL9 warm-prefix credit coverage)`). Log segments for the
anchor carry exactly this attribution; llama-server restarted with it (warm KV
and prompt cache not preserved).

**Baseline window:** 2026-12-16 00:32:00 → 2026-12-17 00:32:00 UTC (24.0 h,
restart-free, build `44b45e8f9`) — the window of record in
[`local-retention-measurement-2026-12-16-to-12-17.md`](local-retention-measurement-2026-12-16-to-12-17.md).
**Post-fix window:** 2026-12-18 22:00:00 → 2026-12-19 22:00:00 UTC (24.0 h,
first whole minute after the anchor); the next proxy restart (2026-12-19
22:05:07Z) lands outside it.
**Dataset:** [`resident-prefix-epic-measurement-2026-12-18-to-12-19.json`](resident-prefix-epic-measurement-2026-12-18-to-12-19.json).
**Derivation:** [`scripts/local_retention_measurement.py`](../../scripts/local_retention_measurement.py)
(the shared instrument; its `meta.work_item` constant still reads its original
work item — the dataset is otherwise unmodified tool output) plus
`analyze_proxy_usage.py --json` and a token/`routed_resident_prefix` scan
described in § 2.

---

## Verdict

The epic's primary gate moved decisively and three of its four acceptance
criteria are met; **AC2 misses on one metric**: the analyzer's average stream
duration rose +19.6 % (34.2 s → 40.9 s), above the ±5 % tolerance. The rise
tracks a composition shift toward larger local turns (local prompt tokens per
turn +15.6 %, completion tokens per turn +20.7 %), not slower prefill per
admitted local turn (−3.9 %) — the converted decisions are the larger-prompt
population the change deliberately admits. **Producer decision (2026-12-23):
the miss is accepted — this post-fix result is the new baseline** (average
stream duration 40.9 s); no rollback is applied and
`local_resident_prefix_min_ratio` stays `0.45`.

| AC | Verdict | Deciding number |
|---|---|---|
| 1 — `resident_prefix_insufficient` below baseline, share below 42.9 %, structure recorded | **MET** | 2,416 → **1,513** fallbacks (−37.4 %); share of fallbacks 43.5 % → **33.6 %** |
| 2 — no increased prefill time, converted decisions ≤ 38,000, evictions ≤ 9.6 % | **MET (re-baselined by producer decision 2026-12-23)** | original-baseline miss: avg stream duration 34.2 → **40.9 s (+19.6 %, tolerance ±5 %)** — accepted as the new baseline; prefill per admitted local turn −3.9 % ✓, evictions 5.0 % ✓, converted decisions max 37,128 tokens ✓ |
| 3 — queue wait p50 ≤ 2 ms, p90 ≤ 5 ms, no material tail regression | **MET** | p50 1.1 → **1.2 ms**, p90 2.5 → **2.5 ms**, max 49,566.8 ms → **3.9 ms** |
| 4 — children terminal and linked, regressions linked, `## Impact` present | **MET** | 3/3 children `in_review`; trade-offs recorded; `## Impact` present |

## 1. Window, restart integrity and coverage

| Fact | Baseline (2026-12-16 → 12-17) | Post-fix (2026-12-18 → 12-19) |
|---|---|---|
| Window (UTC, 24.0 h, half-open) | 2026-12-16 00:32:00 → 2026-12-17 00:32:00 | 2026-12-18 22:00:00 → 2026-12-19 22:00:00 |
| Proxy restarts in window (`Logging initialised … pid=`) | 0 | **0** |
| Backend (llama-server) restarts in window | 0 | **0** |
| Log coverage | complete, 0 gaps, 5 segments | complete, 0 gaps, 5 segments |
| Loaded build | `44b45e8f9` | `e1498d5b7` |
| Synthetic `audit-*` sessions excluded | 13.8 % of lines | excluded (default filter) |

The post-fix window is **restart-free for both proxy and llama-server** and
its five proxy-log segments cover every second of the 24 h with no gap.

## 2. Method and reproducible commands

All figures are deterministic derivations over the proxy log stream in
`/var/log/llama-proxy`; no proxy state, no live slot, no network.

```bash
# 1. Analyzer summaries (local busy %, prefill/decode, residency decisions, speeds)
python3 .pi/skills/proxy-usage-analysis/scripts/analyze_proxy_usage.py \
  --log-dir /var/log/llama-proxy \
  --start '2026-12-16 00:32:00' --end '2026-12-17 00:32:00' \
  --json --quiet --no-discord --no-metrics-update \
  --output-dir /tmp/retention-fix/before > /tmp/retention-fix/before.json

python3 .pi/skills/proxy-usage-analysis/scripts/analyze_proxy_usage.py \
  --log-dir /var/log/llama-proxy \
  --start '2026-12-18 22:00:00' --end '2026-12-19 22:00:00' \
  --json --quiet --no-discord --no-metrics-update \
  --output-dir /tmp/retention-fix/after > /tmp/retention-fix/after.json

# 2. Before/after retention + interleaving derivation (writes the committed dataset)
python3 scripts/local_retention_measurement.py \
  --log-dir /var/log/llama-proxy \
  --before-start '2026-12-16 00:32:00' --before-end '2026-12-17 00:32:00' \
  --after-start '2026-12-18 22:00:00' --after-end '2026-12-19 22:00:00' \
  --analyzer-before /tmp/retention-fix/before.json \
  --analyzer-after /tmp/retention-fix/after.json \
  --json > docs/dev/resident-prefix-epic-measurement-2026-12-18-to-12-19.json
```

Two further derivations over the same window segment lists (synthetic
`audit-*` sessions excluded):

* **Tokens sent / received** — `Stream finished: … tokens=<prompt>/<completion>/<total> … provider=…`
  lines with measured usage (`tokens=missing` excluded), summed per window and
  split by provider `local` vs remote.
* **Converted decisions** — `routing_resident_prefix` lines with
  `0.45 <= reuse_ratio < 0.50` (the band the lowered `min_ratio` newly admits).

## 3. Headline before → after (share-based)

| Metric | Baseline | Post-fix | Δ |
|---|---:|---:|---:|
| Completed turns (local / remote / total) | 1,844 / 6,490 / 8,334 | 1,587 / 5,893 / 7,480 | local −13.9 %, total −10.2 % |
| Local turn share | 22.13 % | 21.22 % | **−0.91 pp** |
| Local turns per hour | 76.8 | 66.1 | −13.9 % |
| `resident_prefix_insufficient` fallbacks | **2,416** (100.7/h) | **1,513** (63.0/h) | **−37.4 %** |
| — share of all fallbacks | **43.5 %** | **33.6 %** | **−9.9 pp** |
| `routing_resident_prefix decision=resident_prefix_insufficient` | 2,678 | 1,736 | −35.2 % |
| All fallbacks | 5,550 | 4,508 | −18.8 % |
| Post-acceptance evictions | 180 (7.5/h, **9.8 %** of local turns) | 80 (3.3/h, **5.0 %** of local turns) | **−55.6 %** |
| `measured_cache_abort` | 176 | 125 | −29.0 % |
| Queue wait p50 / p90 / p99 (ms) | 1.1 / 2.5 / 3.7 | **1.2 / 2.5 / 3.4** | within gate |
| Queue wait max (ms) / >100 ms / >1 s | 49,566.8 / 6 / 3 | **3.9 / 0 / 0** | tail gone |
| Restore attempts / hit rate | 323 / 98.1 % | 300 / 96.3 % | −1.8 pp |
| Dispatch cache state warm / restored / cold | 28.0 % / 36.4 % / 34.5 % | 27.2 % / 32.4 % / 34.1 % | −0.8 / −4.0 / −0.4 pp |
| Local busy % (analyzer, dispatch→finish union) | 56.6 % (48,890.9 s) | 58.7 % (50,703.5 s) | +2.1 pp |
| Prefill busy seconds (analyzer) | 6,284.8 | 5,199.0 | **−17.3 %** |
| Prefill busy **per admitted local turn** | 3.408 s | **3.276 s** | **−3.9 % (within ±5 %)** |
| Average stream duration (analyzer) | 34.2 s | **40.9 s** | **+19.6 % (FAILS ±5 %)** |
| Local prompt tokens / turn | 40,282 | 46,568 | +15.6 % |
| Local completion tokens / turn | 480 | 580 | +20.7 % |
| Tokens sent (prompt, measured subset) | 427,632,432 | 337,121,988 | −21.2 % |
| — local share of tokens sent | 74,280,174 (**17.4 %**) | 73,904,053 (**21.9 %**) | **+4.5 pp** |
| Tokens received (completion) | 2,670,853 | 2,338,454 | −12.4 % |
| — local share of tokens received | 885,800 (**33.2 %**) | 919,934 (**39.3 %**) | **+6.1 pp** |

The epic description's baseline (`2,422` fallbacks = `42.9 %` of all fallbacks)
is the all-session count (2,422 / 5,715 = 42.4 % on the all-session line count;
2,416 / 5,550 = 43.5 % on the derived population). Both denominators fall well
below the bar in the post-fix window (all-session `resident_prefix_insufficient`
**1,516 / 4,600 = 33.0 %**).

## 4. Fallback reasons (derived population, share of all fallbacks)

| Reason | Baseline | Post-fix | Δ count |
|---|---:|---:|---:|
| `resident_prefix_insufficient` | 2,416 (43.5 %) | **1,513 (33.6 %)** | −903 |
| `local_concurrency_limit` | 1,662 (29.9 %) | 1,954 (43.3 %) | +292 |
| `local_admission_guard` | 865 (15.6 %) | 625 (13.9 %) | −240 |
| `context_too_large` | 287 (5.2 %) | 196 (4.3 %) | −91 |
| `local_lease_active` | 188 (3.4 %) | 91 (2.0 %) | −97 |
| `post_deadline_terminal` | 53 (1.0 %) | 52 (1.2 %) | −1 |
| `tenant_limit` | 42 (0.8 %) | 51 (1.1 %) | +9 |
| `HTTP` | 15 (0.3 %) | 10 (0.2 %) | −5 |
| `large_context_bypass` | 11 (0.2 %) | 8 (0.2 %) | −3 |
| `empty_response` | 6 | 1 | −5 |
| `prefill_thrash_cooldown` | 2 | 3 | +1 |
| `unmeasured_residency_cold` | 0 | 4 | +4 |
| other (`measured_cache_deficit`, `eta_exceeds_budget`) | 3 | 0 | −3 |
| **Total** | **5,550** | **4,508** | −1,042 |

`local_concurrency_limit` is now the largest fallback class (43.3 %), offsetting
part of the resident-prefix gain — it is the slot-contention bucket the epic
explicitly puts out of scope (a slot-availability/queueing problem, not a
prefix-credit one).

## 5. Admission guard, cold-priced refusals and converted decisions

| Metric | Baseline | Post-fix |
|---|---:|---:|
| Admission admits / rejects | 2,394 / 1,700 | 1,860 / 1,275 |
| — rejects per hour | 70.8 | 53.1 |
| Cold-priced `prefill_budget_exceeded` rejects | 1,442 (60.1/h) | 1,233 (51.4/h) |
| — cold share of rejects | 84.8 % | 96.7 % |

**Converted decisions** (`0.45 <= reuse_ratio < 0.50`, the band the lowered
`min_ratio` newly admits): **24 admitted** decisions, **all** priced at
`new_tokens <= 38,000` — min 73, **max 37,128** (0 over the 38,000 cold cap,
0 with missing `new_tokens`). The other 10 band decisions were refused by
unrelated gates (`tenant_limit` 2, `large_context_bypass` 8).

## 6. Restores, evictions and counters

| Metric | Baseline | Post-fix |
|---|---:|---:|
| `slot_restore` attempts / success / skipped | 323 / 317 / 6 | 300 / 289 / 11 |
| Hit rate | 98.1 % | 96.3 % |
| — skipped reasons | `no_prediction` 3, `below_break_even` 3 | `below_break_even` 11 |
| `virtual_slot_turn_end` releases | 1,199 | 1,045 |
| Post-acceptance evictions | 180 (`prefill_eta_exceeded` 109, `measured_cache_deficit` 71) | 80 (`measured_cache_deficit` 49, `prefill_eta_exceeded` 31) |
| — share of local turns | 9.8 % | **5.0 %** |
| `measured_cache_abort` | 176 | 125 |
| `local_dispatch_denied` / `local_dispatch_yield` lines | 277 / 57 | 150 / 4 |
| `abandoned_slot_drain` | 95 | 68 |

## 7. Queue waits

| `queue_wait_ms` (on `dispatch_first_byte_ms` lines) | Baseline | Post-fix |
|---|---:|---:|
| n | 1,837 | 1,582 |
| p50 | 1.1 ms | **1.2 ms** |
| p90 | 2.5 ms | **2.5 ms** |
| p99 | 3.7 ms | **3.4 ms** |
| max | 49,566.8 ms | **3.9 ms** |
| > 100 ms / > 1 s / > 10 s | 6 / 3 / 3 | **0 / 0 / 0** |

The AC3 gates (p50 ≤ 2 ms, p90 ≤ 5 ms, no material tail regression) are met —
the baseline tail is gone and p50 moved +0.1 ms.

## 8. Tokens sent / received

Derived from `Stream finished: … tokens=<prompt>/<completion>/<total>` lines
with measured usage (`tokens=missing` excluded; synthetic `audit-*` sessions
excluded):

| | Baseline | Post-fix | Δ |
|---|---:|---:|---:|
| Tokens sent (prompt) | 427,632,432 | 337,121,988 | −21.2 % |
| — local | 74,280,174 (17.4 %) | 73,904,053 (21.9 %) | +4.5 pp |
| — remote | 353,352,258 (82.6 %) | 263,217,935 (78.1 %) | −4.5 pp |
| Tokens received (completion) | 2,670,853 | 2,338,454 | −12.4 % |
| — local | 885,800 (33.2 %) | 919,934 (39.3 %) | +6.1 pp |
| — remote | 1,785,053 (66.8 %) | 1,418,520 (60.7 %) | −6.1 pp |

Local tokens sent held flat (−0.5 %) while total prompt tokens fell 21.2 %,
and local completion tokens rose +3.9 % — the local share of both directions
increased (local turn share fell 0.9 pp only because total workload fell
10.2 % and fewer turns completed locally per hour).

## 9. Analyzer cross-check (all sessions, no session filter)

| Metric | Baseline | Post-fix |
|---|---:|---:|
| Local / remote requests (analyzer) | 1,967 / 6,578 (23.0 % local) | 1,741 / 5,901 (22.8 % local) |
| Local busy % (dispatch→finish union) | 56.6 % | 58.7 % |
| — prefill / decode busy (s) | 6,284.8 / 42,606.1 | 5,199.0 / 45,504.5 |
| — avg / peak concurrency | 1.34 / 4 | 1.38 / 3 |
| — streams / total compute (s) | 1,919 / 65,675.8 | 1,708 / 69,776.7 |
| — **avg stream duration (s)** | **34.2** | **40.9 (+19.6 %)** |
| Residency decisions (measured) | 4,366 (3,739) | 3,278 (2,798) |
| Residency resident admits | 1,610 | 1,439 |
| Local admission admits / rejects | 1,764 / 1,736 | 1,398 / 1,288 |
| `prefill_budget_refusals` | 1,467 | 1,245 |
| Local idle admits | 447 | 312 |
| Local evictions after acceptance | 184 | 83 |
| `fallback_events` | 5,715 | 4,600 |
| Prompt-eval speed median (tok/s) | 494.6 (p10 114.3, p90 759.1; 2,045 samples) | **517.5** (p10 149.0, p90 731.8; 204 samples) |
| Decode speed median (tok/s) | 18.1 (2,045 samples) | 16.2 (204 samples) |

**On the AC2 stream-duration miss.** Average stream duration is
`total compute / streams` over the dispatch→finish intervals. The number of
local streams fell 11 % (1,919 → 1,708) while total compute rose 6.2 %
(65,675.8 s → 69,776.7 s), so the per-stream average rose +19.6 %. The per-turn
token composition explains it: local prompt tokens/turn +15.6 % and local
completion tokens/turn +20.7 % — exactly the larger-prompt population the
lowered min-ratio and the wider warm-prefix credit deliberately admit.
Prefill time per admitted local turn is **better** (−3.9 %), and prompt-eval
median throughput is better (517.5 vs 494.6 tok/s), so this is not slower
prefill per token; it is more (and longer-output) work per local turn. The
decode-speed medians (16.2 vs 18.1 tok/s) come from an incomplete
llama-server-log sample in the post-fix window (the analyzer matched 204 of
2,045 samples; the post-fix llama-server rotation retained only the first
~2 h of the window), so they are advisory only.

## 10. AC verdicts and producer decision

* **AC1 — MET.** Clean restart-free ≥ 24 h before/after measurement recorded
  with the share-based tables and tokens sent/received: `resident_prefix_insufficient`
  **1,513 < 2,422** baseline, share **33.6 % < 42.9 %**, with the reason mix,
  local turn share, queue wait, post-acceptance evictions and tokens above.
* **AC2 — MET on the re-baselined criterion (producer decision 2026-12-23).**
  Prefill busy per admitted local turn **−3.9 %** (within ±5 % ✓); converted
  decisions all priced at `new_tokens <= 38,000` (max 37,128 ✓);
  post-acceptance evictions **5.0 %** of local turns (≤ 9.6 % ✓). Against the
  original 2026-12-16 → 12-17 baseline **average stream duration 34.2 s →
  40.9 s (+19.6 %) — outside the ±5 % tolerance**; the analysis attributes the
  rise to the intended composition shift (larger local prompts and longer
  local completions per turn), not to slower prefill per token. **The producer
  accepted that miss and adopted this result (40.9 s) as the new baseline**;
  no rollback is applied.
* **AC3 — MET.** Queue wait p50 **1.2 ms** ≤ 2 ms, p90 **2.5 ms** ≤ 5 ms, no
  tail regression (max 3.9 ms vs 49,566.8 ms; 0 waits > 100 ms vs 6).
* **AC4 — MET.** All three children terminal and linked; child 3's trade-off
  record is linked; the epic description carries `## Impact`.

**Producer decision (AC2) — recorded 2026-12-23:** the composition-driven
average stream-duration shift is accepted and this result is the new baseline;
the epic closes with AC2 re-baselined.

## 11. Caveats

* The 2026-12-16 → 12-17 baseline ran on build `44b45e8f9`; the post-fix window
  ran on `e1498d5b7`, which also carries the intervening `dev` commits deployed
  between the two windows (notably the residency refresh-path hardening
  `LP-0MXBECO6U003HK6O`, deployed 2026-12-17T21:54:38Z). The comparison is
  therefore "epic children + intervening dev changes vs baseline", not a pure
  single-change A/B.
* Total workload differed between the two 24 h windows (completed turns
  8,334 → 7,480, −10.2 %); all comparisons are share-based where possible, and
  absolute counts are reported alongside.
* The `avg_stream_duration` figure is a mean over dispatch→finish intervals and
  is sensitive to the long tail (the baseline window contains a few
  multi-thousand-second streams: median per-stream duration 14.0 s → 19.0 s on
  a stream-start→finish pairing; the analyzer mean is reported above as the AC
  metric).
* The post-fix decode/prompt-eval speed samples come from a partial
  llama-server-log rotation (204 of 2,045 baseline samples).
* Tokens sent/received cover the reported-token subset (`tokens=missing`
  lines excluded), synthetic `audit-*` sessions excluded.
