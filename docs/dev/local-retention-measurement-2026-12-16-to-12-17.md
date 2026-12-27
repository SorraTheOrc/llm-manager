# Local retention and session-interleaving measurement — before / after

**Work item:** LP-0MXNUGCYI004WDHM — *Measure local retention and
session-interleaving outcomes before/after* (epic LP-0MXNUFNZM003YTA9, *Keep
local work local* — step 5).
**Steps measured (all in the loaded build, ancestors of `44b45e8f9`):**

1. `LP-0MXNUG9KZ004HSJ7` (commit `7e3d7cf86`) — persist warm slot snapshots on
   every slot release, stop `slot_busy` suppression.
2. `LP-0MXNUGADE008126B` (commit `7e899accb`) — price verified restored
   residency in admission, calibrate the free-gate deadline capacity.
3. `LP-0MXNUGB970046L8P` (commit `30fc442d1`) — `local-preferred` for work
   clients, bounded-deferral escalation review.
4. `LP-0MXNUGC3H006THEC` (commit `cc18a54b6`) — per-turn virtual-slot scheduler
   with a bounded-LRU session snapshot pool.

**Deploy anchor:** proxy restart **2026-12-16T00:31:59.805Z** (pid 3919997,
loaded build `44b45e8f9`; log attribution `reason=deploy 44b45e8f9`).
**Baseline window:** 2026-12-14 18:47:00 → 21:47:00 UTC (3.0 h, the epic's
2026-12-14 analysis window).
**Post-change window:** 2026-12-16 00:32:00 → 2026-12-17 00:32:00 UTC (24.0 h,
first whole minute after the anchor).
**Dataset:** [`local-retention-measurement-2026-12-16-to-12-17.json`](local-retention-measurement-2026-12-16-to-12-17.json)
(committed derivation output; every figure in this document is in it or a
rounded rendering of it).
**Derivation script:** [`scripts/local_retention_measurement.py`](../../scripts/local_retention_measurement.py).

---

## Verdict

**PARTIAL SUCCESS — the contention and cache-restore mechanisms work, the
headline local turn share did not move.** On the clean 24 h post-change window
(restart-free for proxy and llama-server, synthetic/test sessions excluded):

- fallback rate per hour fell **30.1 %** (330.7/h → 231.3/h) and the hot
  contention class fell **72.3 %** (`local_concurrency_limit` 249.7/h → 69.3/h);
- the restore-hit rate is **98.1 %** (317 / 323 attempts; 0 invalidated) with
  **1,199** `virtual_slot_turn_end` releases; restored-cache dispatches rose from
  **25.6 %** to **36.4 %** of dispatches;
- cold-priced `prefill_budget_exceeded` refusals fell **25.5 %** per hour
  (80.7/h → 60.1/h) and from **95.3 %** to **84.8 %** of guard rejects;
- **local turn share did not move: 21.7 % → 22.1 % (+0.45 pp)** — the contention
  gain was offset by `resident_prefix_insufficient` growing **+228 %** per hour
  (30.7/h → 100.7/h, 92 → 2,416 events; now the largest fallback class at 43.5 %
  of fallbacks) and `context_too_large` rising 1.0/h → 12.0/h;
- two regressions rose: post-acceptance evictions **+32.3 %** per hour
  (5.67/h → 7.5/h) and a **new queue-wait tail** (max 4.5 ms → 49,566.8 ms, 6
  waits > 100 ms, 3 > 1 s).

**Pool-4 is NOT revisited.** The measured structural gain is the bounded-LRU
virtual-slot pool over the two physical slots (8 virtual slots, GO bake-off,
`LP-0MVOG8U4D0026YCL` pool-4 NO-GO unchanged): four physical slots would shrink
each slot's context and the earlier physical pool-4 evidence still holds.

**Follow-up** (all linked as `discovered-from` children of this item):

- **LP-0MXRJZFJJ0076UNP** (high, bug) — investigate the `resident_prefix_insufficient`
  rise (43.5 % of fallbacks): restored residency still does not clear the
  resident-prefix gate for most sessions.
- **LP-0MXRJZK2A008J372** (medium, bug) — attribute the `prefill_eta_exceeded`
  post-acceptance evictions and the queue-wait tail introduced with the
  virtual-slot scheduler / restored-residency admission.
- **LP-0MXHEVW72003BRZU** (existing, open) — the 1M context window now has direct
  evidence: `context_too_large` 287 events (12.0/h) vs 3 (1.0/h) baseline.
- **LP-0MXPCGOQT0080BI4** (existing, open) — the lease-fairness AC4 gate **fails**
  on this window (productive-holder denials 64 vs ≤ 1); see § 11.

---

## 1. Windows, restart integrity and coverage (AC2)

| Fact | Baseline | Post-change |
|---|---|---|
| Window (UTC, half-open) | `2026-12-14 18:47:00` → `21:47:00` | `2026-12-16 00:32:00` → `2026-12-17 00:32:00` |
| Length | 3.0 h | **24.0 h** |
| Anchor | epic baseline (no deploy anchor) | first whole minute after the 2026-12-16T00:31:59.805Z proxy restart (`44b45e8f9`) |
| Log coverage | complete, 0 gaps; start gap 1 s, end gap 0 s; 56,927 lines | complete, 0 gaps; start gap 0 s, end gap 2 s; 269,737 lines |
| Log segments | `proxy.log.2026-12-14_200301.gz` (23,816), `…14_211540.gz` (21,965), `…14_230306.gz` (11,146) | `proxy.log.2026-12-16_00` (72,785), `…16_06` (56,942), `…16_12` (93,491), `proxy.log-2026-12-17_00` (44,189), `…16_18` (2,330) |
| Proxy restarts **inside** the window (`Logging initialised … pid=`) | **2** — 20:03:06 pid 3060515, 21:15:44 pid 3103786 → **not restart-free** | **0** → **restart-free** |
| Backend (llama-server) restarts inside the window | analyzer `backend_restarts_in_window = 0` (llama-server log coverage caveat: `mismatch`, indicative only) | **0** — llama-server pid **3744891**, `ps lstart` **2026-12-15 20:19:34 UTC**, up before the window opened and after it closed |
| Analyzer `restart_free` | `false` (`proxy_restarts_in_window = 2`) | **`true`** (`proxy_restarts_in_window = 0`, `backend_restarts_in_window = 0`) |
| Synthetic/test (`audit-*`) sessions | present in the raw log — **excluded** from the measured population (§ 3) | present in the raw log — **excluded** from the measured population (§ 3) |

**AC2 reading.** The **measurement window** is the post-change window: **24.0 h**,
**restart-free for proxy and llama-server**, and its **measured population is
free of synthetic/test sessions** (every `audit-*` session is excluded by an
explicit filter, with the excluded volume published in § 3). The baseline window
is the epic's 3.0 h evening-peak analysis window — **not** restart-free (two
proxy restarts inside it, 20:03:06 and 21:15:44) and shorter than 24 h, so
**before/after numbers are compared as rates per hour and shares, never as raw
counts**. This is a documented limitation of the pre-change reference, not a
defect of the post-change window; see § 12.

## 2. Method and reproducible commands (AC1)

All figures are deterministic derivations over the proxy log stream in
`/var/log/llama-proxy`; no proxy state, no live slot, no network.

```bash
# 1. Analyzer summary (busy %, residency decisions/admits, request counts, restart facts)
python3 .pi/skills/proxy-usage-analysis/scripts/analyze_proxy_usage.py \
  --log-dir /var/log/llama-proxy \
  --start '2026-12-14 18:47:00' --end '2026-12-14 21:47:00' \
  --json --quiet --no-discord --no-metrics-update \
  --output-dir /tmp/retention-measure/baseline > /tmp/retention-measure/baseline.json

python3 .pi/skills/proxy-usage-analysis/scripts/analyze_proxy_usage.py \
  --log-dir /var/log/llama-proxy \
  --start '2026-12-16 00:32:00' --end '2026-12-17 00:32:00' \
  --json --quiet --no-discord --no-metrics-update \
  --output-dir /tmp/retention-measure/post > /tmp/retention-measure/post.json

# 2. Before/after retention + interleaving derivation (writes the committed dataset)
python3 scripts/local_retention_measurement.py \
  --log-dir /var/log/llama-proxy \
  --before-start '2026-12-14 18:47:00' --before-end '2026-12-14 21:47:00' \
  --after-start '2026-12-16 00:32:00' --after-end '2026-12-17 00:32:00' \
  --analyzer-before /tmp/retention-measure/baseline.json \
  --analyzer-after /tmp/retention-measure/post.json \
  --json > docs/dev/local-retention-measurement-2026-12-16-to-12-17.json

# 3. Restore outcomes alone (the same derivation the script consumes, all sessions)
python3 scripts/explain_virtual_slot_restores.py --log-dir /var/log/llama-proxy \
  --since '2026-12-16 00:32:00' --until '2026-12-17 00:32:00' --json

# 4. Lease-fairness AC4 denial classes (see § 11)
python3 scripts/prefill_recovery_verification.py --measure \
  --log-dir /var/log/llama-proxy --no-pipeline \
  --since '2026-12-16 00:32:00' --until '2026-12-17 00:32:00' --json
```

Derivations (`scripts/local_retention_measurement.py`):

| Metric | Log lines / field | Rule |
|---|---|---|
| completed turn | `Stream finished: … provider=…` | `provider=local` → local, else remote; `reason=error` terminals excluded |
| per-session transition | the session's completed turns, time-ordered | count of adjacent turns whose side (local/remote) differs |
| fallback | `Fallback triggered … from=local-qwen … reason=X` | counted by `reason=` |
| admission reject | `local_admission_guard decision=reject … reason=… capacity_basis=…` | cold-priced = `reason=prefill_budget_exceeded` **and** `capacity_basis=cold` |
| restore outcome | `slot_restore success` / `slot_restore_skipped reason=…` / `slot_restore_invalidated` | via `explain_virtual_slot_restores.collect`; hit rate = success / attempts |
| queue wait | `queue_wait_ms=` on `dispatch_first_byte_ms=` lines | linear-interpolated p50/p90/p99; tails `>100 ms`, `>1 s`, `>10 s` |
| dispatch cache state | `cache_state=warm|restored|cold|unknown` on the same lines | share of dispatches |
| post-acceptance eviction | `local_eviction_after_acceptance … reason=…` | counted by `reason=` |
| coverage | `scripts/lib/proxy_logs.measure_log_coverage` | adjacent-file gaps > 1 h, start/end gaps |
| proxy restart | `Logging initialised … pid=` in-window | 0 markers ⇒ restart-free |

Figure provenance: log-derived figures are **measured population** (synthetic
`audit-*` sessions excluded, default); `analyzer_all_sessions` figures (§ 10)
come from `analyze_proxy_usage.py --json` which has no session filter and are
over all sessions. `unfiltered` in the dataset keeps the all-session totals for
every log-derived metric so the exclusion delta is auditable.

## 3. Synthetic/test traffic (AC2)

Audit fixtures (`session=audit-…`: lease fixtures `audit-TEST-*` /
`audit-OSL-*`, phantom-occupancy and prefill probes `audit-PH-*`, `audit-SA-*`,
`audit-F-*`, `audit-WL-*`) issue genuine inference but are not operator
workload — the usage report already classifies them as agent-audit traffic
(`AUDIT_SESSION_PREFIX = "audit-"`). They are **excluded by prefix from every
measured metric**; `--include-synthetic` disables the filter.

| | Baseline | Post-change |
|---|---:|---:|
| Synthetic sessions in the log | 3,571 | 16,421 |
| Synthetic log lines / share of window lines | 12,340 (21.7 %) | 37,153 (13.8 %) |
| — `Stream finished` (incl. error terminals) | 60 | 180 |
| — `Fallback triggered` | 32 | 90 |
| — guard rejects / admits | 10 / 27 | 36 / 107 |
| — dispatches (`dispatch_first_byte_ms`) | 26 | 81 |
| — `local_eviction_after_acceptance` | 0 | 4 |
| — `local_dispatch_denied` / `measured_cache_abort` | 1 / 2 | 21 / 8 |

Exclusion delta on the headline counts (all sessions → measured):

| Metric | Baseline all → measured | Post all → measured |
|---|---|---|
| Completed turns local / remote | 418 / 1,450 → **392 / 1,416** | 1,925 / 6,585 → **1,844 / 6,490** |
| Fallbacks | 1,024 → **992** | 5,640 → **5,550** |
| Admission rejects | 264 → **254** | 1,736 → **1,700** |
| Cold-priced `prefill_budget_exceeded` | 252 → **242** | 1,467 → **1,442** |
| Dispatches | 420 → **394** | 1,918 → **1,837** |
| Post-acceptance evictions | 17 → **17** | 184 → **180** |

The exclusion moves no headline by more than 1.4 pp and changes no direction.

## 4. Headline before → after (AC3)

| Metric | Baseline (3.0 h) | Post-change (24.0 h) | Change |
|---|---:|---:|---:|
| Completed turns local / remote | 392 / 1,416 | 1,844 / 6,490 | — |
| **Local turn share** | **21.7 %** (0.2168) | **22.1 %** (0.2213) | **+0.45 pp** |
| Local turns / h · remote turns / h | 130.67 · 472.0 | 76.83 · 270.42 | −41.2 % · −42.7 % |
| Error streams (`reason=error`) | 6 (2.0/h) | 44 (1.83/h) | ~flat |
| **Fallback events** (`from=local-qwen`) | **992 (330.67/h)** | **5,550 (231.25/h)** | **−30.1 %/h** |
| **Cold-priced `prefill_budget_exceeded` rejects** | **242 (80.67/h)** | **1,442 (60.08/h)** | **−25.5 %/h** |
| — share of guard rejects | 95.3 % (242 / 254) | 84.8 % (1,442 / 1,700) | −10.46 pp |
| Guard admits | 515 | 2,394 | — |
| Guard rejects / h | 84.67 | 70.83 | −16.3 % |
| **Restore-hit rate** (success / attempts) | **31 / 31 = 100 %** (4 sessions) | **317 / 323 = 98.1 %** (38 sessions) | −1.9 pp |
| `virtual_slot_turn_end` releases | 0 (scheduler not deployed) | 1,199 | — |
| Dispatch `cache_state` warm / restored / cold / unknown | 177 · 101 · 109 · 7 (394) | 515 · 668 · 633 · 21 (1,837) | — |
| — shares | 44.9 / 25.6 / 27.7 / 1.8 % | 28.0 / 36.4 / 34.5 / 1.1 % | restored **+10.7 pp** |
| Sessions with completed turns | 38 | 148 | — |
| — with ≥ 1 local↔remote transition | 21 (55.3 %) | 90 (60.8 %) | +5.5 pp |
| — transitions total (local→remote / remote→local) | 187 (99 / 88) | 1,017 (530 / 487) | — |
| — per active session · per 100 turns | 4.92 · 10.34 | 6.87 · 12.21 | +1.86 /100 turns |
| **Post-acceptance evictions** | **17 (5.67/h)** | **180 (7.5/h)** | **+32.3 %/h** |
| — `prefill_eta_exceeded` / `measured_cache_deficit` | 7 / 10 | 109 / 71 | — |
| `measured_cache_abort` | 26 | 176 | — |
| `local_dispatch_denied` / `local_dispatch_yield` / `abandoned_slot_drain` | 26 / 0 / 13 | 277 / 57 / 95 | — |
| Queue wait ms p50 / p90 / p99 / max (n) | 1.0 / 1.9 / 3.11 / 4.5 (394) | 1.1 / 2.5 / 3.7 / **49,566.8** (1,837) | — |
| — waits > 100 ms / > 1 s / > 10 s | 0 / 0 / 0 | 6 / 3 / 3 | new tail |

## 5. Fallback reasons

Per hour (measured population), largest post-change classes first:

| Reason | Baseline count | Baseline /h | Post count | Post /h | Change /h |
|---|---:|---:|---:|---:|---:|
| `resident_prefix_insufficient` | 92 | 30.67 | 2,416 | 100.67 | **+228.3 %** |
| `local_concurrency_limit` | 749 | 249.67 | 1,662 | 69.25 | **−72.3 %** |
| `local_admission_guard` | 109 | 36.33 | 865 | 36.04 | −0.8 % |
| `context_too_large` | 3 | 1.0 | 287 | 11.96 | **+1,095.8 %** |
| `local_lease_active` | 17 | 5.67 | 188 | 7.83 | +38.2 % |
| `post_deadline_terminal` | 6 | 2.0 | 53 | 2.21 | +10.4 % |
| `tenant_limit` | 11 | 3.67 | 42 | 1.75 | −52.3 % |
| `HTTP` | 1 | 0.33 | 15 | 0.63 | +87.7 % |
| `large_context_bypass` | 0 | 0.0 | 11 | 0.46 | new |
| `empty_response` | 0 | 0.0 | 6 | 0.25 | new |
| `eta_exceeds_budget` | 3 | 1.0 | 1 | 0.04 | −95.8 % |
| `measured_cache_deficit` | 0 | 0.0 | 2 | 0.08 | new |
| `prefill_thrash_cooldown` | 1 | 0.33 | 2 | 0.08 | −75.1 % |
| **Total** | **992** | **330.67** | **5,550** | **231.25** | **−30.1 %** |

The epic's initial 2026-12-14 baseline sketch quoted slightly different reason
counts (`local_concurrency_limit` 649, `local_admission_guard` 87,
`resident_prefix_insufficient` 83, `context_too_large` 1); this document
re-derives the baseline from the raw segments with the rule in § 2 and is the
measurement of record. The direction is the same: capacity/contention dominates
the baseline, and after the change `local_concurrency_limit` more than halves
per hour while `resident_prefix_insufficient` becomes the top class.

## 6. Admission guard and cold-priced refusals

| | Baseline | Post-change |
|---|---:|---:|
| Guard admits | 515 | 2,394 |
| Guard rejects | 254 (84.67/h) | 1,700 (70.83/h) |
| — `prefill_budget_exceeded` (cold-priced, `capacity_basis=cold`) | **242** | **1,442** |
| — `eta_exceeds_budget_direct` | 5 | 122 |
| — `prefill_eta_exceeds_capacity` | 0 | 110 |
| — `prefill_eta_exceeds_deadline` | 0 | 14 |
| — `eta_exceeds_budget` | 7 | 12 |
| Cold-priced share of rejects | 95.3 % | 84.8 % |
| Cold-priced refusals / h | 80.67 | 60.08 (−25.5 %) |

Step 2 (pricing verified restored residency) is visible: cold-priced refusals
grew far more slowly than total dispatches (+818 % vs the baseline window, over
8× the wall-clock span), and their share of rejects fell 10.5 pp while the
`eta_exceeds_budget_direct` / `prefill_eta_exceeds_capacity` classes appeared.
The analyzer's own cold-refusal count (`prefill_budget_refusals`, all sessions)
is 252 → 1,467, consistent with the measured 242 → 1,442 plus the synthetic share.

## 7. Restores, warm admissions and cache state

- **Restore outcomes** (`explain_virtual_slot_restores.collect`, measured
  population): post-change **317 success / 323 attempts = 98.1 %**, 6 skipped
  (`no_prediction` 3, `below_break_even` 3), **0 invalidated**, 38 sessions (36
  with a success). Baseline: 31 / 31 = 100 %, 4 sessions, 0 turn-end releases.
  The all-session figures (incl. one `audit-*` restore line) are 318 / 324 =
  98.1 %, 39 sessions, 1,266 turn-end releases.
- **Warm admissions**: dispatches with `cache_state=warm` 177 of 394 (44.9 %) →
  515 of 1,837 (28.0 %) — a smaller *share* because restored dispatches grew
  (101 → 668, 25.6 % → 36.4 %); `cold` dispatches stayed a third (27.7 % →
  34.5 %). Analyzer residency: resident admits **187 → 1,610** over 4,366
  measured residency decisions (3,739 measured); idle admits **0 → 447**.
- **Restore-hit rate is not the bottleneck**: the mechanism restores almost
  every attempted snapshot (0 invalidations), yet restored dispatches still do
  not convert into local turn share — the loss is on the fallback side
  (`resident_prefix_insufficient`, § 5).

## 8. Session interleaving

| | Baseline | Post-change |
|---|---:|---:|
| Active sessions (≥ 1 completed turn) | 38 | 148 |
| With ≥ 1 local↔remote transition | 21 (55.3 %) | 90 (60.8 %) |
| Transitions total | 187 | 1,017 |
| — local→remote / remote→local | 99 / 88 | 530 / 487 |
| Per active session | 4.92 | 6.87 |
| Per 100 turns | 10.34 | 12.21 (+1.86) |

Interleaving per turn rose modestly (more sessions, slightly more switching per
100 turns) while local share stayed flat: sessions interleave more, but the
local side of the interleave did not grow.

## 9. Queue waits and post-acceptance evictions

| | Baseline | Post-change |
|---|---:|---:|
| Queue-wait samples (`queue_wait_ms`) | 394 | 1,837 |
| p50 / p90 / p99 (ms) | 1.0 / 1.9 / 3.11 | 1.1 / 2.5 / 3.7 |
| Max (ms) | 4.5 | **49,566.8** |
| > 100 ms / > 1 s / > 10 s | 0 / 0 / 0 | 6 / 3 / 3 |
| Post-acceptance evictions | 17 (5.67/h) | 180 (7.5/h) |
| — `prefill_eta_exceeded` | 7 | 109 |
| — `measured_cache_deficit` | 10 | 71 |
| `measured_cache_abort` | 26 | 176 |
| `abandoned_slot_drain` (routing-skip lines) | 13 | 95 |
| `local_dispatch_denied` | 26 | 277 |
| `local_dispatch_yield` lines (fairness yield) | 0 | 57 |

The contingency queue delivers near-instant dispatch in the body (p50 1.1 ms,
p90 2.5 ms), but a **new tail** exists (3 waits > 10 s, max 49.6 s) and
post-acceptance evictions per hour rose 32 % — both tracked in
LP-0MXRJZK2A008J372.

## 10. Analyzer cross-check (all sessions, no session filter)

| Metric | Baseline | Post-change |
|---|---:|---:|
| Local / remote requests (analyzer) | 426 / 1,454 (22.7 % local) | 1,967 / 6,578 (23.0 % local) |
| Local busy % (dispatch→finish union) | 92.3 % (9,963.4 s of 10,800) | 56.6 % (48,890.9 s of 86,400) |
| — decode / prefill busy (s) | 9,169.0 / 794.4 | 42,606.1 / 6,284.8 |
| — avg / peak concurrency | 1.62 / 2 | 1.34 / 4 |
| Analyzer `prefill_budget_refusals` | 252 | 1,467 |
| Residency decisions (measured) | 302 (247) | 4,366 (3,739) |
| Residency resident admits | 187 | 1,610 |
| Idle admits | 0 | 447 |
| `prefill_deadline_events` | 0 | 0 |

The analyzer's all-session request share (22.7 % → 23.0 %) agrees with the
measured completed-turn share (21.7 % → 22.1 %): the flat local share is not a
filtering artefact. Local busy fell because the same work took fewer slot-hours
and the baseline is an evening-peak 3 h window at 92.3 % busy (§ 12).

## 11. Lease-fairness AC4 gate (cross-item)

`scripts/prefill_recovery_verification.py --measure` over the same 24 h window
(recorded on LP-0MXPCGOQT0080BI4): `wedge_denials` **0** (pass),
`productive_holder_denials` **64** against the **≤ 1** AC4 gate → **gate NOT
MET**; `short_hold_denials` 107, `stale_owner_denials` 127,
`fairness_yield_denials` 57, `denials_examined` 298. The gate failure is
tracked on LP-0MXPCGOQT0080BI4 / LP-0MVOJ6KAW004EBV0.

## 12. Caveats

- **Baseline is a 3 h busy evening-peak window, not restart-free.** It contains
  two proxy restarts (20:03:06, 21:15:44) and ran at 92.3 % local busy; the post
  window averages 24 h at 56.6 % busy. Compare **rates per hour and shares**,
  never raw counts. The baseline is the epic's fixed 2026-12-14 reference; no
  restart-free 24 h "before" window exists for this deploy.
- **Post window is restart-free** for the proxy (0 `Logging initialised` markers;
  pid 3919997 from 2026-12-16T00:31:59.805Z, next restart 2026-12-17T00:53:14Z —
  after the window) and llama-server (pid 3744891 from 2026-12-15T20:19:34Z,
  still running at window close). The analyzer's llama-server log join reports
  `coverage: mismatch` (184 releases), so its backend figures are indicative;
  the pid start time is the authoritative restart-free evidence. The proxy
  restart at 00:31:59 was followed by failed spawn attempts and a TTS timeout;
  health was clean from 00:32:54 and the first dispatch line (00:33:06) already
  carries the new build.
- **Synthetic/test sessions are present in the raw log** (`audit-*`, § 3) — the
  *measured population* excludes them; the window is not literally free of
  synthetic log lines, and analyzer figures are over all sessions. The exclusion
  delta is published in § 3 and changes no direction.
- **Baseline reason counts differ slightly from the epic's initial sketch**
  (§ 5); this document's re-derivation is the measurement of record.
- `prefill_deadline_events` is 0 in both windows (the prefill-deadline path did
  not fire), so the post-window eviction rise is the `prefill_eta_exceeded`
  class, not a deadline expiry.

## 13. Verdict and follow-up (AC4)

**Verdict: partial success — mechanism validated, headline outcome not
achieved.** Fallback rate, contention fallbacks, cold-priced refusals and
restored-cache share all improved materially; restore-hit rate is 98.1 % with
zero invalidations; but local turn share is flat (21.7 % → 22.1 %), because
`resident_prefix_insufficient` rose 3.3× per hour and became the dominant
fallback, and post-acceptance evictions and the queue-wait tail regressed.

**Pool-4: not reconsidered.** The gain measured here comes from the
bounded-LRU virtual-slot pool over the two physical slots (8 virtual slots; GO
bake-off `LP-0MVOG8U4D0026YCL` remains NO-GO because the reuse uplift is not
produced and four physical slots shrink per-slot context).

**Follow-up work items** (all linked from this item as `discovered-from`):

| Item | Priority | Scope |
|---|---|---|
| LP-0MXRJZFJJ0076UNP | high (bug) | `resident_prefix_insufficient` rise (+228.3 %/h; 43.5 % of fallbacks) — why restored residency does not clear the resident-prefix gate |
| LP-0MXRJZK2A008J372 | medium (bug) | post-acceptance evictions (+32.3 %/h) and the new queue-wait tail (max 49.6 s) |
| LP-0MXHEVW72003BRZU (existing, open) | — | 1M context window; `context_too_large` 287 events (12.0/h vs 1.0/h) |
| LP-0MXPCGOQT0080BI4 (existing, open) | — | lease-fairness AC4 gate **NOT MET** (productive-holder denials 64 vs ≤ 1) |
