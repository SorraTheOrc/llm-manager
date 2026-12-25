# Virtual-slot spike: measured save/restore tables, break-even model and verdict

**Item:** `LP-0MVKU4A7L0007KAO` (C7 of the virtual-slot spike `LP-0MVGD9ZKI004ETTE`).
**Date:** 2026-12-17.
**Question:** does a llama-server slot save/restore actually avoid re-prefill
(the win), or does this hybrid-attention build invalidate the restored cache
and re-prefill anyway (the cost), and is an N-session-over-2-physical-slot
"virtual slot" layer worth building?

## Verdict

**Verdict: `conditional`** — virtual slots are viable only under a named
condition: the retained session-snapshot pool must stay bounded inside the
20 GiB disk budget (the 8-entry bounded LRU pool modelled 5,220.27 MiB with
100 % restore success in the committed deterministic replay) **and** restores
must be gated so a snapshot predicted to miss or be invalidated is not restored
on every turn (cooldown/drop-on-invalidation). The live 8-concurrent-session
A/B p50/p90/abandonment comparison and the N=8 host page-cache/MemAvailable
delta were not measured (open follow-up `LP-0MXRJABY100441MH`), and the
restore hit-rate was measured on 38k/72k tokens only.

**Driving measurement (quoted verbatim from
`proxy/benchmarks/results/restore-3/restore.json`):**

> Restore avoids re-prefill: overall hit-rate 100% at threshold 0.9; fastest size 72000 tokens at 713.05x.

The restored cache was **not** rejected: 38k tokens replayed in 0.118 s against
a 44.572 s cold prefill (**377.73×**); 72k replayed in 0.146 s against
104.105 s (**713.05×**), with median cached ratio 0.9999 and every pair's slot
clearance proven. Save cost is negligible beside the prefill it replaces
(0.133–0.581 s p50, measured on 38k/72k/100k).

---

## Provenance and run conditions

Measured in a quiet window: the operator stopped all dispatchers at ~2026-12-11
19:35 UTC; the pre-run measurement recorded 0 local dispatches in the trailing
5 minutes, `slot_pool_exhausted` 0, `prefill_eta_exceeded` 0, and
`MemAvailable` 24.0 GiB. Runs targeted the live llama-server at
`http://127.0.0.1:8080` (model `Qwen`) after the quiet-window gate; see
`LP-0MXJB0FI8004E9N8` for the sweep log.

| Run | Label | Inputs | Command (from `proxy/`) | Raw artefact |
|---|---|---|---|---|
| Save cost | `save-2` | 38k, 72k, 100k; 2 reps | `python3 -m benchmarks.slot_save_restore_benchmark --mode save --bands 38k,72k,100k --reps 2 --run-label save-2` | `proxy/benchmarks/results/save-2/save.json` |
| Restore cost + hit-rate | `restore-3` | 38k, 72k; 2 reps | `python3 -m benchmarks.slot_save_restore_benchmark --mode restore --bands 38k,72k --reps 2 --run-label restore-3` | `proxy/benchmarks/results/restore-3/restore.json` |
| Restored-cache invalidation | `invalidation-4` | 38k, 72k; 5 shapes; 1 rep | `python3 -m benchmarks.slot_save_restore_benchmark --mode invalidation --bands 38k,72k --second-slot-id 1 --llama-log /var/log/llama-proxy/llama-server.log --run-label invalidation-4` | `proxy/benchmarks/results/invalidation-4/invalidation.json` |
| Memory / page-cache pressure | — | planned `--mode memory --bands 38k --n-target 8` | not executed | no `memory.json` exists |
| End-to-end virtual-slot contention | — | planned 8 sessions over 2 physical slots | not executed (prototype had no CLI driver) | no live A/B artefact; deterministic replay below |

Result-file notes and commands are committed beside each raw artefact under
`proxy/benchmarks/results/{save-2,restore-3,invalidation-4}/RESULTS_NOTE.md`.

---

### Table 1 — Save size and time

Source: `proxy/benchmarks/results/save-2/save.json` (`by_size`; 12 total
attempts = 6 completions + 6 saves; 6/6 saves ok, 0 failures by any class).

| Tokens | Save attempts | Ok | Save p50 (s) | Save p90 (s) | Save max (s) | On-disk size (MiB) | Bytes/token | Expected KV table (B/token) | Measured / expected |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 38000 | 2 | 2 | 0.133 | 0.271 | 0.271 | 748.8 | 20,592.41 | 10,901.6 | **1.89×** |
| 72000 | 2 | 2 | 0.183 | 0.415 | 0.415 | 1191.5 | 17,320.90 | 10,901.6 | **1.59×** |
| 100000 | 2 | 2 | 0.581 | 0.912 | 0.912 | 1556.0 | 16,294.92 | 10,901.6 | **1.49×** |
| 124000 | — | — | — | — | — | — | — | — | **not measured** (band not run) |

- The 124k band was in the planned four-size sweep but was **not measured**;
  no value for it is claimed here (open follow-up `LP-0MXRJABY100441MH`).
- **Bytes/token cross-check disagreement:** `proxy/benchmarks/kv_memory_table.py`
  gives `1362.7 MiB / 131072 cells` = **10,901.6 B/token**; the measured
  snapshots are 20,592.41 / 17,320.90 / 16,294.92 B/token (1.89× / 1.59× /
  1.49× the table expectation). The save artefact's
  `kv_bytes_per_token_expected` field is `null`, so this cross-check is
  stated here rather than read from the artefact; the disagreement is recorded,
  not hidden. The KV table describes per-cell q8_0 KV only; the measured
  snapshot is larger.
- Failure classes are retained by design (`timeout`, `http_error`, `exception`,
  `skipped`); this run recorded **0** failures, including no ReadTimeout.

### Table 2 — Restore time

Source: `proxy/benchmarks/results/restore-3/restore.json` (`by_size`).

| Tokens | Pairs | Cold first-byte p50 (s) | Restored first-byte p50 (s) | Speed-up | Clearance proven | Median cached ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 38000 | 2 | 44.572 | 0.118 | **377.73×** | 2/2 | 0.9999 |
| 72000 | 2 | 104.105 | 0.146 | **713.05×** | 2/2 | 0.9999 |
| 100000 | — | — | — | — | — | **not measured** |
| 124000 | — | — | — | — | — | **not measured** |

The restore cost is 0.118–0.146 s in these runs; the 100k/124k restore cost was
not measured and in the break-even model below is split into a measured 38k/72k
value and an explicitly **assumed** conservative value.

### Table 3 — Restore hit-rate

Source: `proxy/benchmarks/results/restore-3/restore.json` (`by_size`,
`hit_threshold: 0.9`).

| Tokens | Attempts | Hit | Partial | Miss | Hit-rate | Token cross-check |
|---:|---:|---:|---:|---:|---:|---|
| 38000 | 2 | 2 | 0 | 0 | **100%** | token ratio agreed with `usage.prompt_tokens_details.cached_tokens` |
| 72000 | 2 | 2 | 0 | 0 | **100%** | agreed |
| 100000 | — | — | — | — | **not measured** | — |
| 124000 | — | — | — | — | **not measured** | — |

Hit is token-derived (`cached_tokens = prompt_total − timings.prompt_n`), never
latency-derived; a 200-OK restore that re-prefilled the whole prompt would be
classified as a `miss`. None occurred in the measured runs. Overall hit-rate
in the artefact is **100%**, and `clear_unproven_attempts` is 0.

### Table 4 — Invalidated-restore rate

Source: `proxy/benchmarks/results/invalidation-4/invalidation.json` (`cells`;
1 attempt per shape × band; 10 attempts total). Per-shape rows are the
authoritative evidence; same-slot and cross-slot rows are never merged.

| Shape | Tokens | Slot relation | Attempts | Hit-rate | Hit / partial / miss | Restore-OK | Median cached ratio | Median tokens re-processed | Slot ids |
|---|---:|---|---:|---:|---|---:|---:|---:|---|
| `exact_replay` | 38000 | same_slot | 1 | **100%** | 1 / 0 / 0 | 100% | 0.9999 | 0.0001 | 0 |
| `exact_replay` | 72000 | same_slot | 1 | **100%** | 1 / 0 / 0 | 100% | 0.9999 | 0.0001 | 0 |
| `one_turn_extension` | 38000 | same_slot | 1 | **100%** | 1 / 0 / 0 | 100% | 0.9999 | 0.0001 | 0 |
| `one_turn_extension` | 72000 | same_slot | 1 | **100%** | 1 / 0 / 0 | 100% | 0.9999 | 0.0001 | 0 |
| `cross_slot` | 38000 | cross_slot | 1 | **100%** | 1 / 0 / 0 | 100% | 0.9999 | 0.0001 | 1 |
| `cross_slot` | 72000 | cross_slot | 1 | **100%** | 1 / 0 / 0 | 100% | 0.9999 | 0.0001 | 1 |
| `prefix_drift` | 38000 | same_slot | 1 | 0% | 0 / 1 / 0 | 100% | 0.0003 | 0.9997 | 0 |
| `prefix_drift` | 72000 | same_slot | 1 | 0% | 0 / 1 / 0 | 100% | 0.0002 | 0.9998 | 0 |
| `cold_control` | 38000 | same_slot | 1 | 0% | 0 / 0 / 1 | 100% | 0.0000 | 1.0000 | 0 |
| `cold_control` | 72000 | same_slot | 1 | 0% | 0 / 0 / 1 | 100% | 0.0000 | 1.0000 | 0 |

- **Prefix-drift guard: PASS** — `drift_guard = {checked: true, ok: true,
  hit_rate: 0.0, max_ok_rate: 0.05, why: "prefix drift correctly earned no credit"}`.
  A deliberately mismatched head earned no credit, so the hit signal does not
  over-credit.
- **Unattributed markers: 0** (`unattributed_markers: 0`).
  Quoted result sentence (`proxy/benchmarks/results/invalidation-4/invalidation.json`
  `verdict_sentence`): "Cross-slot and same-slot restore hit rates are identical (100% same-slot vs 100% cross-slot, delta +0 pp) for the working shapes (exact_replay, one_turn_extension, cross_slot); prefix_drift and cold_control are 0% controls by design."
- **Corrected slot-relation reading:** the working shapes are 100% same-slot
  (`exact_replay`, `one_turn_extension`) vs 100% cross-slot (`cross_slot`) —
  **no difference**, so restored prefixes are fully reusable either way. The
  historical generated sentence claimed cross-slot beat same-slot (100% vs
  50%) by averaging the two controls (`prefix_drift`, `cold_control`, 0% by
  design) into the same-slot mean; that aggregation bug is fixed in
  `LP-0MXKCXNRV001U271` (commit `c99d18d33`), and the buggy sentence is
  deliberately not reproduced as the conclusion.
- Sample size is 1 attempt per cell per band; the 100k/124k invalidation rate
  was not measured.

### Table 5 — Memory delta

Sources: `proxy/benchmarks/results/save-2/save.json` (`by_size` for measured
per-snapshot size/bytes-per-token) and
`proxy/benchmarks/results/pool_bakeoff_virtual_2026_12_15/summary.json`
(modelled 8-entry pool disk footprint). The dedicated `--mode memory` run was
**not executed**: no `memory.json` exists for this spike.

| Quantity | Measured / derived value | Source | Status |
|---|---|---|---|
| Per-snapshot on-disk 38k | 748.8 MiB (785,188,720 B) | `save-2/save.json` | **measured** |
| Per-snapshot on-disk 72k | 1191.5 MiB | `save-2/save.json` | **measured** |
| Per-snapshot on-disk 100k | 1556.0 MiB | `save-2/save.json` | **measured** |
| Per-snapshot on-disk 124k | — | — | **not measured** |
| Bytes/token 38k / 72k / 100k | 20,592.41 / 17,320.90 / 16,294.92 | `save-2/save.json` | **measured** |
| N=8 total at 38k (8 × 748.8) | 5,990.4 MiB | arithmetic from `save-2/save.json` | **derived, not measured** |
| N=8 total at 72k (8 × 1191.5) | 9,532.0 MiB | arithmetic from `save-2/save.json` | **derived, not measured** |
| N=8 total at 100k (8 × 1556.0) | 12,448.0 MiB | arithmetic from `save-2/save.json` | **derived, not measured** |
| 8-entry bounded LRU pool modelled disk footprint | 5,220.27 MiB | `pool_bakeoff_virtual_2026_12_15/summary.json` | **modelled in deterministic replay, not a live N=8 run** |
| Host `/proc/meminfo` `Cached` growth | — | — | **not measured** (`memory.json` absent) |
| Host `MemAvailable` delta | — | — | **not measured** |
| Snapshot read-back bandwidth (MiB/s) | — | — | **read-back bandwidth not measured** |
| ROCm VRAM | — (degraded ~0.2 GB reading) | fidelity convention | **non-available / non-graded**, not estimated |

The N=8 totals in this table are arithmetic from measured per-snapshot means,
explicitly **derived, not measured**; they are not presented as a measured
page-cache or host-memory reading. The measured memory/page-cache run remains
open under `LP-0MXRJABY100441MH`.

### Table 6 — End-to-end contention metrics

Sources: `proxy/benchmarks/results/pool_bakeoff_virtual_2026_12_15/summary.json`
(deterministic replay of the 2026-10-24 thrash-window fixture with the busy
gate fixed) and the measured baseline reference in the same artefact.

**Live 8-concurrent-session A/B contention metrics were not measured.** The
harness-side prototype (`proxy/benchmarks/virtual_slot_prototype.py`) has a
state machine and tests but no CLI driver, so no p50/p90 live TTFT or live
abandonment comparison was produced by this spike; that remains open under
`LP-0MXRJABY100441MH`. The committed deterministic replay gives the following
snapshot-pool contention metrics instead, and is labelled as a replay:

| Arm | Live slots | Retained pool | Calibrated aggregate reuse | Calibrated median >20k | Restore success | Busy/cooldown exclusions | Disk footprint (MiB) | Local serve share | Cold prompts (>20k) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Measured baseline reference | 2 | per-session | 26.1% | 15.6% | — | — | — | — | 28/227 |
| `control_busy_fixed` | 2 | per-session | 38.90% | 34.47% | 100% | 0 / 0 | 18,765.44 | 0.31 | 21/309 |
| `virtual_slots` | 2 | 8 (bounded LRU) | 38.52% | 34.29% | 100% | 0 / 0 | 5,220.27 | 0.31 | 22/309 |

All six bake-off gates (G1–G6) pass for `virtual_slots` with verdict `go`
(`failed_gates: []`); the replay is a snapshot-pool dimension replay, not a
live concurrency measurement. Live TTFT p50/p90 and live abandonments are
**not measured** for 8 virtual sessions.

---

## Break-even model

The break-even condition is an explicit inequality; every term is measured
except the values explicitly marked **assumed** or **derived**:

```
hit_rate × (cold_prefill_s − restore_s) > (1 − hit_rate) × eviction_reprefill_s + save_s_share
```

- `cold_prefill_s` — full cold prefill of the same prompt (win when a restore hits).
- `restore_s` — restore first-byte latency (measured for 38k/72k; conservatively
  assumed at the largest measured value 0.146 s for 100k/124k because those
  bands were not measured).
- `eviction_reprefill_s` — cold re-prefill paid by the session whose slot is
  evicted. Modelled equal to `cold_prefill_s` (the evicted session re-prefills
  its own same-sized prompt cold).
- `save_s_share` — the save cost paid per swap-out, conservatively taken as the
  measured save p50 per save (0.581 s at 100k; 0.581 s assumed for 124k as the
  largest measured save, since 124k was not measured), not amortised over
  multiple hits.

Solving for the break-even hit-rate with `eviction_reprefill_s = cold_prefill_s`:

```
hit_rate* = (cold_prefill_s + save_s_share) / (2 × cold_prefill_s − restore_s)
```

**Cold-prefill baseline stated:** the parent's traffic window
(2026-10-19 07:23 → 2026-10-20 07:23) recorded `dispatch_first_byte_ms`
**median 61.8 s, p90 269.8 s** (max 817 s), and the parent's impact analysis
gives the solitary cold-prefill rate **~254 new tok/s**. These historical
baselines are quoted from `LP-0MVGD9ZKI004ETTE`'s impact analysis and the
committed prefill-concurrency record
(`docs/dev/prefill-concurrency-2026-11-11.md`); they are **not re-derived**
here. Where a per-size cold prefill was measured in this spike
(`restore-3` cold p50 44.572 s at 38k, 104.105 s at 72k; `save-2` cold
completions 172.046/172.731 s at 100k) it is used; 124k uses the parent's
~254 tok/s figure (124000 / 254 = 488.19 s), labelled **derived**.

| Tokens | `cold_prefill_s` (s) | `restore_s` (s) | `eviction_reprefill_s` (s) | `save_s_share` (s) | Solved `hit_rate*` | Measured hit-rate |
|---:|---:|---:|---:|---:|---:|---:|
| 38000 | 44.572 (measured, `restore-3`) | 0.118 (measured, `restore-3`) | 44.572 (assumed = C) | 0.133 (measured, `save-2`) | **50.2%** | **100%** (2/2, `restore-3`) |
| 72000 | 104.105 (measured, `restore-3`) | 0.146 (measured, `restore-3`) | 104.105 (assumed = C) | 0.183 (measured, `save-2`) | **50.1%** | **100%** (2/2, `restore-3`) |
| 100000 | 172.046 (measured, `save-2` completion rows; lower of 172.046/172.731) | 0.146 (**assumed**, largest measured restore) | 172.046 (assumed = C) | 0.581 (measured, `save-2`) | **50.2%** | **not measured** |
| 124000 | 488.19 (**derived** from ~254 tok/s; not measured) | 0.146 (**assumed**) | 488.19 (assumed = C) | 0.581 (**assumed**, largest measured save) | **50.1%** | **not measured** |

Interpretation: with the evicted session paying a cold re-prefill equal to the
win, the break-even hit-rate is ~50.1–50.2% at every measured size. The two
measured hit-rates (38k, 72k) are 100%, far above break-even, and the measured
save/restore costs are 0.1–0.6 s against 44.6–104.1 s cold prefills. For
100k/124k the hit-rate is **not measured**; their break-even rows are shown
with the assumptions stated, not as measured outcomes.

---

## Substitutes (ranked, since the verdict is `conditional`)

### Substitute 1 — Shorter post-stream lease (cheapest; no new geometry)

- **Owning items:** `LP-0MRHV4UYE0013F6P` (release-on-finish: default
  `local_dispatch_lease_timeout_seconds` reduced from **180 s to 60 s** plus
  release on session eviction), followed by `LP-0MSKLI4FH0082TEB` (60 s → 15 s)
  and `LP-0MSUO82NF002HUMC` (raised base lease to **30 s** as the safety net).
  The shipped per-turn scheduler `LP-0MXNUGC3H006THEC` (commit `cc18a54b6`)
  releases the physical slot at turn end (`lease_released
  reason=virtual_slot_turn_end`) instead of holding the post-stream cooldown.
- **Measured evidence:**
  - `LP-0MRHV4UYE0013F6P` measured the 180 s idle-lease hold (session finished
    13:50:49, lease released 13:53:56; next session blocked by
    `local_concurrency_limit`) and reduced the default to 60 s with release on
    session eviction.
  - `LP-0MSKLI4FH0082TEB` reduced the base lease to 15 s (cutting idle-lease
    denials, with a 15× increase in mid-request orphan cleanups), and
    `LP-0MSUO82NF002HUMC` settled the safety-net value at 30 s.
  - The committed deterministic replay (`proxy/benchmarks/results/pool_bakeoff_virtual_2026_12_15/summary.json`)
    with turn-end release shows **0** `slot_busy` exclusions and **100%**
    restore success with the live 2-slot geometry.

### Substitute 2 — Idle-aware local admission

- **Owning items:** `LP-0MVGD9Z8Z0055Y5J` (implementation),
  `LP-0MVGHXD59008UOUD` (measurement tooling),
  `LP-0MVJXGSEG0045IAF` (≥24 h window).
- **Measured evidence (window 2026-10-22 21:48 → 2026-10-23 21:48, 24.0 h):**
  31 `local_idle_admit` events, **0 local first bytes (0% conversion)** — 22
  admitted prompts were cancelled at `prefill_deadline_exceeded` and 9 were
  rejected by `local_admission_guard` (`eta_exceeds_budget_direct`). The
  tool's recommendation was `measure`, not `enable_by_default`
  (`docs/dev/idle-window-measurement-2026-10-22-to-2026-10-23.json`). A later
  post-fix window (eligibility fix) recorded 57 admissions, 6 first bytes, 30
  deadline cancellations and 21 neither. As a standalone lever it does not
  close the capacity gap; it is cheap and can complement a shorter lease.

### Substitute 3 — More physical slots (N=3 / N=4)

- **Owning items:** `LP-0MVGCQ3QN009HRE8` (re-evaluation; recommends **keep
  N=2**), `LP-0MVGPEP3O000RKKD` (controlled N=2/N=3 quiet-window sweep),
  `LP-0MVN3KPEC007WWL5` (pool-4 bake-off parent; `LP-0MVOG8U4D0026YCL` covers
  the NO-GO record).
- **Measured evidence:**
  - The controlled N=2/N=3 sweep ran in a quiet window but both runs are
    **INVALID for local metrics — local stream share 0.0%** (see
    `proxy/benchmarks/results/slot_sweep_2_3_4_20261023/RESULTS_NOTE.md`), so
    the N=3 concurrency benefit is not validated by that sweep.
  - The pool-4 bake-off is **NO-GO**: candidate B (retained pool 4) produced
    median >20k reuse 15.5% vs the 31.2% required and a 56.1% busy/cooldown
    exclusion share (vs 20.0% ceiling); candidate A (literal 4 live slots)
    shrinks the per-slot clamp from 126,976 to 61,440 tokens and collapses
    local serve share from 29.82% to 6.89% (measured in the committed bake-off
    evidence with `docs/slot-snapshot-pool-evaluation-LP-0MVN3KPEC007WWL5.md`).
  - This is the most expensive substitute and has the weakest measured
    evidence; rank it third.

---

## Fidelity caveats

Convention reference: `docs/slot-count-verdict-lp-0mv9ungeb009xuz5.md`.

- **Not measured (explicit):** the `--mode memory` run for N=8 (no
  `memory.json`; host page-cache `Cached`/`MemAvailable` delta, read-back
  bandwidth and per-snapshot 124k footprint are absent), the 124k save/restore
  band, the 100k/124k restore hit-rate/invalidation cells, live 8-concurrent
  A/B TTFT p50/p90/abandonments, and per-slot physical KV memory. All are
  recorded as open under `LP-0MXRJABY100441MH`; none is presented as measured.
- **Derived or assumed values are labelled:** N=8 totals are arithmetic from
  measured means (derived, not measured); 124k cold prefill is derived from the
  parent's ~254 tok/s; restore/save terms for 100k/124k not measured are marked
  assumed in the break-even table.
- **VRAM is non-available:** the ROCm reading on this host is degraded
  (~0.2 GB reading) and is reported as **non-available / non-graded**, never
  estimated, per the fidelity convention.
- **Live-load validity caveat:** the save/restore/invalidation runs were taken
  in a quiet window with dispatchers stopped (0 local dispatches in the
  trailing 5 min). Under live load, prefill contention changes absolute
  latency; the historical window baseline (median 61.8 s, p90 269.8 s) is the
  live-load reference and is cited, not re-derived. The deterministic
  bake-off replay is not live-load evidence.
- **Sample sizes:** save has 2 reps per measured band; restore has 2 pairs per
  measured band; invalidation has 1 attempt per shape × band. These are small
  samples; the 100%-hit rows are the measured values at those sizes and n.
- **Invalidation aggregate bug:** the raw `invalidation-4` cells are valid
  (prefix-drift guard PASS), but its originally rendered summary sentence
  averaged control shapes into the same-slot mean and was fixed by
  `LP-0MXKCXNRV001U271`; this doc uses the per-shape cells and the corrected
  working-shape comparison (100% vs 100%, no difference).

## No production behaviour change

The spike's implementation and measurement commits are restricted to
`proxy/benchmarks/`, `proxy/tests/` and `docs/`; **no file under
`proxy/proxy/` was modified** by the spike.

**Commits touched (16 commits, 19 files; +6,049 / −389 lines):**

- Harness and measurement children: `1367b939f` (C1 scaffolding),
  `e1be36fda` (C2 save), `4f436e2eb` (C3 restore), `c437f2eb4` (C4
  invalidation), `1014602de` (C5 memory), `2ada32876` (C6 prototype).
- Sweep execution and harness fixes (`LP-0MXJB0FI8004E9N8`): `9ed702668`,
  `6c243cdff`, `50bc139b3`, `81b4c9d17`, `9fc766158`, `e67793d6e`,
  `19dee20db`, `ce9fa947c`.
- Invalidation fixes: `11464e782` (`LP-0MXKBKR8V003QL3H`),
  `c99d18d33` (`LP-0MXKCXNRV001U271`).

**`git diff --stat` restricted to the allowed paths (union across those
commits; no path outside `proxy/benchmarks/`, `proxy/tests/`, `docs/`):**

```
 docs/dev/memory-page-cache-measurement.md          |   60 +
 docs/dev/restore-hit-rate-measurement.md           |   70 +
 docs/dev/restored-cache-invalidation.md            |  103 +-
 docs/dev/slot-save-cost-measurement.md             |   45 +
 docs/dev/virtual-slot-prototype.md                 |   66 +
 proxy/benchmarks/README.md                         |   82 +
 proxy/benchmarks/invalidation.py                   |  385 +-
 proxy/benchmarks/memory_pressure.py               |  300 +
 proxy/benchmarks/restore_hit.py                   |  290 +
 proxy/benchmarks/save_cost.py                     |  201 +-
 proxy/benchmarks/slot_save_restore_benchmark.py   | 2494 +-
 proxy/benchmarks/virtual_slot_prototype.py        |  296 +
 proxy/tests/test_benchmark_run.py                 |   37 +
 proxy/tests/test_invalidation.py                  |  289 +
 proxy/tests/test_memory_pressure.py               |  149 +
 proxy/tests/test_restore_hit.py                   |  186 +
 proxy/tests/test_save_cost.py                     |  148 +
 proxy/tests/test_slot_save_restore_benchmark.py   |  686 +
 proxy/tests/test_virtual_slot_prototype.py        |  162 +
 19 files changed, 6049 insertions(+), 389 deletions(-)
```

- **`proxy/config.yaml` sha unchanged by the spike:** sha256 at the base before
  C1 (`1367b939f^`) and after C6 (`2ada32876`) is
  `67083be3c0c075b2b15983f52506279dcf136953978015dcda1efb5622315db2`
  (identical); none of the 16 spike/measurement commits touches
  `proxy/config.yaml`. (Later production commits after this chain, such as
  `LP-0MXNUGC3H006THEC`, are outside the spike diff.)
- **Proxy healthy after the runs:** on 2026-12-17, `GET
  http://127.0.0.1:8000/health` returned 200 `{"status":"healthy","ready":true,
  "slots_surface_status":"ok","slots_stale":false}`, and `GET
  http://127.0.0.1:8080/health` returned 200 `{"status":"ok"}`.
- **This doc commit** adds only `docs/virtual-slot-spike-LP-0MVGD9ZKI004ETTE.md`,
  the committed result artefacts under `proxy/benchmarks/results/`, and the
  doc consistency test `proxy/tests/test_virtual_slot_spike_doc.py`.

## Traceability

Every measured number in this document traces to a committed artefact:

- `proxy/benchmarks/results/save-2/save.json` — save time/size/bytes-per-token.
- `proxy/benchmarks/results/restore-3/restore.json` — restore time/hit-rate.
- `proxy/benchmarks/results/invalidation-4/invalidation.json` — per-shape
  invalidation, tokens re-processed, drift guard, unattributed markers.
- `proxy/benchmarks/results/pool_bakeoff_virtual_2026_12_15/summary.json` —
  deterministic contention replay and modelled disk footprint.
- `docs/dev/idle-window-measurement-2026-10-22-to-2026-10-23.json` — idle-aware
  admission conversion evidence.
- `proxy/benchmarks/results/slot_sweep_2_3_4_20261023/RESULTS_NOTE.md` — N=3
  sweep invalid-local-metrics evidence.
- `docs/slot-snapshot-pool-evaluation-LP-0MVN3KPEC007WWL5.md` — pool-4 NO-GO
  and candidate A/B evidence.
- `proxy/benchmarks/kv_memory_table.py` — KV bytes/token expectation.
- `docs/dev/prefill-concurrency-2026-11-11.md` — ~254 tok/s solitary baseline.
- Historical window baseline (median 61.8 s, p90 269.8 s) is cited from the
  parent item `LP-0MVGD9ZKI004ETTE` impact analysis and is not re-derived.
