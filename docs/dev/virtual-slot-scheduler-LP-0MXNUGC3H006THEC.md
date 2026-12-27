# Per-turn virtual-slot scheduler with a bounded LRU snapshot pool

`LP-0MXNUGC3H006THEC` — step 4 of epic `LP-0MXNUFNZM003YTA9` (*Keep local work
local*). Module: `proxy/proxy/virtual_slot_scheduler.py`.

## Why

At the time of this record `session_slot_pool_size: 2` was the **physical** GPU
slot geometry (2 x 327,680 = 655,360 tokens total) and this change does not
touch it. Since LP-0MXXWGOKK004NA6U the shipped geometry is 4 x 163,840 =
655,360 tokens total (clamp 159,744); the scheduler preserves whatever
geometry is configured. With two slots, two sessions could hold a
physical slot at once and every other session falls back remote
(`local_concurrency_limit` 649 times in the 2026-12-14 3 h window). The problem
is not the geometry but the lease lifetime: a finished turn keeps its inactive
lease reserved for the post-stream cooldown, so a third session cannot use an
idle slot.

Measured save/restore is cheap beside the cold prefill it replaces: save
0.03–0.29 s, restore 0.02–0.09 s, >= 99.4 % cache effectiveness
(`docs/slot-snapshot-pool-evaluation-LP-0MVN3KPEC007WWL5.md`) against 20–481 s of
cold prefill. The lever is reuse and interleaving, not more slots.

## How it works

The scheduler multiplexes **N virtual session slots** (default 8) over the
**P physical slots** (2) at per-turn granularity:

1. **Turn start** — the session's dispatch binds any free physical slot (a
   returning session is not pinned to its old slot). The turn is admitted when a
   slot is free; otherwise it joins the fair waiting queue.
2. **Turn end** — the physical slot lease is released (`lease_released
   reason=virtual_slot_turn_end`) instead of being held for the 30 s post-stream
   cooldown, while the session's warm snapshot is retained in the bounded pool
   as its *virtual* slot. This is what lets at least four sessions interleave
   locally over the two physical slots.
3. **Next turn** — the snapshot is restored into *any* free physical slot when
   the predicted cached ratio clears the break-even threshold; otherwise the
   request pre-fills cold.

Two accompanying pieces decide the restore and bound the retention:

### Restore break-even gate (no thrash)

A restore is issued only when its **predicted cached ratio** (from the snapshot's
`.ratio.json` sidecar, via the same `ratio_from_sidecar`/`safety_margin` chain
the routing seed uses) clears

```
max(session_snapshot_restore_min_cached_ratio,
    restore_cost_seconds * cold_prefill_tokens_per_second / prompt_tokens)
```

with the measured restore cost 0.09 s and the most conservative measured
cold-prefill rate 156 tok/s. Below the threshold the request falls back to cold
prefill and logs `slot_restore_skipped … reason=below_break_even`. A missing
sidecar is `reason=no_prediction`; a session in cooldown is
`reason=restore_cooldown`.

Restore failures arm a per-session cooldown
(`session_snapshot_restore_cooldown_seconds`, default 300 s). A restore that
returns 200 but is then measured as a **miss** (hybrid-attention checkpoint
invalidation: cached ratio ~ 0) is classified as `invalidated`: the stale
snapshot is dropped from the pool, its file and sidecar retired, and the session
put in cooldown, so the useless snapshot is not restored again every turn.

### Bounded LRU snapshot pool

- Retained snapshots are bounded by an **entry cap**
  (`session_snapshot_pool_max_entries`, default = virtual slot count) **and a
  disk budget** (`session_snapshot_pool_max_gib`, default 20 GiB, matching
  `scripts/cleanup-slot-cache.sh`).
- Eviction is least-recently-used. A returning session with cache history keeps
  **retention priority** (its entry is evicted only after every non-priority
  entry); when every entry is protected the oldest is still evicted, so the
  caps always converge and priority can never make the pool unbounded.
- Each pruned snapshot is deleted **together with its `.ratio.json` sidecar**
  through the shared sidecar helper (the same coupling the invalidation path
  uses), and `sweep_orphan_sidecars` removes any sidecar whose `.bin` is gone,
  so no orphan sidecar remains. `enforce_snapshot_budget` applies the same
  budget to the on-disk directory (protecting the file just saved), so the
  bound holds across proxy restarts too.
- The cleanup story is unchanged operationally: the daily
  `scripts/cleanup-slot-cache.sh` still enforces the age/orphan rules; the
  in-process pool now keeps the directory inside the size budget between runs.

### Fairness

A returning session with cache history keeps retention priority in the waiting
queue; a waiter that has been skipped `max_priority_skips` (1) times ages past
every priority waiter, so neighbours are served within a bounded number of
grants and cannot be starved.

## Configuration

All keys live in the `server` block of `proxy/config.yaml` (documented there):

| Key | Default | Purpose |
|---|---|---|
| `session_virtual_slot_enabled` | `false` when absent (shipped `true`) | One-value rollback; absent = pre-change behaviour |
| `session_virtual_slot_pool_size` | `8` | Logical session slots over the physical slots (>= 4) |
| `session_snapshot_pool_max_gib` | `20` | Disk budget for retained snapshots |
| `session_snapshot_pool_max_entries` | = virtual slots | Entry cap on the retained pool |
| `session_snapshot_restore_min_cached_ratio` | `0.05` | Restore break-even floor |
| `session_snapshot_restore_cooldown_seconds` | `300` | No-thrash cooldown after a failure/invalidation |
| `session_snapshot_retention_priority_seconds` | `900` | Window in which a returning session's snapshot keeps eviction priority |

Geometry is never written by this module: at the time of this record
`session_slot_pool_size` stayed `2` (now 4 since LP-0MXXWGOKK004NA6U) and
`local_model_ctx_size` stays `655360`, i.e. 327,680 per slot then and 163,840
per slot at the shipped 4 slots (`virtual_slot_scheduler.geometry_summary`
reports it, tests assert it).

## Bake-off re-run with the busy gate fixed — verdict **GO**

The pool-4 NO-GO (`LP-0MVOG8U4D0026YCL`) was caused by `skip_when_busy`
suppressing 56.1 % of persistence decisions; step 1
(`LP-0MXNUG9KZ004HSJ7`) made a busy skip keep its snapshot intent (deferred /
completion save) instead of dropping it. The C2 §4 replay is re-run with the
busy gate fixed and the bounded LRU pool as the candidate:

| Arm | Live slots | Retained pool | Busy gate | Cal. aggregate | Cal. median >20k | Restore success | Disk (MiB) | Serve share |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `control_busy_fixed` | 2 | per-session | fixed | 38.90 % | 34.47 % | 100 % | 18,765 | 0.3100 |
| `virtual_slots` | 2 | **8 (bounded LRU)** | fixed | **38.52 %** | **34.29 %** | **100 %** | **5,220** | **0.3100** |

Measured baseline: 26.1 % aggregate / 15.6 % median >20k (28 of 227 cold). All
six C2 §4.3 gates pass for the candidate — G1 (reuse uplift: +12.42 pp
aggregate, +18.69 pp median, paired per-session median delta +0.002264), G2
(100 % restore success, **0 %** busy/cooldown exclusions), G3 (2 slots /
126,976 clamp), G4 (per-band restore inside the adaptive timeout), G5 (5,220 MiB
<= 20 GiB, local serve share not lower) and G6 (deterministic, calibrated to the
measured baseline) — so the re-run verdict is **GO**.

The unbounded control shows the busy-gate fix is the dominant reuse lever; the
candidate's contribution is holding that same reuse class inside a bounded pool
(28 % of the unbounded footprint) while at least four sessions interleave over
the two physical slots per turn.

Evidence:

- `proxy/benchmarks/results/pool_bakeoff_virtual_2026_12_15/summary.json`
  (machine-readable, regenerated by
  `python3 proxy/tests/virtual_slot_bakeoff.py --write`);
- `proxy/benchmarks/results/pool_bakeoff_virtual_2026_12_15/RESULTS_NOTE.md`.

## Tests

`proxy/tests/test_virtual_slot_scheduler.py` covers per-turn swap / save /
restore interleaving over shared slots, the LRU and disk-cap pruning (with no
orphan sidecars), restore failure / invalidation fallback, fairness and the
geometry assertion; `proxy/tests/test_virtual_slot_bakeoff.py` pins the
committed go/no-go evidence byte-for-byte.
