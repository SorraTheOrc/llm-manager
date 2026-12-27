# Restored-cache invalidation — measured run `invalidation-4`

Committed evidence for the virtual-slot spike results doc
(`docs/virtual-slot-spike-LP-0MVGD9ZKI004ETTE.md`, item `LP-0MVKU4A7L0007KAO`).
Harness: `proxy/benchmarks/invalidation.py` via
`proxy/benchmarks/slot_save_restore_benchmark.py --mode invalidation`
(measurement child `LP-0MVKU2J0T0023RRW`, commit `c437f2eb4`; shape-construction
fixes `LP-0MXKBKR8V003QL3H`, commit `11464e782`).

## Provenance

- **Run label:** `invalidation-4`
- **Generated (UTC):** `2026-12-12T11:53:13.669373+00:00`
- **Command (from `proxy/`):** `python3 -m benchmarks.slot_save_restore_benchmark --mode invalidation --bands 38k,72k --second-slot-id 1 --llama-log /var/log/llama-proxy/llama-server.log --run-label invalidation-4`
- **Target:** `http://127.0.0.1:8080` (llama-server), model `Qwen`, second slot `1`
- **Load:** quiet window — all dispatchers stopped by the operator at ~2026-12-11 19:35 UTC; 0 local dispatches in the trailing 5 min, `slot_pool_exhausted` 0, `prefill_eta_exceeded` 0, `MemAvailable` 24.0 GiB.
- **Raw artefact:** `invalidation.json` (copied verbatim from `/var/tmp/sweeps/invalidation-4/` on 2026-12-17 by `LP-0MVKU4A7L0007KAO`).

## Contents / caveats

- 10 cells (5 shapes × 2 bands), **1 attempt per cell**; `unattributed_markers`
  0; prefix-drift guard **PASS** (`drift_guard.ok: true`, `hit_rate: 0.0`,
  `max_ok_rate: 0.05`).
- Per-shape cells are authoritative: `exact_replay` and `one_turn_extension`
  (same-slot) and `cross_slot` (cross-slot) all hit at 100 % with median cached
  ratio 0.9999; `prefix_drift` and `cold_control` hit at 0 % as designed.
- The run's rendered verdict sentence ("Cross-slot invalidation is better than
  same-slot (hit-rate 100% vs 50% ...)") averaged the control shapes into the
  same-slot mean and is **not** committed or repeated. The aggregation bug was
  fixed in `LP-0MXKCXNRV001U271` (commit `c99d18d33`): the working shapes are
  100 % same-slot vs 100 % cross-slot — no difference.
- Only bands `38k`, `72k` were run; `100k`/`124k` invalidation is not measured.
