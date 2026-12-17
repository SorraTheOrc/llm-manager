# Slot save cost — measured run `save-2`

Committed evidence for the virtual-slot spike results doc
(`docs/virtual-slot-spike-LP-0MVGD9ZKI004ETTE.md`, item `LP-0MVKU4A7L0007KAO`).
Harness: `proxy/benchmarks/save_cost.py` via
`proxy/benchmarks/slot_save_restore_benchmark.py --mode save`
(measurement child `LP-0MVKU2ID0005FOJN`, commit `e1be36fda`).

## Provenance

- **Run label:** `save-2`
- **Generated (UTC):** `2026-12-11T21:59:50.778786+00:00`
- **Command (from `proxy/`):** `python3 -m benchmarks.slot_save_restore_benchmark --mode save --bands 38k,72k,100k --reps 2 --run-label save-2`
- **Target:** `http://127.0.0.1:8080` (llama-server), model `Qwen`, slot `0`
- **Load:** quiet window — all dispatchers stopped by the operator at ~2026-12-11 19:35 UTC; 0 local dispatches in the trailing 5 min, `slot_pool_exhausted` 0, `prefill_eta_exceeded` 0, `MemAvailable` 24.0 GiB.
- **Raw artefact:** `save.json` (copied verbatim from `/var/tmp/sweeps/save-2/` on 2026-12-17 by `LP-0MVKU4A7L0007KAO`).

## Contents / caveats

- 12 attempts = 6 cold completion rows + 6 save rows; 6/6 saves `ok`, 0 failures.
- Per-size save p50/p90/max, on-disk size and bytes/token are aggregated in
  `by_size`; the two reps per band are 2 saves each.
- Only bands `38k`, `72k`, `100k` were run. `124k` was **not measured** and is
  absent from this artefact (open follow-up `LP-0MXRJABY100441MH`).
- `kv_bytes_per_token_expected` is `null` in the artefact; the cross-check
  against `proxy/benchmarks/kv_memory_table.py` (`1362.7 MiB / 131072` cells =
  10,901.6 B/token) is recorded in the results doc (measured 1.49–1.89× higher).
