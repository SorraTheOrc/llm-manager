# Restore cost and hit-rate — measured run `restore-3`

Committed evidence for the virtual-slot spike results doc
(`docs/virtual-slot-spike-LP-0MVGD9ZKI004ETTE.md`, item `LP-0MVKU4A7L0007KAO`).
Harness: `proxy/benchmarks/restore_hit.py` via
`proxy/benchmarks/slot_save_restore_benchmark.py --mode restore`
(measurement child `LP-0MVKU2IOR000T1OD`, commit `4f436e2eb`).

## Provenance

- **Run label:** `restore-3`
- **Generated (UTC):** `2026-12-12T00:34:56.130285+00:00`
- **Command (from `proxy/`):** `python3 -m benchmarks.slot_save_restore_benchmark --mode restore --bands 38k,72k --reps 2 --run-label restore-3`
- **Target:** `http://127.0.0.1:8080` (llama-server), model `Qwen`, slot `0`
- **Load:** quiet window — all dispatchers stopped by the operator at ~2026-12-11 19:35 UTC; 0 local dispatches in the trailing 5 min, `slot_pool_exhausted` 0, `prefill_eta_exceeded` 0, `MemAvailable` 24.0 GiB.
- **Raw artefact:** `restore.json` (copied verbatim from `/var/tmp/sweeps/restore-3/` on 2026-12-17 by `LP-0MVKU4A7L0007KAO`); `restore-report.md` is the artefact's own rendered summary.

## Contents / caveats

- 4 pairs (2 bands × 2 reps); every pair `clear_proven: true`
  (`clear_unproven_attempts: 0`), every restore `ok`, hit-rate **100 %** at the
  0.9 threshold, median cached ratio **0.9999**.
- Per band: `38000` cold p50 `44.572` s → restored p50 `0.118` s (377.73×);
  `72000` cold p50 `104.105` s → restored p50 `0.146` s (713.05×).
- Only bands `38k`, `72k` were run. `100k` and `124k` restore hit-rate are
  **not measured** (open follow-up `LP-0MXRJABY100441MH`).
- Hit is token-derived (`cached_tokens = prompt_total - prompt_n`); latency is
  corroborating, not the primary signal.
