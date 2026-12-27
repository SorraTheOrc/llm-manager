# Restore cost and hit-rate measurement

LP-0MVKU2IOR000T1OD, measurement 2 of the virtual-slot spike
(LP-0MVGD9ZKI004ETTE). This is the load-bearing question of the spike: **does a
restore actually avoid re-prefill, and what does it cost?**

## Usage

```bash
cd proxy
python3 -m benchmarks.slot_save_restore_benchmark --mode restore \
    --bands 38k,72k,100k,124k --reps 3 --run-label restore-1
```

Options: `--hit-threshold` (default 0.9), `--reps`, `--dry-run` (sizes only, no
GPU). Artefacts: `results/<label>/restore.json` (+ `restore-report.md`).

## What one pair does, and why in that order

Per size and repetition:

1. **erase** the slot — a cold run must not inherit the previous prefix;
2. **cold completion** of the salted prompt — a real full prefill;
3. **save** the snapshot;
4. **erase** again — the restore must land in a slot that does *not* already
   hold the prefix, or it proves nothing;
5. **restore**;
6. **replay the identical prompt** — the hit signal.

`clear_proven` records whether both erases returned OK. A pair whose clearance
could not be proven is **reported, not silently kept**: it is compared against a
prefix it may still hold. This is the constraint the item names explicitly, made
observable rather than assumed.

## Hit is token-derived, never latency-derived

```
cached_tokens = prompt_total - timings.prompt_n
cached_ratio = cached_tokens / prompt_total
```

- `hit` — `cached_ratio >= --hit-threshold`
- `partial` — some reuse, below the threshold
- `miss` — a **200-OK restore that re-prefilled the whole prompt**
- `no_measurement` — no token counts, or the completion failed

The `miss` class is the whole point: it is the difference between *"restore is
broken"* (non-200) and *"restore is silently ignored"* (200 + full re-prefill),
which is exactly how a hybrid-attention model can behave. A latency-only
definition would score an ignored restore as fast whenever the GPU was warm.

## Reported per size

hit-rate and the hit/partial/miss distribution, cold p50 first-byte seconds,
restored p50, speed-up factor, median cached ratio, and any disagreement between
the token-derived ratio and `usage.prompt_tokens_details.cached_tokens`.

Percentiles are nearest-rank, so a p50 over two samples is the lower one: the
latency figures sit **beside** the hit-rate rather than being averaged into it,
because a mean would let a single miss flatter the comparison.

## What is not done here

The measured sweep. It needs the GPU and writes ~0.5–0.7 GiB per snapshot, and
the residency verification window (LP-0MXHNC12Y0028IQ7) runs to
2026-12-12 09:07:08; benchmarking now would contend with the traffic it
measures. The arithmetic, the pairing order and the artefact path are implemented
and tested; the sweep is a short run once that window closes — and it is the
measurement that explains the production gap between a predicted 0.9 reuse and a
measured 0.15.
