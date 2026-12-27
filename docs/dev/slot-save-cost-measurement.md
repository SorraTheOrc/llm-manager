# Slot save cost measurement

LP-0MVKU2ID0005FOJN, measurement 1 of the virtual-slot spike
(LP-0MVGD9ZKI004ETTE). Produces the save-cost table the spike's results doc
needs: per-size wall time, on-disk size, bytes per token against the KV
profile, and success rate with **every failure retained in its class**.

## Usage

```bash
cd proxy
python3 -m benchmarks.slot_save_restore_benchmark --mode save \
    --bands 38k,72k,100k,124k --reps 3 --run-label save-cost-1
```

Writes `results/<label>/save.json` (raw, including every attempt row) and
`save-report.md` (the quoted table). `--dry-run` validates fixture sizes without
touching the GPU.

## Design decisions

- **Unique prompt per repetition.** Each rep re-renders the fixture with a
  `-repN` salt. Without it the second completion is a cache hit, the slot holds
  less than the fixture intends, and the save times the wrong state.
- **No prefill, no save.** A rep whose completion fails is recorded and its
  save skipped: timing a save of an empty slot would be a fabricated number.
- **Failures are never retried.** `timeout` is its own outcome class and is
  reported as a result — the intermittent save ReadTimeout is part of the
  measured cost, not noise. Percentiles are computed from successes only; a
  timeout has no duration and scoring it as 0 would flatter the p50.
- **On-disk size is measured, not assumed.** `snapshot_bytes` comes from
  `stat()` on llama-server's cache directory (it joins the basename onto its own
  dir); a missing file is `None`, never `0`.
- **Bytes/token is cross-checked** against `kv_bytes_per_token` from
  `proxy/benchmarks/kv_memory_table.py`, so a snapshot that is unexpectedly
  large or small shows up as a ratio instead of looking plausible.

## What is not done here

The **measured run** for the spike is not part of this commit. It needs the
GPU, writes ~0.5–0.7 GiB per snapshot, and is deliberately deferred to the
post-window quiet period: the residency verification window (LP-0MXHNC12Y0028IQ7)
is open until 2026-12-12 09:07:08 and a benchmark sweep would contend with the
traffic it is measuring. The artefact path and arithmetic are ready and tested;
the sweep is a five-minute run once the window closes.
