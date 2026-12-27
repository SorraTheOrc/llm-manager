# Memory and page-cache pressure for N snapshots

LP-0MVKU49K1002FJ2X, measurement 4 of the virtual-slot spike
(LP-0MVGD9ZKI004ETTE). Holding 8 session snapshots instead of 2 is a capacity
decision, so the spike needs the cost in the units that bind: footprint, bytes
per token, aggregate disk growth, the `MemAvailable` delta as the page cache
fills, and read-back bandwidth.

## Usage

```bash
cd proxy
python3 -m benchmarks.slot_save_restore_benchmark --mode memory \
    --bands 38k --n-target 8 --run-label memory-1
```

`--max-write-mib` overrides the budget. Artefacts: `results/<label>/memory.json`
+ `memory-report.md`.

## The budget guard

The run is bounded **before the first save**: with no explicit cap it may claim a
quarter of `MemAvailable`, chosen so live inference keeps its headroom. A
measurement that fills the page cache and degrades the service it is measuring is
not a measurement.

When the budget is reached the run **stops and records truncation**
(`budget.truncated`, `budget.truncated_at`). Truncation is a result, not a
failure: a table that silently stops at snapshot 2 while claiming N=8 would
misreport the capacity requirement, which is the whole question.

## What is measured

| quantity | how |
|---|---|
| per-snapshot and total on-disk size | `stat()` on the snapshot file |
| bytes per token | size / `usage.prompt_tokens` |
| page-cache growth | `/proc/meminfo` `Cached` before/after the whole run |
| host pressure | `/proc/meminfo` `MemAvailable` before/after |
| read-back bandwidth | sequential read of each snapshot to `/dev/null` (what the restore path does) |
| extrapolation | mean footprint × N for N ∈ {2, 4, 8, 16} |

Read-back is the term that decides restore cost as snapshots grow, so it is
measured rather than derived: reading the file is also what pulls it into the page
cache, which is why it runs after the size is recorded.

## VRAM is reported non-graded

The ROCm reading on this host is known-degraded (~0.2 GB). It is recorded with
`graded: false` and a note, per the spike's fidelity convention — printing it as a
trustworthy figure would be a false number, and the spike ranks fixes from these
tables.

## What is not done here

The measured N=8 run. It needs llama-server to write eight snapshots (~0.5–0.7 GiB
each) while the residency window is open. The arithmetic, the budget guard, the
truncation semantics and the artefact path are implemented and tested (12 tests);
the run is bounded by construction and can be executed in the quiet block planned
once the window closes.
