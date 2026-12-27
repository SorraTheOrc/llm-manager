# Restored-cache invalidation measurement

LP-0MVKU2J0T0023RRW, measurement 3 of the virtual-slot spike
(LP-0MVGD9ZKI004ETTE). Tests the hypothesis that this build — Qwen hybrid
attention + recurrent/SWA — invalidates its own context checkpoints, so a
restored snapshot may be rejected or only partially usable.

## Usage

```bash
cd proxy
python3 -m benchmarks.slot_save_restore_benchmark --mode invalidation \
    --bands 38k,72k --second-slot-id 1 \
    --llama-log /var/log/llama-proxy/llama-server.log \
    --run-label invalidation-1
```

Artefacts: `results/<label>/invalidation.json` + `invalidation-report.md`.
Omitting `--second-slot-id` records the cross-slot shape as
`skipped:no_second_slot` — recorded, never silently dropped.

## The five shapes

| shape | what it is | why it is in scope |
|---|---|---|
| `exact_replay` | same prompt, no extension | the best case: upper bound on reuse |
| `one_turn_extension` | same prompt + a short follow-up | the real session pattern |
| `prefix_drift` | snapshot of the **original** head, replay of a **different** head | must always miss — the over-crediting guard |
| `cold_control` | **an unseen prompt**, no snapshot | the full-prefill baseline |
| `cross_slot` | save on slot A, restore into slot B | the no-affinity production path |

`cross_slot` is not a nicety. This build's native checkpoints are per-slot, so a
session that changes slot forfeits them by construction and is forced down the
proxy's save→restore path — the exact path under investigation. Averaging it with
same-slot restores would hide the effect.

## Reporting

Every figure is per **`(shape, size, slot relation)`** cell. Same-slot and
cross-slot rows are **never merged**, and the markdown prints the slot ids each
cell actually used, so a cell can be checked against what happened.

Per cell: hit / partial / miss counts, restore-OK rate, full-reprocessing rate
(from markers), median cached ratio, and the median fraction re-processed
(`1 - cached_ratio` — exactly the share the model had to evaluate again).

## Construction rules (learned by running it wrong)

Both controls were, in the first implementation, measuring themselves:

- `prefix_drift` prefilled and saved the *drifted* prompt, then replayed it — a
  shape compared against its own snapshot, which always hits. The snapshot must be
  of the original head and the replay must carry the different one.
- `cold_control` re-sent the prompt the run had already prefilled. **`action=erase`
  clears the slot's KV but not llama-server's prompt cache**, so the control read
  97 % cached with no snapshot at all. "Cold" therefore means an **unseen prompt**,
  not merely a cleared slot.

The drift guard is what caught the first; the second was visible only in the
per-attempt `prompt_n` (1 018 of 38 127).

## Two guards

- **Prefix drift (AC3).** A deliberately broken head must earn no credit. A
  non-zero hit rate here means the hit signal is over-crediting — the failure
  direction that matters — so the CLI exits non-zero rather than writing a
  plausible-looking report. When the shape was not run the guard says so instead
  of passing silently.
- **Marker attribution (AC4).** llama.cpp lines carry no timestamps, so each
  attempt records the **byte span** of the llama-server log it covers; markers
  are bucketed into exactly one span and anything outside every span is counted
  as unattributed. Markers explain *why* a replay was a hit or a miss; the
  token-derived signal stays primary and is never overruled by them.

The drift direction is easy to invert: a **lower** cross-slot hit-rate is
*worse*. The verdict sentence prints both rates beside the direction so the sign
can be checked by eye.

## What is not done here

The measured run. It needs the GPU, writes ~0.5–0.7 GiB per snapshot, and would
contend with the traffic the residency window is measuring
(LP-0MXHNC12Y0028IQ7). Shapes, attribution, guards and artefact are implemented
and tested (13 tests); the run is a short sweep when the machine is quiet.

## Comparing like with like

`slot_relation_verdict` compares **only the shapes that are supposed to work**
(`exact_replay`, `one_turn_extension`, `cross_slot`). The controls
(`prefix_drift`, `cold_control`) stay in the table and keep driving the drift
guard, but they are excluded from the comparison.

Why: on the first valid run the sentence read *"cross-slot is better than
same-slot (hit-rate 100 % vs 50 %)"* — and the 50 % was the mean of four same-slot
cells, two of which fail by design. The corrected sentence for that same run is
*"no different (100 % vs 100 %), so restored prefixes are fully reusable either
way"* (LP-0MXKCXNRV001U271). A verdict that can be reversed by its own controls is
worse than no verdict.

The sentence also names the shapes that fed it, so the figure can be audited
without re-deriving the mix.

## Expected hybrid-arch behaviour (recorded 2026-12-26)

`forcing full prompt re-processing` on a restored snapshot is **expected
hybrid-attention architectural behaviour with a cost**, never a defect: the
table quantifies the cost as `full_reprocessing_rate` and
`tokens_reprocessed_median` (proxy/benchmarks/invalidation.py) and the marker is
parsed as expected. The prefix-drift control behaves as expected (near-zero
usable prefix); the one-turn-extension shape is measured; the log-marker
attribution method is documented above so another operator can reproduce the
counts from raw logs. Limitation: `invalidation-4` has n=1 per cell and no p90
(recorded in `proxy/benchmarks/results/invalidation-4/RESULTS_NOTE.md`).
