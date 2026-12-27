# The Qwen4 context ladder: measurements and the adopted window (LP-0MXGHV4620098YTL)

Measured record for the measurement/adoption child of **LP-0MXFC2R2Q001QFV1**
(raise the Qwen4 window). The ladder it ran comes from F1
([`context-budget-model-LP-0MXGHV2KI005HGO5.md`](context-budget-model-LP-0MXGHV2KI005HGO5.md));
the instrument is F2's harness
([`ctx-ladder-harness-LP-0MXGHV3DB0040X1Z.md`](ctx-ladder-harness-LP-0MXGHV3DB0040X1Z.md)).
Everything below the "Pass rule" section is a **measurement**; the rejected next
increment's cost is the only **prediction** and is labelled as such.

The machine-readable twin of this page is
[`ctx-ladder-measurement-LP-0MXGHV4620098YTL.json`](ctx-ladder-measurement-LP-0MXGHV4620098YTL.json)
(one rung per `ladder` entry plus the adoption block). `models.ini` is **not**
touched here — F4 applies the adopted window; F5 re-derives the constants that
depend on it.

## Headline

| Question | Answer |
|---|---|
| Adopted `ctx-size` | **655,360** total (327,680 per slot, 2 slots) — 2.5x today's 262,144 |
| Binding constraint | The **worst-case prompt cache** (`cache-ram = 40,960` MiB) stacked on floor + co-tenant: the adopted rung clears it by **639.3 MiB** |
| Measured margin at adoption | **+59,007.3 MiB** over the 15,292.3 MiB floor; **+41,599.3 MiB** over floor + the 17,408 MiB co-tenant allowance |
| Rejected next increment | **786,432** — computed **2,010.3 MiB short** of floor + co-tenant on a full cache (never measured: the host was not quiet) |
| Rungs measured | 6 sizes, 7 records (the baseline was measured twice) |
| Failures | none — every rung passes all three declared criteria |
| Regression check | `cached_ratio` 1.000 at every rung; warm first byte 134.5 ms → 221.4 ms across the ladder |

## How it was run

- **Geometry (fixed by decision):** `--parallel 2`, KV `q8_0`, `load-mode = mmap`,
  `lazy-mode = on`, `cache-ram = 40,960`, `ctx-checkpoints = 32`. No KV quant, no
  slot change, no ubatch tuning — a confounded ladder is not a result.
- **Production launch path:** each rung applied `LLAMA_CTX_SIZE=<size>` through
  `start-llama.sh` in **router mode** (no model argument), so llama-server
  applies every per-model key in `models.ini` plus `[global] ngl`. The one-token
  load probe verified the geometry against `/props` *before* measuring, so a
  silently ignored override fails the run (`geometry.verified = true` in every
  record).
- **Rungs:** 262,144 (baseline), 327,680, 393,216, 524,288 (F1's candidate),
  622,592 (F1's finer step), 655,360 (F1's first predicted failure).
- **Quiet-window gate:** every rung was preceded by
  `scripts/slot_sweep_preflight.py`; a contended host was refused rather than
  measured. Rungs that hit a refusing window were retried, never forced (one
  exception is documented under *Deviations*).
- **Dates:** 2026-12-09T21:34Z – 2026-12-10T00:28Z (first pass), baseline
  repeated 2026-12-10T00:28Z.
- **Harness revision:** `cd29df887bcb6a8feb9dd910c556009114381c05`.

## Pass rule

A rung passes only when all three declared criteria hold — there is **no
averaging**:

| Criterion | Rule |
|---|---|
| `headroom_floor` | warm `MemAvailable` ≥ 15,292.3 MiB (12 % of `MemTotal`) |
| `allocation` | no allocation failure in the loader log |
| `cached_ratio` | not more than 0.05 absolute below the 262,144 baseline |

The warm `MemAvailable` sample is taken with the prompt cache already warm, so
the figure is **net of `cache-ram`** and the floor is compared directly.

Because the sample is net of the cache but the cache was never full (see
*Limitations*), the adoption decision applies F1's worst case **on top of** the
measured figure: `warm MemAvailable - 40,960 >= 15,292.3 + 17,408` (i.e. a
required headroom of 32,700.3 MiB). That overlay is stricter than the harness's
own rule and is what selects 655,360 over 786,432.

## The ladder

| ctx total | per slot | role | GTT used | RSS steady / HWM | warm MemAvailable | margin vs floor | margin vs floor + co-tenant | worst case cache | prompt-eval tok/s | decode tok/s | first byte warm / cold | cached_ratio | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 262,144 | 131,072 | baseline | 41,786.8 MiB | 1,720.2 / 38,938.4 MiB | 81,334.5 MiB | +66,042.2 MiB | +48,634.2 MiB | +7,674.2 MiB | 562.4 | 19.73 | 134.5 ms / 205,253 ms | 1.000 | PASS |
| 262,144 | 131,072 | baseline | 45,027.2 MiB | 1,729.5 / 38,938.5 MiB | 77,780.1 MiB | +62,487.8 MiB | +45,079.8 MiB | +4,119.8 MiB | 562.0 | 18.68 | 131.1 ms / 205,376 ms | 1.000 | PASS |
| 327,680 | 163,840 | smaller_increment | 42,932.9 MiB | 1,783.2 / 38,939.6 MiB | 80,219.7 MiB | +64,927.4 MiB | +47,519.4 MiB | +6,559.4 MiB | 486.0 | 19.02 | 144.8 ms / 298,785 ms | 1.000 | PASS |
| 393,216 | 196,608 | smaller_increment | 44,080.9 MiB | 1,788.0 / 38,942.5 MiB | 79,122.9 MiB | +63,830.6 MiB | +46,422.6 MiB | +5,462.6 MiB | 433.8 | 17.82 | 160.2 ms / 403,424 ms | 1.000 | PASS |
| 524,288 | 262,144 | candidate | 46,376.9 MiB | 1,880.1 / 38,939.0 MiB | 76,717.3 MiB | +61,425.0 MiB | +44,017.0 MiB | +3,057.0 MiB | 356.1 | 15.52 | 188.7 ms / 658,790 ms | 1.000 | PASS |
| 622,592 | 311,296 | finer_step | 48,098.8 MiB | 1,949.6 / 38,953.8 MiB | 74,872.2 MiB | +59,579.9 MiB | +42,171.9 MiB | +1,211.9 MiB | 313.8 | 13.98 | 211.6 ms / 890,059 ms | 1.000 | PASS |
| 655,360 | 327,680 | reject | 48,670.9 MiB | 1,991.7 / 38,939.1 MiB | 74,299.6 MiB | +59,007.3 MiB | +41,599.3 MiB | +639.3 MiB | 301.6 | 13.42 | 221.4 ms / 975,353 ms | 1.000 | PASS |

Reading the table:

- **Memory scales linearly, and modestly.** GTT used grows 41,786.8 → 48,670.9
  MiB (+6,884.1 MiB) for +393,216 tokens (≈ 17.9 MiB per 1,024 tokens, i.e. the
  ~13.3 KiB/token KV + indexer coefficient F1 used, plus buffers). RSS steady
  stays at ~1.7–2.0 GiB because the weights are mmap'd page cache.
- **The 17 GB co-tenant allowance is never at risk at the adopted size.** Even
  after the whole 40,960 MiB prompt cache is filled, 639.3 MiB of the floor +
  co-tenant requirement remain.
- **The F1 role labels move.** F1 called 655,360 its *first predicted failure*;
  measured, it is the last passing rung and the adoption. The prediction was
  conservative by 949.6 MiB (see the delta table).
- **Throughput falls with the window** (prompt-eval 562 → 302 tok/s, decode
  19.7 → 13.4 tok/s). That is the prefill cost of a 2.5x longer full-length
  prompt in the same 2 slots, not a regression at a fixed prompt size; the
  per-rung cold first byte (205 s → 975 s) is that same prefill measured
  end-to-end.

## Adoption decision

**Adopt `ctx-size = 655360`** — the largest measured rung that passes every
declared criterion *and* keeps F1's worst case (a full 40,960 MiB prompt cache)
above floor + co-tenant.

- Per slot: **327,680** tokens; router clamp derived from it: `655360 // 2 -
  4096 = 323,584` (F5 re-derives the constant everywhere it appears).
- Measured margin vs the floor: **+59,007.3 MiB**.
- Measured margin vs floor + co-tenant: **+41,599.3 MiB**.
- Worst-case-cache margin: **+639.3 MiB** — small, and the reason 786,432 is not
  adopted.
- The rung passes at 2.5x today's window, so the parent's user story (long
  agentic sessions that no longer compact three times) is served without
  consuming the training co-tenant's margin.

### The rejected next increment — 786,432 (393,216 per slot)

Never measured: the host never held a quiet window long enough (see
*Deviations*). Its cost is therefore **computed** from the F1 register, not
observed:

| Quantity | Value |
|---|---|
| Predicted warm `MemAvailable` | 71,650.0 MiB |
| After a full 40,960 MiB prompt cache | 30,690.0 MiB |
| Required (floor 15,292.3 + co-tenant 17,408) | 32,700.3 MiB |
| Shortfall | **2,010.3 MiB** |

Adopting it would eat 2,010.3 MiB of the co-tenant allowance — precisely the
margin the operator asked to keep — so the ladder stops one rung below it. This
is consistent with F1's arithmetic boundary of **631,435.5** tokens: 655,360
sits just above it, 786,432 well beyond it.

The native maximum (1,048,576) is rejected on the same arithmetic: F1 predicts
68,250.0 MiB warm `MemAvailable`, i.e. **5,410.3 MiB short** of the requirement
once the cache is full, and it is 66 % above the boundary.

## Predicted versus measured (feedback into the F1 model)

| ctx total | predicted warm MemAvailable | measured | delta |
|---|---|---|---|
| 262,144 | 78,450.0 MiB | 81,334.5 MiB | +2,884.5 MiB |
| 262,144 | 78,450.0 MiB | 77,780.1 MiB | −669.9 MiB |
| 327,680 | 77,600.0 MiB | 80,219.7 MiB | +2,619.7 MiB |
| 393,216 | 76,750.0 MiB | 79,122.9 MiB | +2,372.9 MiB |
| 524,288 | 75,050.0 MiB | 76,717.3 MiB | +1,667.3 MiB |
| 622,592 | 73,775.0 MiB | 74,872.2 MiB | +1,097.2 MiB |
| 655,360 | 73,350.0 MiB | 74,299.6 MiB | +949.6 MiB |

The model is **conservative**: measured headroom is at or above the prediction
at every rung above the baseline, and the delta shrinks as the window grows
(+2,884.5 MiB at the baseline, +949.6 MiB at the adopted rung). Two effects:

1. **The fixed residual `U` (7,467.9 MiB) is over-stated** at the baseline by
   about the size of the delta. Fitting `U` from the repeat baseline sample
   instead would move it down by ~670 MiB and shift the arithmetic boundary up
   by ~50,000 tokens — worth doing in a follow-up, not in this measurement.
2. **The cache never filled**, so the prediction's full-cache assumption is
   pessimistic in practice (see *Limitations*). F1's identity is deliberately
   worst-case; the measurements confirm it is an upper bound on residency.

The 262,144 rung's two samples disagree by 3,554.4 MiB (GTT used differs by
3,240.4 MiB). That spread is reported, not averaged: it is the floor below which
a single-rung difference should be treated as noise.

## Cache and first-byte behaviour per size

| ctx total | cached_ratio | vs baseline | warm first byte | cold first byte |
|---|---|---|---|---|
| 262,144 | 1.000 | reference | 134.5 ms | 205,253 ms |
| 327,680 | 1.000 | no regression | 144.8 ms | 298,785 ms |
| 393,216 | 1.000 | no regression | 160.2 ms | 403,424 ms |
| 524,288 | 1.000 | no regression | 188.7 ms | 658,790 ms |
| 622,592 | 1.000 | no regression | 211.6 ms | 890,059 ms |
| 655,360 | 1.000 | no regression | 221.4 ms | 975,353 ms |

- **No rung regressed `cached_ratio`** — every rung reports 1.000 against the
  262,144 baseline (tolerance 0.05), so the parent item's cache-thrash risk is
  not observed at any measured size.
- **Warm first byte** (a prompt whose prefix is already cached) grows only from
  134.5 ms to 221.4 ms across a 2.5x window: cache hits stay cheap.
- **Cold first byte** grows with the window in proportion to prefill work, as
  the host's documented prefill-bound behaviour predicts. It is *not* a failing
  increment: it is the same throughput measured on a 2.5x longer full-length
  prompt, and it is the reason the adopted window is a 2.5x step rather than the
  native 4x.

## Deviations and limitations

- **786,432 and 1,048,576 were not measured.** Six quiet-window attempts were
  refused with `slot 0/1 lease_state='idle_leased'`, other local lease holders
  present and `local_idle_seconds < 120`, because other agent sessions were
  using the host's local slots. Rather than force a contended measurement, the
  ladder stops at the adopted rung and the next increment's cost is computed
  (above). A quiet-window probe of 786,432 remains an **open follow-up**; F6's
  live verification measures the adopted window again under load.
- **The prompt cache never filled.** `cache_peak_mib = 0.0` and
  `cache_prompts_max = 0` in every record — the harness holds one or two
  full-length prompts, far below `cache-ram`. The worst-case-cache column is
  therefore an **overlay on measured headroom**, not a measured full-cache
  figure. It is the conservative reading and the one the adoption uses.
- **The baseline was measured twice** (2026-12-09T23:01Z and 2026-12-10T00:28Z)
  and the two samples differ by 3,554.4 MiB. Both are committed; the second is
  the `cached_ratio` reference because it is the most recent.
- **`cached_ratio` source** is the eval-line prefill figure
  (`cached_ratio_source = eval-line-prefill`), not `/slots` accounting: the
  harness records which source produced the number so the comparison is
  auditable across rungs.

## Reproduce

```bash
cd .worklog/worktrees/wl-LP-0MXGHV4620098YTL-measure-the-ladder-and-adopt-a-window
python3 scripts/slot_sweep_preflight.py          # quiet-window gate
python3 scripts/ctx_ladder_harness.py \
  --size 262144 --size 327680 --size 393216 \
  --size 524288 --size 622592 --size 655360
python3 scripts/ctx_ladder_report.py --records benchmark-results/ctx-ladder
```

The harness is the only supported way to reproduce these figures; it restores
the pre-run preset and stack on success, failure and interrupt.

## Open questions

1. **Quiet-window probe of 786,432** — the computed rejection is 2,010.3 MiB
   short, but the F1 model is conservative by ~950 MiB at this scale, so a
   measured probe could land within a few hundred MiB of passing. Worth one
   dedicated run on an idle host (follow-up work item).
2. **Refit `U` and the boundary** from the repeat baseline sample. A lower `U`
   moves the arithmetic boundary from 631,435 to roughly 680,000 tokens.
3. **`ctx-checkpoints` at the new window.** 32 checkpoints at ~63.1 MiB each is
   ~2 GiB per cached prompt at 131,072 per slot; at 327,680 per slot a checkpoint
   is proportionally larger. F4 re-derives `cache-ram`/`ctx-checkpoints` from
   these measurements — this record deliberately does not, since it does not
   tune anything mid-ladder.
