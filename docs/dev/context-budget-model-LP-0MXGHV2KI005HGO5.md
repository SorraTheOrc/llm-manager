# The Qwen4 context budget and the ladder (LP-0MXGHV2KI005HGO5)

Arithmetic child of **LP-0MXFC2R2Q001QFV1** (raise the Qwen4 window). This page
derives the host's context budget from the measured 262,144-token load and turns
it into a **reproducible prediction** for any candidate `ctx-size`, plus the
named ladder of increments the measurement child (**LP-0MXGHV4620098YTL**) runs.

Everything here is either a **measured input** (cited to a committed register,
with its date) or a **prediction** computed from those inputs by
[`scripts/context_budget_model.py`](../../scripts/context_budget_model.py). No
prediction is a measurement, and the machine-readable register
[`context-budget-model-LP-0MXGHV2KI005HGO5.json`](context-budget-model-LP-0MXGHV2KI005HGO5.json)
carries every figure below with its provenance. No model is loaded and nothing
is restarted by this child.

## Headline

| Question | Answer |
|---|---|
| What is the arithmetic optimum? | **~631,436 tokens** — where headroom after `cache-ram` exactly meets the floor **plus** the co-tenant reserve |
| Which constraint binds? | The **~17 GB co-tenant allowance**, not the 15,292 MiB headroom floor (the floor never binds inside the validity range) |
| Candidate to test | **524,288** total (262,144/slot) — passes with **34,090.0 MiB** headroom, 1,389.7 MiB above the requirement |
| Finer step near the boundary | **622,592** (311,296/slot) — passes by 114.8 MiB, a knife-edge the measurement must decide |
| First predicted failure | **655,360** — 32,390.1 MiB headroom, 310.2 MiB **short** of the requirement |
| Validity range | **65,536 – 1,048,576** tokens, 2 slots, window a multiple of the slot count |

## The budget identity

Two equations, not one. The first says what is *resident*; the second says what
must remain *available*.

```
resident_non_cache(ctx) = W_device + C_buf + U + KV(ctx) + IDX(ctx) + REC(slots)
                          \________ non-reclaimable ________/

MemAvailable(ctx)       = MemTotal - resident_non_cache(ctx)

resident(ctx)           = resident_non_cache(ctx) + cache-ram      (worst case: cache full)

budget constraint       = MemAvailable(ctx) - cache-ram  >=  floor + co-tenant reserve
```

The 58 GiB of *mapped weights* are deliberately absent from
`resident_non_cache`: they are file-backed page cache, so they live inside
`MemAvailable` and are reclaimed under pressure (see consequence 1 below).

where (all figures MiB unless stated):

| Term | Value | Meaning | Source | Date |
|---|---|---|---|---|
| `MemTotal` | 127,436 | host RAM (= GTT pool on this APU) | `measurements/qwen4-validation-memory-2026-12-09.json` → `host.mem_total_mib` | 2026-12-09 |
| `MemAvailable` | 78,450 | **post-load**, before the prompt cache fills | same → `host.mem_available_after_qwen4_load_mib` | 2026-12-09 |
| `W_device` | 36,488.00 | `ROCm0 model buffer` (device weights) | `qwen4-chat-preset-swap-LP-0MXFC28I70071WZQ.md` § Measured load | 2026-12-09 |
| `C_buf` | 1,503.88 | compute buffers (1,331.87 + 172.01) | same | 2026-12-09 |
| `KV` | 2,720.00 | `llama_kv_cache` K+V, q8_0, 10 layers, 2 seqs | same | 2026-12-09 |
| `IDX` | 680.00 | sparse-attention indexer KV cache | same | 2026-12-09 |
| `REC` | 126.19 | `llama_memory_recurrent`, 40 layers, 2 seqs (DeltaNet) | same | 2026-12-09 |
| `cache-ram` | 40,960 | shipped prompt cache | `measurements/qwen4-cache-analysis-2026-12-09.json` → `recommendation.recommended_cache_ram_mib` | 2026-12-09 |
| `checkpoint` | 63.094 | one context checkpoint, per slot | same → `summary.checkpoint_size_mib` | 2026-12-09 |
| `floor` | 15,292.3 | 12 % of `MemTotal`, the host-pressure fallback trigger | same → `recommendation.mem_available_floor_mib` | 2026-12-09 |
| `co-tenant` | 17,408 | the "~17 GB" training co-tenant, read as 17 GiB (see Q2) | **LP-0MXFC2R2Q001QFV1** constraints | declared |
| `U` | 7,467.93 | calibrated residual — the part of the post-load claim that the logged buffers do not explain (see Q1) | derived: `MemTotal - W_device - C_buf - state - MemAvailable` | derived |
| **Weights, mappable** | **37.25 GiB** | the 58.03 GiB of files minus the lazy Engram table; mapped, so its pages are reclaimable page cache and therefore *inside* `MemAvailable`, not in `resident` | `models.ini` `[Qwen]` load-shape commentary; `monitoring/llama_memory_alerts.yaml` (see Q5) | 2026-12-09 |
| **Weights, lazy Engram** | **20.75 GiB** | `per_layer_token_embd=CPU` + `lazy-mode = on`: read from SSD on demand | same | 2026-12-09 |

Three consequences of the identity are worth stating because they are what a
one-line "MiB per token" figure gets wrong:

1. **The 58 GiB of weights do not sit in the budget as one term.** With
   `load-mode = mmap` the mapped pages (37.25 GiB mappable + 20.75 GiB lazy
   Engram) are file-backed page cache: touched pages count as *available* and
   are reclaimed under pressure (measured `VmHWM` 38.0 GiB during load falling
   to 4.79 GiB RSS steady). Only the device weight buffer (`W_device`) is
   non-reclaimable.
2. **`cache-ram` is a claim on `MemAvailable`, not on residency.** The identity
   therefore compares headroom *after* a full cache, which is the worst case.
3. **`U` is a calibrated constant, not a term the log explains.** It is fixed
   once from the baseline measurement, so predictions at other windows stay
   falsifiable: if a real load disagrees, either `U` or the linear coefficient
   is wrong. Q1 records what `U` might be instead of pretending it is known.

### The state coefficients (derived from the measured point)

| Quantity | Value | Derivation |
|---|---|---|
| KV per token | 0.010376 MiB (10.625 KiB) | 2,720.00 / 262,144 |
| Indexer per token | 0.002594 MiB (2.656 KiB) | 680.00 / 262,144 |
| State per token (KV + indexer) | 0.012970 MiB (**13.28 KiB**) | 3,400.00 / 262,144 — the parent item's "~13.3 KiB/token" |
| Recurrent per slot | 63.095 MiB | 126.19 / 2 — **constant in the window** |
| Baseline state | 3,526.19 MiB | 2,720.00 + 680.00 + 126.19 |
| Non-reclaimable fixed | 45,459.81 MiB | `W_device` + `C_buf` + `U` |
| Requirement | 32,700.3 MiB | `floor` 15,292.3 + `co-tenant` 17,408 |

## Two non-linear terms (do not average them away)

**The recurrent state is a per-slot constant, so residency is affine.** KV and
the indexer grow with the total window; the Gated-DeltaNet recurrent state does
not. A single slope fitted through the 262,144 point absorbs `REC` into the
slope and then over-predicts state by `REC x (ratio - 1)` — 126.19 MiB at twice
the window, 378.6 MiB at the native maximum. The helper carries `REC` separately
for that reason, and a test pins the naive fit's error rather than tolerating it.

**The prompt cache is hyperbolic, not inverse-linear.** A cached full-context
prompt costs

```
per_prompt_state(per-slot ctx) = 0.0130157 MiB/token  x  per-slot ctx   +  3 x 63.094 MiB
```

fitted from the three measured cache-state lines (19,846 → 447.594 MiB,
61,760 → 993.136 MiB, 107,915 → 1,593.878 MiB; max residual 0.001 MiB). The
checkpoint term is a **fixed floor**, so capacity does not halve when the window
doubles:

| Window | per-slot | per-prompt state | prompts held by 40,960 MiB | naive "halve on 2x" |
|---|---|---|---|---|
| 65,536 | 32,768 | 615.8 MiB | **66** | 84 |
| 262,144 (today) | 131,072 | 1,895.3 MiB | **21** (models.ini's ~21) | 21 |
| 524,288 (candidate) | 262,144 | 3,601.3 MiB | **11** | 10 (correct answer is 11) |
| 1,048,576 (native) | 524,288 | 7,013.3 MiB | **5** | 5 |

That is the cache-thrash risk the parent names, quantified: at the candidate the
cache still holds ~11 full-context prompts, so long coding sessions compete for
residency and prefill work can return — a prediction the measurement must
falsify, not an assumption to carry forward.

## Validity range

The coefficients are measured at **one** point, so the model is a **linear
extrapolation** and declares where it may be used:

- **Window:** 65,536 to **1,048,576** tokens inclusive. 1,048,576 is Qwen4's
  native window (GGUF `qwen35moe.context_length`, `models.ini`); beyond it a
  larger number is not meaningful. Below 65,536 the constant terms dominate and
  no geometry has ever been served, so the per-token coefficients are not
  representative.
- **Geometry:** the fixed 2 slots and q8_0 K/V — these are inputs, not
  variables, so the model does not claim a one-slot or f16 prediction.
- **Divisibility:** the window must be a multiple of the slot count, because
  per-slot context is a whole number of tokens.

Outside that range [`predict`](../../scripts/context_budget_model.py) raises
`BudgetRangeError` naming the range and the reason. It never clamps, never
averages two rungs, and never silently extrapolates — the three things that
would turn a prediction into a plausible-looking guess.

## The ladder (predictions; the measurement decides)

Residency and `MemAvailable` are **predicted**. 2 slots, q8_0 K/V, a full
`cache-ram` of 40,960 MiB, `MemTotal` 127,436 MiB.

| Role | Total ctx | Per slot | Routing clamp | KV | Indexer | Recurrent | State | Predicted residency | Predicted post-load `MemAvailable` | Headroom after cache | vs requirement 32,700.3 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 262,144 | 131,072 | 126,976 | 2,720.0 | 680.0 | 126.19 | 3,526.2 | **89,946.0** | **78,450.0** | **37,490.0** | +4,789.7 — passes |
| smaller increment | 327,680 | 163,840 | 159,744 | 3,400.0 | 850.0 | 126.19 | 4,376.2 | 90,796.0 | 77,600.0 | 36,640.0 | +3,939.7 — passes |
| smaller increment | 393,216 | 196,608 | 192,512 | 4,080.0 | 1,020.0 | 126.19 | 5,226.2 | 91,646.0 | 76,750.0 | 35,790.0 | +3,089.7 — passes |
| **candidate** | **524,288** | **262,144** | **258,048** | 5,440.0 | 1,360.0 | 126.19 | 6,926.2 | **93,346.0** | **75,050.0** | **34,090.0** | +1,389.7 — passes |
| finer step (boundary) | 622,592 | 311,296 | 307,200 | 6,460.0 | 1,615.0 | 126.19 | 8,201.2 | 94,621.0 | 73,775.0 | 32,815.0 | **+114.8 — knife-edge** |
| reject | 655,360 | 327,680 | 323,584 | 6,800.0 | 1,700.0 | 126.19 | 8,626.2 | 95,046.0 | 73,350.0 | 32,390.1 | **−310.2 — fails** |
| reject | 786,432 | 393,216 | 389,120 | 8,160.0 | 2,040.0 | 126.19 | 10,326.2 | 96,746.0 | 71,650.0 | 30,690.0 | −2,010.3 — fails |
| reject (native) | 1,048,576 | 524,288 | 520,192 | 10,880.0 | 2,720.0 | 126.19 | 13,726.2 | 100,146.0 | 68,250.0 | 27,290.0 | −5,410.3 — fails |

Reading the ladder:

- **The candidate is 524,288** — a clean doubling and the largest clean rung at
  least 1 GiB inside the boundary, so the ladder tests the model's linearity
  exactly (2x tokens must cost 2x the state) before it tests the ceiling.
- **622,592 is the finer step near the boundary** (1.4 % below it) and
  655,360 is the first predicted failure. The measurement child therefore has a
  rung on each side of the predicted edge, which is what makes the prediction
  falsifiable rather than merely decorative.
- **1,048,576 is not rejected by the host running out of memory** — it is
  rejected because 27,290 MiB of headroom cannot hold both the 15,292.3 MiB
  floor and the 17,408 MiB co-tenant reserve. The failure is a policy failure,
  not an OOM.

## Which constraint binds

| Constraint | Requirement | Binding window | At the candidate | At native |
|---|---|---|---|---|
| Headroom floor (12 % of `MemTotal`) | headroom ≥ 15,292.3 | never inside the validity range | 34,090.0 ✓ (+18,797.7) | 27,290.0 ✓ (+11,997.7) |
| Co-tenant reserve | headroom ≥ 15,292.3 + 17,408 = **32,700.3** | **631,436 tokens** | 34,090.0 ✓ (+1,389.7) | 27,290.0 ✗ (−5,410.3) |

**The co-tenant allowance binds; the headroom floor does not bind.** The floor
is cleared at every rung including the native maximum — it is a *survival* floor
(`MemAvailable` below 12 % is the host-pressure fallback trigger), not a
sizing constraint. What actually limits the window is that a co-tenant starting
at any moment must find its ~17 GB without pushing the host under that floor, so
the sizing requirement is the two added together.

Two readings, both shown because the parent's wording admits both:

- **floor only** — the floor binds (Reading A): every rung passes, including
  1,048,576, and the answer is "nothing here is a limit".
- **floor + co-tenant reserve** — the co-tenant binds (Reading B, **adopted**):
  the boundary is ~631,436 tokens; 655,360 and above fail.

Reading B is adopted because the parent's own wording — native "consumes the
~17 GB co-tenant margin" — treats the co-tenant as headroom that must remain
free, not as a term the floor already covers. Blanking the co-tenant term
(`cotenant_mib = 0`) reproduces Reading A exactly, and a test pins both.

### Sensitivity to the "~17 GB" unit (Q2)

| Co-tenant reading | Value | Reserve boundary |
|---|---|---|
| **17 GiB** (adopted, conservative) | 17,408 MiB | **631,436** tokens |
| 17 GB decimal | 16,212.5 MiB | ~723,613 tokens |

The unit choice moves the boundary by ~92,000 tokens, which is more than one
ladder rung, so it is recorded as an open question rather than silently
resolved. Both numbers are in the register's `sensitivity` block.

## What the measurement child must falsify

The ladder's verdict (**LP-0MXGHV4620098YTL**) is the measurement's, and these are
the prediction-specific failure modes to watch, in order:

1. **Post-load vs warm `MemAvailable`.** The model is anchored on the 78,450 MiB
   *post-load* figure. The same register also carries 71,131.8 MiB idle after a
   benchmark sweep — 7,318 MiB lower — and on that figure *today's* 262,144
   deployment already fails floor + co-tenant. If the warm figure is the right
   baseline, every prediction here is ~7.3 GiB optimistic. Recorded as Q3.
2. **Linearity of the state coefficients.** A measured state above the predicted
   value at 524,288 by more than ~1 % means the 13.28 KiB/token coefficient does
   not extrapolate and the candidate must fall.
3. **`U` stability.** If `MemTotal − MemAvailable − (W_device + C_buf + state)`
   moves with the window, `U` is not a constant and the prediction method, not
   just the numbers, is wrong.
4. **Cache behaviour.** Predicted prompt capacity at the candidate is 11
   full-context prompts. A lower measured capacity is the parent's cache-thrash
   risk arriving, and it is a failing increment regardless of throughput.

## Reproducing

```bash
# Full prediction, human-readable (exits non-zero if a self-check fails)
python3 scripts/context_budget_model.py

# Machine-readable register (the committed artefact is this output)
python3 scripts/context_budget_model.py --json

# Re-derive the committed register from its own inputs (drift check)
python3 scripts/context_budget_model.py \
  --register docs/dev/context-budget-model-LP-0MXGHV2KI005HGO5.json --check

# One window, ad hoc
python3 scripts/context_budget_model.py --ctx 786432
```

Read-only: two new inputs are read from committed registers, nothing is
measured, no model is loaded, no proxy or config surface changes.

## Open Questions

Recorded, **not silently reconciled**. Each one is a known gap between what the
model assumes and what the evidence says.

**Q1 — 7,467.93 MiB of the post-load claim is unattributed.** `MemTotal −
MemAvailable` is 48,986 MiB; the device weight buffer, compute buffers and cache
state account for 41,518 MiB. Candidates: ROCm/GTT allocations the loader does
not log as model buffers, GTT-versus-RSS accounting (GTT measured 44,806 MiB at
load), and `si_mem_available`'s page-cache reserve. The model carries the
difference as one calibrated constant `U`; it is not claimed to be explained.
A future load that logs `mem_info_gtt_used` per buffer would close it.

**Q2 — "~17 GB" has no unit.** Read as 17 GiB (17,408 MiB) here — the larger
reserve, so the tighter and safer boundary. The decimal reading (16,212.5 MiB)
moves the boundary from ~631,436 to ~723,613 tokens. Both are in the register's
`sensitivity` block; the operator's intent should be confirmed before the
adoption child fixes a number.

**Q3 — the register carries two `MemAvailable` baselines.** 78,450 MiB
post-load and 71,131.8 MiB idle-after-benchmark (`host.mem_available_idle_with_qwen4_mib`),
a 7,318 MiB gap that includes the benchmark sweep's RSS peak (7,697.6 MiB) and
its GTT peak (45,570.8 MiB, +765 MiB over load). The post-load figure is used
because it is the figure `models.ini` and the parent AC pin. On the warm figure
the 262,144 baseline itself fails floor + co-tenant by 2,528 MiB, which means
either the reserve must be treated as schedulable or the warm figure must become
the baseline. Not resolved here — it is the single largest uncertainty in the
ladder.

**Q4 — per-prompt checkpoint count disagrees by one.** `models.ini` derives
~1,873 MiB per full-context prompt as "~13 KiB/token + 2 x 63.094 MiB"; the
measured cache-state lines fit 13.33 KiB/token + **3** x 63.094 MiB (1,895 MiB at
131,072 tokens). The 1.2 % difference is recorded, not reconciled. The cache
register's `checkpoint_overhead_per_prompt_mib` of 2,019 MiB (32 pinned
checkpoints) is a different, upper-bound quantity and is used as a bound only.

**Q5 — the weight split does not match the artefacts.** The declared split is
37.25 GiB mappable + 20.75 GiB lazy Engram, but the two GGUF files are
37.74 GiB + 20.27 GiB and the measured buffers are `ROCm0` 36,488 MiB and
`CPU_Mapped` 20,752.42 MiB. The budget narrative above quotes the declared split
(because that is the documented budget); the `MemAvailable` arithmetic uses the
**measured** device buffer, so no prediction depends on the split. Recorded, not
reconciled.

## Cross-reference

- **LP-0MXFC2R2Q001QFV1** — parent: raise the Qwen4 window; constraints, the
  "~17 GB" co-tenant allowance and the first-order estimate table this page
  replaces.
- **LP-0MXFC28I70071WZQ** — `qwen4-chat-preset-swap-LP-0MXFC28I70071WZQ.md`: the
  measured load (weights, KV, indexer, recurrent, compute buffers, cache-state
  lines) every coefficient comes from.
- [`measurements/qwen4-validation-memory-2026-12-09.json`](measurements/qwen4-validation-memory-2026-12-09.json)
  — `MemTotal`, post-load and warm `MemAvailable`, GTT and RSS.
- [`measurements/qwen4-cache-analysis-2026-12-09.json`](measurements/qwen4-cache-analysis-2026-12-09.json)
  — `cache-ram`, the 12 % floor, checkpoint size.
- **LP-0MXGHV3DB0040X1Z** — child 2: the increment harness that consumes this
  ladder; **LP-0MXGHV4620098YTL** — child 3: the measurement whose verdict the
  ladder waits on. Its result is
  [`ctx-ladder-measurement-LP-0MXGHV4620098YTL.md`](ctx-ladder-measurement-LP-0MXGHV4620098YTL.md):
  the measured ladder, the adopted 655,360-token window and the
  predicted-versus-measured delta table that feeds back into this model.
- `models.ini` `[Qwen]` — the live preset: `ctx-size`, `cache-ram`,
  `ctx-checkpoints`, q8_0 K/V, load shape.
