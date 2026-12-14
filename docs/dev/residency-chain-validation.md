# Residency chain validation (2026-12-14)

`LP-0MXNT19CK007KHUV`. Eight residency changes shipped on 2026-12-14. This is the
verdict for each, measured **from its own deploy time** — the first version of the
tool used the chain start and read 1 713 pre-deploy `reason=none` promotions as a
refutation of the fix that removed them.

```
./scripts/validate_residency_chain.py            # the table below
./scripts/validate_residency_chain.py --json
```

| item | change | verdict | deciding number |
|---|---|---|---|
| LP-0MXMI4S79001IMJP | large-append cap | validated | `capped=2637` (full_prefill=293) |
| LP-0MXN6C33G006WO59 | seed coverage bound | validated | corrected seeds n=898, coverage p50 0.385 (baseline 0.335) |
| LP-0MXHMXRI0009E2QK | guard prices proven residency | validated | size rejects with credit 437 of 1004 (44 %); **≥128k zero-credit 415 of 429** |
| LP-0MXNCZJF3004O8VE | recorded_prefix bound | **refuted** | **12 aborts attributed to `recorded_prefix`** of 42 since deploy |
| LP-0MXMI4T8N006NR8B | deferred snapshot save | validated | recorded 1 089, completed 19, abandoned 23 |
| LP-0MXNI4MCY000Q1NL | snapshot on turn completion | validated | `slot_save source=completion=37` |
| LP-0MXMHWQ77004W6LY | promotion names its reason | validated | promoted rows `too_large=216`, `none=0` |
| LP-0MXMI4WQ7006KYS4 | free-pool deadline price | **unexercised** | free-pool lines 639, calibrated 0, above-cap 0, `budget_max=0` |

## The two findings that matter

**`recorded_prefix` still over-credits — the revert trigger fired.** The bound
(coverage + restorability) was landed to stop aborts attributed to that rung. The
join says **12 of the 42 aborts since its deploy** still follow a `recorded_prefix`
credit within 10 minutes. The parent item's trigger was explicit: if the rung still
leads after the bound, it is **removed, not tightened again**.

**The free-pool price is blocked on its own input.** Across 639 free-pool guard
lines since the deploy, the cold capacity was never calibrated (`calibrated=0`),
so the derived price never applied. This is a potential deadlock worth naming: the
cold window calibrates from *completed* large cold prefills, and large cold prompts
are exactly what the flat cap refuses.

## How to read a verdict

- **validated** — the change's own signal is present in its post-deploy window;
- **unexercised** — the inputs never aligned, so the change has not been tested by
  reality (recorded with the counts that explain why);
- **refuted** — the signal says it is not working.

Every verdict names the number that produced it, so a reader can re-derive it.
