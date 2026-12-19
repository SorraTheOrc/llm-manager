# The free-pool deadline price no longer waits for a calibration that never comes

`LP-0MXOF6MMF003ZGCB`, deciding the fork on `LP-0MXNUGADE008126B`.

## The situation

`local_free_pool_deadline_price` (`LP-0MXMI4WQ7006KYS4`) prices a free,
non-interactive prefill up to the deadline-derived capacity. It required a
**calibrated** cold bucket — and the cold window had never once reached
`min_samples` (5) in the whole log history:

| `cold_samples` on guard lines | lines |
|---|---|
| 0 | 43 413 |
| 1 / 2 / 3 | 255 / 6 / 171 |
| **>= 5** | **0** |

The predicate demands a *genuinely cold large prefill* (cached ratio < 0.10,
processed >= 32 000) — almost never seen in a workload where sessions warm their
prefixes. The rule was deployed and permanently dead.

## The decision (option a — relax for the capacity derivation only)

The capacity derivation now uses `deadline_capacity()` **whether or not** the
cold window is calibrated. That is rate-consistent, not a guess: an uncalibrated
capacity is computed from the default **3.9 ms/token**, which is the very rate
the guard already prices cold prompts with — `cold_ms_per_token=3.9000` appears
on every cold guard line in production. At the 180 s deadline that is
**46 153 tokens**, the number the operator has been reading on busy-pool lines.

The guardrails are unchanged:

* only a **free prefill gate** (`in_flight_prefills`, `gate_occupancy` 0; a
  decoder-only neighbour does not hold the prefill gate — `LP-0MXUAJS6G005RHW3`);
* only a **non-interactive** priority (`high` keeps the flat cap);
* **AC5 still holds in the refusal direction**: `capacity_exceeded` requires
  `capacity.calibrated`, so an uncalibrated capacity can never *refuse* — it can
  only raise this cap, and only where the pool is free;
* the 180 s deadline and its 0.95 safety budget still fire on every accepted
  dispatch;
* `local_free_pool_deadline_price: false` is the rollback.

## What to expect

The first free-pool, non-interactive prompt whose `new_tokens` lands between
25 000 and the deadline capacity will now be **admitted** instead of refused with
`prefill_budget_exceeded` — visible as `free_pool_deadline_price=true` and
`budget_tokens > 25000` on its guard line. `too_large` promotions (the largest
lost-local cause, 813 this week) should fall.
