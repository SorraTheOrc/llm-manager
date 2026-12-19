# A free pool may price up to what the deadline affords

`LP-0MXMI4WQ7006KYS4` AC1-AC4/AC7.

## The measurement

| quantity | value |
|---|---|
| flat cold cap | **25 000** tokens |
| deadline | 180 s, safety budget 171 s |
| logged `deadline_capacity_tokens` | **46 153** (at the logged 3.9 ms/token) |
| size refusals with `busy_slots=0` | **1 603 of 2 341 (68 %)** |
| every remaining lost-local promotion | named `too_large` (`LP-0MXMHWQ77004W6LY`) |

The flat cap is ~1.8x tighter than the deadline it protects, and a prefill
started on a free gate blocks nothing.

## The rule

```python
if flat_cap > 0 and enabled and in_flight == 0 and gate_occupancy == 0
   and not interactive(priority):
    capacity = deadline_capacity(model, prompt_tokens, config)
    if capacity.tokens > flat_cap:
        cap = capacity.tokens          # the deadline price, not a constant
```

Three guards keep it from becoming a general cap raise:

* **only a free prefill gate** — `in_flight_prefills` and `gate_occupancy`
  zero; a genuinely prefill-busy request keeps the flat cap, so nothing is ever
  queued behind a bigger prefill. `busy_slots` alone does not block the raise
  (`LP-0MXUAJS6G005RHW3`): a decoder-only neighbour holds no prefill gate, and
  for a legacy caller without `in_flight_prefills`, `gate_occupancy` falls back
  to `busy_slots` so the old occupancy rule still applies;
* **only a non-interactive priority** — `high` keeps the flat cap in every pool
  state, because it is the latency-sensitive class the cap was sized for;
* **only a capacity above the flat cap**, and the number used is the *derived*
  one: at a slow rate (6.8 ms/token) the ceiling collapses back to ~25 000, which
  is why a global cap raise would be the wrong lever.

The decision records both the effective budget (`budget_tokens`) and
`free_pool_deadline_price=true`, so the log says which bound was used; the
`budget_cap_reason` field (and the flat-cap reasons in
`proxy/docs/routing.md`) names the guard that kept or raised it.

## Rollback

`local_free_pool_deadline_price: false` restores the flat cap everywhere. The
code default is **off** (byte-identical legacy unless a deployment opts in); the
shipped `proxy/config.yaml` sets it `true`.

## What it does not change

`local_cold_prefill_budget_tokens` is untouched, no priority threshold moved, and
the deadline / safety-budget bounds still fire on every accepted dispatch. The
interactive class and contended pool keep exactly today's numbers.
