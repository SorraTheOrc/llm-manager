# A restored slot may not promise more than it can serve

`LP-0MXN6C33G006WO59`. The slot-snapshot seed predicts how much of an incoming
prompt the restored KV will serve. That prediction was bounded by its **token
count** but not by its **message coverage**, and the two disagree.

## The measurement

`slot_ratio_seed outcome=found`, current log (2026-12-14):

| quantity | value |
|---|---|
| seeds with coverage + ratio | 1 199 |
| message coverage `stored/incoming` p50 | **0.62** |
| predicted `cached_ratio` p50 | **0.76** |
| seeds predicting more reuse than their coverage (+0.05) | **739 (62 %)** |
| coverage p10 / p90 | 0.16 / 0.90 |

A snapshot holding 9 of 66 messages predicted 0.90 in the observed data. The KV it
restores stops where the stored conversation stops, so 90 % of that prompt cannot
be served from it — whatever `cached_tokens` measured at save time.

## The rule

```
coverage = stored_messages / incoming_messages      # None when unknowable
ratio    = min(1.0, cached_tokens / estimated_tokens) * margin
ratio    = min(ratio, coverage)                     # only when coverage is known
```

- Applied in `ratio_from_sidecar`, where the ratio is **produced**, so every
  consumer inherits the bound instead of each having to remember it.
- `min()` is symmetric: coverage can lower a ratio, never raise one.
- Unknown coverage (no count on either side) leaves the ratio alone — the bound is
  never invented from absent data.
- A 9-of-66 seed now prices **0.1364**, not 0.54.

Each corrected seed logs one countable line:

```
slot_ratio_seed_capped session=... model=... stored_messages=9 incoming_messages=66
    coverage=0.1364 uncapped_ratio=0.5400 cached_ratio=0.1364 slot=...
```

so the size of the over-credit class is measured rather than inferred.

## Why this had to land before the guard trusts the rung

`LP-0MXHMXRI0009E2QK` would let the admission guard trust restorable residency
instead of pricing every non-live ratio as a cold whole prompt. Without this
bound, that change would over-credit **62 % of restored sessions before the
dispatch starts** — the 2026-11-07 failure shape, where a 55 492-token prompt was
priced `cached_ratio=1.00 new_tokens=172`, admitted at 130.8 s and evicted at
180.1 s.

The plumbing is the easy half of that item; this bound is the half that keeps the
mispricing canary quiet.

## Note for the completion-write work

`LP-0MXMI4T8N006NR8B` writes snapshots on turn completion instead of only on
eviction. That raises coverage, which raises this cap — the two changes compound
in the intended direction: fuller snapshots earn larger (still truthful) credit.
