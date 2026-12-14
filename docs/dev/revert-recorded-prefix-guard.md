# Revert: the guard no longer prices `recorded_prefix`

`LP-0MXNT9QQE009RLFE`. Reverting the `recorded_prefix` half of
`LP-0MXHMXRI0009E2QK`.

## Why

`LP-0MXHMXRI0009E2QK` let the admission guard price residency the routing ladder
had proven, adding `recorded_prefix` and `routing_credit` to
`_ETA_MEASURED_SOURCES`. The `recorded_prefix` rung proves the session **recorded**
a prefix that still matches the incoming head — not that the snapshot is
restorable now: the file may be evicted, the engine checkpoint invalidated, or the
slot reused.

`LP-0MXNCZJF3004O8VE` bounded that credit by message coverage and restorability.
**It did not work.** `scripts/validate_residency_chain.py` (LP-0MXNT19CK007KHUV)
joins every `measured_cache_abort` to the session's last residency source:

| measurement (since the 14:48:44 deploy) | value |
|---|---|
| `measured_cache_abort` | 44 |
| of those, whose session was credited `recorded_prefix` within 10 min | **13 (30 %)** |

The parent item pre-committed: if the rung still leads after the bound, **remove it
rather than tighten it again.**

## The change

```python
_ETA_MEASURED_SOURCES = (
    RESIDENCY_SOURCE_MEASURED,
    RESIDENCY_SOURCE_MEASURED_LAST_DISPATCH,
    RESIDENCY_SOURCE_ROUTING_CREDIT,      # recorded_prefix removed
)
```

Three sources remain, each with evidence about the present: a live
`context_tokens` reading, the `(model, session)` measurement store, and the
coverage-bounded restored credit.

**The routing ladder keeps its `recorded_prefix` rung.** This is only about what
the *admission guard* may price from: the ladder still uses it to decide residency,
and the guard simply does not believe it.

## What to expect and watch

- `measured_cache_abort` joined to `recorded_prefix` must fall to **0** (the rung
  can no longer price, so it cannot be the credited source) — the deciding number;
- `prefill_budget_exceeded` may **rise**, because the guard loses one rung: that is
  the cost of the revert and is recorded rather than assumed away;
- the guard still prices `measured`, `measured_last_dispatch` and `routing_credit`,
  which is where the 45 %-with-credit improvement came from.

## Rollback

Re-adding `RESIDENCY_SOURCE_RECORDED_PREFIX` to `_ETA_MEASURED_SOURCES` is the
revert of this revert.
