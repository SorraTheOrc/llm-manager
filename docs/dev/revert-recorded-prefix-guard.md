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

## Post-deploy measurement (2026-12-22)

Measured over the window the retained proxy logs cover after the 2026-12-14
23:03:14 revert deploy: 2026-12-15 00:00:01 → 2026-12-22 22:45:39 (190.76 h).
The pre-revert window's rotated logs have aged out, so the rate baseline is the
pre-revert measurement already recorded on the item (42 aborts in 7h07m = 5.9/h).

| measurement | post-revert | last 24 h |
|---|---|---|
| `measured_cache_abort` | 1108 (**5.8/h**) | 143 (**6.0/h**) |
| aborts attributed to `recorded_prefix` | **0** | **0** |
| `prefill_budget_exceeded` | 8831 (46.3/h; 90.1 % of 9802 guard rejects) | 702 (29.3/h; 82.3 % of 853) |

- **AC3 met:** the abort join gates `recorded_prefix` attribution at the revert
  deploy (the ladder keeps logging the rung, but the guard can no longer price
  from it), so the post-deploy window shows **0** attributed. The abort rate
  (5.8/h) sits in the pre-revert band (5.9/h).
- **AC4 recorded:** `prefill_budget_exceeded` is 46.3/h over the full window
  (29.3/h in the last 24 h), 90.1 % of guard size rejects, with 4040 (45.7 %)
  charged zero credit. The pre-revert logs are no longer retained, so this is
  recorded as the post-revert number rather than asserted unchanged.
- **AC5:** re-adding `RESIDENCY_SOURCE_RECORDED_PREFIX` to
  `_ETA_MEASURED_SOURCES` is the revert of this revert.

## Rollback

Re-adding `RESIDENCY_SOURCE_RECORDED_PREFIX` to `_ETA_MEASURED_SOURCES` is the
revert of this revert.
