# A recorded prefix is evidence about the past

`LP-0MXNCZJF3004O8VE`. Why trusting `recorded_prefix` over-credited, and the two
bounds that make it evidence about the present.

## What went wrong

`LP-0MXHMXRI0009E2QK` let the admission guard price the `recorded_prefix` rung.
The rung proves that the session **recorded a prompt prefix whose fingerprints
still match the incoming conversation's head**. The guard priced that as though
the snapshot were certainly restorable.

Measured 2026-12-14, joining every `measured_cache_abort` to that session's last
residency decision, 82 minutes after that deploy:

| prior residency source | aborts | share |
|---|---|---|
| **`recorded_prefix`** | **6** | **33 %** |
| `measured_last_dispatch` (pre-existing) | 2 | 11 % |
| none / no decision logged | 10 | 56 % |

with deficits of **0.40–0.86** — the engine reused far less than the credit
promised, and the abort rate ran 13/h against a 4.9/h baseline.

The distinction the rung elided: *a record is a claim about the past. The guard
needs a claim about the present.* Between recording and dispatching, the snapshot
may be evicted, the engine's checkpoint invalidated (hybrid attention), or the
slot reused by another session.

## The two bounds

**1. Message coverage.** The record describes `len(fingerprints)` messages. A
snapshot holding 9 of 66 messages can serve at most 9/66 of the prompt, so:

```
credit = min(recorded_tokens, round(stored_messages / incoming_messages × estimated_tokens))
```

This is the same bound the sidecar credit uses (`LP-0MXN6C33G006WO59`, which
corrected 94 % of seeds and removed 0.103 of credit per seed).

**2. Restorability.** When `session_slot_save_path` is configured:

- no snapshot file for the session → **no credit** (the dispatcher would restore
  nothing);
- a snapshot older than `session_slot_ratio_ttl_seconds` → **no credit**.

When the path is **not** configured the check is skipped: the bound is never
invented from absent data, and an environment without persistence keeps today's
behaviour. The helper fails closed only on a determined absence.

## What is deliberately unchanged

- `min()` is symmetric: coverage and restorability can only **lower** a credit,
  never raise one.
- The fingerprint check still fails closed on a changed system prompt or a
  truncated history.
- No cap, threshold or margin moved. The defect was that the credit was
  unverifiable, not that the budget was wrong.

## How it is verified

Equal windows, after deploy: `measured_cache_abort` per hour against the 13/h
measured here, joined by prior residency source, with `recorded_prefix` no longer
the leading attributed rung. If the rung still leads, the parent item's revert
trigger applies — the rung is removed, not tightened again.

## Re-measurement and refutation (recorded 2026-12-24)

- Equal-window measurement after the first change: `measured_cache_abort`
  **8.6/h vs 15.6/h** prior, with **0** aborts attributed to `recorded_prefix`.
- Later chain validation: **12 of 42 aborts still followed `recorded_prefix`**
  (later join 13 of 44) — the sustained effect was **refuted**.
- Disposition: reverted rather than tuned — `recorded_prefix` is excluded from
  ETA pricing (`_ETA_MEASURED_SOURCES`, `proxy/proxy/provider.py:4875-4896`,
  revert item `LP-0MXNT9QQE009RLFE`); full removal from the routing ladder is
  owned by that filed revert item.
