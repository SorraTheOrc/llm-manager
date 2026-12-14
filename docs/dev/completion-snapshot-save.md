# Snapshots must cover the conversation, not a third of it

`LP-0MXNI4MCY000Q1NL`. The last residency bound in the chain, and the one that
feeds all the others.

## The measurement that made this necessary

Every credit is capped at the snapshot's **message coverage** — that is the right
bound (`LP-0MXN6C33G006WO59` corrected 94 % of seeds), but it means the credit can
never exceed how much of the conversation the snapshot holds. Measured
2026-12-14, with snapshots written **only on eviction**:

| quantity | value |
|---|---|
| seed coverage `stored_messages / incoming_messages` p50 | **0.335** |
| observed stored/incoming pairs | 9/66, 5/205, 20/77, 24/375 |
| `slot_ratio_seed_capped` share of found seeds | 94 % |
| local share, 128-200k band | **0 %** |
| local share, >200k band | **0 %** |

A snapshot that covers a third of the prompt caps the credit at a third, so the
guard prices the remaining two thirds cold and refuses on the 25 000-token budget.

## The change

After a **served local turn**, the session's snapshot and sidecar are refreshed:

```
_cleanup_after_request(...)                     # every completed request
  -> asyncio.create_task(save_slot_on_turn_completion(session_id, server_config))
       -> plan_eviction_snapshot(...)           # THE SAME gate list
       -> _save_slot_snapshot(..., source="completion")
```

Three properties make it safe to run on every turn:

1. **Detached and fail-soft.** The save runs as a task, so it never delays a
   response; every failure is caught and reported (`reason=error`), never raised.
2. **The same gates.** Planning goes through `plan_eviction_snapshot`, so pool
   size, the busy gate (own lease excluded), the context cap and the per-slot
   circuit breaker all still apply — a completion save cannot bypass a safeguard
   an eviction respects.
3. **Bounded write rate.** `session_slot_completion_save_min_interval_seconds`
   (default 60) per session, because a save costs 0.13-0.58 s p50 at 38-100k
   tokens (`LP-0MVKU2ID0005FOJN`). A busy session cannot turn every turn into a
   KV write.

`session_slot_completion_save_enabled: false` restores the eviction-only
behaviour.

## How the effect is attributed

- `slot_save ... source=completion` counts against `source=eviction`, so the write
  mix is visible per source rather than inferred;
- `slot_completion_save_skipped reason=gated|rate_limited` counts the saves that
  did not happen and why, so a low save count is explainable;
- **the metric that matters** is the p50 of `coverage=` on `slot_ratio_seed_capped`
  lines, against the 0.335 baseline — that is the number every residency credit is
  multiplied by.

If coverage does not rise, this change is refuted and the eviction-only behaviour
returns; the bounds stay either way.
