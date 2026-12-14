# The admission guard prices residency the ladder already proved

`LP-0MXHMXRI0009E2QK`. The defect, the fix, and the two-sided evidence that the
fix is bounded.

## The defect

The residency ladder decides whether a local dispatch may proceed, and it has
rungs that prove a prefix is resident:

| rung | evidence |
|---|---|
| `measured` | live `context_tokens` from `/slots` |
| `measured_last_dispatch` | the `(model, session)` measurement store |
| `recorded_prefix` | the session's recorded prompt prefix, **fingerprint-proven** against the incoming conversation's head |
| `routing_credit` | the ratio the routing decision already trusts — bounded by the snapshot's message coverage since `LP-0MXN6C33G006WO59` |

The admission guard, which decides whether the prefill fits the cold budget,
only trusted the first two. Every other rung was priced as if **nothing** were
cached, so it compared the *whole prompt* against a 25 000-token cap.

Measured 2026-12-14:

| measurement | value |
|---|---|
| guard size-rejections with `eta_pricing_ratio=0.0000` | **814 of 883 (92 %)** |
| last hour: zero-credit vs credited rejections | **215 vs 25** |
| rejections of prompts >= 128 000 tokens | **58 of 58, all zero-credit** |
| local share, 34–64k band | 93 % |
| local share, 64–128k band | 65 % |
| **local share, >128k band** | **0 %** |

So the prompts most worth keeping local were priced as cold strangers while the
gate had already proven their prefixes resident. Two days of residency work never
moved these numbers because they moved the gate, and the guard does not consult
the gate's verdict.

## The fix

1. `_ETA_MEASURED_SOURCES` gains `recorded_prefix` and `routing_credit`.
   `session_slot` stays out: ownership without a size is not a measurement.
2. `_resolve_eta_residency` accepts `messages`, `routing_cached_ratio` and
   `cross_session_ratio` — the same inputs the routing gate passes — and forwards
   them to `resolve_resident_prefix`, so the ladder's proven rungs can run on the
   guard's path at all.
3. Each guard call site marks residency measured when the resolver produced a
   prefix: `residency_measured = measured_n_past is not None or ...`. The flag is
   what lets `prefill_eta` price measured new tokens instead of the whole prompt.

Measured effect of the shape, pinned by test:

| price | new tokens on a 30 000-token prompt with a 28 000-token proven prefix |
|---|---|
| cold (before) | **30 000** — refused by the 25 000 cap |
| warm (after) | **2 000** — admitted |

## Why it is safe

- **The 2026-11-07 incident stays impossible.** It was a 55 492-token prompt
  priced `cached_ratio=1.00 new_tokens=172`, admitted at 130.8 s, evicted at
  180.1 s. A source outside the proven set contributes no measured tokens, so the
  guard still prices the whole prompt — pinned by test.
- **The credit is bounded where it is produced.** A restored-slot credit cannot
  exceed the snapshot's message coverage (`LP-0MXN6C33G006WO59`): the measured
  over-credit removed was 0.103 per seed, with 94 % of seeds corrected.
- **The append cap still applies.** A large append is priced at
  `1 − appended_tokens / estimate` and never more (`LP-0MXMI4S79001IMJP`).
- **The flat cap is unchanged.** This item does not raise
  `local_cold_prefill_budget_tokens`; it makes the price the cap compares
  truthful. Raising the cap is `LP-0MXMI4WQ7006KYS4`, deliberately ordered after.
- **The canary still watches.** `measured_cache_abort` is the revert trigger: a
  rise means the new credit over-reaches.

## Out of scope, recorded rather than implied

The pre-dispatch reservation endpoint (`POST /llama/local/reserve`,
`admission_reserve.py`) has no access to residency facts and still prices
`residency_measured=(cached_ratio_source == "live")`. An external dispatcher
probing that endpoint therefore still receives a cold price for the same warm
prompts. That is a separate plumbing change (facts must reach `handlers.py`) and
is filed as a follow-up rather than smuggled into this one.

## How the fix is verified

On a restart-free window after deploy:

1. `eta_pricing_ratio=0.0000` stops being the modal value on guard
   size-rejections (baseline 215 of 240 in the hour before).
2. Guard size-rejections fall against the 2 774-line baseline.
3. **Local share of the 24–34k band rises**, and the >128k band stops being 0 %.
4. `measured_cache_abort` does not rise (the canary).

If (3) does not happen, the mechanism is recorded as refuted rather than left
deployed.
