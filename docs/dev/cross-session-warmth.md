# Pricing cross-session prompt-cache warmth

LP-0MWRWBPFV00339XP. llama-server's prompt cache is **global**: a matching prefix is
restored into any slot, for any session. The proxy prices from per-`(model,
session)` KV residency, so a fresh session whose system prompt and history are
already warm was priced as a full cold prefill — queued or refused behind work it
would never perform.

Measured 2026-11-21 (`docs/dev/prompt-cache-tuning.md`): 572 cold-labelled
dispatches under 800 ms with >3,000 estimated tokens had **99.94 % of their prompt
tokens reused** — 54,063 implied tok/s against an engine measuring 207.2 tok/s.

## What was built

`proxy/proxy/warm_prefix.py` — an in-process index of measured warmth:

| side | where | what |
|---|---|---|
| **write** | first-byte, beside the existing `prompt_progress` capture (off the admission path) | `(model, message fingerprints) → (measured total, measured cache, observed_at)` |
| **read** | admission, in `_proxy_with_fallback_cycle` | one prefix match against the incoming messages; the credit **raises** the predicted ratio and nothing else |

Reuses `slot_cache_ratio.message_fingerprints` / `prefix_matches` / `safety_margin`
rather than forking them, and is deliberately **not** a `/slots` poller: no new
task, no new upstream call.

## Guards (over-crediting is the failure mode this introduces)

- **credit ≤ measurement**: the credit is the matched prompt's measured reuse,
  multiplied by `session_slot_ratio_safety_margin` (default 0.9).
- **coverage-proportional**: a prefix covering half the incoming conversation
  credits at most half of it.
- **bounded and aged**: 512 entries, 30-minute expiry — llama-server evicts its own
  cache oldest-first by bytes against `cache-ram`, so an old entry may describe a
  prefix the engine has dropped.
- **never lowers, never relabels**: the per-session ratio is computed first and
  only raised; a prediction is never reported as a measurement.
- **fail-open**: any error leaves the pre-change pricing untouched.
- **rollback**: `server.local_cross_session_warmth_enabled: 0`.
- **backstop stays armed**: the measured-cache early release still terminates a
  mis-credited dispatch (measured p50 3.8 s).

## The gate can now act on it (LP-0MXLSILDX006NBWU)

Pricing the warmth was only half: the residency ladder still refused on
`n_past_actual=0`, because the warmth lives in llama-server's **global** prompt
cache, not in this session's slot. Measured 2026-12-13: **13 credits at 0.70–0.81
fired and none converted into an admit.**

Rung **2d** (`residency_source=cross_session`) now prices the verdict from the same
credit the pricing path uses, so the two cannot disagree:

| guard | behaviour |
|---|---|
| no credit | the rung does not fire — the verdict stays `resident_prefix_insufficient` |
| weak credit | `min_ratio` still refuses; a refusal keeps its existing reason |
| credit source | the *same* `_cross_session_ratio` value the price used |
| live measurement | still outranks the credit (rung 1 first) |
| rollback | `local_cross_session_warmth_enabled: 0` disables pricing **and** admission |

## Widened to the insufficient case (LP-0MXM1R2C70041LXK)

Rung 2d originally required an **exactly empty** slot, which is the rare case.
Measured 2026-12-13 over 3.2 h: 453 credits computed, only **2** decisions reached
the rung, while ~1,200 requests resolved remote with `resident_prefix_insufficient`
as the dominant refusal.

Rung 1 now **defers** to 2d when, and only when, all three hold:

1. the session's own measured ratio is below the ladder's `min_ratio`
   ("insufficient", not merely zero);
2. a cross-session credit exists;
3. that credit is **strictly greater** than the session's own ratio.

Rung 2d then fires under `residency_source=cross_session`, and `min_ratio` is
applied to the credit by the ladder as usual — so a weak credit still refuses.

The comparison is the safety property: the rung can only **improve** an outcome,
never worsen one, and it never fires on a credit equal to or below the session's
own measurement.

## What a refusal considered (LP-0MXM4UGM6004UVXZ)

A credit that does not decide the verdict now says why, with an append-only tail:

```
… pricing_basis=full warmth_credit=0.7200 warmth_own_ratio=0.2000 warmth_decline=credit_not_better
```

| `warmth_decline` | meaning |
|---|---|
| `own_ratio_sufficient` | the session's own measurement already cleared `min_ratio` |
| `credit_not_better` | a credit existed but did not beat the own measurement |
| `below_min_ratio` | the credit beat the own ratio but is below `min_ratio` |
| `not_reached` | a credit existed and the ladder was never consulted |

A decision with no credit carries **no** new fields — byte-identical to the
deployed grammar — and the three fields are appended after every existing key, so
positional parsers and the frozen analyser keys keep matching.

This exists because two very different worlds produced identical evidence on
2026-12-13: **70 credits computed, 0 `cross_session` admits, 178 requests remote.**
Either the guard declined each credit by design, or the ladder was never reached —
and those call for opposite fixes.

## Observability

One line, only when the credit actually raises the price:

```
cross_session_warmth session=<id> model=<m> measured_warmth=<f> estimated_tokens=<n>
```

## Accepted limitation

The index keys on **message fingerprints**, so it only recognises a prefix whose
messages are identical. A prompt with the same text but a different tool-schema
serialisation is not matched. That is deliberate: it can under-credit, never
over-credit.

## Post-deploy 24 h measurement (2026-12-23 05:00 → 2026-12-24 05:00 UTC) — LP-0MWRWBPFV00339XP AC6

Restart-free window (proxy up since 2026-12-22 00:52:49 UTC, build `0e09f2e57`,
includes the cross-session warmth pricing).

- Cold-labelled sub-second population (`python3
  proxy/scripts/analyse_cold_labelled_cache_hits.py --log-dir /var/log/llama-proxy
  --start "2026-12-23 05:00:00" --end "2026-12-24 05:00:00" --json`):
  3,775 dispatches, 1,417 cold-labelled, **203** cold-labelled sub-second with a
  server measurement (coverage 100 %), measured reuse **99.68 %** (median
  measured cached ratio 0.9977), implied prefill 55,188 tok/s, median first byte
  552.5 ms.
- Guard join over the cold-labelled sub-second pairs (`local_admission_guard
  decision=admit` for the same session, nearest preceding within 600 s, 175
  matched pairs): guard `eta_prefill_s` p50 **1.9 s** (baseline 2026-11-22:
  29.7 s) and matched `prefill_eta_accuracy` p50 **355 %** (baseline: 10,764 %;
  target < 1,000 % met). The < 1 s own-ETA sub-target needs the coded
  coefficient of LP-0MWL0VHOY0065EI8 in the same build; with the cross-session
  credit alone the floor is the coded term.
- Usage report over the same window: `basis_split` measured 4,091 / predicted
  799 (measured share 83.7 %, up from the 2.3 % baseline); the new `credited`
  bucket counts admitted guard records whose ratio came from
  `cache_ratio_source=measured_prefix`.

The guard and routing lines now name `cache_ratio_source=measured_prefix` when
the ratio came from the cross-session warm-prefix index, so the credit is
visible per dispatch. Rollback: `server.local_cross_session_warmth_enabled: 0`.

## Fresh 24 h window — LP-0MXLSILDX006NBWU AC7 (2026-12-23 05:00 → 2026-12-24 05:00 UTC)

- Residency admits by source: measured 684, measured_last_dispatch 442,
  recorded_prefix 231, **cross_session 81** (14 sessions), routing_credit 2,
  session_slot 1 — 1,441 admits over the window.
- Realised dispatch reuse (`cache_ratio_basis=measured`): 4,091 measured-basis
  guards (measured share 83.7 % in the usage report basis split).
- Evictions attributable to `cross_session`: **0** (`attribute_admits_by_source`).
- The measured-cache-abort backstop is armed in the shipped config
  (`local_measured_cache_abort_enabled: true`) and asserted by
  `test_cross_session_admission.py::test_the_measured_cache_abort_backstop_stays_armed`.

## Before/after window — LP-0MXM1R2C70041LXK AC6 (2026-12-23 05:00 → 2026-12-24 05:00 UTC)

**Before (2026-12-13, 3.2 h):** 453 credits computed, only 2 decisions reached rung 2d;
~1,200 requests resolved remote with `resident_prefix_insufficient` dominant.

**After (fresh restart-free 24 h window):**

- `residency_source` mix (admits): measured 684, measured_last_dispatch 442,
  recorded_prefix 231, **cross_session 81** (14 sessions), routing_credit 2,
  session_slot 1 — 1,441 admits.
- asserted realised reuse (`cache_ratio_basis=measured` only): cross_session
  measured dispatches 10, reuse p50 0.928 (share > 0.5: 0.70).
- evictions attributable to `cross_session`: **0**.
- remote-resolved count: 6,507 of 10,679 requests (60.9 %); resident_prefix_insufficient 1,174.

Done-when: admits rise (cross_session 81/24 h on the widened rung) while realised
reuse holds (0.928) and nothing attributable is evicted (0) — **met**.
