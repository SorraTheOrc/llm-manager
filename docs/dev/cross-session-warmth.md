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
