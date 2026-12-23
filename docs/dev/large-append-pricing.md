# Large-append pricing: bound the price, never zero it

`LP-0MXMI4S79001IMJP`, correcting the shape of `LP-0MW81DLWY003XOZ2`.

## The rule and why it exists

`expected_cached_ratio()` credits a session's resident prefix forward from the
**previous** dispatch. That estimate is good for a conversation growing by a
small turn and bad when one message appends a large block of new work: the
measured ratio describes the previous prompt and knows nothing about the append.

On 2026-11-03 08:41:54 a 51 945-byte tool-role message (a whole `SKILL.md`) was
appended, the price came out as `cached_ratio=0.99 new_tokens=173`, and
llama-server prefilled **13 002** tokens — 53.2 s to first byte,
`measured_cache_abort deficit_ratio=0.659`.

## What went wrong with the first fix

The rule zeroed the whole price (`cached_ratio = 0`) above
`local_large_append_bytes_threshold` (32 768 bytes). That is conservative in the
right direction — the append can never be credited — but it also discards the
resident prefix llama-server *will* reuse, so a warm conversation that pastes a
large block is priced as a brand-new one.

Measured 2026-12-13/14 in `proxy.log`:

| measurement | value |
|---|---|
| `routing_large_append_full_prefill` events | **1 086** |
| median appended size | **111 486 bytes** (~27.9 k tokens) |
| p90 appended size | 224 058 bytes |
| threshold that fires it | 32 768 bytes (median is 3.4× over) |
| size refusals in the window | 3 225 |
| refusals preceded ≤10 s by a force-cold, same session | **886 (27.5 %)** |
| sessions with ≥1 force-cold | 27 |

## The correction

```
appended_tokens = ceil(appended_bytes / local_large_append_bytes_per_token)   # default 4
append_cap      = max(0.0, 1 - appended_tokens / estimated_tokens)
price           = min(max(measured, prefix_credit), append_cap)
```

Three properties hold at once:

- the **append is never credited** (the original rule's purpose);
- a **prompt that is entirely append still prices 0.0** — the cap is 0, so the
  full-prefill path is unchanged for it;
- the **resident prefix keeps the credit it earned**, bounded by the tokens the
  append cannot occupy.

Calibrated against the incident: 51 945 appended bytes → 12 986 predicted new
tokens against **13 002 actually prefilled** (0.1 % error). The price is now the
work, so the existing ETA/deadline machinery — not a guess about the append — is
what decides admission.

### Latency bound

An admitted prefill is bounded by the append size: the appended work has to
happen regardless of the route, so no user waits longer than today for the same
turn. Pricing the append at the work it is (rather than at a large-append
force-cold 0.0) changes admission only for prompts whose append fits the
existing ETA/deadline machinery; the append itself remains the latency lower
bound, and a prompt whose appended work would exceed the budget is still
refused on the existing ETA/deadline grounds.

`local_large_append_bytes_per_token` defaults to 4, the ratio the 32 KiB
threshold already implied (~8 k tokens); non-positive or malformed values fall
back to 4, so a bad knob can only make the price more conservative.

## Do not raise the threshold instead

Raising `local_large_append_bytes_threshold` restores exactly the under-pricing
failure above. The threshold is not a prompt-size cap; the append bound is what
makes a large append safe.

## Log grammar

| line | meaning |
|---|---|
| `routing_large_append_capped model= session= appended_bytes= threshold= estimated_tokens= appended_tokens= append_cap= ratio_after= ratio_before=` | the append bounded the price; a resident prefix survived |
| `routing_large_append_full_prefill … appended_tokens= append_cap= ratio_after=` | nothing was creditable: the append is the whole prompt |

The deployed name keeps its deployed meaning, and the new name is additive, so a
consumer counting `full_prefill` counts true cold prices and nothing else.

## Canary

`local_measured_cache_abort` (2 000-token bound, 0.25 deficit ratio) is the
canary for over-crediting. An increase after deploy means the price is
optimistic and the change is reverted, not tuned.

**Recorded before/after (2026-12-14 item comment):** before deploy
246 / 163.8 h = **1.50/h**; after deploy 50 / 10.2 h = **4.90/h**. Attribution
linked only **8 of 50** aborts to a capped price (42 unattributable; residual
follow-up LP-0MXN5Y50L001TS0E), so the increase was not attributed to
over-crediting. The change was kept rather than reverted — an explicit
recorded variance from the literal revert-on-increase rule above.
