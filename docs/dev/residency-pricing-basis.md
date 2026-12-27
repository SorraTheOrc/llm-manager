# Residency pricing basis: price the body you send

LP-0MXI6I6WP007C1XD. The residency admission ladder and the dispatcher priced
different prompts for the same turn.

## The definition

**Capacity is the conversation. Cost is the dispatch.**

| Figure | Definition | Who uses it |
|---|---|---|
| `estimated_tokens` | The **client conversation** as sent to the proxy (`_estimate_prompt_tokens_for_routing(body_json)`) | Checks 1 and 2 of the ladder — the hard cap (`context_too_large`) and the cold threshold. This is what must *fit* the window, so it must not shrink. |
| `dispatch_estimated_tokens` | The projected size of the body the dispatcher will actually send (`_projected_dispatch_tokens`) | The residency measurement (`resolve_resident_prefix`), `priced_new_tokens` (Check 4) and the predicted-ratio price (Check 5). This is what gets *processed*, so it is what a reuse ratio can be computed against. |
| `pricing_basis` | `delta` when the projection is smaller than the conversation, else `full` | Recorded on every `routing_resident_prefix` line so a refusal is traceable to its basis. |

Both figures are additive on the decision line:

```
routing_resident_prefix ... estimated_tokens=49821 ... \
  dispatch_estimated_tokens=7922 pricing_basis=delta
```

If the projection cannot be justified — no session header, no store, no stored
history, a history mismatch, an empty delta, or a projection that is not smaller
than the conversation — the basis stays `full` and the pre-change pricing is
used byte-for-byte.

## Why

A returning session does not resend its conversation: `_handle_session`
(`proxy/proxy/router_helpers.py`) forwards only `delta_messages` once the stored
history matches. The ladder nevertheless priced the conversation, so it asked
"is this 49 821-token prefix warm?" of a 7 922-token body that was never going
to be sent.

Measured 2026-12-10 20:59:41 → 23:04, one minute of one session:

```
routing_resident_prefix ... estimated_tokens=49821 n_past_actual=0 ...
    measurement=measured ... decision=resident_prefix_insufficient
dispatch_to_first_byte_ms=107.2 ... estimated_tokens=7922 cached_ratio=0.000
routing_check provider=local-qwen ... estimated_tokens=8394 new_tokens=839
    cached_ratio=0.90 cache_state=restored
```

**Limit of this change.** With a slot measuring exactly zero the refusal stands
on either basis (`0 / n < min_ratio` in both), so this basis correction does not
by itself move the resident-admission counter — it removes one way for the gate
to be unanswerable and makes the priced figure honest. The zero measurement
itself is the ordering defect owned by LP-0MXI6I52V0027124, and the reason the
prefix is not reusable at all is LP-0MXI5Z0FA005QQGE / LP-0MXI5Z16M00335GU.

## What the tests pin

`proxy/tests/test_residency_pricing_basis.py` uses the evidence's own numbers
(conversation 49 821, dispatch 7 922, thresholds 38 000 / 300 000) and a slot
holding 10 000 tokens — more than the delta, less than the conversation:

- the delta basis **admits** the prompt (10 000 ≥ 7 922 is a full reuse of the
  dispatched body);
- the full basis **refuses the identical measurement** as
  `resident_prefix_insufficient` (10 000 is 20 % of 49 821, below `min_ratio`
  0.50) — the regression pin proving the basis, not the fixture, moves the
  verdict;
- a slot measuring **zero** still refuses on the delta basis (no fabricated
  admission);
- `_projected_dispatch_tokens` prices the delta from the session store, and
  returns `None` on a history mismatch (full prompt still dispatched).
