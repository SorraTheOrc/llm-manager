# Why a dispatch has no measured cache ratio

LP-0MXKIYBXN005VV1B. On 2026-12-12 only **29 of 123** local dispatches carried a
measured cache ratio, and every one of them fell inside a single hour. The
correspondence between a `prefill_progress_measured` capture and a
`cache_ratio_basis=measured` line is exactly 1:1 (29 and 29, capture 1 ms before
the line), so the measurement is used correctly whenever it exists — the gap is
in **capture**, and the logs could not say why.

## The closed vocabulary

Two new INFO lines per local dispatch:

```
prompt_progress_injection session=<id> injected=<true|false> already_present=<true|false>
prompt_progress_capture_skipped session=<id> reason=<not_streaming|capture_disabled>
```

| observation | meaning | a defect? |
|---|---|---|
| `injected=true` | the proxy asked for progress | — |
| `injected=false already_present=true` | the client already set `return_progress`; the proxy deliberately does not rewrite it | no |
| `injected=false already_present=false` | the body was not a mapping / not serialisable — injection failed open | investigate |
| `capture_skipped reason=not_streaming` | the body is not a stream, so SSE progress cannot arrive | no |
| `capture_skipped reason=capture_disabled` | `local_measured_cache_abort_enabled` is off | configuration |

With these, an uncaptured dispatch can be attributed rather than guessed at. The
vocabulary is closed on purpose: a free-text reason would recreate the ambiguity
the lines exist to remove.

## What this does not do

It does not raise the capture rate. `injected=true` followed by no
`prefill_progress_measured` is the remaining unexplained case, and that is an
llama-server event-emission question (prompt shape, batching), not a proxy
decision. This item makes it *visible* so the next step can be evidence-led
instead of another guess — the previous guess on this path (that the line read a
stale measurement) was refuted by a 1 ms ordering check.

## Safety

Metadata only. No routing, admission or pricing behaviour changes, and the lines
are emitted whatever the outcome, so a dispatch can never be silently
unattributable.

## Measured capture-rate split by cause (AC2) — 24 h window 2026-12-23 05:00 → 2026-12-24 05:00 UTC

Restart-free window, counted from the committed log fields:

| measure | count |
|---|---:|
| local dispatches (`dispatch_first_byte_ms` lines) | 3,775 |
| with `cache_ratio_basis=measured` | **3,775 (100 %)** |
| `prompt_progress_injection injected=true` | 5,176 (all `already_present=false`) |
| `prompt_progress_capture_skipped reason=not_streaming` | 14 |
| `injected=true` with no measured line | 0 |

The capture gap this item was filed on (29 of 123 on 2026-12-12) is gone in the
fresh window: every dispatch carries a measured basis. No defect fix was needed
beyond the measurement path already shipped.
