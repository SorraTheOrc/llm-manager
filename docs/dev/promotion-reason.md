# A promotion names its reason

`LP-0MXMHWQ77004W6LY`.

## The measurement

`scripts/explain_remote_routing.py` classifies every routing resolution into
served / deliberate / capacity / lost-local. On 2026-12-14 the largest lost-local
class was:

```
local-preferred | promoted | reason=none | 27-72 events per half hour
```

The routing *knew* it was promoting a request away from local and recorded **no
reason**. That made the biggest bucket in the breakdown unattributable: the fix
could be in the prompt (too large), in the capacity (contended), or in the caller.

## Where the reason was lost

`provider.py` stamped the outcome at the too-large capacity strip:

```python
setattr(request, "_local_routing_outcome", LOCAL_ROUTING_OUTCOME_PROMOTED)
```

with no `_note_local_fallback_reason(...)` call — unlike the *deferral*
escalation, which stamps both. So `_local_routing_reason_for_response` fell back
to `none`.

## The seven lines

```python
LOCAL_FALLBACK_TOO_LARGE = "too_large"          # admission_reserve.py
LOCAL_FALLBACK_REASON_TOKENS = frozenset({ ..., LOCAL_FALLBACK_TOO_LARGE })
_note_local_fallback_reason(request, LOCAL_FALLBACK_TOO_LARGE)   # provider.py
```

The token is **canonical** — it lives in `LOCAL_FALLBACK_REASON_TOKENS`, so
`canonical_local_fallback_reason` accepts it and the response header, the
`local_preference_resolved` line and any refusal body cannot disagree about what
happened. It is deliberately distinct from
`LOCAL_FALLBACK_DEFERRAL_EXHAUSTED` (`deferral_refusals_exhausted`), so the log
still separates "your prompt cannot fit" from "we stopped waiting for you".

## What changed in the tests, and why

Two existing expectations pinned `reason="none"` for a too-large promotion — the
old, defective contract. Both were updated to `too_large` with the reason stated
in the test, rather than deleted: a test that asserts the absence of a reason is
exactly the test that must be made to assert its presence.

New: `proxy/tests/test_promotion_names_its_reason.py` — the token is canonical,
it is distinct from the deferral token, and the promotion stamp is followed by a
`_note_local_fallback_reason(request, LOCAL_FALLBACK_TOO_LARGE)` call (a
positional source guard, because the stamp has no unit surface).

## Verification

`scripts/explain_remote_routing.py --hours 0.5` after deploy: `promoted` rows must
name a reason instead of `none`, and the `lost_local` bucket must split by reason
so the next tuning decision targets a cause rather than a label.
