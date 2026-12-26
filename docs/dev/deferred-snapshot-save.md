# A snapshot skipped for a busy pool is deferred, not dropped

`LP-0MXMI4T8N006NR8B` AC2. Measured 2026-12-14: **276** `slot persistence skipped
reason=slot_busy` events. Because snapshots were written only on eviction, the one
that survived covered a median **12 %** of the prompt a returning session would
send — which caps every residency credit the guard can grant.

## The rule

When the load-aware gate skips a save because another session is streaming:

1. **record the intent** — `slot_persistence_deferred session=… slot=…
   estimated_tokens=… ttl_s=…`;
2. **retry on the next idle window** — `flush_deferred_slot_saves()` saves every
   pending entry whose pool now reports no active session, through the *same*
   save path an eviction uses (so the context cap, circuit breaker and filename
   convention still apply), logging `slot_persistence_deferred_completed
   session=… slot=… age_s=…`. The deferral records the computed token estimate
   and the flush sizes the call with the adaptive timeout (`base + per_token ×
   estimate`, capped), not the static 3 s base — measured before the fix, 69
   deferred saves timed out at `timeout=3.0s`. A timed-out call whose snapshot
   is present, non-empty and size-stable is reconciled and paired with its
   sidecar rather than abandoned as lost (LP-0MXRHC78N009URL9);
3. **never lose it silently** — an entry past
   `session_slot_deferred_save_ttl_seconds` (default 900) is dropped with
   `slot_persistence_deferred_abandoned reason=ttl`, and a definite save failure
   with `reason=save_failed`, so an uncaptured snapshot is counted.

## Two properties that matter

**One pending save per session.** The registry is keyed by
`(session_id, slot_id)`, so a second skip replaces the first — an older snapshot
of the same session is strictly less useful than a newer one.

**A deferral belongs to the directory it was skipped in.** Each entry records its
`slot_dir`; the flush abandons (with `reason=store_changed`) any entry for a
different store rather than writing a snapshot into a directory that has changed
underneath it. Without that, a pending save could be written into an unrelated
deployment's slot path — and a test process would flush another test's tmp_path,
which is exactly the isolation failure this rule removed.

## Failure semantics

A save that **raises** leaves the entry pending (it is logged and retried next
window); a save that **returns False** abandons it unless the failure class is a
client-side timeout and the snapshot is present and size-stable on disk, in
which case reconciliation treats it as saved and pairs the sidecar. The
distinction keeps a transient error retryable while a definite refusal is
counted.

## What this does not do

It does not raise coverage by itself. Coverage is low because the snapshot is
taken at eviction, by which time the recorded prefix is old. Writing on turn
completion is the change that raises coverage, and it belongs to the same item —
this deferral stops the *avoidable* losses (a skip while another session streams)
from being permanent.

## Read-only measurement on the fresh 24 h window — LP-0MXMI4T8N006NR8B AC5 (2026-12-23 05:00 → 2026-12-24 05:00 UTC)

- `slot persistence skipped reason=slot_busy`: **7,698** skips in the window
  (the deferred-save path records each; earlier equal-window pair recorded
  23 → 4 on 2026-12-14).
- `resident_prefix_insufficient`: **1,174** skips in the window (resident
  admits 1,633; measured ratio share 80.9 %).
- Snapshot-before-lend hook (`save_idle_lease_owners_before_lend`, called from
  `_maybe_admit_idle_lease_reuse` when admitted on a verified-idle lease) saves
  each bound owner's snapshot through the existing eviction gate before the lend.

### Equal-window before/after for `resident_prefix_insufficient` (AC5)

Raw `routing_resident_prefix` decision lines over two equal 24 h windows:

| window | resident_prefix_insufficient | residency decisions |
|---|---:|---:|
| before: 2026-12-22 05:00 → 2026-12-23 05:00 UTC | 1,587 | 3,288 |
| after: 2026-12-23 05:00 → 2026-12-24 05:00 UTC | 1,391 | 2,861 |

`slot persistence skipped reason=slot_busy`: 23 → 4 on the 2026-12-14 equal
window pair; 7,698 skips in the fresh 24 h window.
