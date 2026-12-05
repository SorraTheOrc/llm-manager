# Per-slot details in `GET /llama/local/status`

LP-0MSORPUMX002LLIA — proxy-side enabler for herdr same-slot idle tracking
(ContextHub WL-0MSG7P9N8009PCKG).

## What changed

`GET /llama/local/status` now includes a `slots` array in addition to the
`available_slots` / `total_slots` counts:

```json
{
  "available_slots": 1,
  "total_slots": 2,
  "slots": [
    {"slot_id": 0, "is_processing": true,  "n_decoded": 872},
    {"slot_id": 1, "is_processing": false, "n_decoded": 860}
  ]
}
```

- Each slot dict is compact: `slot_id` (int), `is_processing` (bool),
  `n_decoded` (int|null) — no streaming state or session identifiers.
- Fetched from llama-server `/slots?model=<current>` via the existing
  `_query_slots_detail()` helper (`proxy/proxy/observability.py`), wired in
  `get_llama_local_status` (`proxy/proxy/handlers.py`).
- Bounded by the `STATUS_QUERY_TIMEOUT` window (default 1.0s) via the
  helper's own httpx timeout, so a slow `/slots` response cannot blow the
  endpoint's response budget.
- Fail-open: `slots` falls back to the last-known per-slot detail cache
  (updated by the periodic broadcast/SSE loops) when the fresh query fails
  or returns nothing, so slot identity survives a transient `/slots`
  failure (LP-0MUFSVXID0039ZAQ). It is an empty array only when
  llama-server is not running, no model is loaded yet, or no cached detail
  exists — never a malformed payload. `total_slots` / `available_slots`
  behavior is unchanged.

## Graceful degradation on `/slots` failure (LP-0MSVP7XJ6008QPKX)

After a cheap-mode restart, llama-server's `/slots` endpoint can return
HTTP 500 while the model reloads. Before this fix the status endpoint
surfaced that as `total_slots=0`, fail-closing the herdr downtime worker
(`isIdleStatus` false → zero dispatches overnight, silently).

Now:

- `_query_slots()` records the last successful `(available_slots,
  total_slots)` counts (module-level cache in `proxy/observability.py`).
- On a fresh `/slots` failure (HTTP error, timeout, connection error, or
  unexpected payload), the status endpoint serves the last known counts
  instead of 0/0, bounded by `SLOT_COUNTS_STALE_AFTER_SECONDS` (default
  3600s; env-configurable) so a genuinely-unavailable llama-server
  eventually fail-closes rather than serving stale capacity forever.
- The payload and `status_request` log gain a `slots_stale` boolean. Since
  LP-0MVVXGM54009TOXD it reports the **freshness of the snapshot the poll was
  served from** (see ["`slots_stale` measures snapshot age"](#slots_stale-measures-snapshot-age-lp-0mvvxgm54009toxd)),
  not cache use: a cache-served snapshot inside the freshness ceiling is
  fresh, and the per-source `slot_counts_stale` / `slots_detail_stale` flags
  disclose the cache path.
- Per-slot detail degrades the same way (LP-0MUFSVXID0039ZAQ): when the
  fresh `_query_slots_detail()` call fails or returns an empty list, the
  handler serves `_last_slot_details_cache` instead of `slots: []`, preserving
  herdr per-slot identity; an empty cache still yields a well-formed empty
  array. A cached-detail response sets `slots_detail_stale: true` (and
  `slots_stale: true` only once the served snapshot is past the freshness
  ceiling).
- Every failed query increments `llama_slots_query_failures_total{reason=...}`
  (Prometheus counter), alerting via `monitoring/slots_query_alerts.yaml`
  when the failure rate is sustained.

## Stale log-derived progress (LP-0MVECWYWK000U3E1)

The `n_decoded` value served for a slot can be supplemented from
`llama-server.log` progress lines (`slot update_slots: ... n_tokens = N
progress = P`) when the `/slots` endpoint is unresponsive during busy
generation. That supplemental path used to pin the UI at stale token counts
forever when the log stopped being written (e.g. an adopted llama-server
whose stdout pipe was never re-attached):

1. `_update_slot_progress_from_log()` re-parsed the same frozen tail every
   cycle and stamped each entry with `time.time()` (the *read* time), so the
   values never aged past the 60 s prune window.
2. The periodic loop aliased `_last_slot_details_cache` to the list it then
   enriched in place, permanently baking the stale counts into the fallback
   cache.
3. Enrichment replaced `n_decoded` whenever the log value was larger — always
   true for stale data.

Now:

- Log-derived entries are stamped with the log file's **mtime** (clamped to
  `now` if the mtime is in the future), not the read time. A frozen log
  self-expires after `SLOT_PROGRESS_MAX_AGE_SECONDS` (60 s) and leaves no
  progress data behind.
- `_slot_progress_is_fresh()` is the single freshness gate used by the prune,
  enrichment, and processing-slot assignment. A stale entry is rejected even
  if injected directly (AC3).
- `_resolve_slot_details_for_enrichment()` stores a pristine copy of the raw
  `/slots` values in `_last_slot_details_cache` and returns a **detached
  copy** for enrichment, so log-derived fields can never poison the fallback
  cache. Both the periodic broadcast loop and the SSE `status_events()` path
  use it.
- A status response served from the cache (`slots_detail_stale: true`) therefore
  reports only genuine `/slots` values — never a log-derived `n_decoded`
  greater than the live value (AC5).
- With a fresh log the override still works exactly as before (AC4), so the
  original unresponsive-`/slots` use case is preserved.

## Why

herdr's downtime worker (ContextHub `packages/herdr/src/downtime-worker.ts`)
needs to dispatch into PARTIAL-idle states (N of M slots free) while
guaranteeing the SAME slots stay free for the full idle threshold. The
counts-only endpoint could not provide per-slot identity, so `evaluateIdle`
deliberately degraded any `0 < N < total` to "ALL slots free". The `slots`
array delivers the missing per-slot identity.

## Live verification (2026-08-14)

The new code was run live (proxy on :8000 from the implementation worktree,
llama-server :8080 router-mode with Qwen3 loaded, 2 active slots) and
herdr's real consumer code
(`parseLlamaStatus` / `isIdleStatus` / `evaluateIdle` from ContextHub
`packages/herdr/src/downtime-worker.ts`, run via tsx) was exercised against
the live endpoint. Results:

| Check | Result |
|-------|--------|
| `parseLlamaStatus` accepted the new payload on all 4 polls | PASS |
| `isIdleStatus(s, 0)` / `evaluateIdle(s, 1)` ran on parsed live status | PASS (idle=false while a slot processed; idle=true when both free) |
| Free slot_ids across 4 polls (15 s window) | `[[1],[1],[0,1],[0,1]]` |
| Same-slot intersection (SAME slots free every poll) | `[1]` — slot 1 stayed free the whole window while slot 0 processed |
| Every slot dict compact `{slot_id, is_processing, n_decoded}` | PASS |

The intersection result is the key AC6 demonstration: during polls 1–2 the
counts-only payload reported `available_slots=1/2` but could not say WHICH
slot was free; the `slots` array shows it was slot 1, and that the same
slot remained free for the full window — exactly what herdr's same-slot
idle tracking (WL-0MSG7P9N8009PCKG) needs.

Repeatable harness: `RUN_LIVE_SLOTS_VERIFY=1 pytest tests/test_slots_live_verify.py -v`
(guarded live test, skipped by default).

Note: herdr's shipped `evaluateIdle` still applies its documented Q7
degradation (`N < total` ⇒ require ALL slots free) until the ContextHub
consumer item WL-0MSG7P9N8009PCKG lands; this item delivers the
proxy-side enabler the consumer will build on.

---

# Truthful local capacity: slot phase + prefill ETA (LP-0MVGDUVGE0024YAI)

`GET /llama/local/status` now publishes enough per-slot detail for a
dispatcher to tell a slot that is **actually working** from one that is merely
**reserved but idle**, and to price the wait before it launches a session. The
change is additive and versioned (`status_schema_version: 3`); a client that
ignores the new fields behaves exactly as before (contract test:
`test_new_capacity_fields_are_additive_and_versioned`). v3
(LP-0MVKSXR4P001V0CM) adds stale-detail reconciliation of `capacity_hint` and
truthful in-flight accounting. v4 (LP-0MVRMI5HK00558TB) adds the abandoned-work
annotation, the `abandoned_busy` hint value and the top-level
`local_abandoned_slots` count; v4 additionally carries the `abandoned_scope`
discriminator and can annotate a draining slot from an **endpoint-wide**
registry entry when the release could not resolve a slot identity
(LP-0MVUVHB1V006HA5I / LP-0MVUVHAQP001IRKK). That is an additive widening of
*which* abandonments are annotatable — no field is removed or reinterpreted, so
the abandonment change kept `status_schema_version` at `4`. v5
(`LP-0MVWFKIKJ005XHAY`) added the read-only `local_route_available` /
`local_route_reason` / `local_route_cooldown_remaining_s` fields (see
[routing.md](routing.md#the-published-route-fields-status_schema_version-5)),
v6 added the enumerated `slots_stale_reason`, v7 derived `available_slots` from
`slots[]` plus `availability_unknown`, v8
([`slots_stale` measures snapshot age](#slots_stale-measures-snapshot-age-lp-0mvvxgm54009toxd))
redefined `slots_stale` as age-derived, and v9 (LP-0MW3ED6K5000RT5R) added the
per-field authority map (`slots_field_sources`), the engine capability flag
(`slots_metrics_available`) and the ETA freshness markers (`prefill_eta_stale`
/ `prefill_eta_age_seconds` / `queue_eta_stale` / `queue_eta_age_seconds`).
No field described below is removed or renamed by those bumps.

## Payload (new fields)

```json
{
  "status_schema_version": 9,
  "total_slots": 2,
  "available_slots": 0,
  "contention_queue_depth": 3,          // existing, elsewhere in the payload
  "capacity_hint": "prefill_bound",
  "local_abandoned_slots": 0,
  "prefill_budget_seconds": 120.0,
  "queue_eta_seconds": 240.0,
  "queue_eta_stale": true,
  "queue_eta_age_seconds": 1.8,
  "slots_stale": false,
  "slots_stale_reason": null,
  "slots_snapshot_age_seconds": 0.42,
  "slots_snapshot_source": "snapshot",
  "slots_field_sources": {
    "total_slots": {"source": "props", "age_seconds": 0.11},
    "available_slots": {"source": "snapshot", "age_seconds": 0.42},
    "slots": {"source": "snapshot", "age_seconds": 0.42}
  },
  "slots_metrics_available": false,
  "slots_detail_stale": false,
  "slot_counts_stale": false,
  "local_in_flight_requests": 1,
  "slots": [
    {"slot_id": 0, "is_processing": true, "n_decoded": 0,
     "context_tokens": 102345, "owner_session_id": "…",
     "lease_state": "generating", "phase": "prefill",
     "prefill_eta_seconds": 187.0, "abandoned": false,
     "abandonment_reason": null, "abandoned_session_id": null,
     "abandoned_at_seconds_ago": null, "abandoned_scope": null},
    {"slot_id": 1, "is_processing": true, "n_decoded": 41,
     "context_tokens": 4096, "owner_session_id": null,
     "lease_state": "generating", "phase": "decode",
     "prefill_eta_seconds": null, "abandoned": true,
     "abandonment_reason": "measured_cache_deficit",
     "abandoned_session_id": "herdr-…", "abandoned_at_seconds_ago": 12.4,
     "abandoned_scope": "endpoint"}
  ]
}
```

Per-slot fields (all additive):

| Field | Type | Meaning |
|---|---|---|
| `owner_session_id` | `str \| null` | Session holding a live dispatch lease on the slot (active, or post-stream cooldown). `null` when unowned. |
| `lease_state` | `"generating" \| "idle_leased" \| "free"` | `generating` whenever `is_processing` is true (never `free` while a prefill or decode is in flight); `idle_leased` when not processing but a live lease still reserves it; `free` otherwise. |
| `phase` | `"prefill" \| "decode" \| null` | Inferred proxy-side (see below); `null` when the slot is not processing. |
| `context_tokens` | `int \| null` | Prompt progress (`max(n_past, n_prompt_tokens_processed)`) when the llama.cpp build reports it, else `null`. |
| `prefill_eta_seconds` | `float \| null` | Shared calibrated prefill cost of the slot's loaded context, only for a slot in `prefill`; `null` otherwise or when not computable. It is a **cache-cold** estimate (`cached_ratio = 0.0`), labelled by `prefill_eta_kind` / `prefill_eta_assumed_cached_ratio` (LP-0MVSD5RJW008F1IB). |
| `prefill_eta_kind` | `"reference_cold_bound"` | Discriminator: the ETA is a cache-cold bound, not a per-request estimate. |
| `prefill_eta_assumed_cached_ratio` | `0.0` | The cache state the ETA assumes: nothing served from the prompt cache. |
| `abandoned` | `bool` | `true` when the proxy gave up on the dispatch occupying this slot (see [Abandoned work](#abandoned-work-lp-0mvr5hk00558tb-ac1)) and llama-server has not released it yet — matched either by this slot's own registry entry or, for a draining ghost with no live owner, by an endpoint-wide entry. Always present. |
| `abandonment_reason` | `str \| null` | Which abandonment gave the slot up: `prefill_deadline`, `session_evicted`, `no_progress_watchdog`, `client_disconnect` (also `orphan_cleanup` / `measured_cache_deficit` from the sweep and the early abort). `null` when `abandoned` is `false`. |
| `abandoned_session_id` | `str \| null` | The session that was abandoned (the slot's own identity is already `slot_id`). `null` when `abandoned` is `false`. |
| `abandoned_at_seconds_ago` | `float \| null` | Age of the abandonment, so a consumer can reason about how long a ghost may persist (the registry TTL is 900 s). |
| `abandoned_scope` | `"slot" \| "endpoint" \| null` | Which registry entry produced the annotation: `"slot"` when the slot's own recorded identity matched, `"endpoint"` when an endpoint-wide entry (an abandonment recorded without a resolvable slot id, or one whose recorded id no longer matched the draining slot) was applied behind the no-live-owner guard, `null` when the slot is not abandoned (LP-0MVUVHB1V006HA5I). |

Top-level fields: `capacity_hint`, `prefill_budget_seconds`,
`local_abandoned_slots` (count of `abandoned: true` slots — including slots
annotated from an endpoint-wide entry, so an abandonment that could not name a
slot is still counted and reported rather than dropped),
`status_schema_version` (plus the existing `prefill_eta_seconds` /
`queue_eta_seconds`).

## `lease_state` (AC2)

- `generating` — `is_processing` is true. Takes precedence, so a working slot is
  **never** reported `free`.
- `idle_leased` — not processing, but the slot's session still holds a live
  dispatch lease (active, or inactive inside its post-stream cooldown window,
  `expires_at` in the future). This is the reserved-but-idle case behind 2,633
  of 2,641 `local_dispatch_denied` events while local decoded only 29.3 % of
  wall clock.
- `free` — not processing and no live lease. An **expired** inactive lease
  does not keep a slot `idle_leased`.

Source: `_build_status_slot_owners()` joins the slot registry
(`proxy.session._slot_owners`, `(endpoint, slot_id) → session`) to the
per-session dispatch records (`srv.local_dispatch_records`), normalising keys
through `_dispatch_key_session_id()`.

## `phase` inference (AC5)

llama-server exposes no phase field, so it is derived proxy-side from
`/slots` signals (`infer_slot_phase()`):

- not processing → `null`;
- processing and `next_token.n_decoded` is `None` or `0` → `prefill` (prompt
  progress, when present, corroborates — including the transition where
  `n_past` advances while `n_decoded` stays at zero);
- processing and `n_decoded > 0` → `decode`.

The rule is deliberately conservative for very short prefills: a processing
slot with no decode signal is reported `prefill`, never guessed as `decode`.

## ETA fields (AC3) — one source of truth

Every ETA comes from the shared calibration / admission guard in
`proxy/proxy/prefill_eta.py`; there is no second estimator.

- per-slot `prefill_eta_seconds` — `prefill_eta.per_slot_prefill_eta_seconds()`,
  a thin wrapper over `estimate_prefill_seconds()` (cache-cold, the conservative
  case used by the published reference estimate). `null` when the slot is not
  in `prefill`, or when `context_tokens` is unknown (modern llama.cpp builds
  dropped `n_past`/`n_prompt_tokens_processed`) — never a misleading `0`.
- `queue_eta_seconds` / `prefill_eta_seconds` (top level) — unchanged, from
  `prefill_eta.status_estimate()`.
- `prefill_budget_seconds` / `prefill_queue_wait_budget_seconds` — the
  admission guard's **queue-wait budget** (`prefill_eta.wait_budget_seconds()`,
  i.e. the contention-queue max wait) that a default-priority caller is paced
  against; `null` when no budget is resolvable. `budget_priority` names that
  priority (`default`).
- `prefill_admission_budget_seconds` — the guard's **admission bound**, the
  projected wait at/above which it refuses (`local_prefill_deadline_seconds`,
  read through `prefill_eta.admission_budget_seconds()`); `null` when
  unresolvable. Distinct from the queue-wait budget above — see
  [Dispatch pacing vs admission](../docs/llama-router.md#dispatch-pacing-vs-admission-two-published-budgets-lp-0mxah59sm005a8ll).

## `capacity_hint` decision table (AC4)

Evaluated **in order** (`compute_capacity_hint()`):

0. `abandoned_busy` — no slot is free and **nothing** generating is live
   (proxy-owned) work, i.e. every working slot belongs to a dispatch the proxy
   abandoned (LP-0MVRMI5HK00558TB AC1). Busy, but not ours.
1. `idle` — at least one slot is `free` **or** every occupied slot is
   `idle_leased` (nothing is actually generating).
2. `prefill_bound` — no slot is free and at least one occupied slot is in
   `prefill`.
3. `saturated` — no slot is free and every occupied slot is in `decode`.

Two documented extensions: an empty `slots` array (server down / no model / no
cached detail) is `idle` (fail-open — never claim saturation without evidence),
and a pool with no free slot, no prefill and mixed `decode` / `idle_leased`
occupancy is `saturated` (genuine decode work, nothing available to a newcomer).

Rule 0 is conservative in one direction only: it fires **only** when no
generating slot is live, so live work alongside an abandoned slot keeps the
previous verdict. An abandonment never discounts real work, and slots without
the `abandoned` annotation behave exactly as before.

## Abandoned work (LP-0MVRMI5HK00558TB AC1)

An *abandoned* dispatch is one the proxy stopped waiting for while
llama-server still had it — the prefill deadline expired, the session was
evicted, the no-progress watchdog fired, or the client disappeared. Before this
fix the proxy only closed the *downstream* connection, which llama-server acts
on at its next write, so the abandoned prefill ran to completion and a later
fresh `/slots` poll reported the slot as `is_processing` with
`local_in_flight_requests=0` — counted as `saturated`, i.e. live work nobody
was waiting for. Measured 2026-10-24 20:00 → 2026-10-25 07:00: 332
abandonments left **247** such polls (2.12 %).

Two mechanisms now apply, per reason (details and the log lines are in
[routing.md](routing.md#abandoned-local-dispatches-lp-0mvr5hk00558tb-ac1)):

1. **Cancel the upstream task** wherever a handle exists (the deadline and
   session-eviction paths now close the captured upstream stream, as the
   watchdog and client-disconnect paths already did). llama-server aborts at
   its next socket write, and `return_progress` guarantees writes during
   prefill, so the ghost window is short rather than the whole prefill.
2. **Annotate what remains.** The abandoned slot identity (endpoint, slot,
   session, reason, timestamp) is recorded in-process with a 900 s TTL, and the
   status payload publishes it. An abandonment that cannot name a slot is
   recorded as an endpoint-wide entry instead of being dropped (see below). A
   slot the backend has not released yet is then
   *busy, not ours*: `capacity_hint` is `abandoned_busy` — **never**
   `saturated` (that must keep meaning live, proxy-owned decode work) and
   **never** `idle` (a busy-but-abandoned pool folded into `idle` would admit a
   newcomer behind the ghost and make the tail worse).

The annotation is explicit and attributable (slot identity + reason + session),
never a blanket discount of llama-server processing: a fresh snapshot whose
slots are genuinely live still reports `saturated`.

### Registry entries: slot-scoped and endpoint-wide

The registry (`_abandoned_slots` in `proxy/proxy/router_helpers.py`) is
in-process and keyed `(endpoint, key)` — it resets with the routing state it
describes. An abandonment is recorded as **one of two scopes**:

| `scope` | Key | Recorded when | Matched to |
|---|---|---|---|
| `slot` | the slot id | the release resolved a real slot identity | that slot only (exact endpoint first, then the legacy/default label, then any endpoint carrying that id) |
| `endpoint` | `ABANDONED_SLOT_ENDPOINT_WIDE` (`-1`) | the release could **not** resolve a slot identity, **or** the resolved id did not match the slot the backend reported for the session | any *processing* slot on the endpoint that no lease and no live dispatch record owns |

The sentinel is a negative `int` on purpose: llama-server slot ids are always
non-negative, so an endpoint-wide entry can never collide with a real slot, and
keeping it an `int` preserves the registry's `tuple[str, int]` key contract.
There is at most **one** endpoint-wide entry per endpoint, so the registry can
never hold more entries than the pool size plus one — re-abandoning refreshes
the entry instead of adding another.

Identity is resolved **before** the assignment is freed, in precedence order
(explicit slot id → the dispatch record's `slot_id` pinned at admission → the
live session assignment), and the provenance is logged as
`slot_source=explicit|assignment|endpoint_wide` on every
`abandoned_slot_recorded` line. The resolved id is re-verified against the slot
llama-server reports for that session; a mismatch logs
`abandoned_slot_mismatch recorded_slot=… observed_slot=…` and records the
endpoint-wide entry **in addition to** the exact one, so the "attributable but
unmatched" shape is diagnosable from production logs instead of silent
(LP-0MVUVHAQP001IRKK).

The status builder matches in order
(`annotate_slots_for_status`, `proxy/proxy/observability.py`):

1. the slot's own registry entry → `abandoned_scope="slot"`;
2. the endpoint-wide entry, applied **only** to a slot with
   `is_processing: true` and `owner_session_id: null` — i.e. no dispatch lease
   **and** no live dispatch record → `abandoned_scope="endpoint"`;
3. otherwise no annotation (`abandoned_scope: null`).

Step 2's guard is the whole safety argument: an endpoint-wide entry names no
slot, so it may only describe a *draining ghost*. A slot a live dispatch record
still owns keeps reporting `saturated`, which is why the truthful-status
contract of LP-0MVKSXR4P001V0CM is not weakened. The annotation is read-only
status decoration: it never frees or acquires capacity, never decrements a
counter and never creates a lease.

### Clearing, TTL and freshness

An entry is dropped when the backend **disproves** it, and only on fresh
evidence: a fresh (`slots_detail_stale=false`) snapshot that reports a slot
`is_processing: false` clears that slot's entries, and a fresh snapshot with
**nothing** processing clears the endpoint-wide entry. A *stale* snapshot is a
fossil of a past request and clears nothing, and a snapshot that reports no
slots at all (no model, server down) annotates and clears nothing — omitting a
slot id is not evidence about that slot. Clearing is registry hygiene only:
no lease is released and no capacity counter moves.

The 900 s TTL (`DEFAULT_ABANDONED_SLOT_TTL_SECONDS`) is the backstop that keeps
the annotation bounded even if the backend never reports the slot free: it is
comfortably longer than the 90 s prefill deadline and the 180 s no-progress
watchdog, so an entry outlives the window in which its ghost can still be seen
processing, and it is lazily pruned on read (no timer task). Re-recording the
same slot or endpoint refreshes the window, so a slot abandoned twice does not
expire from the first event.

### Why a draining-only pool never reads `saturated`

`compute_capacity_hint()` rule 0 returns `abandoned_busy` when no slot is free
and **no generating slot is live**. With every abandonment now attributable —
by slot id, by a re-verified id, or endpoint-wide behind the no-live-owner
guard — a pool whose only work is draining can no longer present a single live
generating slot, so it reads `abandoned_busy`, never `saturated` and never
`idle`.

### Attribution in the measurement tool

`scripts/capacity_signal_verification.py` counts a lease release as an
abandonment event only for its `_ABANDON_REASONS` set. The set was widened to
include `measured_cache_deficit` (imported from `proxy.measured_cache_abort`,
so the two cannot drift): that release gives up on a dispatch while
llama-server keeps working on it, exactly like the deadline, watchdog and
eviction reasons, and leaving it out is what made 5 of the 12 residual polls
below unattributable (LP-0MVUVHBD40067FE3).

**Baseline effect.** The published historical counts — 247 polls / 2.12 % (pre-
fix baseline) and 12 polls / 0.11 % (post-fix residual) — were computed with
the narrower four-reason set. A widened tally is therefore not directly
comparable with them; every report the tool emits states this discontinuity
explicitly rather than silently re-basing the numbers.

The table is authoritative only while the served `/slots` detail is **fresh**.
When `slots_detail_stale` is true, the cached `is_processing`/`phase` describe
*past* work, so the hint is reconciled with live proxy state
(`downgrade_stale_capacity_hint`, LP-0MVKSXR4P001V0CM AC3):

1. **No live in-flight local request** (`local_in_flight_requests == 0`,
   derived from active dispatch records — a retained lease or a leaked
   counter is *not* work) → `idle`, and `available_slots` is reconciled
   upward to the pool size (fail-open, matching the no-model-loaded branch).
2. **In-flight work with fresh decode evidence** (proxy forwarded a chunk
   within `STALE_DECODE_EVIDENCE_MAX_IDLE_SECONDS`) → stays `saturated`.
3. **Any other in-flight work** → `prefill_bound` — never `saturated` on
   stale data.

This is the gate that starved herdr's downtime worker on 2026-10-22: a cached
busy snapshot served for hours while the GPU was idle, and the leaked
`local_active_queries` counter kept `local_active_query` true. Both are now
truthful.

## `slots_stale` measures snapshot age (LP-0MVVXGM54009TOXD)

`slots_stale` **changed meaning** in `status_schema_version: 8`. It used to be
the union "counts **or** per-slot detail came from the last-known cache". Once
the status path serves a warm shared `/slots` snapshot by design
(LP-0MVVXGLTM008ROJ9) that condition is true for almost every poll, so it
measured the read path rather than freshness. The published definition is now:

> `slots_stale` is `true` **iff** the age of the snapshot the poll was served
> from (`slots_snapshot_age_seconds`) exceeds the delivered ceiling
> `slots_max_snapshot_age_seconds` (`local_slots_max_snapshot_age_seconds` /
> `LOCAL_SLOTS_MAX_SNAPSHOT_AGE_SECONDS`), and `true` whenever the poll cannot
> date a snapshot at all (nothing served, or a failed read that served no
> cache). `age == ceiling` is still fresh; the age is stamped from the fetch
> that produced the served payload on a monotonic clock and is never reset by
> serving the cache again.

Read it as an **unusably-old-or-undatable bound, never as a freshness claim**:
the operator-facing statement of the same contract — the staleness vocabulary,
the `slots_stale_reason` table, the ceiling and the fail-closed rules — is
[`docs/local-slots-observability.md`](../../docs/local-slots-observability.md);
this page carries the measurement and derivation detail. Freshness is the
snapshot-age distribution in
[Measured outcome](#measured-outcome--post-fix-24-h-window-lp-0mwlz68sf0052e7z),
not this flag.

Consequences a consumer must know:

- **No new knob, no renamed field.** The ceiling is the one delivered by
  LP-0MW1VVKPF001ZAV5; `slots_snapshot_age_seconds`, `slots_snapshot_source`,
  `slot_counts_stale` and `slots_detail_stale` keep their names and meanings.
- **`slots_stale_reason` never contradicts the flag.** The enumerated reason
  (LP-0MW1VVIPG008896N) is `null` whenever `slots_stale` is `false` — a fresh
  snapshot inside the ceiling publishes `slots_stale: false` **and**
  `slots_stale_reason: null` even when a phase served a cache entry. The
  vocabulary and precedence are unchanged (`snapshot_too_old` dominates), and
  the forced `true` for `router_model_missing` is retained: the proxy holds no
  live evidence at all in that state.
- **A cache-served phase is not staleness.** Use `slot_counts_stale` /
  `slots_detail_stale` to see *which* phase fell back to the last-known cache.
  `capacity_hint` reconciliation still keys on `slots_detail_stale` only
  (LP-0MVKSXR4P001V0CM), so the hint can never claim `saturated` from stale
  detail while `local_in_flight_requests == 0`.
- **A definitive "model not loaded" answer is fresh.** llama-server's HTTP
  400/404 (or a resolver skip) is a live answer, not a missing snapshot: the
  payload reports the configured pool and does not set `slots_stale`.
- **Rates before and after the change are not comparable.** The field name is
  unchanged but its meaning tightened, so judge any `slots_stale` target on
  post-change windows only. `scripts/capacity_signal_verification.py`
  re-derives the flag from the published age/ceiling pair when a line carries
  them and falls back to the line's own flag for pre-F1 windows, so historical
  windows stay readable; its `slots_stale_derivation` block reports which
  definition produced each verdict and how many polls disagree.

Pinned by `test_slots_stale_follows_snapshot_age` (the `<`/`==`/`>`/missing
table), `TestSnapshotAgeIsMonotonic` (a frozen backend's age grows and crosses
the ceiling) and the `/health` mirror (`slots_surface_status` reports `unknown`,
never `stale`, when the backend is unreachable).

## Freshness honesty (AC7)

The per-source flags `slot_counts_stale` and `slots_detail_stale` disclose
which phase was served from the last-known cache; `slots_stale` is the
age-derived observable above. When the served slot detail is stale,
**both per-slot and top-level ETA fields are `null`** — a dispatcher never acts
on a stale wait estimate. `prefill_budget_seconds`,
`prefill_queue_wait_budget_seconds`, `prefill_admission_budget_seconds` and
`budget_priority` are configuration constants (not poll-derived) and stay
truthful.

### Counts-stale never asserts availability (LP-0MVXSX0TZ00798KA)

The two `/slots` reads degrade independently, so a poll can serve a
cache-served counts pair (`slot_counts_stale: true`) beside a *fresh* detail
snapshot (`slots_detail_stale: false`). The 2026-10-30 06:01:20 poll is the
canonical shape: `available_slots=1` from the cached counts while the fresh
detail showed both slots decoding and `capacity_hint=saturated`.

The rule is: a cache-served counts pair is **never** published as a positive
`available_slots`. The value is withheld as `0` with
`availability_unknown: true`; the fresh detail still drives `capacity_hint`
and the served `slots[]`, and `slot_counts_stale` / `slots_detail_stale`
disclose which half (or both) came from the cache. So the payload can never
pair a fossil `available_slots>0` with a fresh-detail `saturated` or
`abandoned_busy` hint.

Consumer contract rule: when `slot_counts_stale` is `true`, treat
`available_slots` as **unknown** (`0` is a withholding sentinel, not "no free
slot") and gate on `capacity_hint` + `slots[]` instead. Only when both
`slot_counts_stale` and `slots_detail_stale` are `false` may `available_slots`
be read as a live free-slot count. Pinned by
`test_counts_stale_with_fresh_detail_never_serves_cached_availability`.

## Truthful in-flight accounting (LP-0MVKSXR4P001V0CM AC1/AC2)

- `local_active_query` is driven by **active dispatch records**, not the
  `local_active_queries` counter: a retained post-stream lease (record
  `active: false`) or a leaked counter never reports local work in flight.
  Legacy proxies without the record registry keep the counter fallback.
- `local_in_flight_requests` publishes the active-record count itself.
- `local_prefills_in_flight` publishes only prefills backed by a live dispatch
  record (LP-0MVKUKFSO008GI6O AC3) — an orphaned marker is not published.
- The 10 s `_dispatch_cleanup_loop` now **clamps** `local_active_queries` to
  the active-record count instead of only resetting when no records are
  active, so a leak that coexists with real work cannot persist (AC2).

### Per-dispatch attribution (LP-0MVYZEYZY003IQAH)

`local_in_flight_requests`, `local_owner_session_id` and `local_active_query`
reflect the in-flight dispatch from **admission through first byte** — the whole
prefill — not only generation. A dispatch is live work while its record is
`active`; a `lease_renewed` retained lease (`active: false` with a future
`expires_at`) reserves the slot for the owning session (post-stream cooldown)
but is **not** live work and never counts toward these fields. The attribution
is sampled **after** the `/slots` query in the same poll, so fresh busy slot
detail can never be paired with an attribution snapshot taken before a
dispatch admitted during a multi-second poll (LP-0MVZ3V8UR003KCSZ).

A dispatch record is keyed `(endpoint, session_id)`, so back-to-back turns of
the same session share a key. Each acquisition stamps a per-dispatch token and a
teardown/release carrying a different token is a no-op, so a late turn-N
teardown cannot clear turn-N+1's live-work attribution
(LP-0MVZ3V8J1006YGFN). This closed the 2026-11-01/02 residual class in which a
prefilling slot read `saturated` with empty live-work fields. The cache-served
`available_slots` paired with a fresh `saturated` hint is a **separate** family
tracked by LP-0MVXSX0TZ00798KA and is not fixed here.

`saturated_without_live_work_attribution.csv` carries the live-work evidence
columns `local_in_flight_requests`, `local_active_query`,
`local_owner_session_id`, `slots_stale` and `slot_counts_stale` after its
original seven, so a residual poll is re-checkable from the artifact alone
(LP-0MVZ3V96D007A825). The columns are empty when the poll's schema does not
carry the field — never fabricated.

## Consumer contract — herdr `downtime-worker.ts` (AC6)

The consumer change lives in ContextHub
`packages/herdr/src/downtime-worker.ts` and is a separate ContextHub work item
(referenced from this item's description); this document defines the contract it
gates on. Its `parseLlamaStatus` / `LlamaSlot` parser notes already accept an
optional per-slot `owner_session_id`; extend them to also read:

- `slots[].lease_state` — prefer this over "non-empty `owner_session_id` ⇒
  busy". A slot is genuinely busy only when `lease_state === "generating"`;
  `idle_leased` is reserved-but-idle (the false-busy case); `free` is available.
- `slots[].phase` and `slots[].prefill_eta_seconds` — price the wait for a
  prefilling slot instead of treating all busy time as equal (prefill dominates
  hold time: p50 61.8 s, p90 269.8 s).
- `capacity_hint` — a one-field summary: `idle` (safe to dispatch),
  `prefill_bound` (a prefill is in flight), `saturated` (all occupied slots are
  decoding), `abandoned_busy` (the pool is occupied only by work the proxy has
  abandoned — busy, not ours).
- `slots[].abandoned` / `abandonment_reason` / `abandoned_session_id` and the
  top-level `local_abandoned_slots` (LP-0MVRMI5HK00558TB) — for reporting and
  for distinguishing a ghost from live work without re-deriving it.
  `slots[].abandoned_scope` (`"slot"` | `"endpoint"` | `null`) says whether the
  slot's own identity matched or the annotation came from the endpoint-wide
  entry, i.e. whether the ghost's identity could be resolved at release time
  (LP-0MVUVHB1V006HA5I).
- `prefill_budget_seconds` — the queue-wait budget the guard paces a
  default-priority caller against (alias `prefill_queue_wait_budget_seconds`),
  with `prefill_admission_budget_seconds` publishing the number it actually
  refuses at/above. Use the admission bound for "will it be admitted?"; use
  the queue-wait budget only for "should I defer?".

**Unknown hint values must be treated as busy.** The hint set is additive
(`abandoned_busy` was added in `status_schema_version` 4 and more may follow),
so a consumer must never assume the three values it knows are exhaustive: an
unrecognised value means *do not dispatch* — the conservative direction. Because
the herdr `downtime-worker.ts` contract admits **only** on `idle`, a new
non-`idle` value is already conservative for it, so **no ContextHub change is
required** for `abandoned_busy` (only the optional reporting reads above, if
wanted). The alternative — folding abandoned work into `idle` — was rejected:
it would admit a dispatch behind a ghost and lengthen the tail.

All of these are optional: the existing `is_processing` / `n_decoded` /
`available_slots` reads keep working unchanged (AC1).

`available_slots` and `capacity_hint` answer different questions and their pair
can read `available_slots: 1` with `capacity_hint: saturated`. `available_slots`
counts the slots llama-server reports as **not processing**; the hint classifies
**admission capacity**, and a slot held by a post-stream lease is
`idle_leased` — not capacity for a newcomer — while another slot decodes (626 of
the 1,283 `saturated` polls in a direct scan of that window's status log; the
tool's own filtered count is 1,307). That pair is only possible while both
reads are fresh: a cache-served counts pair withholds `available_slots` to `0`
(see [Counts-stale never asserts availability](#counts-stale-never-asserts-availability-lp-0mvxsx0tz00798ka)).
A dispatcher that needs
the engine verdict reads `capacity_hint` (keyed on `lease_state`), not the raw
slot count; `slot_counts_stale` additionally flags a count served from the
last-known cache
([triage of the residual](#the-12-poll-residual-2026-10-29-night-lp-0mvt2kw5a008x037)).

## Post-fix measurement (2026-10-24 20:00 → 2026-10-25 07:00, Europe/Dublin)

What the reconciliation above actually did on the first post-fix night
(LP-0MVLNBCTN0084MT0, reported by LP-0MVOG7IX6006MZ23). The measured window is
~12 real hours, not 11: Irish summer time ended at 02:00 on 2026-10-25, so the
local label `01:00–01:59` occurs twice inside it. The deployed code was
`56a3a28a`/`2d2b6b51` (live from 2026-10-24 10:35); the child-port resolver
(`f58e8964`, 2026-10-26 12:51 UTC) post-dates the window, so **every** `/slots`
poll measured here traversed the llama-server router.

| Metric | Measured | Target |
|---|---|---|
| Status polls | 11,654 | — |
| `slots_stale=true` | 9,278 (79.61 %) | < 5 % → **missed**, see (3) |
| `capacity_hint` `idle` / `prefill_bound` / `saturated` | 4,577 (39.27 %) / 6,024 (51.69 %) / 1,053 (9.04 %) | — |
| `saturated` with no live local work | 247 (2.12 %) | 0 → **missed**, all attributed — see (2) |
| `saturated` with `available_slots=0` | 890 (7.64 %) | 82.3 % pre-fix control |
| `slots_detail_stale=true` | 9,012 of the 9,278 stale polls | — |
| `proxy_restart` events in window | 0 | — |

What the numbers say about this contract:

1. **Stale detail never produced a false `saturated`.** Of the 9,012
   detail-stale polls, the 2,927 with no live local work were all reconciled to
   `idle` (rule 2 of `downgrade_stale_capacity_hint`) and the rest read
   `prefill_bound` (6,024) or `saturated` with live work (61). Zero polls
   claimed saturation from a cached busy snapshot — the false-signal class that
   starved herdr's downtime worker on 2026-10-22 is measured at zero.
2. **The 247 `saturated`-without-live-work polls are fresh detail, not stale.**
   llama-server kept finishing dispatches the proxy had already abandoned: 332
   abandonments in the window (`prefill_deadline` 260, `session_evicted` 60,
   `no_progress_watchdog` 11, `client_disconnect` 1). Every violating poll is
   attributed to an abandonment within the preceding 600 s
   (`prefill_deadline` 204, `session_evicted` 43, unattributed 0). That is a
   dispatch-lifecycle issue (deadline vs. upstream cancellation), not a
   capacity-signal one — the reconciliation rules do not apply to a genuine
   fresh snapshot.
3. **`slots_stale` was a polling-path metric, not a capacity-truthfulness
   metric.** Its age-derived redefinition came later (schema 8 — see
   [`slots_stale` measures snapshot age](#slots_stale-measures-snapshot-age-lp-0mvvxgm54009toxd)),
   and at the time of this window the rate tracked the `/slots` round-trip: the
   handler then budgeted 2.0 s for the counts query and `STATUS_QUERY_TIMEOUT`
   (1.0 s) for the detail query — the serialised counts/detail split that the
   delivered read path (see [Read path delivered](#read-path-delivered-lp-0mvvxgltm008roj9))
   replaces with one shared, at-most-one-request fetch — while router-serialised
   polls took p50 3,029 ms (detail-cache-served) against 3 ms for a fresh poll.
   The per-hour rate followed GPU load (44.3 % at 03:00, 96.0 % at 02:00), which
   a truthfulness defect would not. The < 5 % target can only be judged on a
   build that contains `f58e8964`; measured here it stays at the pre-fix level
   (79.5 %) by construction.

Re-derivation (LP-0MVOG6YRA000T9PK tool): the artifacts are in
`~/proxy-usage-reports/2026-10-24_post-fix-night-measurement/` — `REPORT.md`,
`measurement.json` / `measurement.txt`, one row per violating poll in
`saturated_without_live_work_attribution.csv`, plus the hourly, crosstab and
dispatch tables — and are regenerated with:

```bash
python3 scripts/capacity_signal_verification.py \
  --since '2026-10-24 20:00' --until '2026-10-25 07:00' \
  --window-closed --label post-fix-night --limit 250 \
  --write-artifacts ~/proxy-usage-reports/2026-10-24_post-fix-night-measurement
python3 ~/proxy-usage-reports/2026-10-24_post-fix-night-measurement/supplementary_derivations.py
```

**Cross-check against the nightly usage report.** The nightly report covering
this window is `~/proxy-usage-reports/2026-10-25_2/report.md` (generated
2026-10-25 05:00, window 2026-10-24 05:00 → 2026-10-25 05:00; the top-level
`report.md` is overwritten by each 05:00 run, so the per-run directory is the
durable surface). The two surfaces agree where they overlap:

- **Local attempts.** The tool's `local_dispatches` (lines carrying
  `dispatch_first_byte_ms=`, i.e. dispatches that reached a first byte) totals
  **206** over the nightly window and **145** over the 20:00–05:00 overlap —
  exactly the nightly report's `Local attempts` (local `Stream started`)
  totals, 206 and 145.
- **Restarts.** The nightly restart timeline ends at 2026-10-24 10:35:06
  (before the window starts); the tool reports no `proxy_restart` events
  inside it.
- **`Local dispatch` is a different metric, not a disagreement.** The nightly
  column counts every `[local] POST` attempt (1,427 over its window, 692 over
  the overlap), including attempts that never delivered a first byte, so it is
  ~4.8× the first-byte count on the overlap (692/145).
- The nightly analyzer publishes neither `slots_stale` nor `capacity_hint`, so
  those figures have no nightly counterpart to compare against. Adding them is
  a change under `.pi/skills/proxy-usage-analysis/` (agent infrastructure, out
  of scope here) and is recorded as a follow-up rather than made silently.

## Post-fix re-measurements (12 h and 24 h, LP-0MVLNBCTN0084MT0)

Two further windows were measured with the same tool to judge the `< 5 %`
`slots_stale` target on a build that contains the child-port resolver
(`f58e8964`, 2026-10-26 12:51 UTC) instead of the router-serialised polling path
measured above.

| Window (local) | Build | Polls | `slots_stale` | `saturated` w/o live work | herdr downtime dispatches |
|---|---|---|---|---|---|
| 2026-10-24 20:00 → 10-25 07:00 (night) | `56a3a28a`/`2d2b6b51` (router path) | 11,654 | 9,278 (79.61 %) | 247 (2.12 %) | 5 |
| 2026-10-28 09:30 → 21:30 (12 h) | + `f58e8964` | 10,817 | 5,832 (53.92 %) | 116 (1.07 %) | 21 (rolling log; durable 21) |
| 2026-10-29 01:00 → 10-30 01:00 (24 h) | + `f58e8964`, HEAD `b12a0299` | 26,019 | **7,698 (29.59 %)** | **70 (0.27 %)** | **81 (durable trail)** |

What the 24 h window says:

1. **`slots_stale` still misses the `< 5 %` target (29.59 %), but it is now a
   latency measurement rather than a router artefact.** 77 % of the residual
   stale polls were served from cache after a refresh lasting longer than the
   budget (`STATUS_QUERY_TIMEOUT` 1.0 s detail / 2.0 s counts): ≥ 5 s 2,063,
   2–5 s 3,888, 1–2 s 1,637, < 1 s 110. The source split is unchanged in
   character — detail cache 7,224, counts cache 474, unknown 0. Removing the
   router roughly halved the rate (79.61 % → 53.92 %) and the resolver build
   roughly halved it again (→ 29.59 %); the remainder belongs to the `/slots`
   read path under load and is carried forward as LP-0MVVCO1N7004TNGY.
2. **False saturation is now rare and still fully attributable.** 70 polls
   (0.27 % of polls, 2.13 % of `saturated` polls) reported `saturated` with no
   live local work, down from 247; 65 are attributed to an abandonment or
   restart within the preceding 600 s (`prefill_deadline` 27,
   `no_progress_watchdog` 20, `session_evicted` 18) and 5 remain unattributable
   from the proxy log. The cache-time reconciliation contract above is intact:
   no stale poll produced `saturated`.
3. **Dispatch recovery is met.** 81 durable herdr downtime dispatches in the
   24 h window (target ≥ 10; kinds `plan` 31, `audit` 18, `intake` 18,
   `implement` 13, `effort-and-risk` 1; 53 distinct items). The rolling
   `.worklog/downtime-dispatches.log` retains only the last 100 rows and does
   **not** cover a 24 h window — audit the durable comment trail instead.
4. **Two proxy restarts occurred inside the window** (2026-10-29 12:58:34 and
   14:09:25); coverage was still `covered` with no internal gaps. Neither
   restart changed the qualitative result.

Re-derivation: `~/proxy-usage-reports/2026-10-29_24h-remeasure/` (`SUMMARY.md`,
`measurement.json` / `measurement.txt`, `saturated_without_live_work_attribution.csv`,
`downtime-dispatches-durable.csv`, `provenance.json`, `run_remeasure.py`):

```bash
python3 scripts/capacity_signal_verification.py \
  --since '2026-10-29 01:00' --until '2026-10-30 01:00' --window-closed \
  --label 24h-remeasure --limit 250 --json \
  --write-artifacts ~/proxy-usage-reports/2026-10-29_24h-remeasure
# or: python3 ~/proxy-usage-reports/2026-10-29_24h-remeasure/run_remeasure.py
```

### Measurement disposition (LP-0MVLNBCTN0084MT0)

What each acceptance criterion of the measurement item stands on, so the
numbers above can be read against the item that produced them rather than in
isolation. The measurement, attribution and documentation deliverables are
delivered on `dev`; the `< 5 %` target itself is a `/slots` read-path target
that outlived the fixed evidence window and is owned by a follow-up item.

| AC | Disposition | Evidence |
|---|---|---|
| AC1 `slots_stale` < 5 % of polls, `saturated` only with live work | **Missed — accepted as a documented miss** (producer decision, 2026-10-30) | 24 h: 7,698 / 26,019 stale (29.59 %), 70 `saturated`-without-live-work polls. Night: 9,278 / 11,654 (79.61 %), 247. The residual is a `/slots` refresh-latency defect (77 % of residual stale polls refreshed in > 2 s against the 1.0 s detail / 2.0 s counts budgets) carried forward to **LP-0MVVCO1N7004TNGY**. |
| AC2 herdr downtime dispatches ≥ 10/night, same queue | **Met** | 81 durable `herdr-downtime` dispatches in the 24 h window against a target of 10, on the unchanged `own-backlog` queue — `downtime-dispatches-durable.csv`. |
| AC3 residual stale polls attributable in the nightly usage report | **Met in the measurement artifacts; nightly counterpart tracked separately** | 100 % of stale polls attributed by cache source (detail 7,224 / counts 474 / unknown 0) and 65 of 70 false-`saturated` polls attributed within a 600 s lookback, in `SUMMARY.md` and `saturated_without_live_work_attribution.csv`. The 05:00 nightly generator publishes no stale metric, so the nightly counterpart is owned by **LP-0MVRMHY0F007RWA0** (additive change under `.pi/skills/proxy-usage-analysis/**`, producer-authorised). |
| AC4 numbers reported on LP-0MVKSXR4P001V0CM | **Met** | Comment `LP-C0MVVCR6FO008R0DG` on the fix item, plus the same numbers on LP-0MVSTQT8V002SPRZ. |
| AC5 reproducible/validated | **Met** | `scripts/capacity_signal_verification.py` docstring derivation plus the commands above; the 24 h run reproduces every figure in the table. |
| AC6 documentation reflects the post-fix findings | **Met** | This section; `proxy/README.md`'s measured-effect note. The nightly-report omission is the LP-0MVRMHY0F007RWA0 gap recorded under AC3. |
| AC7 full suite green | **Met** | Changed-scope validation at `finish`, then the dev-push pre-push gate runs the full suite on the pushed commit. |

Trend across the three measured windows, same tool and semantics: 79.61 %
(router-serialised `/slots`, `56a3a28a`/`2d2b6b51`) → 53.92 % (+ child-port
resolver `f58e8964`) → 29.59 % (same build, 24 h cycle). False `saturated`
falls in step (2.12 % → 1.07 % → 0.27 % of polls), and no stale poll produced
`saturated` in any window, so the cache-time reconciliation contract above
still holds.

## The 12-poll residual (2026-10-29 night, LP-0MVT2KW5A008X037)

One further comparable night (2026-10-29 20:00 → 2026-10-30 07:00, the first
window entirely inside the post-deploy uptime) took the false-saturation
residual to **12 polls / 0.11 %** from the 247 / 2.12 % baseline — a 95.1 %
reduction and not quite zero. Artifacts:
`~/proxy-usage-reports/2026-10-29_night-post-deploy/` (`REPORT.md`,
`saturated_without_live_work_attribution.csv`). Every remaining violation has
**fresh** slot detail (`slots_detail_stale=false`), so none of them is a
cache-reconciliation miss; the same tool and window length were used for both
sides.

| Episode (local) | Polls | Attribution | Release → poll gap |
|---|---|---|---|
| 2026-10-30 06:57:36 | 3 (inside one second) | none — nearest release `measured_cache_deficit`, 31 s earlier | 31 s |
| 2026-10-30 06:01:20–21 | 2 | none | — |
| 2026-10-29 20:19:25 | 1 | `session_evicted` | 295 s |
| 2026-10-29 20:35:03 | 1 | `prefill_deadline` | 14 s |
| 2026-10-29 23:36:23 | 2 | `no_progress_watchdog` | 182 s |
| 2026-10-29 23:47:30–31 | 2 | `prefill_deadline` | 48 s |
| 2026-10-30 01:43:11 | 1 | `session_evicted` | 520 s |

That is 7 attributable and 5 unattributable polls, and they are **two shapes
of the same annotation gap**, not a liveness defect:

1. **Attributable but unmatched (7 polls).** An abandonment whose cancel
   succeeded left a slot still `is_processing` while the registry carried no
   entry the status builder could match — `local_abandoned_slots=0` on every
   one of them. The recorded identity (or its endpoint label) did not line up
   with the slot llama-server kept draining. Fixed by pinning the slot id at
   admission, re-verifying it against the slot the backend reports, and
   falling back to the endpoint-wide entry on a mismatch
   (`slot_source=` / `abandoned_slot_mismatch` now make the answer readable
   from the logs).
2. **Unattributable (5 polls).** A release with no slot identity at all —
   notably `measured_cache_deficit`, which used to pass neither a slot id nor
   an upstream stream — so no entry could name the slot. Fixed by (a) every
   release path recording either an exact identity or the endpoint-wide entry
   (an abandonment is never silently dropped) and (b) the measurement tool
   counting `measured_cache_deficit` as an abandonment reason.

Both shapes are what the endpoint-wide entry plus the no-live-owner guard
exist to close: the draining slot has no lease and no live dispatch record, so
it is annotated `abandoned_scope="endpoint"`, and a pool occupied only by such
ghosts reads `abandoned_busy` rather than `saturated`.

Two observations on the residual table were **not claimed as causes** and were
triaged by the follow-on item `LP-0MVUVHCAP004V0JI`; neither is fixed by this
change:

1. **`available_slots=1` alongside `saturated` (06:01:20 and 01:43:11).**
   Reproduced. It is not one defect: the two fields measure different things,
   and one of the two rows was counts-stale.
   - *01:43:11*: fresh counts **and** fresh detail, and the shape is common —
     626 of the 1,283 `saturated` polls in that window carried
     `available_slots>0`.
     The streaming dispatch finished at 01:43:10, its 30 s lease was renewed at
     01:43:10.6, so the backend-freed slot was `idle_leased` (reserved, not
     capacity for a newcomer) while the other slot was processing. On that
     (pre-fix) build the freed slot also kept its abandonment annotation — the
     pre-fix no-clear-on-free behaviour that clearing/TTL above now removes —
     so `local_abandoned_slots` was non-zero. With the shipped fix the
     unannotated processing slot is matched by the endpoint-wide entry and the
     poll reads `abandoned_busy`; the `available_slots`/`capacity_hint` pairing
     itself is documented behaviour and is pinned by
     `test_available_slots_free_while_hint_saturated_for_leased_slot`.
   - *06:01:20*: `slots_stale=true` with `slots_detail_stale=false`, i.e.
     `slot_counts_stale=true` — the counts were served from the last-known
     cache (89 of the 144 counts-stale polls that night reported
     `available_slots>0`, 54 of them `saturated`) while the hint came from fresh
     detail. At the time of that observation the handler reconciled
     `available_slots` only when *detail* was stale, never when *counts* were,
     so the pair could disagree. **Fixed since** by LP-0MVXSX0TZ00798KA: a
     counts-stale pair is withheld (`available_slots: 0` +
     `availability_unknown: true`) while the fresh detail keeps driving
     `capacity_hint` and `slots[]` — see
     [Counts-stale never asserts availability](#counts-stale-never-asserts-availability-lp-0mvxsx0tz00798ka)
     and its pinned test. Recorded as
     `discovered-from:LP-0MVUTYHG7001S6BM`.
2. **`latency_ms=3355` with `slots_detail_stale=false` (06:57:36).**
   **Not reproduced as a distinct defect.** `latency_ms` is the whole poll, not
   the `/slots` detail budget: the handler issued up to three sequential bounded
   queries (`query_llama_status` 1 s, counts 2 s, detail 1 s → 4 s envelope) at
   the time of the window, so 3,355 ms is inside that envelope. (Since
   LP-0MVVXGLTM008ROJ9 the counts and detail phases share one snapshot and one
   bounded fetch, so the `/slots` envelope is a single `STATUS_QUERY_TIMEOUT`
   budget; see [the shared-snapshot read path](#read-path-delivered-lp-0mvvxgltm008roj9).) That second also produced three concurrent
   polls (3,355 / 856 / 26 ms) — the leader fetched and the two followers reused
   the single-flight payload — and `slots_detail_stale=false` truthfully says the
   detail query returned 200 within its own budget.

The next measurement of this residual (a comparable night on the build that
contains the endpoint-wide annotation) is a separate operational run; the
history above is the baseline it is read against, with the widened
`_ABANDON_REASONS` set noted as a discontinuity.

## Residual attribution tiers and the stale-snapshot invariant (LP-0MVVXGMGB004DUGR)

The 24 h run of 2026-10-29 left 5 of its 70 residual polls unattributable. The
measurement tool now explains that class instead of leaving a bare empty
`cause`. Three tiers are joined per poll, in precedence order:

| Tier | Evidence | Reported as |
|---|---|---|
| primary | nearest preceding abandonment/restart within `--attribution-lookback-seconds` (600 s) — **unchanged** | `cause` / `confidence: primary` |
| corroborated | a local dispatch record's lifetime (`Stream started: provider=local` → the next `Stream finished`/`lease_released` for the session) inside, or within `--live-work-window-seconds` (10 s) of, the poll | `cause: live_work_attribution_lag` / `confidence: corroborated` |
| extended | nearest preceding abandonment/restart within `--attribution-extended-lookback-seconds` (3600 s) but outside the primary lookback | `extended_cause` / `extended_evidence_timestamp` / `extended_seconds_since_evidence`, `confidence: extended` |

`lease_renewed` is deliberately **not** evidence on its own: it is a retention
heartbeat that also fires for an idle retained lease, and a retained lease is
not work. Only the primary and corroborated tiers move `attributed_polls` /
`by_cause`, so a window measured before this change stays comparable with the
same window measured after it. Every per-poll row (and CSV column) now carries
`reason` and `confidence`; a poll no tier explains is reported `unexplained`,
with its timestamp in `unexplained_timestamps` and a stated verdict note —
never silently dropped.

**Fresh-window evidence** (`2026-11-16 15:21` → `2026-11-17 22:00`, covered, 
31,334 polls): 23 residual polls, **23 attributed / 0 unattributed / 0
unexplained** — 19 `session_evicted`, 2 `measured_cache_deficit`, 1
`proxy_restart`, 1 `live_work_attribution_lag`. The corroborated poll is the one
the primary tier could not explain: `2026-11-16 17:32:11`, 575 ms after its own
local dispatch's `Stream finished`, while llama-server still reported the slot
processing and `local_in_flight_requests` had already dropped to 0. Artifacts:
`~/proxy-usage-reports/2026-11-17_f5-residual-attribution/`.

The 2026-10-29 window itself cannot be re-attributed from the log: retention
now starts at `2026-11-10 00:00:23`, and the tool reports `outside_retention`
for that window. Its five previously-unattributable polls are classified from
the artifact columns instead: three (`01:47:19`, `18:41:05`, `18:44:22`) are
fresh-detail polls with no live work — the dispatch-lifetime class corroborated
live above — and two (`05:15:12`, latency 2.7 s / 2.3 s) carried
`available_slots=1` beside `saturated`, which is either the documented
leased-slot pairing or a counts-stale divergence; that artifact predates the
`slot_counts_stale` column, so the two cannot be told apart from it. The
per-poll table is in `~/proxy-usage-reports/2026-11-17_f5-residual-attribution/SUMMARY.md`.

The same harness also checks the stale-snapshot invariant from the log:
`stale_saturated_without_live_work` counts polls whose
`slots_snapshot_age_seconds` exceeds their own published
`slots_max_snapshot_age_seconds` (or whose snapshot cannot be dated) and that
still report `capacity_hint=saturated` with `local_in_flight_requests=0`. The
verdict fails on any such poll. Measured on the fresh window above: 31,334
judgeable polls, 0 over-age, 2 undatable, **0 violations**.


## Read-path cost attribution and the child-port probe (LP-0MVVXGI490089OX5)

Two tools together separate "the handler ran out of budget" from "the backend was slow". They are
deliberately different measurements, because the handler's per-phase timings are **clamped by the
handler's own budgets** and therefore cannot show how slow a `/slots` fetch actually was:

- `scripts/capacity_signal_verification.py` reports `per_phase_read_path` — p50/p90/p99 for
  `status_query_ms`, `slots_counts_ms` and `slots_detail_ms`, split stale vs fresh, with the
  per-poll upstream fan-out (`slots_upstream_calls`) and the served `slots_snapshot_source`.
- `scripts/probe_child_slots.py` times `GET /slots?model=…` **directly against the resolved
  llama-server child port** (never through the proxy), pairs every sample with the child's
  `is_processing` flags so "the GPU was busy" is recorded per sample, and reads the proxy's last
  `status_request` line before and after so the two costs are compared at the same moment.

```bash
# closed-window profile
python3 scripts/capacity_signal_verification.py \
  --since '2026-11-16 15:20:47' --until '2026-11-17 15:20:47' --window-closed \
  --label post-f1-24h --json --write-artifacts ~/proxy-usage-reports/post-f1-24h

# ≥ 10 timed child-port /slots calls while a slot is processing
python3 scripts/probe_child_slots.py --model Qwen3 --samples 12 --interval 0.15 --timeout 35 \
  --write-artifact ~/proxy-usage-reports/post-f1-24h/ac2-child-port-probe --json
```

### Measured — restart-free closed window, 2026-11-16 15:20:47 → 2026-11-17 15:20:47

29,053 status polls (coverage complete, no gaps); `slots_stale` 5,239 (**18.03 %** — the target is
< 5 %), all of them served from the last known snapshot (`slots_snapshot_source=snapshot`).

| phase | stale p50 / p90 / p99 (ms) | fresh p50 / p90 / p99 (ms) |
|---|---|---|
| `status_query_ms` | 4 / 6 / 21 | 4 / 6 / 29 |
| `slots_counts_ms` | **1647 / 4002 / 5388** | 0 / 1 / 2963 |
| `slots_detail_ms` | **1015 / 2029 / 3043** | 0 / 0 / 0 |

Per-poll fan-out: stale `0:992 · 1:2780 · **2:1467** (28 %)`; fresh `0:23067 · 1:747`.
Snapshot age of the served payload: p50 0.55 s, p90 14.5 s, p99 61.8 s, max 235.9 s; **17.80 %**
of polls were served a snapshot older than 2 s (4.44 % older than 30 s, 1.09 % older than 60 s,
0 % older than 300 s).

### Measured — live child-port probe, 2026-11-17 18:35:30 (12 samples, all while a slot processed)

`p50 17.8 ms`, **`p95 32 096 ms`**, min 13.4 ms, max 32 096 ms; **3 of 12 samples exceeded the
1 s `STATUS_QUERY_TIMEOUT`** (per-sample: 32 096 · 4 614 · 12 556 · 18.4 · 17.8 · 18.3 · 18.5 ·
17.3 · 14.4 · 14.4 · 13.4 · 14.4 ms). The proxy's own phases at that moment were
`status_query_ms=4`, `slots_counts_ms=1148`, `slots_detail_ms=1016`, `slots_upstream_calls=1` — the
handler clamped at its budgets while the single upstream fetch it was waiting on took tens of
seconds.

### Conclusion

The dominant contributor to > 2 s refreshes was the **child `/slots` handler blocking behind
llama-server's generation loop**: while a prompt is being prefilled the endpoint returns in seconds
to tens of seconds (idle/decode cost is 1–18 ms). Proxy-side serialisation was an **amplifier, not
the cause**: at the time of this profile the handler issued counts and detail as two sequential
bounded queries, so 28 % of stale polls paid that blocking cost twice and the 2 s + 1 s budgets
guaranteed the poll was reported stale long before the backend answered. Neither shape is current:
the delivered read path below coalesces both phases onto **one** bounded fetch (per-poll fan-out is
0 or 1 by construction and the detail phase costs ~0 ms).

### Read path delivered (LP-0MVVXGLTM008ROJ9)

The status poll now serves **one shared snapshot** per request:

- `_query_slots()` and `_query_slots_detail()` are grouped by
  `observability.slots_read_scope()`; the first read fetches (at most one
  bounded upstream request), and both the counts pair and the per-slot detail
  are derived from that one payload by `derive_slots_from_payload()`. The
  summary therefore cannot contradict its own `slots[]` — including the
  previously inconsistent default for a slot that omits `is_processing`.
- A snapshot within the coalescer's freshness window
  (`SLOTS_POLL_TTL_SECONDS`, default 1 s) is reused with **zero** upstream
  calls; otherwise the poll joins the URL's one shared fetch task.
- The fetch is bounded by `STATUS_QUERY_TIMEOUT`. If it outlives the poll's
  budget the poll degrades to the last-known snapshot and the fetch **keeps
  running**, landing in the coalesced cache for later polls — a slow backend no
  longer extends the poll, and concurrent polls never promote a second fetch.
- The per-phase fields keep their names and meanings: `slots_counts_ms` now
  carries the shared fetch, `slots_detail_ms` is the shared-snapshot read
  (≈0), and `slots_upstream_calls` is 0 or 1 by construction.

To re-measure the backend cost after this change, run
`scripts/probe_child_slots.py` while a slot is processing and compare it with
the same-moment `slots_counts_ms` / `slots_detail_ms` (the probe bypasses the
proxy; the handler's phases are clamped by their budgets).

Consequences recorded for the follow-up items (LP-0MVVXGLTM008ROJ9, LP-0MVVXGM54009TOXD): serving
one shared snapshot removes the double fetch and keeps poll latency inside budget, but it cannot
make the data fresher than the last **completed** fetch — so a `slots_stale` defined by snapshot
age inherits the backend's blocking time. Against the delivered ≈300 s ceiling an age-derived
`slots_stale` would read **0 %** on this window (max age 235.9 s); against a 2 s budget it reads
17.8 %. The freshness budget, not the derivation, decides the verdict; that trade-off belonged to
the producer (parent AC2 second branch) and was **decided on 2026-11-22** — option 3, two-tier
(LP-0MWRXH13L000UXSA): see [Measured outcome](#measured-outcome--post-fix-24-h-window-lp-0mwlz68sf0052e7z).

### Measured outcome — post-fix 24 h window (LP-0MWLZ68SF0052E7Z)

First 24 h window measured **after** F3/F4/F5 were live (schema 8):
`2026-11-18T10:25:00Z → 2026-11-19T10:25:00Z`, restart-free (0 in-window startup
markers), 100 % log coverage, loaded build `d8ce36dc9`.

| Reading | Value |
|---|---|
| Status polls | 12,450 |
| `slots_stale` at the delivered 300 s ceiling (an **unusably-old-or-undatable bound**, not a freshness claim) | **608 = 4.88 %** (target < 5 %: met) |
| — over the ceiling | 51 (0.41 %; `detail_cache`) |
| — no datable snapshot (counted stale by contract) | 557 (4.47 %; `counts_cache`, `slots_snapshot_source=none`) |
| Snapshot age, datable polls | p50 **0.73 s** · p90 **35.14 s** · p99 **187.73 s** · max **424.20 s** |
| Tightened reading, age > 2 s (plan Q3 candidate) | **31.60 %** of datable polls · 30.18 % of all polls — of which 81.3 % `capacity_hint=prefill_bound` |
| `slots_upstream_calls = 0` | 11,492 / 12,450 polls (92.3 %) |
| `saturated` without live local work | 11 (0.09 %), 11/11 attributed; zero stale-and-saturated violations |

Read the pass with the **two-tier framing** in mind (producer decision
2026-11-22, option 3 — LP-0MWRXH13L000UXSA):

| Statement | Value | How to read it |
|---|---|---|
| `slots_stale` — age > 300 s ceiling, undatable ⇒ stale | **4.88 %** (608 / 12,450) | an **unusably-old-or-undatable bound** — never a freshness claim |
| Snapshot-age distribution (freshness, **reported not targeted**) | p50 **0.73 s** · p90 **35.14 s** · p99 **187.73 s** · max **424.20 s** | **the number to watch** — **31.60 %** of datable polls above 2 s, **4.47 %** of polls undatable |
| Hard 2 s freshness SLO | **none today** | not introduced by this decision |

91.6 % of the residual is an **undatable** snapshot rather than an old one, so
the `< 5 %` verdict holds at the 300 s ceiling. At a 2 s ceiling the same polls
read 31.6 %, but 81.3 % of those carry `capacity_hint=prefill_bound` — that
figure is a statement about backend load, not about the read path — and
tightening today would start life *failing* at 31.6 % with nothing gained.

**Revisit trigger** (recorded so the question cannot drift): set a freshness SLO
from the post-fix distribution only when **both** hold — (i) undatable polls
below **0.5 %** over a 24 h window (LP-0MWRXFO0I005UBVM closed), and (ii) the
nightly age series (LP-0MWRXGPO3004GXD7) has **≥ 14 days** of data. **Clause (i)
is satisfied as of the 2026-11-26→27 re-measurement (0.0368 %); clause (ii) is
not assessed here**, so no threshold moves until the producer rules on it. A threshold
that moves must ship the relabelling test (LP-0MWRXH13L000UXSA AC3), and every
pre/post figure is labelled by the definition that produced it. Until then,
quote `slots_stale` only with its definition and watch the distribution above
as the freshness number.

Reproduce (both commands were run against the archived window; the artifacts
live in `~/proxy-usage-reports/slots-stale-postfix/`):

```bash
# as-configured reading — slots_stale at the delivered 300 s ceiling
python3 scripts/capacity_signal_verification.py \
  --since '2026-11-18 10:25:00' --until '2026-11-19 10:25:00' --window-closed \
  --label slots-stale-postfix --limit 250 --json \
  --write-artifacts ~/proxy-usage-reports/slots-stale-postfix

# tightened (> 2 s / > 5 s / > 300 s) reading and the snapshot-age distribution
python3 scripts/slots_snapshot_age_distribution.py \
  --since '2026-11-18 10:25:00' --until '2026-11-19 10:25:00' \
  --threshold-seconds 2 --threshold-seconds 5 --threshold-seconds 300 --json \
  > ~/proxy-usage-reports/slots-stale-postfix/age_distribution.json
```

Full record: [`docs/dev/slots-stale-postfix-window-2026-11-18-to-19.md`](../../docs/dev/slots-stale-postfix-window-2026-11-18-to-19.md)
(+ `.json`); the staleness contract, reason vocabulary and ceiling are stated
for operators in [`docs/local-slots-observability.md`](../../docs/local-slots-observability.md).

#### Re-measured after the joiner-age fix (LP-0MWSD6D24002J0K7)

Second 24 h window, `2026-11-26T10:18:00Z → 2026-11-27T10:18:00Z`, restart-free
(0 in-window startup markers), 100 % log coverage, loaded build `989358278`
(carries `aa6115bcc` and `5ef9b5ebb`). The **counts-cache provenance gap is
gone**: the undatable share fell to a handful of refresh timeouts.

| Reading | 2026-11-18 → 19 | 2026-11-26 → 27 |
|---|---|---|
| Status polls | 12,450 | **16,296** |
| `slots_stale` at the 300 s ceiling | 4.88 % (608) | **0.0368 % (6)** |
| — over the ceiling | 51 (`detail_cache`) | **0** |
| — no datable snapshot | 557 (4.47 %, `counts_cache`) | **6 (0.0368 %, `slots_snapshot_source=none`, refresh timeout)** |
| Snapshot age, datable polls | p50 0.73 s · p90 35.14 s · max 424.20 s | p50 **0.74 s** · p90 **38.51 s** · max **295.44 s** |
| Tightened reading, age > 2 s | 31.60 % of datable | **34.49 %** of datable (82.1 % `prefill_bound`) |
| `saturated` without live local work | 11, 11/11 attributed | **4, 4/4 attributed** |

Agreement check: `slots_stale` **6 == over-age 0 + undatable 6**, and
`slots_snapshot_age_distribution.py` independently reports the same 6.
Full record:
[`docs/dev/slots-stale-postfix-window-2026-11-26-to-27.md`](../../docs/dev/slots-stale-postfix-window-2026-11-26-to-27.md)
(+ `.json`). The freshness distribution is **unchanged in shape** (the
prefill-bound tail still dominates), so the two-tier framing below still stands:
this fix removed the *undatable* class, not the backend-driven staleness.

