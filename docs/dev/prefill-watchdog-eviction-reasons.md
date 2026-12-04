# Prefill-watchdog eviction reasons — the umbrella split (LP-0MWKQJHSM000CI6W)

The no-progress watchdog releases an accepted local dispatch with a **distinct
reason** it computed, and the post-acceptance eviction line
(`local_eviction_after_acceptance`) reports that same reason. Before this
change the release path stamped the umbrella label `no_progress_watchdog` on the
eviction line even when the `lease_released` line carried
`prefill_eta_exceeded`, so the residual analyser counted a *label* rather than a
*behaviour* and a relabelling could be mistaken for a fix.

Observability only: no admission decision, abort policy or threshold changed.

## Reason vocabulary

`:mod:`proxy.admission_events` is the single source of truth; these are the
watchdog's five values.

| `reason=` | Meaning | Set by |
|---|---|---|
| `prefill_eta_exceeded` | Still inside the hard ceiling, and elapsed exceeds `eta_prefill_s * local_prefill_eta_factor` (default factor 2.0). A **runaway prefill**. LP-0MWNRBUUX0015S4A: when measured progress makes completion timeurable, fires only on a **projected miss** of `local_prefill_deadline_seconds`; progress-blind records keep the elapsed bound. | `_watchdog_release_reason` |
| `prefill_stalled` | No measured progress for `local_dispatch_no_progress_timeout_seconds` (default 180 s). A **genuine wedge**. | `_watchdog_release_reason` |
| `prefill_max_exceeded` | Total active time exceeds `local_dispatch_max_prefill_seconds` (default 900 s), regardless of progress. The hard backstop. | `_watchdog_release_reason` |
| `prefill_queue_wait_exceeded` | LP-0MX91FB4U003EV5J: the backend never **started** the dispatch and its explicit `local_dispatch_queue_wait_budget_seconds` (default 45 s) was spent. A queue wait is not a prefill failure; this is the *only* reason a not-started dispatch may be released for. | `_watchdog_release_reason` (and `_release_prefill_deadline_dispatch` once the budget is spent) |
| `no_progress_watchdog` | **Fallback only** — a watchdog release that no distinct reason attributes. It no longer stands in for a behavioural class. | release path fallback |

Priority order is earliest-abort first: `prefill_eta_exceeded` →
`prefill_stalled` → `prefill_max_exceeded`. A record without a
`last_progress_ts` baseline (legacy records) returns no distinct reason and is
left to the pre-existing expiry/orphan path.

### Backend-start gate (LP-0MX91FB4U003EV5J)

`started_at` is stamped when the **proxy** admits a dispatch, so the prefill
clock used to charge backend queue time. `_queue_wait_gate` now decides whether
the backend has demonstrably **started** the dispatch's task, from the cached
`/slots` snapshot only (`observability.slot_task_id_from_cache`):

- **started** — a first byte has arrived, measured progress (`last_progress >
  0`) or a fresh `last_progress_ts` exists, or the record's pinned
  `llama_task_id` matches its slot's cached `id_task`;
- **not started (fail closed)** — no pinned slot, no snapshot, an idle target
  slot, or a slot running a different task. An indeterminate record is treated
  as *not started*, never inferred to have started;
- while **not started** the ETA/stall/projected-deadline cuts are suppressed and
  the dispatch is held for `local_dispatch_queue_wait_budget_seconds`; expiry is
  the only release (`prefill_queue_wait_exceeded`, carrying `queue_wait_s`);
- the hard backstops (`prefill_max_exceeded`, the first-byte ceiling,
  `local_dispatch_max_prefill_seconds`) stay armed unchanged;
- `local_dispatch_queue_wait_budget_seconds: 0` disables the gate and restores
  the pre-change decision exactly (the kill switch).

## Eviction line contract

The line below is emitted at **ERROR**:

```
local_eviction_after_acceptance session=<id> reason=<reason> \
  estimated_tokens=<n> new_tokens=<n> eta_prefill_s=<s|unknown> \
  elapsed_s=<s> slot_id=<id|unknown> llama_task_id=<id|unknown> \
  endpoint=<name>[ llama_task_id_reason=<why>] \
  task_started=<yes|no> progress_observed=<yes|no> queue_wait_s=<s|unknown> \
  [<caller extra_fields>]
```

- **Every pre-existing key keeps its position.** The only change to an existing
  key is the `reason=` *value* (the distinct reason instead of the umbrella).
- `llama_task_id_reason=` (LP-0MW959RRO008AAH9) appears only when a known slot
  could not be attributed.
- The **release-context evidence is always appended**:
  - `task_started=yes|no` — the llama-server task id resolved from the cached
    `/slots` snapshot (the same evidence the `task_id_not_started` reason names;
    `no` is the never-started class).
  - `progress_observed=yes|no` — a **measured** numeric token progress was
    recorded (`last_progress > 0`). A liveness-only lease extension does not
    count as progress.
  - `queue_wait_s=<s|unknown>` — the measured contention-queue wait stamped on
    the dispatch record at admission; `unknown` when the request never queued.
  - Caller-specific `extra_fields` (e.g. the measured/priced numbers behind a
    `measured_cache_deficit` release) still come last.
- `parse_fields` consumers are unaffected: the line remains flat `key=value`
  and the new keys are appended, never interleaved.

This is the field set the V1 window (LP-0MWM0CP4B001088M AC3) classifies every
post-acceptance abort by: emitted reason, `task_started`, `progress_observed`
and queue-wait bucket.

## Reconciliation between the two lines

For every watchdog release the sweep emits exactly one `lease_released` line and
exactly one `local_eviction_after_acceptance` line, and **the two per-reason
breakdowns must match**. In the group-2 window they did not: 327
`lease_released reason=prefill_eta_exceeded` against 0 evictions carrying that
reason. A mixed-window replay test
(`proxy/tests/test_watchdog_reason_split.py::test_mixed_window_reconciles_the_two_breakdowns`)
now fails if the two paths drift again.

The residual analyser (`proxy/scripts/analyse_prefill_deadline_residual.py`)
groups by whatever `reason=` the line carries, so the distinct reasons appear in
its per-reason split and attribution without a schema change. The named
constants are `REASON_PREFILL_ETA_EXCEEDED`, `REASON_PREFILL_STALLED`,
`REASON_PREFILL_MAX_EXCEEDED` and `REASON_NO_PROGRESS_WATCHDOG`.

The analyser also publishes `release_context_split` (LP-0MWM0CP4B001088M AC3):
counts and Σ `elapsed_s` per hour by emitted reason, `task_started`,
`progress_observed` and queue-wait bucket, plus the never-started share keyed on
`llama_task_id_reason=task_id_not_started` — the same field the group-2 baseline
counted, so the two windows stay comparable. Two readings it makes structural:

- a line that predates the split (no release-context fields) lands in `unknown`
on every dimension — absence is never inferred as `task_started=no`;
- `task_started=no` is split by whether the slot was resolvable at all. Only a
**known** slot with no backend task carries `task_id_not_started`; a dispatch
whose slot is `unknown` is *not attributable*, which is weaker evidence than a
task that never started. The V1 window
(`docs/dev/prefill-deadline-residual-v1-label-split-24h.md`) found 9 attributable
never-started events against 81 unattributable ones, so the two must not be
collapsed.

## Rollback

The change is label-only. Rolling back is reverting the commit; there is **no
config value** to change and no restart-side effect. The distinct reasons are
also emitted on the pre-existing `lease_released` line, which is unchanged by
this work.

---

## Runaway-ETA lever — policy options and the chosen change (LP-0MWNRBUUX0015S4A)

The runaway-ETA bound (`local_prefill_eta_factor` × the admission
`eta_prefill_s`) was 85.5 % of post-acceptance evictions in the 2026-12-02
re-validation window, and **31.6 % of the releases fired with
`stalled_for_s = 0`** — i.e. the dispatch was measurably progressing at the cut.
The admission ETA prices best-case throughput, so `2 ×` an optimistic estimate
lands well before the 180 s deadline. Four levers were considered (AC2); each
is stated with its expected effect on dead-air duration, fallback rate, slot
hold time and total stall cost.

| Option | Dead air | Fallback rate | Slot hold | Total stall cost |
|---|---|---|---|---|
| **(i) Raise `local_prefill_eta_factor`** (2 → ~4.4) | **Up** ~15 s for every abort (the user waits longer for the same outcome) | Roughly unchanged (fewer, later cuts) | **Up** ~15 s per abort — delays the request queued behind it, feeding occupancy | **Up** — same dispatches still cut, later |
| **(ii) Projected-completion bound** (chosen) | **Down** for progressing dispatches (kept while on track; cut early only on a projected miss) | **Down** for dispatches that would have finished (fallback avoided); unchanged for scheduled misses | **Down** — no needless ~2× ETA hold of an on-track prefill | **Down** — keeps measured-progress work, cuts genuine misses early |
| **(iii) Minimum observed-progress age before any ETA cut** | Down for the few with visible progress | Slightly down | Slightly down | Down, but **cannot see the progress-blind majority** (V1: 6 yes / 92 no progress-observed), so it barely helps |
| **(iv) Admit fewer (pricing)** | N/A (prevents the dispatch) | Down (falls through before dispatch) | Down | Down — but out of scope here (LP-0MWLZGHN50003SKC / LP-0MWM0CT2J006H0RX) |

**Chosen: option (ii)**, because the re-validation shows the defect is precisely
a progressing dispatch cut on an optimistic ETA, and because option (i) would
*worsen* the occupancy and dead-air terms the epic is trying to eliminate, while
(iii) cannot observe the majority and (iv) is a separate pricing lever. Option
(ii) leaves the progress-blind majority on the conservative elapsed bound
(unchanged) and is complementary to (iv), which the epic sequences separately.

### Implementation

`_projected_prefill_completion_s` turns measured progress into a completion
time: `elapsed × estimated_tokens / last_progress` (`last_progress` is the
measured `n_past`; `estimated_tokens` is the prompt size). The
`prefill_eta_exceeded` branch now fires only when that projection **misses**
`local_prefill_deadline_seconds`; a dispatch on track is kept. Progress-blind
records (`last_progress <= 0`), a missing `estimated_tokens`, no `started_at`, or
a disabled deadline all fall back to the conservative elapsed bound, so the
change can only *reduce* cuts, never introduce an earlier one. The reason stays
`prefill_eta_exceeded` (counted, no new uncounted label — AC4); the existing
`progress_observed` field already distinguishes a projected miss (`yes`) from a
progress-blind fallback (`no`), so no log-format change is needed.

### Rollback (AC5)

The change is guarded by the projected-completion helper's `None` fallbacks and
the `deadline > 0` condition, so it can be reverted by reverting the commit with
no config change. **Roll it back if** the V4 window (LP-0MWZDLRBH006XCPQ) shows
the total all-reasons user-class stall cost does **not** fall, or if the
`prefill_eta_exceeded` `progress_observed=yes` share does not drop (the
projection is not actually retaining work), or if it re-creates a counted-reason
improvement by moving work into `prefill_stalled`/`prefill_deadline` (AC4). The
rollback is safe because the pre-change behaviour is exactly the `projected is
None` / `deadline <= 0` path.
