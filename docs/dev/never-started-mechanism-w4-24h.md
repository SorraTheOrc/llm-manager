# Never-started release mechanism: W4 24 h window

**Work item:** LP-0MX91ERJL0002ER9 (diagnosis half of the never-started fix
chain; parent LP-0MWM0CR18001SB1U AC1).
**Code under test:** **none** — this is an evidence document. It ships no proxy
runtime change, no threshold and no configuration value (AC4). The only code
committed with it is a read-only analyser plus its tests.
**Measurement tool:** `proxy/scripts/analyse_never_started_mechanism.py`.
**Dataset (committed beside this document):**
`docs/dev/never-started-mechanism-w4-24h.json`.
**Window:** `2026-12-02 21:45:00` → `2026-12-03 21:45:00` UTC, exactly 24.000 h,
restart-free — the W4 window of `LP-0MWZDLRBH006XCPQ`
(`docs/dev/prefill-deadline-residual-w4-runaway-eta-24h.md`), re-used verbatim
so this analysis and W4's share one corpus (49 files, 237 613 in-window lines,
404 duplicate lines dropped, 0 unreadable). The restart-free certification is
W4's (§ 1 there: one restart at `2026-12-02T21:44:17Z`, 0 in-window restarts);
this dataset re-uses that corpus rather than re-certifying it.

The corpus is **W4**, not V1: W4 is the most recent certified window and the one
the parent's own re-basing note quotes (`progress_observed=no` 87/94,
`task_started=no` 78/94, `slot_id=unknown` 68/94). Every figure below is
reproducible from the command in § 1.

## 0. Result at a glance

**The never-started class is dominated by a blind progress/availability signal,
not by a second tenant's prefill.** 54 of the 78 never-started aborts (69.2 %,
2 072.2 s = 86.342 s/h of stall) were released on a record the proxy could not
observe at all: no slot attribution on the eviction line, and an availability
view that was **withheld** at the release instant in 70 of the 75 observable
events (93.3 %). Only 15 events (19.2 %) carry any queue evidence, and only
**6 events (7.7 %)** are admissions that bound a slot and never started a task
on it.

| Mechanism | Events | Share of class | Σ stall | Σ stall/h | user Σ stall/h | user / audit | Σ by reason |
|---|---|---|---|---|---|---|---|
| `blind_progress_signal` | **54** | **69.23 %** | **2 072.2 s** | **86.342** | **46.496** | 34 / 20 | `prefill_eta_exceeded` 52, `measured_cache_deficit` 1, `lease_evicted` 1 |
| `queue_wait_behind_other_prefill` | 15 | 19.23 % | 805.9 s | 33.579 | 29.317 | 13 / 2 | `prefill_eta_exceeded` 15 |
| `admission_could_not_complete` | 6 | 7.69 % | 911.5 s | 37.979 | 15.083 | 2 / 4 | `prefill_eta_exceeded` 3, `prefill_stalled` 2, `prefill_deadline` 1 |
| `unclassifiable` (residual) | 3 | 3.85 % | 1.2 s | 0.050 | 0.050 | 3 / 0 | `measured_cache_deficit` 3 |
| **Never-started total** | **78** | 100 % | 3 790.8 s | 157.950 | **90.946** | 52 / 26 | — |

Context: W4 has **94** post-acceptance aborts; 78 of them (82.98 %) are
never-started. The never-started user-class stall is **90.946 s/h of W4's
159.992 s/h** — **56.8 % of the user-class stall** — so this class is not a
footnote to the runaway-ETA lever: it is the majority of the remaining cost.

### 0.1 The per-bucket answer AC1 asks for

| Bucket | Events | Σ stall | user Σ stall/h | **Dominant mechanism** | Split | Residual unclassifiable |
|---|---|---|---|---|---|---|
| **Evidenced** never-started (`llama_task_id_reason=task_id_not_started`) | 10 | 1 148.9 s | 24.975 | **`admission_could_not_complete`** (6/10) | queue 2, admission 6, blind 0, unclassifiable 2 | 2/10 = **20.0 %** |
| **Not attributable** (`slot_id=unknown`, `task_started=no`) | 68 | 2 641.9 s | 65.971 | **`blind_progress_signal`** (54/68) | queue 13, admission 0, blind 54, unclassifiable 1 | 1/68 = **1.47 %** |
| **Whole class** | 78 | 3 790.8 s | 90.946 | **`blind_progress_signal`** (54/78) | queue 15, admission 6, blind 54, unclassifiable 3 | 3/78 = **3.85 %** (0.03 % of stall) |

The two buckets fail in **different** ways, which is the single most useful
result for the fix:

- When the record **is** attributable (10 events), it is a **bound slot that
  never started a task** — `/slots` said the slot was idle
  (`task_id_not_started`), no queue evidence exists, and the admission simply
  never produced a started task on its own slot. Six of the ten, carrying
  911.5 s (24.0 % of the class stall), are this shape.
- When it is **not** attributable (68 events), it is blindness: the release
  line carries `slot_id=unknown` / `task_started=no` / `progress_observed=no`
  and the availability view was withheld — the watchdog had **no signal at all**
  to distinguish "queued", "running" and "wedged".

## 1. Method and exact commands (AC1, AC2)

The dataset was produced by this command, verbatim, from the repository root:

```bash
python3 proxy/scripts/analyse_never_started_mechanism.py \
  --start "2026-12-02 21:45:00" --end "2026-12-03 21:45:00" \
  --json --output docs/dev/never-started-mechanism-w4-24h.json
```

The analyser reads the same log corpus the W4 report used (default
`--log-dir /var/log/llama-proxy`, `--log-glob proxy.log*`) and re-uses W4's
parsers (`read_log_lines`, `parse_window`, `parse_fields`, `is_audit_session`),
so the eviction population is **identical by construction** — 94 evictions, 78
of them `task_started=no`, matching W4 § 3.5 exactly.

For every eviction the script joins, from the proxy log alone:

| Evidence | Source line | What it proves |
|---|---|---|
| The release half | `lease_released` (same session, ≤ 2 s before the eviction) | `elapsed_s` / `stalled_for_s`; **absent on 6 events** (see § 5) |
| The eviction half | `local_eviction_after_acceptance` | `reason`, `slot_id`, `llama_task_id_reason`, `task_started`, `progress_observed`, `queue_wait_s` |
| Admission view | every `status_request` in `[ts − elapsed_s, ts)` | `available_slots`, `availability_unknown`, `slot_counts_stale`, `local_in_flight_requests`, `measured_in_flight_requests`, `local_lease_hosts_tracked`, `local_owner_session_id`, `capacity_hint`, `total_slots` |
| Competing owner | `local_dispatch_denied` / `local_occupancy_divergence` for the session | the other record's `owner` and `llama_available_slots` |
| Another prompt actually prefilling | another session's `lease_extended_during_prefill` / `prefill_wait_exceeds_threshold` / `prefill_progress_measured` inside the window | a concurrent prefill, not merely a lease |

### 1.1 The classification rule (exactly one mechanism, fixed precedence)

| Order | Mechanism | Predicate (first match wins) |
|---|---|---|
| 1 | `queue_wait_behind_other_prefill` | `local_in_flight_requests >= 2` at the release instant, **or** another session emitted prefill progress inside the dispatch window, **or** the record carries a measured `queue_wait_s > 0` |
| 2 | `admission_could_not_complete` | no queue evidence **and** `llama_task_id_reason=task_id_not_started` (a slot was bound and `/slots` reported nothing processing it) |
| 3 | `blind_progress_signal` | no queue evidence, no bound slot, **and** the availability view was withheld (`availability_unknown=true` / `slot_counts_stale=true`) **or** reported a free slot at the release instant |
| 4 | `unclassifiable` | no `status_request` sample inside the dispatch window |

**The trap this rule exists to avoid — a withheld zero is *unknown*, never
"full".** `proxy/proxy/handlers.py` (LP-0MW1VDZIX0011D8M / LP-0MVXSX0TZ00798KA)
publishes `available_slots = 0` **and** `availability_unknown = true` whenever
the slot counts or the slot detail came from the last-known cache, because a
stale list must not assert availability. Reading that `0` as "the backend was
full" manufactures a queue that the log never saw. In this window the flag is up
on **70 of 75** release-instant samples (93.3 %), and the availability view is
withheld on **every** poll of the dispatch window in **47 of 75** events
(`view_health_at_release.windows_with_no_fresh_sample`). A *genuine* zero —
`available_slots=0` with `availability_unknown=false` — exists at the release
instant in **one** event.

## 2. Mechanism 1 — queue wait behind the other slot's prefill (15 events, 805.9 s)

Every one of these carries at least one of the three queue signals, and they are
the only events where a second *dispatch record* is in flight (14 of 15; the
fifteenth carries a measured 25.47 s queue wait).

| Queue evidence | Events carrying it |
|---|---|
| `second_dispatch_record_in_flight` (`local_in_flight_requests >= 2`) | 14 |
| `measured_queue_wait` (`queue_wait_s > 0` on the record) | 4 |
| `other_session_prefilling` (another session's progress lines in-window) | 3 |

Worked example — the strongest instance in the window, `2026-12-02 22:06:06`
(`elapsed_s=62.7`, user):

```
2026-12-02 22:06:06,015 - WARNING - lease_released session=herdr-1796249075-2247177-1076 reason=prefill_eta_exceeded endpoint=http://localhost:8080 elapsed_s=62.7 stalled_for_s=62.7
2026-12-02 22:06:06,016 - ERROR - local_eviction_after_acceptance session=herdr-1796249075-2247177-1076 reason=prefill_eta_exceeded estimated_tokens=7089 new_tokens=7089 eta_prefill_s=27.6 elapsed_s=62.7 slot_id=unknown llama_task_id=unknown endpoint=http://localhost:8080 task_started=no progress_observed=no queue_wait_s=25.4718 prompt_fp=e2044e54897de4655bafef6ebaaa2a0df4a6ec218e4e16d44b340cea91bc1d8e turn=b5210bc2
```

Release-instant admission view: `available_slots` fresh (`availability_unknown=false`,
`slot_counts_stale=false`), `local_in_flight_requests=2`,
`capacity_hint=saturated`, `local_owner_session_id=herdr-1796249069-2009731-28438`
(a **different** session held the local route), and that session emitted
`lease_extended_during_prefill` inside the window. The record also carries
`queue_wait_s=25.4718`. Sequence: the other session prefilled, this dispatch
waited in the contention queue, and the watchdog charged the wait to prefill and
released at 62.7 s for an ETA-priced 27.6 s prompt.

**This is the only mechanism for which the parent's queue-wait budget is
directly the right lever** — and it is 19.2 % of the class, not the majority.

## 3. Mechanism 2 — a blind progress signal (54 events, 2 072.2 s)

The dominant mechanism. Blind evidence breaks down as:

| Blind evidence | Events |
|---|---|
| `availability_withheld` (release-instant view `unknown`/stale, no slot attribution) | 51 |
| `free_slot_at_release` (a *fresh* free slot existed at the release instant) | 3 |

Worked example — `2026-12-03 00:58:23` (`elapsed_s=34.3`, user):

```
2026-12-03 00:58:23,778 - WARNING - lease_released session=herdr-1796259379-2411253-17383 reason=prefill_eta_exceeded endpoint=http://localhost:8080 elapsed_s=34.3 stalled_for_s=34.3
2026-12-03 00:58:23,778 - ERROR - local_eviction_after_acceptance session=herdr-1796259379-2411253-17383 reason=prefill_eta_exceeded estimated_tokens=22687 new_tokens=308 eta_prefill_s=15.0 elapsed_s=34.3 slot_id=unknown llama_task_id=unknown endpoint=http://localhost:8080 task_started=no progress_observed=no queue_wait_s=unknown prompt_fp=52624fb222648ba6e1a947ff1761ae2985fe71b9fdf8913dc02a497bce1e3ad0 turn=0a925adc
```

In its dispatch window (`00:57:49.478` → `00:58:23.778`) all five `status_request`
samples read `available_slots=0 availability_unknown=true ... slot_counts_stale=true
capacity_hint=prefill_bound`, `local_in_flight_requests=1`,
`measured_in_flight_requests=2`. The record was the session's own (no second
dispatch record; no other session's progress line). Immediately after the
release a denied line names the competing owner and the backend's *real*
availability:

```
2026-12-03 00:58:29,422 - INFO - local_dispatch_denied session=herdr-1796259379-... owner=herdr-1796259270-2409135-17643 ... prefill_in_flight=1 llama_available_slots=0 llama_total_slots=2
2026-12-03 00:58:40,948 - INFO - local_occupancy_divergence reason=llama_reports_free_slots session=herdr-1796259379-... owner=herdr-1796259270-2409135-17643 ... llama_available_slots=1 llama_total_slots=2
```

So: the published `0` was a **withheld** zero, not a full backend; the record
could not be attributed to a slot; and the backend reported a free slot 17 s
after the release. The watchdog released at 34.3 s with `progress_observed=no`
because there was nothing to observe — not because the dispatch was queued.

### 3.1 What the blindness actually is (a diagnostic worth carrying forward)

In **45 of the 78** never-started events the backend reported **two occupied
slots** (`measured_in_flight_requests=2`) while only **one** dispatch record
existed (`local_in_flight_requests=1`). At least one slot was therefore occupied
by work the proxy no longer had a live dispatch record for — an abandoned or
zombie slot. That is consistent with W4's `capacity_hint` mix at release
(`prefill_bound` 68, `saturated` 5, `abandoned_busy` 1, `idle` 1) and with the
`local_abandoned_slots` counter on the status surface.

This is why the fix must **fail closed**: the record cannot be attributed, and
the occupancy it would be compared against is partly untracked. "Not started"
is the only safe reading, and the queue-wait budget is the only paced way out —
which is precisely the parent's decision Q1(a).

## 4. Mechanism 3 — an admission that could not complete (6 events, 911.5 s)

All six carry a **bound** slot (`slot_id` 0 or 1) and
`llama_task_id_reason=task_id_not_started` — the cached `/slots` snapshot said
the target slot was **not processing** — with no queue evidence. Example,
`2026-12-03 05:42:28` (`elapsed_s=187.2`, audit):

```
2026-12-03 05:42:28,388 - WARNING - lease_released session=audit-PH-0MX3VSY2A007JYQT-parent-4f0f408d reason=prefill_stalled endpoint=http://localhost:8080 elapsed_s=187.2 stalled_for_s=187.2
2026-12-03 05:42:28,389 - ERROR - local_eviction_after_acceptance session=audit-PH-0MX3VSY2A007JYQT-parent-4f0f408d reason=prefill_stalled estimated_tokens=46564 new_tokens=46564 eta_prefill_s=181.6 elapsed_s=187.2 slot_id=0 llama_task_id=unknown endpoint=http://localhost:8080 llama_task_id_reason=task_id_not_started task_started=no progress_observed=no queue_wait_s=unknown prompt_fp=cde46fe1df844b4db9475e6b0503981256609104a35da527a2754d4066a94a4f turn=8c46ca27
```

34 status samples, all withheld (`availability_unknown=true`), one of them a
*fresh* free slot; the whole prompt was priced as new compute
(`new_tokens == estimated_tokens == 46564`) and the abort fired at the 180 s
stall bound. This is the shape the parent's "dispatch the backend never
started" language names exactly: an admission bound a slot, no task ever
attached, and the only thing that eventually released it was the hard backstop.
These are the events a backend-start gate actually saves, and they are the
longest per event (911.5 s over six events): three of the four longest
never-started aborts in the window (203.4 s, 187.2 s, 181.9 s) are this shape.

## 5. Residual unclassifiable (3 events, 1.2 s) and the missing release lines

Three events (3.85 % of the class, **0.03 % of its stall**) had **no**
`status_request` sample inside the dispatch window: their dispatch was shorter
than the poll interval (`elapsed_s` 0.2 / 0.4 / 0.6 s, all
`measured_cache_deficit`). No mechanism is assigned to them, and none is
inferred.

Six events have no `lease_released` line in the window
(`diagnostics.release_line_missing`): three of the sub-second
`measured_cache_deficit` events, two `prefill_deadline`/`lease_evicted` releases
whose record is released by the deadline path rather than the watchdog, and one
other. Their eviction line is still complete, and the citation for them is the
eviction line alone — the dataset records `lease_released: null` rather than
fabricating one.

## 6. The queue-wait budget decision (AC3)

**Consume this section verbatim in the fix item (LP-0MX91FB4U003EV5J).**

### 6.1 Value

```yaml
local_dispatch_queue_wait_budget_seconds: 45
```

`0` (or a malformed/non-positive value) **disables the gate** and restores
today's decision exactly — the kill switch the fix's AC4 requires.

### 6.2 The ordering constraint it must respect

```
contention_queue_max_wait_seconds        30 s
  < local_dispatch_queue_wait_budget_seconds   45 s      ← this decision
  < local_prefill_deadline_seconds       90 s   (documented default; 180 s shipped)
  < local_dispatch_first_byte_timeout_seconds  840 s
  < local_dispatch_max_prefill_seconds   900 s
```

The analyser reads `contention_queue_max_wait_seconds` (30) and
`local_prefill_deadline_seconds` (**180**, shipped — `proxy/config.yaml` line
~2629) from `proxy/config.yaml` at run time and pins the two code defaults
(840 / 900) with the `router_helpers.py` lines that own them; it asserts the
full chain including 45 s and reports `ordering_holds: true`. The budget is
deliberately **below the 90 s documented default as well as the 180 s shipped
value**, so the LP-0MVN3KMGI009BZ0D rollback (which restores 90 s) cannot invert
the ordering. The startup assert
(`_startup_validate_prefill_timeout_config`) enforces the same chain; extending
it to the new knob is the fix item's job, not this one's.

Two notes for the implementer, both from this evidence:

1. **45 s is above the contention budget (30 s) on purpose.** Reusing 30 s would
   conflate the proxy's contention queue with the backend slot queue, and 4 of
   the 15 queue-mechanism events carry a measured queue wait at the edge of that
   budget (the largest is 25.47 s *inside* the quoted field, i.e. before the
   pre-admission part of the wait), leaving no headroom at all.
2. **The description's `90 s` is the documented default, not the shipped
   value.** `proxy/config.yaml` ships 180 s. 45 s satisfies both, so no re-derive
   is needed — but a fix that hard-codes "below 90" as an assertion against the
   *shipped* config would fail at startup today.

### 6.3 Why 45 s — the measured derivation

Seconds from each release to the **next fresh `available_slots >= 1`** sample
(the dispatch would have waited at most this long):

| Sample | p10 | p25 | p50 | p75 | p90 | ≤ 45 s | ≤ 90 s |
|---|---|---|---|---|---|---|---|
| 78 releases | 2.160 s | 7.398 s | **26.076 s** | 57.173 s | 77.617 s | **53 (67.95 %)** | 73 (93.59 %) |

Caveat, stated because it bounds the claim: the release itself can free
capacity, so this is an **upper bound** on the queue the dispatch would have
waited out, not a causal queue length. The independent cross-check is W4's own
retry join: the same prompt's abort→first byte is **p50 29.385 s** (n = 80
`prefill_eta_exceeded` aborts, all completed; 54 of the 80 retried **locally**).
Both measures land in the same 26–30 s band, so 45 s sits just above the median
wait and below p75 — it converts the majority of the class into a wait instead
of an abort, while still releasing the long tail inside the prefill deadline.

### 6.4 What "backend started" means for the gate

> A dispatch is **not started** while the cached `/slots` snapshot shows its
> target slot occupied by a **different** `id_task`, or while the admission view
> has no free slot. The predicate is occupancy-derived and reads only the
> already-cached snapshot
> (`proxy/proxy/observability.py::slot_task_id_from_cache`) plus the admission
> view's free-slot state — never a new upstream `/slots` call. Because the status
> handler publishes `available_slots=0` whenever the slot data is cache-served
> (`availability_unknown=true`), an unattributable record is treated as **not
> started** (fail closed) and carries an explicit indeterminate marker.

This is the parent's Q1(a) decision, and this window is why it is the right one:
the attributable population is 10 events (13 %), so a strict positive-`id_task`
predicate would fire on almost nothing, while the withheld-zero behaviour of the
availability surface means "no free slot" is already fail-closed in 93 % of
releases. Expiry of the 45 s budget is the **only** way a not-started dispatch
may be released, with its own countable reason
(`prefill_queue_wait_exceeded`); the hard backstops
(`prefill_max_exceeded`, the first-byte ceiling,
`local_dispatch_max_prefill_seconds`) stay armed unchanged.

## 7. Limits of this evidence

1. **Proxy log only.** No `llama-server` join was used: the backend's log is not
   time-stamped per line and its stream is not aligned to the window boundary
   (the same limitation W4 § 2 recorded). Every figure here is derived from
   lines the proxy itself emitted, so nothing here says what llama-server did —
   only what the proxy could see. That is the point of the diagnosis: the
   enforcement point is evidence-blind.
2. **"Another prompt prefilling" is conservative.** It is claimed only when
   another session emitted progress lines inside the window (3 events). A
   concurrent prefill whose session emitted none is not claimed; those events
   fall to `blind_progress_signal`, which is the honest label — the proxy had no
   per-record evidence either way.
3. **The 45 s queue-latency distribution is an upper bound** (§ 6.3).
4. **Attribution is load-bearing for the measurement, not just the decision.**
   68 of 78 never-started events (87.2 %) carry `slot_id=unknown`, so V3 cannot
   measure this fix's effect on the population it is about. Per the plan's scope
   note, that gap is raised as a `discovered-from` item on this work item rather
   than absorbed here — it is epic `LP-0MX92P9SU004RBO7`, closed out by § 8 (the
   resolver and the reason vocabulary) and § 9 (the measurement record).
5. **No behaviour change.** `git diff --stat` over `proxy/proxy/` is empty; the
   change is one read-only analyser under `proxy/scripts/`, its tests, this
   document and its dataset (AC4).

## 8. Slot attribution at release time (LP-0MXAZM61U009P655 C2, LP-0MXAZM94X00507Z2 C3)

Limitation 4 above measured the attribution gap: 68 of 78 never-started events
(87.2 %) carried `slot_id=unknown`. The gap is a timing asymmetry, not missing
information. `_pin_dispatch_slot` (`proxy/proxy/router_helpers.py`) pins the
dispatch record's slot from the live registry at **record creation**,
immediately before the request is sent — the session has usually not been
assigned a slot yet, so the pin is a no-op and the record keeps
`slot_id=None`. By **release** time (tens to hundreds of seconds later) the
request has reached llama-server, so the live registry does know the
session's slot.

Resolution order at release time (the eviction sink,
`record_eviction_after_acceptance`):

1. **Live registry** (LP-0MXAZM61U009P655).
   `observability.resolve_eviction_slot(session_id, endpoint)` scans
   `proxy.session._slot_owners` (keyed `(endpoint, slot_id)`) for the
   session's assignment and, on a hit, writes the resolved id back onto the
   dispatch record before the task-id association runs, so the
   `local_eviction_after_acceptance` line emits an integer `slot_id=` and the
   `llama_task_id` cascade re-resolves against it. Cached/in-process state
   only — never an upstream `/slots` call. The resolver never raises: a
   malformed registry, a non-integer slot id or a missing assignment reads as
   a miss.
2. **Cached-snapshot fallback** (LP-0MXAZM94X00507Z2).
   `observability.resolve_eviction_slot_from_snapshot(session_id)` is
   consulted only when step 1 misses. It reads the already-cached `/slots`
   snapshot (`observability._last_slot_details_cache`) and resolves **only**
   the unambiguous case: exactly one slot flagged `is_processing` names that
   slot's integer id (written back onto the record like step 1, so the task
   cascade runs against it). Idle slots are never a resolution — they keep a
   stale `id_task` fossil from a past task. Two or more processing slots are
   ambiguous and never guess. Still cached state only: no upstream `/slots`
   call is made on the eviction path (llama-server holds that endpoint for
   >15 s during a prefill). Repeated entries for the same processing slot id
   count as one slot.
3. **Countable absence** (LP-0MXAZM94X00507Z2). When neither source resolves,
   the line keeps `slot_id=unknown` and appends
   `slot_id_unavailable_reason=<value>` from the closed vocabulary
   `observability.SLOT_ID_UNAVAILABLE_REASONS`:

   | Value | Meaning |
   |---|---|
   | `session_not_registered` | No session id to attribute and no registry assignment |
   | `snapshot_unavailable` | The cached `/slots` snapshot is empty/unreadable |
   | `no_processing_slot` | The snapshot has no `is_processing` slot |
   | `ambiguous_processing_slots` | More than one `is_processing` slot in the snapshot |

Key position: `slot_id_unavailable_reason=` is appended **after every
pre-existing key** on the `local_eviction_after_acceptance` line (after the
release-context evidence and any caller `extra_fields`), so a deployed
positional parser for the old prefix is unaffected. A record that already
carries a real `slot_id` (or resolves one from either step) emits no
`slot_id_unavailable_reason` key at all. Resolution is observability-only:
the eviction reason, outcome counter and boolean return are unchanged.

**How the improvement is measured** — the before baseline, the exact
post-deploy procedure and what only a post-deploy window can prove — is § 9.

## 9. Slot attribution on the eviction line — the measurement record

**Work item:** LP-0MXAZMGV3008GBQ7 (epic `LP-0MX92P9SU004RBO7` slice C5 — the
terminal docs slice of the attribution chain). § 8 records **what** the
eviction line emits now; this section records **how the improvement is
measured**: the committed before baseline, the reproducible post-deploy
procedure, and an explicit statement of what only a post-deploy window can
prove. It serves the parent's AC2 (no behaviour change without its own restart)
and AC3 (before/after figures committed).

### 9.1 The append-only log contract — why the reading must be prospective

Three facts fix the shape of the measurement, and none of them is a matter of
effort:

1. **Log lines are append-only.** The resolver writes the resolved slot id back
   onto the *dispatch record* at release time and appends
   `slot_id_unavailable_reason=` **after every pre-existing key** (§ 8), so no
   historical line is rewritten and no historical line ever gains the key after
   the fact. A re-run over the historical W4 corpus therefore reproduces the
   pre-change count of **68** exactly: those events were written before the
   change existed.
2. **Step 1 is not back-testable offline.** The corpus carries only aggregate
   `status_request` counts (`available_slots`, `measured_in_flight_requests`,
   `owner_session_at_release`), not the per-slot session map
   (`proxy.session._slot_owners`) that the registry step reads, so the
   resolution outcome of a historical event cannot be reconstructed from the
   log alone.
3. **The W4 corpus has rotated out of the live log directory.** As of
   2026-12-29 every `proxy.log*` under `/var/log/llama-proxy` begins on or after
   **2026-12-22**; the W4 window (`2026-12-02 21:45:00` → `2026-12-03
   21:45:00`) is no longer re-readable from live logs, so the committed dataset
   (§ 1) is the only surviving record of the before window.

The only physically valid reading of AC3 is therefore **prospective**:
*before* = the committed W4 baseline in § 9.2; *after* = the same analyser over
a fresh restart-free 24 h window captured after this change's **own** restart.
This is recorded as a documented assumption on the parent (Appendix Q); if the
producer intended a literal historical back-test, the slice changes to an
offline-simulation item and the producer should say so at review.

### 9.2 The before baseline (committed, W4 24 h)

Recorded verbatim from [`never-started-mechanism-w4-24h.json`](never-started-mechanism-w4-24h.json)
(window `2026-12-02 21:45:00` → `2026-12-03 21:45:00`, exactly 24.000 h,
restart-free; producing command in § 1):

| Before figure | Value | Dataset path |
|---|---|---|
| never-started events (`task_started=no`) | **78** | `population.never_started` |
| **unattributable** (`slot_id=unknown`) | **68** — **87.2 %** of the class | `population.unattributable_never_started`, `by_bucket.unattributable_slot.events` |
| attributable (`slot_id` 0 or 1) | **10** — 12.8 % | `population.evidenced_never_started`, `by_bucket.evidenced_never_started.events` |
| unattributable stall | 2 641.9 s (user 1 583.3 s = 65.971 s/h) | `by_bucket.unattributable_slot` |
| attributable stall | 1 148.9 s (user 599.4 s = 24.975 s/h) | `by_bucket.evidenced_never_started` |

Reproducible from the committed dataset alone, with no log access at all:

```bash
jq '.population.never_started,
    .population.unattributable_never_started,
    .population.evidenced_never_started' \
   docs/dev/never-started-mechanism-w4-24h.json
# 78
# 68
# 10
```

**The baseline dataset predates the analyser's `slot_id_resolution` block**
(C4, `LP-0MXAZMDXX000OAD7`), so it carries no such key. Deriving that block
from the committed per-event records (`events[].slot_id`,
`events[].facts.slot_id_unavailable_reason`) gives **10 resolved / 0 countably
unattributable / 68 blind** — the whole unattributable population is *blind*
(no reason key on a pre-change line), which is exactly the state the change
removes. That is a **derivation from the committed dataset, not a fresh
measurement**, and it is labelled as such here.

### 9.3 The post-deploy procedure (exact and reproducible)

Prerequisites, all of them physical:

- the attribution change (C2 `LP-0MXAZM61U009P655`, C3 `LP-0MXAZM94X00507Z2`)
  is **deployed**, and it takes **its own restart** — parent AC2 and the epic's
  one-behaviour-change-per-restart rule (`LP-0MWM0B7IQ008W2FP`); the rule is
  stated in `docs/dev/measurement-windows.md` § 1;
- the window is **restart-free and exactly 24 h**, the same length and
  definition as W4: the anchor is the restart that loaded the change, the window
  starts at the first whole minute after it, and any subsequent
  `Starting LLama Proxy Server` marker inside it re-anchors the window
  (`docs/dev/measurement-windows.md` § 1);
- no other abort-path behaviour change lands inside that window — a second
  change would confound the before/after pair.

Run the analyser over that window — the same script, the same parsers and the
same window length as the baseline:

```bash
python3 proxy/scripts/analyse_never_started_mechanism.py \
  --start "<window start, UTC>" --end "<window end, UTC>" \
  --json --output docs/dev/never-started-mechanism-postdeploy-24h.json
```

Then compare the two datasets on the AC3 headline and on the resolution split:

```bash
jq '{window:              .window,
     never_started:       .population.never_started,
     unattributable:      .population.unattributable_never_started,
     slot_id_resolution:  .slot_id_resolution}' \
   docs/dev/never-started-mechanism-postdeploy-24h.json
```

| AC3 comparison | before (committed W4) | after (post-deploy window, `2026-12-31 14:54:00 → 2027-01-01 14:54:00` UTC) |
|---|---|---|
| `population.unattributable_never_started` — **the AC3 headline** | 68 of 78 (87.2 %) | **1 of 14 (7.1 %)** |
| `slot_id_resolution.resolved_slot_id` | 10 (derived, § 9.2) | 13 |
| `slot_id_resolution.countably_unattributable` | 0 (derived) | 1 (`ambiguous_processing_slots`) |
| `slot_id_resolution.blind_no_reason_emitted` | 68 (derived) | **0** (expected 0 — achieved) |

The after column is the committed post-deploy run
[`never-started-mechanism-postdeploy-24h.json`](never-started-mechanism-postdeploy-24h.json):
window `2026-12-31 14:54:00 → 2027-01-01 14:54:00` UTC (24.000 h, restart-free),
46 log files, 262 557 in-window lines, 33 duplicate lines dropped, 0 unreadable
files; 180 post-acceptance aborts, 14 never-started, 13 resolved,
1 countably unattributable (`ambiguous_processing_slots`), 0 blind — the
resolution split sums exactly to the never-started total (13 + 1 + 0 = 14).

Two honesty notes bound what the headline can claim:

1. **`unattributable_never_started` falls only by the *resolved* fraction.** Its
   meaning is deliberately unchanged (events with no slot id — C4 keeps it
   identical so the pair stays comparable). C3 makes a residual absence
   *countable*; it does not by itself lower the count. Only steps 1 and 2 of § 8
   — a live registry assignment, or an unambiguous single processing slot — move
   an event out of the unattributable population. The after figure is therefore
   reported as a **pair**: the headline count *and* the `slot_id_resolution`
   split, where `blind_no_reason_emitted → 0` is what the change guarantees and
   the resolved count is what the workload decides.
2. **The after dataset is self-checking.** The analyser asserts
   `resolved + countably unattributable + blind == never_started_total` and
   refuses to publish an inconsistent dataset (the same assert style as the
   budget-ordering check, § 6.2), so a post-deploy run cannot silently mix
   pre-change and post-change lines.

### 9.4 What the post-deploy window proves (and its caveats)

**No after figure is claimed from the pre-change corpus, and none can be.** The
before baseline is the committed W4 corpus (§ 9.2); the after figure is the
committed post-deploy run over `2026-12-31 14:54:00 → 2027-01-01 14:54:00` UTC
(§ 9.3):

> The before baseline is **68 of 78 never-started events (87.2 %) carrying
> `slot_id=unknown`**. In the post-deploy 24 h window the count is **1 of 14
> (7.1 %)**: 13 resolved from a live registry assignment or the unambiguous
> single-processing-slot snapshot, and the 1 remaining absence is countable
> (`slot_id_unavailable_reason=ambiguous_processing_slots`), with **0 blind**
> events (was 68). The resolution split sums exactly to the never-started total.

The window's anchor is the `2026-12-31 14:53:36` UTC proxy start (the first
whole minute after it is the window start, per § 9.3), which loaded build
`20102d822` — a tree that carries this change (commits `6816f4fcb`, `77a878e01`,
`32b10d07d`). Two honesty caveats bound the claim:

1. **The anchor restart was unattributed and batched.** Its attribution line
   records `source=manual actor=unknown reason=manual (no reason provided)`,
   and the loaded tree also carried other merged changes. Because this change
   is **observability-only** (no behaviour change — parent AC2), the epic's
   one-behaviour-change-per-restart rule does not require it to own a dedicated
   restart; the batched restart is a caveat on the *window's isolation* rather
   than a behaviour change introduced by this item. The measurement is a valid
   post-change, restart-free 24 h observation of the eviction-line attribution
   it exercises, and a strict isolated arm would need a fresh attributed
   restart (`start-proxy.sh --restart --reason "…"`) and a new restart-free
   window.
2. **Volume differs from W4.** The after window has 14 never-started events
   (of 180 post-acceptance aborts) against W4's 78 (of 94), so the comparison is
   on the share and the resolution split rather than the absolute count.

`LP-0MWM0CRPQ000E2LJ`'s declared 7-day arm remains **void** (truncated at
23 h 01 m by unattributed restarts — `docs/dev/abort-class-closure-verdict.md`
§ 0.1) and is not re-opened here; this measurement is recorded for the parent
ACs and in `docs/dev/measurement-windows.md`.

### 9.5 Observability-only (parent AC2)

The change is **observability-only**: it changes what the eviction *line says*,
not what the proxy *decides*.

- **No eviction decision changes.** The eviction reason, the outcome counter and
  the boolean return of the eviction sink are untouched (§ 8); neither resolver
  step raises, and no upstream `/slots` call is made on the eviction path.
- **No threshold changes.** The queue-wait budget
  (`local_dispatch_queue_wait_budget_seconds = 45`, § 6.1), the contention
  budget, the prefill deadline and every hard backstop keep their values.
- **No configuration value changes.** The three attribution commits
  (`6816f4fcb`, `77a878e01`, `32b10d07d`) touch only
  `proxy/proxy/admission_events.py`, `proxy/proxy/observability.py`,
  `proxy/scripts/analyse_never_started_mechanism.py`, their tests and this
  document — no `proxy/config.yaml` edit.
- **One change per restart (parent AC2).** The epic's rule budgets
  **behaviour changes** one per restart so each can be measured in isolation.
  This change carries **no behaviour change** — it is observability-only
  (above), so it neither needs nor claims a dedicated behaviour-change restart.
  It is also an isolated observability-only commit chain (`6816f4fcb`,
  `77a878e01`, `32b10d07d`, `2acae3b54`), which is why § 9.3 cannot reuse the W4
  corpus and why § 9.1's prospective reading is not a shortcut but the only
  available one. The window used for the after figure was anchored on the
  2026-12-31 14:53:36 restart; § 9.4 records that its anchor was unattributed
  and batched — a caveat on window isolation, not a behaviour change from this
  item.

