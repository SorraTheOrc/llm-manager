# Resident-prefix admission: staged rollout, observation and rollback

**Work item:** LP-0MVN1IQTF0037WTG (child LP-0MVN4LC7N005XH7P). Design and
rung-by-rung behaviour: `proxy/docs/routing.md` →
*Residency-aware admission ladder*.

## What ships, and where it is gated

| Knob (`server:`) | Shipped | `0` means | Notes |
|---|---|---|---|
| `local_resident_prefix_min_ratio` | `0.45` (tuned from `0.50`, `LP-0MXRHC70A0063RQW`) | residency gate disabled (predicted-ratio decision as before) | the broad rollback switch; one-line config revert to `0.5` for the pre-tune threshold |
| `local_unmeasured_residency_cold_enabled` | `true` | `false`/`0`/`off` restore the predicted-ratio fallback when nothing was measured | the narrow rollback switch (`LP-0MW81DFML006O5KL` / `LP-0MW81DJZ60049X5W`) |
| `local_session_tenants` | derived = `session_slot_pool_size` (`2` today; the key ships absent) | tenancy bound disabled | same-session re-entry always allowed |
| `local_session_tenancy_idle_seconds` | `180` (producer-confirmed think-gap hold) | — (non-positive/missing falls back to the 180 s default) | never longer than the 180 s no-progress watchdog; well inside the 900 s lease ceiling |

The ladder runs **only** for prompts above
`local_large_context_cold_cache_threshold` (38 000 in the base and fast
profiles, 42 000 in cheap); everything below it routes exactly as before.
Within that band a **measured-resident** basis keeps the warm cap
(`local_large_context_warm_cache_threshold`, 120 000), while an **unmeasured**
basis (`residency_source=unknown`) is treated as **cold**: above 38 000 tokens
the prompt skips local with `unmeasured_residency_cold` and follows the remote
chain (`LP-0MW81DFML006O5KL`). `local_idle_admit_enabled` /
`local_idle_admit_seconds` still apply and remain the **last ECONOMIC** rung, so
an idle GPU still serves cold work (`local_last_resort_*` stays the final rung,
reached only when no remote can serve the request).
`contention_queue_*` semantics are untouched: a request denied by the residency
gate or the tenancy bound never enters the queue (same as today's
`large_context_bypass`).

## Staged rollout (three steps, each observable)

1. **Land on `dev`** (this is what the item's commits do). Full suite green at
   the pushed tip — the dev-push pre-push gate owns execution; the cached
   evidence is read with
   `python3 .pi/skills/test/scripts/run_tests.py --summary --suite all --json`
   (never re-run ad hoc during implementation).
2. **Deploy via the release** (`/skill:ship release`, `dev` → `main`). The
   deploy instant is what arms the 24 h AC4 verification item
   (`LP-0MVN44XB0009M33K`) — landing on `dev` does **not** start that clock.
3. **First report cycle after deploy.** Run the usage analysis for the first
   full window and confirm the rollout is *actually on*:

   ```bash
   python3 .pi/skills/proxy-usage-analysis/scripts/analyze_proxy_usage.py \
     --hours 24 --output-dir ~/proxy-usage-reports/rollout
   ```

   Expect in `report.md` / the JSON summary:

   - the `## Residency-aware admission` section exists;
   - `residency_decisions` > 0 with a split across `residency_resident_admits`,
     `residency_evicted_denials` and (usually small) `residency_tenant_limit_denials`;
   - the per-session slot-owner churn table is populated for churned sessions;
   - `local_evictions` counts appear with reasons from the closed vocabulary
     (`lease_evicted`, `slot_assignment_freed`,
     `resident_prefix_evicted_by_tenant`, `tenancy_lease_expired`).

   **Absence of the section means the ladder is not emitting**
   (`routing_resident_prefix` lines) — that is a finding, not a pass. Check the
   provider log level and that the deployed config carries the three knobs.

## What to watch in the first cycle

| Signal | Where | Healthy | Investigate when |
|---|---|---|---|
| Resident admits vs evicted denials | `## Residency-aware admission` | resident admits dominate for multi-turn sessions | nearly all denials ⇒ either genuine churn or a residency-view bug (check `residency_source`) |
| `residency_source=unknown` share | same section, per-decision lines | small | large ⇒ stale snapshot (the ~1 s poller is not refreshing) — unmeasured is **cold** (`LP-0MW81DFML006O5KL`), so these prompts are refused locally above 38 000 tokens (`unmeasured_residency_cold` denials, remote fallback); either restore the snapshot or roll back with `local_unmeasured_residency_cold_enabled: false` |
| `residency_source=measured_last_dispatch` share | same section, per-decision lines | most resident decisions (the deployed b8782 build reports no per-slot `context_tokens`, so `measured` is rare) | `session_slot` dominating ⇒ no prior dispatch was captured (non-streaming clients, or `local_measured_cache_abort_enabled: 0`) |
| `measurement=measured` share | same section | tracks the two measured sources | absent everywhere ⇒ neither measurement source is live |
| `measurement=unavailable:*` breakdown | same section, per-decision lines | dominated by `no_prior_measurement` while the capture feature ramps up | `stale_view` large ⇒ the ~1 s `/slots` poller is not refreshing; `capture_disabled` large ⇒ the rollback switch is off (or the config cannot be read); `no_slot` large ⇒ genuine churn |
| Tenant-limit denials | `residency_tenant_limit_denials` | present but modest | dominating ⇒ the bound is too tight for the workload; raise `local_session_tenants` or lower the idle-lapse |
| Evictions | `local_evictions` by reason | roughly tracks disconnects/cancels | `tenancy_lease_expired` dominant ⇒ sessions are being abandoned silently (client-side problem, proxy is doing the right thing) |
| Remote spend | report summary, local vs remote | no step change | a large local→remote shift ⇒ the 0.5 default is too aggressive for this workload (see Risks in the parent item) |
| `prefill_deadline_exceeded` | error section | falling | rising ⇒ the 24 h AC4 verification (`LP-0MVN44XB0009M33K`) is the place to measure it properly |

## Measurement sources at admission (LP-0MVT2PY3J00077W6)

The deployed llama.cpp b8782 build no longer reports per-slot
`context_tokens`, so the live `/slots` measurement is unavailable in
production. Each `routing_resident_prefix` decision therefore reports the best
*available* measurement, labelled by `residency_source` and the additive
`measurement=` field:

| `residency_source` | Source | `n_past_actual` |
|---|---|---|
| `measured` | live `/slots` `context_tokens` (cached snapshot, ≤ 5 s old) | the reported context size |
| `measured_last_dispatch` | llama-server's own `prompt_progress` `total` for the session's most recent local dispatch (`proxy.measured_prefill` store, keyed `(model, session)`) | that dispatch's total |
| `session_slot` | ownership only — the sentinel rung | `none` (no numeric ratio) |
| `non_resident` / `unknown` | no slot of this session's / no fresh view | `none` |

Rung order: `measured` → `measured_last_dispatch` → `session_slot` →
`non_resident`/`unknown`. The middle rung fires only while the session still
owns a live slot and while capture is enabled, and it prices admission from
`min(n_past_actual, estimated_tokens)` reusable tokens rather than the old
implicit "everything is reused" assumption — so a **grown** prompt whose
measured reuse fell below `local_resident_prefix_min_ratio` is now denied with
`resident_prefix_insufficient`. That is the intended AC4 rule (a) signal (a
visible cold-prefill admission), not a regression.

**Known limits.** A buffered (non-streaming) local dispatch carries no `prompt_progress` events, so it records no measurement; and the stored
measurement is only valid while its session still owns the slot it was
captured against.

**What the number is.** The `measured_last_dispatch` total is the *previous*
prompt's size including that dispatch's decode, so the derived reuse ratio is
an upper bound on what this request will actually reuse — a useful warmth
estimate, not a promise that the whole prefix is still resident.

## What to read

Grep the resident decisions and read `residency_source` together with
`measurement=`:

```bash
grep -o 'residency_source=[a-z_]* measurement=[a-z:_]*' proxy.log | sort | uniq -c
```

- A **resident** decision whose source is `measured` or
  `measured_last_dispatch` reports `measurement=measured` with a **numeric**
  `reuse_ratio` whenever a prior measured dispatch exists for the
  `(model, session)` pair.
- A resident decision that cannot be measured reports `reuse_ratio=none` and
  says why: `unavailable:no_prior_measurement` or
  `unavailable:capture_disabled`.

**Which threshold decided it.** Each line also carries the additive
`threshold_applied=<cold|warm|none>` and `threshold_value=<n|none>` fields
(`LP-0MW81DHPH00650NY`), so an admission above the cold cap is attributable
without reconstructing the ladder: `threshold_applied=cold` is a prompt with
no measured residency (cold-priced, or denied for that reason), while
`threshold_applied=warm` is a measured-resident prompt served under the
120 000 warm cap. Grep them together with the basis:

```bash
grep -o 'residency_source=[a-z_]* measurement=[a-z:_]* threshold_applied=[a-z]*' \
  proxy.log | sort | uniq -c
```

**Two expected unmeasured cases — neither is a regression.**

1. **Buffered (non-streaming) dispatches.** `return_progress` is injected only
   into streaming requests, and llama-server emits `prompt_progress` only while
   streaming. A buffered local dispatch therefore carries no `prompt_progress`
   events and records no measurement, so the next decision for that session
   stays
   `residency_source=session_slot measurement=unavailable:no_prior_measurement`
   even though the slot really is warm. Clients that never stream (scripts,
   batch callers) contribute a persistent `no_prior_measurement` share that no
   amount of waiting will clear.
2. **Capture rolled back.** `local_measured_cache_abort_enabled: 0` stops both
   `return_progress` injection and capture, so every slot-owning resident
   decision reports `unavailable:capture_disabled` instead of
   `unavailable:no_prior_measurement`. That is the documented rollback,
   intended, not a regression — and it never fabricates a ratio (still
   `reuse_ratio=none`).

So read the `unavailable:*` split per cause: a large `no_prior_measurement`
share means "nothing was measured for these dispatches yet" (check whether a
buffered client dominates), while `capture_disabled` means the feature switch
is off.

**Invalidation (LP-0MVT2QFAP0082BKR).** The `(model, session)` entry is
cleared wherever that ownership ends, so a stale `total` cannot be re-reported
as a numeric reuse ratio:

| Event | Where | Scope cleared |
|---|---|---|
| eviction (every reclaim reason) | `router_helpers._record_local_eviction` | all models for the session |
| slot release / reassignment | `session._free_slot_assignment` | all models for the session |
| model switch (and a crashed-backend restart) | `lifecycle.ensure_model_loaded` | everything except the target model's names; **all** entries on a restart |

Clearing never raises and never changes a non-residency decision. Two
backstops remain: admission still requires live slot ownership, and the store
is keyed by `(model, session)` so a decision only ever reads the request's own
model. After an invalidation the next decision for that session reports
`measurement=unavailable:no_prior_measurement` instead of a ratio — the
honest non-measurement, not a fabricated one.

**Rollback.** Two switches, at different scopes.
`local_unmeasured_residency_cold_enabled: false` is the **narrow** one: it
restores only the unmeasured → predicted-ratio fallback (the pre-
`LP-0MW81DFML006O5KL` decision, logged `decision=admit_predicted` /
`skip_predicted` with `n_past_actual=none`) and leaves the residency gate itself
on. `local_resident_prefix_min_ratio: 0` is the **broad** one: it restores the
predicted-ratio decision everywhere (the gate off, so neither rung 2 nor the
unmeasured-cold rule is consulted); `local_measured_cache_abort_enabled: 0`
restores the pre-change `session_slot` behaviour while leaving the residency gate
itself on.

## Unmeasured-reason vocabulary (LP-0MVT2Q1SD009JLKD)

A decision that cannot be measured says **why**: every
`routing_resident_prefix` line carries exactly one `measurement=` value from a
closed vocabulary, so "the ladder cannot measure" is distinguishable from
"there is no slot to measure" and the unmeasured share of AC4 is attributable.

| `measurement=` | Trigger |
|---|---|
| `measured` | a real measurement (`measured` live `context_tokens`, or `measured_last_dispatch`) |
| `unavailable:capture_disabled` | slot-owning session, but `local_measured_cache_abort_enabled` is off — or the switch cannot be read (fail-open ⇒ capture not enabled) |
| `unavailable:no_prior_measurement` | slot-owning session, capture enabled, but nothing measured yet for `(model, session)` |
| `unavailable:no_slot` | a fresh view shows no slot of this session's (a measured zero) |
| `unavailable:stale_view` | the residency view is absent/stale (`residency_source=unknown`), or the decision was logged without residency facts (gate disabled) |

Precedence is deterministic (first match wins): `measured` →
`capture_disabled` → `no_prior_measurement` → `no_slot` → `stale_view`
(`provider.measurement_reason`). For a slot-owning session the capture
rollback wins over a missing prior measurement, so an operator can tell "the
feature is off" from "nothing was measured". `reuse_ratio=none` remains the
numeric-absent form for every non-measurement — the internal `0.0`/`1.0` gate
sentinels are never surfaced.

**Reading the split.** At steady state expect `measured` for resident
decisions. A rise in `no_prior_measurement` means streaming local dispatches
are not being captured (or are all non-streaming); `capture_disabled` means the
rollback switch is off; `stale_view` means the `/slots` snapshot is not being
refreshed; `no_slot` is genuine non-residency.

## Re-arming the 24 h AC4 window (re-arm #3, LP-0MVT2QYXI0025U6C)

The measurement gap is closed on `dev`, so the 24 h AC4 verification
(`LP-0MVN44XB0009M33K`) is unblocked and enters **re-arm #3**. Its window is
anchored to a **restart that loads the fix** — landing on `dev` does not start
that clock, because a running uvicorn does not reload code (see *Staged
rollout* above).

| Slice | Work item | Commit on `dev` |
|---|---|---|
| Admission measurement rung + `measurement=` grammar | `LP-0MVT2PY3J00077W6`, `LP-0MVT2Q1SD009JLKD` | `0e270c1f`, `0ff1d7fe` |
| Measurement invalidation (eviction / slot release / model switch) | `LP-0MVT2QFAP0082BKR` | `d463a35a` |
| Usage-report measured/unmeasured breakdown | `LP-0MVT2QHMU0008F2V` | `2d91ab27` |
| This document | `LP-0MVT2QW9P0054LX2` | `07d0ef40` |
| Regression + grammar suites | `LP-0MVT2PB6U007PKD1`, `LP-0MVT2PF1C008LAPB` | `5b2d5fb5`, `77291663` |

**Arming rule (authoritative).** The window starts at the **first whole minute
after the arming restart** (so the restart line itself stays outside the
window), runs exactly 24 h, and the run instant is the window end. A restart
*inside* the window invalidates it and re-arms against the next restart — the
same convention as re-arms #1 and #2 on `LP-0MVN44XB0009M33K`. Restart only
through the start-proxy skill (`/skill/start-proxy --restart`); never by
killing the proxy process, which also serves every other consumer.

**Check 1 — is the fix loaded?** A process started before the last fix commit
runs pre-fix code, and its decision lines carry **no** `measurement=` field at
all (the additive field simply does not exist in that process):

```bash
ps -eo lstart= -p "$(pgrep -f 'uvicorn proxy.server:app' | head -1)"   # process start
latest=$(git -C /home/rgardler/projects/llm log -1 --format=%cI origin/dev)
# process start older than $latest  =>  restart required before arming
grep -c 'measurement=' /tmp/proxy-startup.log   # 0 => pre-fix code is live
```

**Check 2 — the window is armed on fixed code.** After the restart, decisions
must carry the new grammar and the deployed config must show the capture
switch on:

```bash
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8000/health        # 200
grep -c 'residency_source=[a-z_]* measurement=' /tmp/proxy-startup.log        # > 0
grep -n 'local_measured_cache_abort_enabled:' proxy/config.yaml               # true
```

**Expected measurement shape (what a healthy window looks like).**

```bash
grep -o 'residency_source=[a-z_]* measurement=[a-z:_]*' proxy.log | sort | uniq -c
```

- at least some resident decisions report `residency_source=measured_last_dispatch
  measurement=measured` with a **non-zero numeric** `reuse_ratio` (not `none`,
  and not a fabricated `0.0000`/`1.0000`);
- the remaining unmeasured share is attributable — dominated by
  `measurement=unavailable:no_prior_measurement` while capture ramps up, with
  `unavailable:no_slot` for genuine non-residency, `unavailable:stale_view` if
  the `/slots` snapshot stops refreshing, and `unavailable:capture_disabled` if
  the rollback switch is off;
- in the report, `residency_decisions` equals
  `residency_measured_decisions` plus the sum of
  `residency_unmeasured_reasons`, and a window whose measured count is **0**
  is reported as an all-unmeasured finding rather than a silent zero.

A decision count that is non-zero while the measured count stays at **0** means
the rung is not reaching a captured dispatch — check that the workload is
streaming (buffered dispatches carry no `prompt_progress`) and that
`local_measured_cache_abort_enabled` is on. The soak itself, the verdict and
the classifier rewrite stay with `LP-0MVN44XB0009M33K` and
`LP-0MVQ4X1S30034BQ1`.

**Measured outcome (re-arm #6, 2026-11-17).** Re-arms #3, #4 and #5 were each
invalidated by restarts inside their windows and produced no measurement. The
first complete window after the fix was
`2026-11-16T15:21:00Z → 2026-11-17T15:21:00Z` (anchor restart
`2026-11-16T15:20:47Z`, pid 3720326, loaded build `79f53ac1`) and it **passed
both AC6 gates**: `residency_measured_decisions` **252** of 5,501 (the
all-unmeasured finding is resolved) and scheduling-attributed
`prefill_deadline_exceeded` **0** of 1 event, against re-arm #2's 22 of 99.
The `15:20:47` pin in that item's dated title is 13 s short: pin the **first
whole minute after** the restart, or the anchor's own `Logging initialised`
line falls inside the window. Full record:
[`slot-thrashing-investigation/findings.md`](slot-thrashing-investigation/findings.md)
§ *2026-11-17 Addendum (re-arm #6)*.

**Measured outcome (re-arm #7, 2026-11-29).** Re-arm #6's verdict carried two
qualifiers; both are now closed. The window
`2026-11-27T21:26:00Z → 2026-11-28T21:26:00Z` (anchor restart
`2026-11-27T21:25:28Z`, pid 2883701, loaded build `c9c3a2f` — a build that
carries the orphaned-marker fix `LP-0MWKWGLRT003AUG4`) is 24.0 h, 100 % covered
with no in-window restart markers and **not one** wedge line, and it passes both
AC6 gates **unqualified**: scheduling-attributed cancellations **0 of 8** events
(22 → 0 against re-arm #2), and the longest *stalled* `local_lease_active`
refusal window is **58 s** — longest window of any class 124 s — against the
180 s watchdog bound. Gate (ii) is no longer a throwaway script: it is
`proxy/scripts/analyse_local_lease_refusal_windows.py`, whose productive/stalled
split follows the producer decision recorded for the neighbouring
prefill-recovery AC (LP-0MVLHMCN6003GAMD AC1) and whose only number is the
watchdog bound itself, so the 60 s episode-gap convention the audit rejected is
gone. Full record:
[`slot-thrashing-investigation/findings.md`](slot-thrashing-investigation/findings.md)
§ *2026-11-28 Addendum (re-arm #7)*.

## Rollback

Single knob, no restart needed for the *decision* (config reload picks it up):

```yaml
server:
  local_resident_prefix_min_ratio: 0   # predicted-ratio decision everywhere
```

Then, if tenancy is the suspect rather than the residency gate:

```yaml
server:
  local_session_tenants: 0             # tenancy bound disabled
```

Both are the documented `0`-disables paths and are covered by
`proxy/tests/test_resident_prefix_config_docs.py` (the readers really do
behave that way, not just the comments). Eviction logging, snapshot-on-eviction
and the usage-report section stay active in both cases — they are observability,
not admission.

## What this rollout deliberately does not change

- `local_prefill_deadline_seconds` — owned by `LP-0MVN3KMGI009BZ0D` (90 → 120);
  the residency work neither reads nor rewrites it.
- `local_max_concurrent_prefills` — unchanged (prefill serialisation is a
  separate rolling decision, `LP-0MVGDUUV3001XFRJ`).
- `session_slot_pool_size` (the snapshot pool size) — unchanged; widening it to
  4 is evaluated separately in `LP-0MVN3KPEC007WWL5` (at 3 slots the per-slot
  context drops from 262,144 to 87,381 tokens, which excludes the long-context
  sessions this work is about).
