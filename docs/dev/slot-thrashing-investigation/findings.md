# Slot Thrashing Investigation Findings

**Date:** 2026-06-23
**Work Item:** LP-0MQR75QYM001HAUB (Slot thrashing reproduction & evidence)
**Parent:** LP-0MQR0780Z006TLX6 (Improve slot management)

## Executive Summary

Slot thrashing at the proxy level is **confirmed and reproducible**. With `pool_size=1` (the current production configuration) and ≥2 concurrent sessions, **95–98% of all turn transitions** result in a different session acquiring the slot — meaning a session's KV cache is almost certainly invalidated between every turn.

This is not a GPU-level issue; it's a proxy-level coordination gap. The `SlotLockCoordinator` serializes concurrent requests through the same asyncio.Lock, but between turns the lock is released and any waiting session can immediately acquire it. No ordering or affinity mechanism exists.

## Reproducibility

### Repro Script

A standalone, self-contained repro script is provided at:

```
docs/dev/slot-thrashing-investigation/repro.py
```

Usage:
```bash
python3 docs/dev/slot-thrashing-investigation/repro.py --sessions 4 --turns 10 --json
```

The script:
- Imports no production code; mirrors `SlotLockCoordinator` logic exactly
- Simulates N concurrent sessions making multi-turn requests with realistic timing
- Captures every lock acquire/release event with high-resolution timestamps
- Detects and quantifies inter-session slot stealing
- Reports gap windows, hold times, and estimated save/restore cost

### Requirements

- Python 3.10+
- No live GPU needed
- No test harness dependencies

## Evidence

### Steal Rate vs. Pool Size (4 sessions, 10 turns each)

| Pool Size | Steal Rate | Gap Window (avg) | Notes |
|-----------|-----------|-------------------|-------|
| 1 | 95–98% | ~0.03ms | **Production config** — near-total thrashing |
| 2 | 90% | ~7.8ms | Still severe: 2 slots for 4 sessions causes many collisions |
| 3 | 78% | ~6.3ms | Moderate improvement |
| 4 | 40% | ~5.9ms | Significant improvement: one slot per session |
| 8 | 43% | ~5.3ms | More slots than sessions doesn't help (hash collisions) |

### Steal Rate vs. Session Count (pool_size=1)

| Sessions | Steal Rate | Total Turns | Total Steals |
|----------|-----------|-------------|-------------|
| 1 | 0% | 10 | 0 |
| 2 | 95% | 20 | 19 |
| 4 | 98% | 40 | 39 |
| 8 | 98% | 40 | 39 |

### Lock Hold Times (pool_size=1, 4 sessions)

| Metric | Value |
|--------|-------|
| Min hold | ~10ms |
| Max hold | ~31ms |
| Avg hold | ~23ms |
| Overhead (save+restore) | ~10ms/turn |
| Overhead vs response time | 47–79% |

### Gap Window Analysis (pool_size=1, 4 sessions)

| Metric | Value |
|--------|-------|
| Min gap | ~0.004ms |
| Max gap | ~0.061ms |
| Avg gap | ~0.024ms |
| Median gap | ~0.025ms |

Gap windows are near-zero because asyncio's cooperative multitasking schedules the next waiting task immediately upon lock release. There is no OS-level preemption gap. The lock is released, and the next waiting `lock.acquire()` completes in the same event-loop iteration.

### Control: Single Session (pool_size=1, 1 session, 10 turns)

- **0 steals** — confirming the lock works correctly for single-session use.
- The session holds the same slot for all 10 turns with no interleaving.

## Analysis

### Why Thrashing Occurs

1. **pool_size=1** means all sessions hash to `slot_id=0` (SHA-256 mod 1 = 0)
2. **SlotLockCoordinator** creates one `asyncio.Lock` for slot_id=0
3. The lock serializes concurrent requests through slot 0
4. **But**: when a response is complete, the lock is released
5. **Between turns**: any waiting session can immediately acquire the lock
6. The cooperative asyncio event loop means the next scheduled task gets it — there's no ordering, affinity, or backoff

### Why pool_size>1 Helps (Partially)

With `pool_size=4`:
- Sessions distribute across 4 slots (via SHA-256 hash mod 4)
- Sessions on different slots don't contend
- But 4 sessions across 4 slots still has collisions (40% steal rate vs 98%)

With `pool_size > session_count`:
- No additional benefit — hash collisions still occur
- Extra slots don't help if no session is bound to them

### Cache Invalidation Cost

When a session loses its slot between turns:
1. The proxy must issue `POST /slots/{id}?action=save` to save current KV cache
2. Next time the session acquires the slot, it issues `POST /slots/{id}?action=restore` to reload cache
3. Both operations involve disk I/O and HTTP round-trips to llama-server
4. Configured timeout: `session_slot_timeout_seconds: 3.0`

**With 95–98% steal rate, every session pays save+restore cost on every turn** — even if no other session is actively using the GPU.

## Architectural Context

The proxy has three independent slot-related mechanisms:

| Mechanism | Location | Purpose |
|-----------|----------|---------|
| `SlotLockCoordinator` | `session.py:579` | asyncio lock per slot_id; serializes requests to same slot |
| Slot save/restore | `session.py:476-516` | KV cache persistence to disk via llama-server API |
| `_check_slot_availability` | `router_helpers.py:488` | Pre-route check of llama-server /slots endpoint |

The thrashing problem is in **`SlotLockCoordinator`** — not in slot save/restore (which works correctly) or slot availability check (which works correctly).

## Edge Cases and Boundary Conditions

### Inconclusive Reproduction

All runs were conclusive: thrashing is always reproducible with `pool_size=1` and ≥2 sessions.

### Race Condition Window

The gap between lock release and next acquire is typically **<0.1ms** — far smaller than any cache save/restore latency. This means:
- There is effectively no "safe window" where the original session can reclaim the slot
- Every session must save its cache, and the next session must restore/reload its own

### Worst-Case Analysis

Worst case: all 8 sessions active simultaneously, each making sequential multi-turn requests. Every turn of every session incurs save+restore overhead. With `session_slot_timeout_seconds: 3.0`, a single slow save can hold up all other sessions.

## Key Files (Touch Points)

The following sources were read during the investigation:

- `proxy/proxy/session.py` — `SlotLockCoordinator` (line 579), `_save_slot_snapshot` (line 498), `_restore_slot_snapshot` (line 476), `_slot_id_for_session` (line 526)
- `proxy/proxy/router.py` — slot lock acquire (lines 244, 811), slot save/restore (lines 758, 816, 983)
- `proxy/proxy/router_helpers.py` — `_check_slot_availability` (line 488)
- `proxy/config.yaml` — slot configuration (lines 206-209)
- `proxy/tests/test_slot_polling.py` — existing slot polling tests (not modified)

## Instrumentation Touch Points

The repro script (`repro.py`) is self-contained and mirrors `SlotLockCoordinator` logic without modifying production code. No permanent instrumentation was added to the proxy.

If a future implementation wishes to add runtime logging, the touch points would be:

1. `proxy/proxy/session.py` — `SlotLockCoordinator.acquire()` (line 579): add logging of acquire/release with session_id and timestamp
2. `proxy/proxy/session.py` — `_save_slot_snapshot()` (line 498): add logging of save start/end with slot_id and duration
3. `proxy/proxy/session.py` — `_restore_slot_snapshot()` (line 476): add logging of restore start/end with slot_id and duration

## Related Open Items

- **LP-0MQMC4MKY006J08E** (Prompt-cache / session reuse tests & small fixes) — directly related; F1 evidence confirms the cache-invalidation scenario this item aims to address
- **LP-0MQMC4MNU002QJK4** (Cleanup: slot-cache retention & cleanup script) — slot persistence is orthogonal but affects save/restore reliability
- **LP-0MQ0PYH8P008DLPJ** (Web based logging per slot) — instrumentation touch points identified above would support this

## Conclusion

Slot thrashing at the proxy level is **confirmed** for all tested configurations with `pool_size=1` and ≥2 concurrent sessions. The current `SlotLockCoordinator` provides mutual exclusion but does NOT provide session-level slot affinity, leading to near-100% cache invalidation between turns.

Reference data files:
- `repro.py` — Self-contained reproduction script
- This document — Analysis and findings

---

# 2026-08-07 Addendum: Slot save/restore ReadTimeouts persist under concurrent load

**Work item:** LP-0MSI1RWLM007N367 (Slot save/restore ReadTimeouts persist under concurrent load, ~1.8% of saves)
**Feature:** F1 — Confirm mechanism & document root cause (LP-0MSI5B1SW00222XV)
**Analysis basis:** live proxy logs `/var/log/llama-proxy/proxy.log*` and `llama-server.log*`, 2026-08-06

## Hypothesis under test

The parent plan's preliminary RCA: **slot save/restore requests to llama-server are
starved/queued behind busy slot work under concurrent load**, so the proxy's httpx
ReadTimeout fires at exactly the computed adaptive window. Free-slot saves complete in
~100ms; starved saves exceed the timeout; the next request re-attempts the doomed save
~30s later.

## Evidence (proxy logs, 2026-08-06 full day)

`scripts/slot-persistence-correlate.py --start "2026-08-06 00:00:00" --end "2026-08-07 00:00:00"`:

| Metric | Value |
|--------|-------|
| slot_save failed / success | 38 / 2178 (1.71%) |
| slot_restore failed / success | 19 / 1920 (0.98%) |
| Failures with ≥1 concurrent local stream | **52 of 57 (91%)** |
| Failures with no concurrent local stream | 5 |
| Max concurrent local streams at a failure | 3 |
| llama-server `prompt_save` lines | 21 (no timestamps — see below) |

### Finding 1 — Failures cluster under concurrent local load (confirmed)

52 of 57 failures occurred while ≥1 other local stream was active. Example windows:

- **01:57-01:58 (slot 2):** 3 consecutive failures at 01:57:19 / 01:57:50 / 01:58:15 with
  **4 concurrent local streams** (slots 0+2 busy). Meanwhile slot 0's session
  (`019fd490`) saves+restores completed in ~100ms each (e.g. 01:57:17,589 save →
  01:57:17,694 restore).
- **13:31-13:33 (slot 2):** 3 consecutive failures at 13:31:36 / 13:32:20 / 13:33:26 during
the heavy opencode-go fallback burst (4000+ `local_concurrency_limit` fallbacks counted
across the day's rotated proxy logs).
- **22:44-22:45 (slot 1, after the 22:23:59 restart):** restore failed 22:44:28, save failed
  22:45:07 while 3-5 local streams were active. The in-memory circuit breaker was cleared
  by the restart, so the first failures after restart were not suppressed.

### Finding 2 — Failures time out at EXACTLY the adaptive window (confirmed)

Consecutive failures within a burst repeat at the adaptive-timeout cadence: gaps of
25-70s (01:57:19→01:57:50=31s, 13:31:36→13:32:20=44s, 23:27:52→23:29:02=70s, 02:07:15→
02:07:48=33s), matching `3.0s + 0.001s/token × est_tokens` for est 22K-67K tokens. The
proxy **waits the full computed window before giving up** — the copy did not "fail fast",
it was starved for the entire window.

### Finding 3 — Circuit breaker works but is in-memory only (confirmed)

Bursts of exactly 3 failures are followed by a ~540s gap (01:58:15 → 02:07:15,
02:08:20 → 02:21:59), i.e. the 300s cooldown plus the ~240s of the three timeout waits.
After cooldown expiry the proxy retries — and fails again while load persists (02:07:15
→ 02:07:48 → 02:08:20 → cooldown → ...). The restart at 22:23:59 cleared the breaker,
which is why 22:44/22:45 failures reappeared.

### Finding 4 — llama-server logs lack timestamps (instrumentation gap)

llama-server logs 21 `prompt_save` lines (240-340 MiB KV serializations) but **no
timestamps**, so direct timing correlation is impossible from those logs alone. F1 adds
proxy-side elapsed-time instrumentation (`elapsed=`, `timeout=`, `busy=` fields on every
failed save/restore in `_call_slot_endpoint`) so subsequent windows can be quantified
precisely.

## Conclusion: save-starvation hypothesis CONFIRMED

The residual ReadTimeouts are **proxy-side timeout/coordination bound**: under concurrent
local load, llama-server serializes each KV-cache copy behind its slot work, the save is
starved for the entire adaptive window, and the proxy ReadTimeout fires. Free-slot saves
are near-instant; starved saves exceed the timeout. This matches all four parent RCA
findings and adds the load-correlation numbers above.

## Decision record (for F3 implementation)

1. **Busy-signal definition:** skip save/restore when the proxy-side local backend is
   under load. The signal is `local_active_queries > 0` (equivalently
   `active_sessions > 0` from `_slot_busy_state_snapshot`), i.e. **any other local stream
   active at the moment the persistence call would be issued**. Rationale: 91% of failures
   occur with ≥1 concurrent stream; the 5 no-load failures are the tail of bursts where the
   load had just drained.
2. **Timeout rebalance alone would NOT suffice.** The proxy already waits the full adaptive
   window before failing; raising the coefficient/cap would only extend the same doomed
   waits and re-introduce the GPU-wedge exposure LP-0MS91DHPZ001VWQO fixed. The load gate is
   the primary fix; the timeout rebalance is belt-and-braces only.
3. **Config shape (F3):** `session_slot_skip_when_busy: true` in `proxy/config.yaml`
   (enabled by the deployed config; the code gates only when the key is set true,
   so `_build_slot_context` is not coupled to ambient global state). Busy threshold
   derives from the proxy-side snapshot (F1 instrumentation, `active_sessions > 0`),
   applied in `_build_slot_context` so both save and restore paths are gated
   identically. Context-size gate and circuit breaker stay unchanged.

## Mitigation implemented (F3, 2026-08-07)

The approved recommendation (d) was landed in commit `9acfebc`:

- **Load-aware gate (primary):** `_build_slot_context` now returns `(None, None, timeout)`
  (skips save/restore, logs `reason=slot_busy`) when another local session is actively
  streaming — busy signal = `active_sessions > 0` from dispatch-lease state, with the
  requesting session's own lease excluded. Applied uniformly to save and restore.
- **Conservative timeout rebalance (belt-and-braces):** per-token coefficient 0.001 →
  0.0015; cap unchanged at 60s so the circuit breaker still trips within a bounded
  window (no GPU-wedge regression).
- **Unchanged:** context-size gate, adaptive timeout scaling, circuit breaker
  (3 failures → session-slot 300s cooldown), per-slot `SlotLockCoordinator` serialization.

Post-deploy confirmation: track the F4 7-day observation window via
`scripts/slot-persistence-failures.sh` / `slot-persistence-correlate.py`.

## F1 verification-deliverables

- **Instrumentation** in `_call_slot_endpoint`: failed save/restore logs `elapsed=`, `timeout=`,
  and `busy={active_queries, local_active_queries, active_sessions, slot_busy}`; success
  logs `elapsed=` at DEBUG.
- **Correlation script** `scripts/slot-persistence-correlate.py` (or use the
  `--json` output) reproduces the cadence/load analysis above from `/var/log/llama-proxy`
  for any future window.

---

# 2026-08-15 Addendum: 7-day post-fix observation window complete

**Work item:** LP-0MSI1RWLM007N367 (F4 observation window, parent AC2/AC3)

The 7-day post-fix window (2026-08-08 → 2026-08-14, fix released v0.1.11 on
2026-08-08) has elapsed. Full rows + analysis in
[`observation-log.md`](observation-log.md):

- **save failure rate 0.59%** (67/11267) vs 1.71% baseline → **−65.5%**
- **restore failure rate 0.06%** (6/10000) vs 0.98% baseline → **−93.9%**
- 79% of residual failures still cluster under ≥1 concurrent local stream
  (58/73) — same confirmed save-starvation mechanism at reduced rate.
- Residual ReadTimeouts are the **mid-request-onset class**: the load gate
  samples busy state at request start, but the save executes at request end,
  so concurrency that onsets during a request escapes the gate. This is the
  documented residual path; failures are bounded (≈⅓ baseline rate) with
  load context and a non-load residual (6 ConnectError during llama-server
  restarts + 1 restore-400 capacity error).
- **Verdict: parent AC2 satisfied via the bounded/residual-failures branch**
  of the exit criteria (explicit rationale + load context, vs the ~1.8%
  baseline). AC3 verification evidence posted as a work-item comment.

---

# 2026-10-24 window replay: residency-aware admission (executable evidence)

**Work item:** LP-0MVN1IQTF0037WTG (child LP-0MVN4LB5W005WJ71, AC7 integration
half). Driver: `proxy/scripts/replay_prefill_occupancy.py` (new
`--residency-replay` / `--window-fixture` modes); tests:
`proxy/tests/test_prefill_thrash_replay_2026_10_24.py`.

The replay feeds every captured attempt through the **production** ladder
(`provider._should_skip_local` + `proxy.residency.ResidencyView`), not a copy of
its logic, so these numbers cannot drift from the shipped decision.

## 1. The divergence case, measured both ways

`proxy/tests/fixtures/slot_thrash_2026-10-24/tasks_92383_92422.log` (sanitised
extract of `/var/log/llama-proxy/llama-server.log-2026-10-25`, pid 41395):

| task | slot | prompt tokens | `n_past` (measured reuse) | reuse ratio | ladder verdict |
|---|---|---|---|---|---|
| 92383 | 0 | 49,103 | 738 | 1.5 % | **`resident_prefix_insufficient`** |
| 92422 | 1 | 49,103 | 49,103 | 100 % | **admit** |

The same prompt, seconds apart, measured cold then fully resident: slot churn,
not GPU incapacity. Predicted-ratio pricing (sidecar 0.99) admitted the first
attempt and burned its whole prefill deadline; the residency gate refuses it and
keeps the retry.

## 2. The pinned window, replayed end to end

`proxy/tests/fixtures/prefill_thrash_2026_10_24.jsonl` (2026-10-24
18:38–23:47 UTC, 1,978 local admission attempts):

```
attempts replayed:                1978
  over the cold budget:           1960
  admitted:                         51
  idle-exempt (reported apart):     33
  resident_prefix_insufficient:   1927
over-budget cold admissions:         0 (must be 0)
```

Zero over-budget cold admissions without a resident prefix. The 33 idle-exempt
admissions (`route=idle_bypass`) are reported separately: an idle GPU spends
capacity that would otherwise be wasted, so they are not violations — but they
must stay visible, hence the separate bucket. The 18 remaining admits are
prompts below the 25,000-token budget, which route local as before.

Modelling note: the capture has no per-slot prefill progress
(`prefill_tokens_computed: null` — the `/slots` unobservability documented in
`LP-0MUXTW4MD003TVIC`), so each attempt is replayed as what it measured: a
session owning no slot, i.e. a measured zero prefix. That is the conservative
assumption for an AC whose claim is "cold prompts above the budget from
non-resident sessions are never admitted".

# 2026-10-28 Addendum: 24 h AC4 verification (re-arm #2) — FAIL (attribution blind)

**Work item:** LP-0MVN44XB0009M33K (follow-up of LP-0MVN1IQTF0037WTG AC4/AC5).
**Verdict: FAIL / not pass.** The window-scoped measurement succeeded, but the
AC7 observability check failed as a *finding* (all residency decisions
unmeasured), which AC7 defines as "never a pass". This addendum supersedes the
2026-10-24 numbers as the current measurement; the 2026-10-24 figures below
remain **historical reference only**, never a baseline.

## Window (restart-free, attested)

The first pinned window (`2026-10-26T21:02:00Z → 2026-10-27T21:02:00Z`) was
invalidated by two proxy restarts inside it (`2026-10-27T09:33:12Z` pid
3775724 and `2026-10-27T10:16:12Z` pid 3791954, both `source=manual
actor=unknown`). Re-armed per producer decision A to the latest restart + 24 h:

- **Measured window:** `2026-10-27T10:17:00Z → 2026-10-28T10:17:00Z` (start =
  first whole minute after the 10:16:12 restart).
- **Restart-freedom:** PID 3791954, `ps -o lstart` = `Tue Oct 27 10:16:11
  2026`, continuous uptime `1-00:23:07`; the only restart marker in the six
  overlapping files is the 10:16:12 anchor, **before** the window start.
- **Code identity:** shared checkout tip `1908f431` at run; ladder
  (`_should_skip_local` + `ResidencyView` + `routing_resident_prefix`) present;
  config `local_resident_prefix_min_ratio: 0.5`,
  `local_cold_prefill_budget_tokens: 25000`,
  `local_prefill_deadline_seconds: 120`.

## Corrected capture invocation (the documented one omitted `--log`)

`capture_prefill_thrash_window.py` requires `--log`; the earlier snippet in the
work item omitted it. The working, window-scoped invocation (every disjoint
file, including the daily rotation) is:

```bash
python3 proxy/scripts/capture_prefill_thrash_window.py \
  --start "2026-10-27 10:17:00" --end "2026-10-28 10:17:00" \
  --log /var/log/llama-proxy/proxy.log.2026-10-27_10 \
  --log /var/log/llama-proxy/proxy.log.2026-10-27_16 \
  --log /var/log/llama-proxy/proxy.log-2026-10-28_00 \
  --log /var/log/llama-proxy/proxy.log.2026-10-27_22 \
  --log /var/log/llama-proxy/proxy.log.2026-10-28_04 \
  --log /var/log/llama-proxy/proxy.log \
  --out /tmp/ac4_window_rearm2.jsonl
python3 proxy/scripts/replay_prefill_occupancy.py x \
  --window-fixture /tmp/ac4_window_rearm2.jsonl
```

## Measured result

| Metric | Value |
|---|---|
| `prefill_deadline_exceeded` | **99** (user 85 / audit 14) |
| Wasted prefill tokens | **750,042** (overstated per LP-0MVODJ3P6000AIUM: fields recomputed post-hoc) |
| `prefill_budget_exceeded` refusals | 2,546 |
| Provider exhaustion / upstream 503 | 483 / 100 |
| `residency_decisions` | 3,607 (**measured 0 / unmeasured 3,607**) |
| `residency_resident_admits` | 0 |
| `residency_evicted_denials` | 2,113 |
| `residency_tenant_limit_denials` | 15 |
| slot-owner churn | 31 of 100 sessions |

**AC4 split** (join: same session's most recent `routing_resident_prefix` at/
before each deadline event + the `local_eviction` owner at/around it; ambiguous
events are counted separately and NOT attributed — conservative):

| Class | Count |
|---|---|
| Scheduling-attributed (rule b only; rule a unevaluable) | 22 |
| Ambiguous (no join / owner `none`) | 57 |
| Genuine GPU-speed miss | 20 |

**Window-scoped baseline** (capture → replay through the real ladder):
12,105 attempts, 136 deadline-cancelled, ~631,946 wasted tokens modelled;
replay → 11,238 over budget, 11,224 `resident_prefix_insufficient`, 881
admitted, 14 idle-exempt, **0 over-budget cold admissions (must be 0)**.

## Why FAIL — AC7 finding is decisive

The usage report's `## Residency-aware admission` section and churn table
render, but **every one of the 3,607 decisions is unmeasured**: even
`decision=admit` / `residency_source=session_slot` (234 resident decisions)
logs `n_past_actual=none / reuse_ratio=none`. AC7 states that "decisions logged
but all unmeasured is a finding (ladder not emitting), never a pass". As a
consequence, AC4 rule (a) (`reuse_ratio < 0.5`) could not fire for any of the
99 events; 57 events are ambiguous and the ≥ 90 % reduction claim cannot be
computed rigorously against a window-scoped scheduling-attributed baseline.

AC6 gate (ii) — no `local_lease_active` refusal window longer than the 180 s
watchdog — is **met on a per-session basis** (52 refusals; max
`queued_duration` 60.09 s; max per-session refusal span 79.8 s), with one
aggregate multi-session contention episode of 181 s flagged as marginal.

Follow-up: **LP-0MVRZXPH70025ZNR** (`discovered-from:LP-0MVN44XB0009M33K`) —
populate the measured prefix at admission so AC4 rule (a) and AC7 become
evaluable; the 24 h verification re-runs on a fresh restart-free window after
it lands.

## Re-arm #3 — the attribution gap is closed (LP-0MVRZXPH70025ZNR)

The follow-up landed on `dev` on 2026-10-30 (`0e270c1f`, `0ff1d7fe`,
`d463a35a`, `2d91ab27`, `07d0ef40`, with the regression suites `5b2d5fb5`,
`77291663`). The change is measurement-only — no residency threshold, tenancy
bound or pricing rule moved:

- a new rung between the live `/slots` `context_tokens` measurement and the
  ownership-only `session_slot` sentinel reports the last measured dispatch's
  `total` for the `(model, session)` pair as
  `residency_source=measured_last_dispatch` with a **numeric**
  `n_past_actual` / `reuse_ratio`;
- every decision now carries an additive `measurement=` field: `measured`, or a
  closed unmeasured reason (`unavailable:no_slot`,
  `unavailable:no_prior_measurement`, `unavailable:stale_view`,
  `unavailable:capture_disabled`), so `reuse_ratio=none` is no longer the only
  signal;
- captured measurements are invalidated on eviction, slot release and model
  switch, and the rung requires live slot ownership, so a stale ratio cannot be
  fabricated;
- the usage report's `## Residency-aware admission` section reports
  `residency_measured_decisions` plus a per-reason `residency_unmeasured_reasons`
  breakdown, so the "decisions logged but all unmeasured" condition that made
  this window a FAIL is now a visible finding rather than a silent zero.

**Re-arming rule (unchanged in spirit, restated):** the 24 h window starts at
the first whole minute after a proxy restart that loads the fix (a running
uvicorn does not reload code), runs exactly 24 h, and the run instant is the
window end. Arming is performed through the start-proxy skill, never by killing
the proxy. The full procedure, the arming evidence to record and the expected
measurement shape for re-arm #3 are in
[`docs/dev/resident-prefix-rollout.md`](../../resident-prefix-rollout.md) §
*Re-arming the 24 h AC4 window (re-arm #3)*.

**Status:** re-arm #2 is a FAIL and its numbers above remain the reference for
the *failure* it diagnosed (all-unmeasured decisions). Re-arms #3, #4 and #5
never produced a measurement: each was invalidated by restarts inside its
window. The first complete measurement after the fix is the **2026-11-17
addendum (re-arm #6)** at the end of this file.

# 2026-11-17 Addendum: 24 h AC4 verification (re-arm #6) — PASS, with two documented qualifiers

**Work item:** LP-0MVN44XB0009M33K (follow-up of LP-0MVN1IQTF0037WTG AC4/AC5/AC6).
**Verdict: PASS** — both AC6 gates are met: (i) the scheduling-attributed
`prefill_deadline_exceeded` count fell **100 %** (22 → 0, same classifier as
re-arm #2) against a window-scoped baseline; (ii) no `local_lease_active`
refusal window attributable to the lease watchdog exceeded 180 s. Two
qualifiers are recorded below and must travel with the verdict:

1. **The window's last 56 min had the local route closed by an unrelated
   orphaned-prefill-marker wedge** (`LP-0MWKWGLRT003AUG4`, filed
   `critical`/`open` on 2026-11-17T16:21Z). It is not a restart, so the
   window stays valid, but it depresses the report's local-utilisation figures
   and is the sole cause of the four `local_lease_active` refusal windows
   longer than 180 s (all of which belong to that defect, not to this ladder).
2. **The re-arm #6 title pinned a 13 s-short window.** The title's
   `2026-11-16T15:20:47Z → 2026-11-17T15:20:47Z` starts at the raw restart
   instant, so the anchor restart's own `Logging initialised … pid=3720326`
   (15:20:49) sat *inside* it — which AC2's evidence rule forbids. Measured
   window therefore re-pinned to the whole minute after the restart
   (`15:21:00 → 15:21:00`), the arming rule in
   [`../measurement-windows.md`](../measurement-windows.md) § 1; both pins are
   recorded.

This supersedes re-arm #2's FAIL as the current measurement. The 2026-10-24
figures below stay **historical reference only** and are never a baseline.

## Window (restart-free, attested)

- **Measured window:** `2026-11-16T15:21:00Z → 2026-11-17T15:21:00Z`
  (24.0 h; run instant = window end, run started 2026-11-17T18:17Z).
- **Anchor restart:** `2026-11-16T15:20:47Z`, PID **3720326**,
  `ps -o lstart -p 3720326` → `Mon Nov 16 15:20:47 2026`, `etime`
  `1-03:05:16` at run — continuous uptime covering the whole window.
  Attribution: `Proxy restart attribution: source=manual actor=unknown
  reason=LP-0MW7V14DN007F127: group-2 validation restart (cold-regime ETA +
  deadline token capacity)`.
- **Restart-freedom:** `Logging initialised … pid=` / `Rotated previous proxy
  log aside` / `Starting LLama Proxy Server` occur **only** in the first three
  lines of `proxy.log.2026-11-16_15` at `15:20:48`–`15:20:49` — before the
  window start. **0** such markers inside the window.
- **Log file set** (disjoint, first→last timestamps, coverage **24.0 h of
  24.0 h, 100 %** via `scripts/proxy_usage_window_archive.py coverage`):

| File | First → last | Lines |
|---|---|---|
| `proxy.log.2026-11-16_15` | 15:21:00 → 21:20:47 | 155,296 |
| `proxy.log-2026-11-17_00` | 21:20:48 → 00:00:03 | 62,202 |
| `proxy.log.2026-11-16_21` | 00:00:05 → 03:20:46 | 28,776 |
| `proxy.log.2026-11-17_03` | 03:20:48 → 09:20:46 | 45,875 |
| `proxy.log.2026-11-17_09` | 09:20:52 → 15:20:51 | 71,039 |

Raw segments were archived before retention rotated them away
(`~/proxy-usage-reports/ac4-rearm6/raw`, SHA-256 in `SHA256SUMS`,
`manifest.txt` appended by `run-window`). Naming trap unchanged:
restart-driven asides are `proxy.log.<YYYY-MM-DD_HHMMSS>`, size-driven
rotations `proxy.log.<YYYY-MM-DD_HH>`; the daily rotation lands as
`proxy.log-<YYYY-MM-DD>_00` (plain) even when later gzipped.

## Preconditions (AC1)

- **Loaded build:** the checkout tip at the restart instant —
  `79f53ac1aaa2c9527cf91f813867972c55db1928` (`2026-11-16 15:09:39`,
  `LP-0MW8EAT60003Z28H`), process `cwd` `/home/rgardler/projects/llm/proxy`.
  Checkout tip **at run time** is `de5c4aa16` (`2026-11-17 10:54:20`) — the
  shared checkout moves without a restart, so the tip is *not* the loaded code.
- **Ladder present in the loaded tree:** `RESIDENCY_SOURCE_MEASURED_LAST_DISPATCH`
  (×4) and `resolve_resident_prefix` in `proxy/proxy/provider.py`.
- **Config in the loaded tree** (`proxy/config.yaml` at `79f53ac1`):
  `local_resident_prefix_min_ratio: 0.5`, `local_session_tenants: 2`,
  `local_cold_prefill_budget_tokens: 25000`,
  `local_admission_guard_budget_safety_fraction: 0.95`,
  `local_prefill_deadline_seconds: **180**`,
  `local_measured_cache_abort_enabled: true`. The 120 s value quoted in the
  work item's AC text is stale: the deadline was deliberately widened
  120 → 180 s by `LP-0MW1V0LPM000QLUC` (`31c84215`, 2026-11-04) and the live
  deadline events log `deadline=180s`. The 0.5 ratio threshold AC4 rule (a)
  depends on is unchanged.

## Measured result (AC3, AC7)

`analyze_proxy_usage.py --start "2026-11-16 15:21:00" --end "2026-11-17
15:21:00"` — 406 sessions, 15,515 requests (3,760 local / 11,755 remote),
581,870,906 logged tokens, 110,396 lines parsed / 0 skipped.

| Metric | re-arm #2 (2026-10-28) | **re-arm #6 (this window)** |
|---|---|---|
| `prefill_deadline_exceeded` | 99 (user 85 / audit 14) | **1** (user 1 / audit 0) |
| Wasted prefill tokens | 750,042 | **228** |
| `prefill_budget_exceeded` refusals | 2,546 | 2,269 |
| Provider exhaustion / upstream 503 | 483 / 100 | 339 / 1 |
| `residency_decisions` | 3,607 | **5,501** |
| — measured | **0** | **252** |
| — unmeasured | 3,607 | 5,249 (`no_slot` 2,958 · `no_prior_measurement` 1,231 · `stale_view` 1,060) |
| Resident admits (`decision=admit`) | 0 | **1,459** (231 with a measured ratio ≥ threshold) |
| `resident_prefix_insufficient` denials | 2,113 | 2,979 (21 with a measured prefix, 2,958 with no slot) |
| `tenant_limit` denials | 15 | 3 |
| `local_eviction` (post-acceptance 176) | 16 | 559 (`tenancy_lease_expired` 337, `slot_assignment_freed` 215, `lease_evicted` 7) |
| Slot-owner churn | 31 of 100 sessions | 130 of 186 sessions |

- **Waste caveat (unchanged, LP-0MVODJ3P6000AIUM):** `wasted_prefill_tokens`
  recomputes the event's token fields post-hoc and therefore **overstates**
  the real discard; 228 is an upper bound, reported with this caveat rather
  than re-derived.
- **AC7 verdict:** the `## Residency-aware admission` section renders with all
  five counters and the churn table, and **252 decisions carry a numeric
  measured ratio** (median 100 % for admissions, median 20.7 % / p10 18.5 % /
  max 49.1 % for the 21 measured evicted denials). The re-arm #2
  "decisions logged but all unmeasured" finding — which AC7 defines as never a
  pass — is **resolved**. The 4.6 % measured share is dominated by
  `no_slot` (genuine non-residency, 56.4 % of decisions) and
  `stale_view`/`no_prior_measurement` while capture ramps up.
- **Local route wedge inside the window (qualifier 1):** from
  `2026-11-17T14:24:42.884Z` the log emits
  `local_dispatch_denied … records_total=0 … prefill_in_flight=1` (152 times
  through the window end) — an orphaned in-flight marker counted by the
  dispatch gate (`LP-0MWKWGLRT003AUG4`). No restart is involved, so the window
  is valid, but the report's local-utilisation figures for the last 56.3 min
  (3.9 % of the window) reflect a closed local route, not a scheduling
  decision. The single deadline event precedes the wedge by 4.6 h.

## AC4 split — scheduling-attributed cancellations

Join rule (unchanged from re-arm #2, conservative): for the event's session,
the most recent `routing_resident_prefix` at/before the event is the
**admission**, the `local_eviction` line at the event is the **owner at
deadline**; `reuse_ratio=none` leaves rule (a) unevaluable. Ambiguous events
are counted separately and **never** in the numerator.

| Class | Count |
|---|---|
| Scheduling-attributed (rule a: `reuse_ratio < 0.5`; rule b: owner changed) | **0** |
| Ambiguous / unevaluable (rule a unmeasured, rule b negative) | **1** |
| Genuine GPU-speed miss (declared out of scope) | 0 |

The one event, traced end to end:

- **Admission** `2026-11-17 09:47:49.654` — `decision=admit
  n_past_actual=none reuse_ratio=none slot_owner_session=herdr-1794900481-910524-32268
  residency_source=session_slot measurement=unavailable:no_prior_measurement
  threshold_applied=warm threshold_value=120000 … estimated_tokens=43319
  new_tokens=0` — a **warm resident admit** into the session's own slot, i.e.
  the ladder did what it is supposed to do; rule (a) is unevaluable because no
  measurement had been captured for the pair yet.
- **Deadline** `2026-11-17 09:50:49.964` — `prefill_deadline_exceeded
  deadline=180s`, `lease_released reason=prefill_deadline`,
  `local_eviction reason=lease_evicted slot_owner_session=herdr-1794900481-910524-32268`
  — the **same owner**, so rule (b) is negative.
- **Cause (spot evidence)** `cold_sample_abandoned total=46314 cache=9444
  processed=34017 time_ms=153371` (≈ 222 prefill tok/s) and
  `prefill_wait_exceeds_threshold … waited=30s progress=0`: the prompt never
  reached the resident prefix in time, i.e. a throughput/ETA-projection miss on
  a 46 k-token cold prefill, not a reuse or eviction defect.

⇒ **Scheduling-attributed = 0.** Rule (a) misfires on unmeasured admissions
are the exact class re-arm #2 could not distinguish; here the sole candidate
is decidable by rule (b) and it is *not* scheduling-attributed.

## Window-scoped baseline and reduction (AC5)

```bash
# 1. capture every window file (the documented snippet must pass --log per file)
python3 proxy/scripts/capture_prefill_thrash_window.py \
  --start "2026-11-16 15:21:00" --end "2026-11-17 15:21:00" \
  --log /var/log/llama-proxy/proxy.log.2026-11-16_15 \
  --log /var/log/llama-proxy/proxy.log-2026-11-17_00 \
  --log /var/log/llama-proxy/proxy.log.2026-11-16_21 \
  --log /var/log/llama-proxy/proxy.log.2026-11-17_03 \
  --log /var/log/llama-proxy/proxy.log.2026-11-17_09 \
  --out ~/proxy-usage-reports/ac4-rearm6/ac4_window_rearm6.jsonl
# 2. replay the same window through the real ladder
python3 proxy/scripts/replay_prefill_occupancy.py x \
  --window-fixture ~/proxy-usage-reports/ac4-rearm6/ac4_window_rearm6.jsonl
```

- **Capture:** 18,578 local admission attempts, 2 deadline-cancelled, ~228
  wasted tokens modelled.
- **Replay:** 15,426 over the cold budget, 15,418
  `resident_prefix_insufficient`, 3,160 admitted, 8 idle-exempt,
  **0 over-budget cold admissions (must be 0 ✓)**.
- **Reduction:** scheduling-attributed cancellations **22 → 0 = 100 %**, above
  the ≥ 90 % AC6 gate. Total deadline events **99 → 1 = −99.0 %**. Both
  comparisons use the identical classifier and the same 24 h window shape; the
  re-arm #2 figure (22) is the last *complete* measurement, and the
  window-scoped replay above is the re-anchored baseline AC5 requires.

## AC6 gates

| Gate | Result | Evidence |
|---|---|---|
| (i) ≥ 90 % reduction in scheduling-attributed cancellations | **MET** (100 %) | 22 → 0; 0 of 1 events attributed |
| (ii) no `local_lease_active` refusal window > 180 s watchdog bound | **MET** — with qualifier 1 | 589 refusals over 66 sessions; 99 continuous episodes (consecutive refusals ≤ 60 s apart, broken by any local admission), **max 123.6 s, none > 180 s**; every lease released within the bound (`prefill_eta_exceeded` at 47.6 s / 37.5 s, `prefill_deadline` at 180.1 s); max `queued_duration` 30.0 s |

**Why gate (ii) needs the qualifier.** Two looser readings of "refusal window"
do exceed 180 s and are reported rather than hidden:

- per-session first→last refusal span: 7 sessions > 180 s, max **918.3 s** —
  but 3 of those are *two* isolated refusals separated by ≥ 10 min of normal
  local service (918.3 s, 644.0 s, 366.3 s with 2/0/5 local admissions in
  between), which is contention, not a refusal window.
- episodes under a 180 s gap: 4 episodes > 180 s (**231.2 / 455.6 / 533.8 /
  824.6 s**), every one of them starting at 14:50–15:17 on 2026-11-17, i.e.
  **inside the orphaned-marker wedge** of qualifier 1. The wedge denies *every*
  session's local dispatch (`records_total=0 prefill_in_flight=1`), so these
  are wedge evidence, not lease-watchdog evidence; 523 of the 589
  `local_lease_active` refusals fall in the wedge period.

An **unqualified** gate (ii) therefore requires the wedge fix
(`LP-0MWKWGLRT003AUG4`) and a fresh restart-free window; that is a separate
defect and does not re-open the residency-ladder verdict.

## Reusable recipe (differences from re-arm #2)

1. Anchor the window at the **first whole minute after** the restart, not at
   the restart instant — otherwise the anchor's own `Logging initialised` line
   lands inside the window and fails AC2's own evidence rule.
2. Use `scripts/proxy_usage_window_archive.py coverage|archive|run-window`
   rather than hand-rolled `grep`: it proves 24.0 h/100 % coverage, verifies
   the archived copies byte-for-byte and appends a manifest with the exact
   command and headline numbers.
3. Re-enumerate the file set at run time — this window needed five files, two
   of them size rotations (`…_21`, `…_03`, `…_09`) and one daily rotation
   (`proxy.log-2026-11-17_00`), none of which is predictable from the previous
   window's list.
4. Attribute the tail of the window before trusting an operational gate: an
   unrelated wedge can dominate `local_lease_active` counts without touching
   the metric under test.

# 2026-11-28 Addendum: 24 h AC4 verification (re-arm #7) — PASS, both gates unqualified

**Work item:** LP-0MVN44XB0009M33K (follow-up of LP-0MVN1IQTF0037WTG AC4/AC5/AC6).
**Verdict: PASS** on a window that contains **no orphaned-marker wedge**, with
both AC6 gates met unqualified:

1. **Gate (i)** — scheduling-attributed `prefill_deadline_exceeded` cancellations
   **22 → 0 = 100 %** reduction (≥ 90 % required).
2. **Gate (ii)** — the longest *stalled* `local_lease_active` refusal window is
   **58 s** (longest window of any class 124 s), **none over the 180 s watchdog
   bound**. Measured with `proxy/scripts/analyse_local_lease_refusal_windows.py`,
   which replaces the throwaway `/tmp` scripts and the 60 s episode-gap
   convention the re-arm #6 audit rejected as not reproducible.

Re-arm #6's two qualifiers are both closed by this run: the orphaned-marker
wedge (`LP-0MWKWGLRT003AUG4`) did not occur once in 24 h on a build that carries
its fix, and gate (ii) is now a scripted measurement with no tuned constant.

This supersedes re-arm #6 as the current measurement. The 2026-10-24 figures
remain **historical reference only** and are never a baseline.

## Window (restart-free, attested)

- **Measured window:** `2026-11-27T21:26:00Z → 2026-11-28T21:26:00Z` (24.0 h;
  run instant = window end, run started 2026-11-29T04:2xZ).
- **Anchor restart:** `2026-11-27T21:25:28Z`, PID **2883701**,
  `ps -o lstart -p 2883701` → `Fri Nov 27 21:25:28 2026`, `etime`
  `1-07:07:02` at run — continuous uptime covering the whole window.
  Attribution: `Proxy restart attribution: source=manual actor=unknown
  reason=LP-0MWM0CPQN009SHJR retry-outcome deploy — opens V2 window
  LP-0MWM0CQDM004M2BQ, >=48h restart-free`. One window, many measurements:
  V2 (`LP-0MWM0CQDM004M2BQ`) is armed against a ≥ 48 h span from the same
  anchor and has not yet run; this addendum is the 24 h slice of it.
- **Restart-freedom:** `Logging initialised … pid=` / `Rotated previous proxy
  log aside` / `Starting LLama Proxy Server` occur only at
  `21:25:29`–`21:25:31` — before the window start. A scan of **every**
  `proxy.log*` file for in-window markers returns **0**.
- **Log file set** (disjoint, coverage **24.0 h of 24.0 h, 100 %**, no gaps, via
  `scripts/proxy_usage_window_archive.py coverage --json`):

| File | First → last | Lines |
|---|---|---|
| `proxy.log-2026-11-28_00.gz` | 21:26:00 → 00:00:18 | 107,446 |
| `proxy.log.2026-11-27_21` | 00:00:19 → 03:25:17 | 66,359 |
| `proxy.log.2026-11-28_03` | 03:25:34 → 09:25:31 | 128,385 |
| `proxy.log.2026-11-28_09` | 09:25:37 → 15:25:36 | 253,257 |
| `proxy.log.2026-11-28_15` | 15:25:37 → 21:25:36 | 275,439 |
| `proxy.log-2026-11-29_00` | 21:25:37 → 21:25:59 | 318 |

Naming trap unchanged: restart-driven asides are
`proxy.log.<YYYY-MM-DD_HHMMSS>` (`…_212525` here, wholly before the window),
size-driven rotations `proxy.log.<YYYY-MM-DD_HH>`, and the daily rotation lands
as `proxy.log-<YYYY-MM-DD>_00`.

## Preconditions (AC1)

- **Loaded build:** the checkout tip at the restart instant —
  `c9c3a2f49935e1776dddfb5ed12b92ba662e23b2` (`2026-11-27 21:06:02`,
  `LP-0MWM0CPQN009SHJR`), process `cwd` `/home/rgardler/projects/llm/proxy`.
  Checkout tip **at run time** is `c98be6c3e` (`2026-11-28 23:15:48`) — the
  shared checkout moves without a restart, so the tip is *not* the loaded code.
- **Ladder present in the loaded tree:** `RESIDENCY_SOURCE_MEASURED_LAST_DISPATCH`
  (×5) and `resolve_resident_prefix` in `proxy/proxy/provider.py`.
- **Config in the loaded tree** (`proxy/config.yaml` at `c9c3a2f`):
  `local_resident_prefix_min_ratio: 0.5` (:1547), `local_session_tenants: 2`
  (:1591), `local_max_concurrent_prefills: 1` (:1967),
  `local_cold_prefill_budget_tokens: 25000` (:2508),
  `local_admission_guard_budget_safety_fraction: 0.95` (:2571),
  `local_prefill_deadline_seconds: 180` (:2604),
  `local_measured_cache_abort_enabled: true` (:2871). The AC text's 120 s
  deadline is stale: it was widened 120 → 180 s by `LP-0MW1V0LPM000QLUC`
  (`31c84215`, 2026-11-04) and live deadline events log `deadline=180s`.
- **Orphaned-marker fix present in the loaded tree** (`LP-0MWKWGLRT003AUG4`,
  landed 2026-11-18): the dispatch gate prices the prefill cap with
  `_get_live_prefill_in_flight_count` (`router_helpers.py:5054` in that tree),
  the denial evidence reports the same live count (:8456), record pruning pops
  the session's marker, and a bounded reconciliation drops markers with no
  backing record. **Runtime confirmation:** `local_dispatch_denied` with
  `records_total=0` and `prefill_in_flight>0` — the incident signature —
  occurs **0** times in the window (212 denials total, all with live records).

## Measured result (AC3, AC7)

`analyze_proxy_usage.py --start "2026-11-27 21:26:00" --end "2026-11-28
21:26:00"` — 369 sessions, 2,764 local streams, 212 dispatch denials,
415 post-acceptance evictions.

| Metric | re-arm #6 (2026-11-17) | **re-arm #7 (this window)** |
|---|---|---|
| `prefill_deadline_exceeded` | 1 (user 1 / audit 0) | **8** (user 5 / audit 3) |
| Wasted prefill tokens (upper bound, `LP-0MVODJ3P6000AIUM`) | 228 | **264,828** |
| `prefill_budget_exceeded` refusals | 2,269 | 18,975 |
| `residency_decisions` | 5,501 | **6,927** |
| — measured | 252 | **145** |
| — unmeasured | 5,249 | 6,782 (`no_slot` 4,055 · `stale_view` 1,738 · `no_prior_measurement` 989) |
| Resident admits | 1,459 (231 measured ≥ threshold) | **1,133** (144 measured ≥ threshold) |
| `resident_prefix_insufficient` denials | 2,979 | 4,056 (1 measured, 4,055 no slot) |
| `tenant_limit` denials | 3 | **0** |
| `local_eviction` (post-acceptance 81) | 559 | 415 |
| Slot-owner churn | 130 of 186 sessions | 157 of 244 sessions |

- **Waste caveat (unchanged, LP-0MVODJ3P6000AIUM):** `wasted_prefill_tokens`
  recomputes the event's token fields post-hoc and therefore **overstates** the
  real discard; 264,828 is an upper bound, reported with this caveat rather
  than re-derived.
- **AC7 verdict:** the `## Residency-aware admission` section renders with all
  counters and the churn table, and **145 decisions carry a numeric measured
  ratio** (resident admissions median 100 %, p10 85.7 %; the single measured
  evicted denial 43.0 %). Not the all-unmeasured finding — resolved, as in
  re-arm #6. The measured share is lower than re-arm #6 because this window is
  far busier (2,764 local streams vs 3,760/15,515 requests; `no_slot` is 59.8 %
  of decisions) — more third-session traffic means more `no_slot` decisions.
- **Load context:** prefill p50 3.3 s, p90 34.1 s, max 170.8 s (2,677 samples,
  87 unobservable). The deadline events are therefore throughput outliers, not
  the regime.

## AC4 split — scheduling-attributed cancellations

Join rule (unchanged since re-arm #2, conservative): for the event's session,
the most recent `routing_resident_prefix` at/before the event is the
**admission**, the `local_eviction … lease_evicted` line at the event gives the
**owner at deadline**; `reuse_ratio=none` leaves rule (a) unevaluable; an
ambiguous join is counted separately and **never** in the numerator. The
classifier for this run is archived with the report set
(`~/proxy-usage-reports/ac4-rearm7/classify_prefill_deadline_events.py`).

| Class | Count |
|---|---|
| Scheduling-attributed (rule a: `reuse_ratio < 0.5`; rule b: owner changed) | **0** |
| Ambiguous / unevaluable | 5 |
| Genuine GPU-speed miss (declared out of scope) | 3 |

- The 3 decidable events are **own-lease warm admits that missed on throughput**:
  `reuse_ratio` 0.804 / 1.000 / 0.793 with `owner_at_admission =
  owner_at_deadline` (rule (b) negative), i.e. the ladder admitted the session
  into its own slot and the prefill still did not reach a first byte inside
  180 s.
- The 5 ambiguous events have no measurable admission ratio on the join path
  (four have `reuse_ratio=none`; one has no admission line at all). They are
  **not** attributed, by rule.

⇒ **Scheduling-attributed = 0**, so gate (i) is met at 100 %.

## Window-scoped baseline and reduction (AC5)

```bash
# 1. capture every window file (the documented snippet must pass --log per file)
python3 proxy/scripts/capture_prefill_thrash_window.py \
  --start "2026-11-27 21:26:00" --end "2026-11-28 21:26:00" \
  --log /var/log/llama-proxy/proxy.log-2026-11-28_00.gz \
  --log /var/log/llama-proxy/proxy.log.2026-11-27_21 \
  --log /var/log/llama-proxy/proxy.log.2026-11-28_03 \
  --log /var/log/llama-proxy/proxy.log.2026-11-28_09 \
  --log /var/log/llama-proxy/proxy.log.2026-11-28_15 \
  --log /var/log/llama-proxy/proxy.log-2026-11-29_00 \
  --out ~/proxy-usage-reports/ac4-rearm7/ac4_window_rearm7.jsonl
# 2. replay the same window through the real ladder
python3 proxy/scripts/replay_prefill_occupancy.py x \
  --window-fixture ~/proxy-usage-reports/ac4-rearm7/ac4_window_rearm7.jsonl
```

- **Capture:** 38,701 local admission attempts, **14** deadline-cancelled,
  ~179,580 wasted tokens modelled.
- **Replay:** 36,244 over the cold budget, 36,230
  `resident_prefix_insufficient`, 2,471 admitted, 14 idle-exempt,
  **0 over-budget cold admissions (must be 0 ✓)**.
- **Reduction:** scheduling-attributed cancellations **22 → 0 = 100 %**, above
  the ≥ 90 % AC6 gate. Total deadline events 1 → 8 across windows, which is
  **load**, not regression: the decidable ones are own-lease throughput misses
  (above), none scheduling-attributed. The re-arm #2 figure (22) remains the
  last complete same-methodology baseline for the reduction, and the
  window-scoped replay above is the re-anchored baseline AC5 requires.

## AC6 gates

| Gate | Result | Evidence |
|---|---|---|
| (i) ≥ 90 % reduction in scheduling-attributed cancellations | **MET** (100 %) | 22 → 0; 0 of 8 events attributed |
| (ii) no `local_lease_active` refusal window > 180 s watchdog bound | **MET, unqualified** | 360 refusals over 91 sessions → 109 windows (78 productive, 31 stalled); **max window 124 s, max stalled window 58 s**, 0 over the bound; 0 unattributed; **0 wedge intervals** |

### How gate (ii) is measured now

`proxy/scripts/analyse_local_lease_refusal_windows.py` (unit-tested in
`proxy/tests/test_local_lease_refusal_windows.py`) replaces the re-arm #6
`/tmp` scripts. The definition has **no tuned gap constant** — the only number
is the watchdog bound the AC names:

- a **refusal** is a request the proxy did not serve locally *because a lease
  was active*: `local_preference_resolved … reason=local_lease_active`,
  `local_only_refused reason=local_lease_active`, and a
  `local_dispatch_denied` whose `owner=` names a different session (155 of the
  window's 212 denials; the other 57 name the refused session itself and are
  self-contention, not a third-party hold). Lines for the same session in the
  same second count once;
- a **refusal window** is a session's continuous run of refusals — consecutive
  refusals no further apart than the **watchdog bound**, broken by any local
  acceptance;
- **productive vs stalled** follows the producer decision already recorded for
  the neighbouring prefill-recovery AC (LP-0MVLHMCN6003GAMD AC1): a window is
  productive when the denied route was doing real work (`generating>=1`, the
  owner measurably prefilling with `progress>0`, or the owner already streaming)
  — that is capacity contention, and long decodes can legitimately exceed 180 s.
  A window is **stalled** when none of that evidence exists, which is exactly
  the condition the 180 s prefill deadline exists to terminate;
- the orphaned-marker wedge is detected (`records_total=0` with
  `prefill_in_flight>0`) and **flagged for attribution only** — a wedge window
  still counts against the gate. In this window there are **0** such lines, so
  the flag never fires and the verdict is unqualified.

Run:

```bash
python3 proxy/scripts/analyse_local_lease_refusal_windows.py \
  --start "2026-11-27 21:26:00" --end "2026-11-28 21:26:00" \
  --log /var/log/llama-proxy/proxy.log-2026-11-28_00.gz \
  --log /var/log/llama-proxy/proxy.log.2026-11-27_21 \
  --log /var/log/llama-proxy/proxy.log.2026-11-28_03 \
  --log /var/log/llama-proxy/proxy.log.2026-11-28_09 \
  --log /var/log/llama-proxy/proxy.log.2026-11-28_15 \
  --log /var/log/llama-proxy/proxy.log-2026-11-29_00
```

### Contrast with re-arm #6

| Fact | re-arm #6 | **re-arm #7** |
|---|---|---|
| Orphaned-marker wedge in window | 56.3 min tail (152 denial lines) | **none (0 denial lines with `records_total=0`)** |
| Longest refusal window (any class) | 123.6 s at the 60 s-gap convention; 824.6 s under a 180 s gap | **124 s** at the 180 s convention (**70 s** if the discarded 60 s gap is reapplied) — the convention moves the number, never the verdict |
| Longest stalled window | not separable from wedge episodes | **58 s** (identical at both conventions) |
| Gate (ii) qualifier | required (wedge attribution) | **none** |

## Reusable recipe (updated)

1. Anchor the window at the **first whole minute after** the restart, not at the
   restart instant — otherwise the anchor's own `Logging initialised` line lands
   inside the window and fails AC2's own evidence rule.
2. Use `scripts/proxy_usage_window_archive.py coverage|archive|run-window` rather
   than hand-rolled `grep`: it proves 24.0 h/100 % coverage and verifies the
   archived copies byte-for-byte.
3. Re-enumerate the file set at run time — this window needed six files, three
   of them size rotations (`…_21`, `…_03`, `…_09`, `…_15`) and one daily
   rotation (`proxy.log-2026-11-28_00.gz`).
4. Measure gate (ii) with `proxy/scripts/analyse_local_lease_refusal_windows.py`
   and report the productive/stalled split beside the verdict: a busy window has
   long *productive* windows by design, and presenting them as watchdog breaches
   would be a false alarm, while hiding them would be a false pass.
5. Check the wedge signature (`records_total=0 prefill_in_flight>0`) before
   trusting any `local_lease_active` number — it dominates the counts when
   present and is absent when the kill is fixed.
