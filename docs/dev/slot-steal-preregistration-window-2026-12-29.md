# Pre-registration: single-slot 24 h steal/reuse window (2026-12-29)

Status: **PRE-REGISTERED — window not open**. No configuration was changed and
no restart was performed by this re-registration item. Live geometry stays 4
slots.

- Work item: `LP-0MY7JQKT8007RPYP` (parent `LP-0MW3FSMVQ008PGK8`,
  `discovered-from:LP-0MVWPK2VH008YWBD`)
- Recorded: 2026-12-28T19:18Z (local = GMT)
- Supersedes the **lapsed** 2026-12-21 record:
  `docs/dev/slot-steal-preregistration-window-2026-12-21.md` and its evidence
  JSON `docs/dev/slot-steal-preregistration-demand-2026-12-04-to-12-16.json`.
  The lapsed span **never opened** and **no measurement was taken** in it (see
  §2).
- Decision rule (source of truth, unchanged): `.pi/skills/proxy-usage-analysis/REFERENCE.md`,
  section "Pre-registered steal threshold" — 24 h window, `[24h]` query,
  condition (a) `>= 5` steals per 100 local turns, condition (b) `<= 50 %`
  size-filtered reconsideration (aggregate prefix reuse for prompts
  `> 20,000` tokens sustained across at least two sessions).
- Executable evaluator (unchanged): `scripts/slot_steal_verdict.py` (pinned
  `increase()`-based expressions, `tests/test_slot_steal_verdict.py`).
- Demand evidence: `docs/dev/slot-steal-preregistration-demand-2026-12-15-to-12-27.json`.

## 1. The named span

| Field | Value |
|---|---|
| Start (UTC) | **2026-12-29T09:00:00Z** (epoch `1798534800`) |
| Start (local) | **2026-12-29 09:00 GMT** (`Europe/London`, UTC+0 in December) |
| End (UTC) | **2026-12-30T09:00:00Z** (epoch `1798621200`) |
| End (local) | **2026-12-30 09:00 GMT** |
| Length | 24 h exactly (86,400 s) |
| Weekday | Tuesday 09:00 → Wednesday 09:00 |
| Quietest hour | 09:00–10:00 (50.42 local served/h) |

The window opens at the start instant and closes at the end instant. The
deploy item must not open it early, must not extend it, and must not restore
before the end unless the abort trigger fires. The whole span must be
restart-free to be certifiable (see §6).

## 2. The lapsed 2026-12-21 span (recorded missed, never opened)

The previously pre-registered span
`2026-12-21T06:00:00Z → 2026-12-22T06:00:00Z` (epoch `1797832800` →
`1797919200`) **lapsed unused and is recorded as missed / never opened**:

- The pre-registered deploy item `LP-0MXBDSTUG0075B2Z` never ran a visit-1
  session inside the span: no commit and no visit/window comment exist inside
  the span, and no Arm B flip occurred in the span.
- Automatic downtime dispatch was disabled before the span:
  `.herdr-downtime-disabled` at the repo root was created **2026-12-08 20:12Z**
  and the last entry in `.worklog/downtime-dispatches.log` is **2026-12-08
  19:50Z**, so the item's `startOn` never produced a session.
- Exactly one proxy restart landed inside the span, attributed to
  `LP-0MXXWGOKK004NA6U` (the `session_slot_pool_size` 2 → 4 flip, commit
  `0e09f2e57`): shutdown **2026-12-22T00:52:44Z**, start
  **2026-12-22T00:52:50.937Z**. It would have invalidated a restart-free
  window anyway.
- Consequently **no measurement was taken in the lapsed span**; nothing in this
  record claims otherwise. This re-registration exists precisely because the
  pre-registration's own rule requires re-registering a fallback span *before*
  the flip, never opening unregistered — and the flip landed inside the lapsed
  span.

## 3. Why this span — the demand evidence

Method (same as the lapsed pre-registration): the per-hour
`## Summary by hour` table (`Requests started` / `Local attempts` /
`Local served` / `Local dispatch`) was read from the **latest 12 consecutive
24 h nightly reports** under `~/proxy-usage-reports/`, covering
`2026-12-15 05:00:01 → 2026-12-27 05:00:01` (report dirs `2026-12-17`,
`2026-12-18`, `2026-12-19`, `2026-12-20`, `2026-12-20_2`, `2026-12-22`,
`2026-12-23`, `2026-12-24`, `2026-12-25`, `2026-12-26`, `2026-12-27`,
`2026-12-27_2`). Per-day figures come from each report's `| Totals |` row; the
hour-of-day means average the 24 hourly rows across the 12 reports. The report's
`GPU computing (attributable)` column is included only as corroboration (all 24
hours were numeric on all 12 days in this sample).

**Caveat (recorded, not corrected for):** the 12-report demand sample straddles
the 2 → 4 slot change at 2026-12-22T00:52Z — the windows starting
2026-12-15..2026-12-20 ran at 2 slots, the window starting 2026-12-21 mostly at
2 slots (flip at 00:52Z on 2026-12-22), and the windows starting
2026-12-22..2026-12-26 ran at 4 slots. The method is unchanged; the straddle is
stated, not corrected for.

### Per-hour-of-day demand (12 days, local = UTC)

| Hour (local = UTC) | Local served/h | Local attempts/h | Requests started/h | Local dispatch/h | GPU attributable % (days) |
|---|---:|---:|---:|---:|---:|
| 00:00-01:00 | 115.42 | 120.75 | 448.83 | 164.00 | 62.1 % (12) |
| 01:00-02:00 | 121.83 | 124.33 | 126.92 | 163.75 | 59.0 % (12) |
| 02:00-03:00 | 120.33 | 123.67 | 123.67 | 165.58 | 60.6 % (12) |
| 03:00-04:00 | 117.42 | 121.75 | 121.75 | 167.08 | 52.9 % (12) |
| 04:00-05:00 | 114.75 | 118.00 | 397.25 | 157.50 | 66.1 % (12) |
| 05:00-06:00 | 110.17 | 113.25 | 351.17 | 146.00 | 61.6 % (12) |
| 06:00-07:00 | 86.00 | 87.50 | 87.67 | 108.42 | 47.8 % (12) |
| 07:00-08:00 | 56.50 | 57.00 | 57.00 | 66.33 | 31.8 % (12) |
| 08:00-09:00 | 51.58 | 52.67 | 52.67 | 69.50 | 34.4 % (12) |
| 09:00-10:00 | **50.42** | **51.17** | **51.17** | **63.17** | **30.9 % (12)** |
| 10:00-11:00 | 87.00 | 89.33 | 362.08 | 104.75 | 60.4 % (12) |
| 11:00-12:00 | 118.42 | 123.50 | 541.00 | 167.17 | 68.9 % (12) |
| 12:00-13:00 | 139.75 | 144.92 | 558.75 | 183.67 | 78.6 % (12) |
| 13:00-14:00 | 146.33 | 151.67 | 641.67 | 202.50 | 75.6 % (12) |
| 14:00-15:00 | 158.58 | 165.33 | 566.00 | 209.50 | 85.4 % (12) |
| 15:00-16:00 | 141.25 | 145.50 | 505.75 | 179.00 | 85.1 % (12) |
| 16:00-17:00 | 125.33 | 128.75 | 463.67 | 165.08 | 79.3 % (12) |
| 17:00-18:00 | 115.58 | 118.08 | 362.58 | 151.42 | 77.7 % (12) |
| 18:00-19:00 | 124.92 | 128.75 | 335.25 | 155.33 | 75.3 % (12) |
| 19:00-20:00 | 122.25 | 126.42 | 417.08 | 162.42 | 73.5 % (12) |
| 20:00-21:00 | 113.42 | 116.75 | 455.25 | 158.67 | 63.9 % (12) |
| 21:00-22:00 | 119.75 | 121.92 | 407.83 | 151.42 | 64.9 % (12) |
| 22:00-23:00 | 109.75 | 113.33 | 450.08 | 144.42 | 66.9 % (12) |
| 23:00-00:00 | 113.92 | 118.50 | 452.33 | 155.00 | 69.7 % (12) |

The single quietest hour is **09:00–10:00** (50.42 local served/h, 51.17
attempts/h, 51.17 requests/h, 63.17 dispatch/h, 30.9 % GPU attributable across
12 observed days). The next lowest hours are 08:00–09:00 (51.58 served/h) and
07:00–08:00 (56.50 served/h). That is the hour chosen for both edges.

### Per-day demand (12 consecutive nightly 24 h windows)

| Window start (local = UTC) | Weekday | Local served/day | Local attempts/day | Requests/day | Local dispatch/day |
|---|---|---:|---:|---:|---:|
| 2026-12-15 05:00:01 | Tuesday | 2712 | 2766 | 12046 | 3480 |
| 2026-12-16 05:00:01 | Wednesday | 1613 | 1648 | 7439 | 2291 |
| 2026-12-17 05:00:01 | Thursday | 2165 | 2225 | 8955 | 2961 |
| 2026-12-18 05:00:01 | Friday | 2667 | 2733 | 10697 | 3737 |
| 2026-12-19 05:00:01 | Saturday | 1554 | 1573 | 6479 | 1936 |
| 2026-12-20 05:00:01 | Sunday | 2102 | 2127 | 8193 | 2402 |
| 2026-12-21 05:00:01 | Monday | 2559 | 2587 | 6053 | 2901 |
| 2026-12-22 05:00:01 | Tuesday | 3071 | 3201 | 10482 | 4508 |
| 2026-12-23 05:00:02 | Wednesday | 3786 | 3927 | 10527 | 5189 |
| 2026-12-24 05:00:01 | Thursday | 2301 | 2365 | 4275 | 2836 |
| 2026-12-25 05:00:01 | Friday | 3730 | 3881 | 7057 | 5037 |
| 2026-12-26 05:00:01 | Saturday | 3908 | 4122 | 7848 | 5464 |

Weekday means (local served/day): **Mon 2559.0, Tue 2891.5, Wed 2699.5** vs Thu
2233.0, Fri 3198.5, Sat 2731.0, Sun 2102.0 (12-day mean 2680.7/day).

### The choice

- **A full 24 h span contains every hour-of-day bucket exactly once, so total
  expected local demand is invariant to the start hour.** The per-hour table is
  therefore used for the restart edges, not to "lower the total": both edges
  are placed at 09:00, the quietest hour, so the two unavoidable restarts (flip
  at open, restore at close) land in the trough.
- **The day is chosen from the per-day table using the unchanged cluster rule:**
  the low-demand weekday cluster is Mon/Tue/Wed, and from 2026-12-28 (Monday,
  whose 09:00 edge hour has already passed) the earliest future day in that
  cluster is **Tuesday 2026-12-29**. Candid note: in this sample Sunday (2102.0)
  and Thursday (2233.0) sit below the cluster days, and Tuesday is the
  second-highest weekday mean (2891.5); the method's cluster rule (Mon/Tue/Wed
  vs Thu/Fri/Sat/Sun) is unchanged and is applied as pre-registered (same
  candour as the 2026-12-21 registration, which kept the cluster even when
  Sunday sat below Monday). Because the 24 h invariance makes total demand
  independent of the start hour, the day choice only moves which day the two
  restart edges land on.
- Rejected: Wednesday 2026-12-30 (later in the cluster than Tuesday) and
  Monday 2027-01-04 (outside the earliest-future-day rule); the 2026-12-28
  daily report repeats the non-daily 21:50 window and is not part of the 12
  consecutive nightly reports.

## 4. Readiness evidence (Prometheus can take the measurement)

Checked 2026-12-28T19:15Z (read-only; the Prometheus configuration is
unchanged; the older readiness JSON remains at
`docs/dev/slot-steal-preregistration-readiness-2026-12-10.json`).

| Check | Result |
|---|---|
| Prometheus | `http://127.0.0.1:9090`, `/-/ready` = "Prometheus Server is Ready." |
| `up{job="llama-proxy"}` | `1` (instant query, `instance="localhost:8000"`) |
| Live geometry | `session_slot_pool_size: 4`, `local_model_ctx_size: 655360`; `/llama/local/status` `total_slots: 4`; live `llama-server` `--parallel 4 --ctx-size 655360` (`4 × 163,840`) |

Queries executed (the committed `[24h]` shape, unchanged, as pinned by
`scripts/slot_steal_verdict.py`):

```promql
# reuse share
sum(increase(llama_prefix_cache_reuse_total{outcome="reused"}[24h]))
  / clamp_min(sum(increase(llama_prefix_cache_reuse_total[24h])), 1)

# steal/eviction events per 100 local turns
100 * sum(increase(llama_slot_steal_total[24h]))
  / clamp_min(sum(increase(llama_prefix_cache_reuse_total[24h])), 1)
```

## 5. Pre-window baseline (two slots) — carried forward unchanged

Machine-readable copy (unchanged, from the lapsed registrations):
`docs/dev/slot-steal-preregistration-baseline-2slot-2026-12-10.json`
(produced by `scripts/slot_steal_verdict.py --json --label "pre-window baseline (2 slots)"`).
Baseline record: `docs/dev/slot-steal-preregistration-window-2026-12-14.md` §4.

- Window: **2026-12-09T21:44:01Z → 2026-12-10T21:44:01Z** (24 h).
- Live geometry at measurement: `session_slot_pool_size: 2`,
  `local_model_ctx_size: 655360`, live llama-server
  `--parallel 2 --ctx-size 655360` (**2 × 327,680**);
  `/llama/local/status` `total_slots: 2`.

| Figure | Value | Threshold |
|---|---:|---|
| Reuse share | **97.22 %** (reused 3,842.68 / total 3,952.70; cold 110.02) | condition (b) `<= 50 %` → **not met** |
| Steals per 100 local turns | **21.61** (854.16 steals / 3,952.70 turns) | condition (a) `>= 5` → **met** |
| — `tenancy_lease_expired` | 706.13 (82.7 %) | — |
| — `slot_assignment_freed` | 145.03 (17.0 %) | — |
| — `lease_evicted` | 3.00 (0.4 %) | — |
| Size-filtered reuse (`> 20,000` tokens) | **93.40 %** across 114 sessions / 814 samples | condition (b) `<= 50 %` → **not met** |

**Reading:** condition (a) already fires at the shipped two-slot geometry, so it
is not single-slot-specific (consistent with parent Appendix R3); condition (b)
is the pool-of-one discriminator. The verdict item must report this two-slot
baseline beside the pool-of-one figures and state what is and is not
attributable to the single-slot geometry.

## 6. Abort / revert trigger (pre-registered before the window opens, carried forward verbatim)

**Service trigger — abort the window and restore the shipped configuration if any of:**

1. Local contention visibly queues: `local_dispatch_denied` exceeded 10/h in
   two consecutive hourly buckets (the two-slot baseline in the latest nightly
   report is 2.3/h; 10/h is a 4× excursion, not the ordinary two-slot rate).
2. A user is waiting on a slot: p90 local time-to-first-byte more than 3× the
   two-slot baseline for two consecutive hourly buckets.
3. The operator/on-call needs the second slot for expected concurrent work.
4. The proxy or llama-server becomes unstable (crash loop, or a restart the
   deploy item cannot attribute to an intentional operation).

**Note on the baseline reference numbers:** the 2.3/h and 3× figures above were
measured under the historical two-slot geometry (2 × 327,680) and are kept as
pre-registered, verbatim; they are reference points, not a claim that the
current geometry reproduces them.

**Who acts:** the operator/on-call (Richard) directly, or the driving agent on
the operator's explicit instruction. The deploy item's hold visits check the
trigger at least once per working session and record each check.

**Mechanism (default action = restore the shipped configuration — currently
4 slots × 163,840, commit `0e09f2e57`):**

```bash
# set proxy/config.yaml back to the shipped geometry (session_slot_pool_size: 4,
# local_model_ctx_size: 655360 and the coupled local_large_context_* keys as
# committed) — do NOT use scripts/slot_geometry_arm.py apply --arm A: its
# committed Arm A definition (2 × 131,072) is stale relative to the shipped
# geometry.
/skill:start-proxy --restart                        # controlled restart; never killall/pkill
# verify session_slot_pool_size: 4 and --parallel 4 before leaving the session
```

Record the abort cause, the trigger condition that fired and the restore
timestamp on the deploy item; do not extend the window past abort.

**Measurement-validity guard (not an abort):** a proxy restart inside the
window resets the counters, so a naive `increase` is not clean. The deploy item
must record every restart inside the window; the verdict item must report the
restart count and state the effect on measurability. A restart-free window is
required for a certifiable verdict.

## 7. Close-state options (producer Q4 = b) and the restore clarification

- **Keep one slot** only if the verdict favours it *and* cites the recorded
  figures against the two-slot baseline above.
- **Otherwise restore the shipped configuration** (default). After an abort the
  default is always restore.
- **Restore clarification (agent-resolved 2026-12-28):** "the shipped
  configuration" means the committed shipped geometry **at close time** —
  currently 4 slots × 163,840 (`session_slot_pool_size: 4`,
  `local_model_ctx_size: 655360`, commit `0e09f2e57`) — **not** the historical
  two-slot 2 × 327,680 configuration. Recorded for the close item
  `LP-0MXBDSXBF007MOWU`.
- The choice is recorded by the close item with the reason; this
  pre-registration does not decide it.

## 8. Window geometry and caveats for the deploy item

- **Pool-of-one window geometry = 1 × 655,360.** The window runs
  `session_slot_pool_size: 1` with `local_model_ctx_size: 655360` unchanged,
  `local_large_context_warm_cache_threshold: 300000` unchanged,
  `local_large_context_cold_cache_threshold: 38000` unchanged and
  `local_large_context_economic_ceiling_ratio: 0.4578` unchanged. Derived
  geometry at 1 slot: per-slot 655,360; routing clamp 651,264; economic ceiling
  300,000; effective warm threshold 300,000; tenancy default 1.
- **Do NOT run `scripts/slot_geometry_arm.py apply --arm B`.** The committed
  Arm B (1 × 262,144, warm 258,048, ratio 0.9844) would halve the total context
  and is stale relative to the live geometry. `apply --arm B` is **not used** by
  this window; the deploy item edits `proxy/config.yaml` directly to the
  geometry above and restarts via the start-proxy skill.
  `scripts/slot_geometry_arm.py` must not be edited by these items — its Arm
  A/B definitions belong to the parked A/B item `LP-0MVMHNUXW0061FGN`.
- **Scheduling caveat (operator-owned).** `.herdr-downtime-disabled` (repo
  root, created 2026-12-08 20:12Z) disables automatic downtime dispatch, so
  the deploy item's `startOn` will not by itself produce a visit-1 session.
  Visit 1 needs an explicit session / `implement.py start` at the span start
  (or the operator re-enabling downtime); the marker must not be deleted by an
  agent.
- **Demand-sample straddle (2 → 4 slot change).** The evidence sample straddles
  the slot change at 2026-12-22T00:52Z (five of the twelve windows ran at 4
  slots). Stated, not corrected for; the method is unchanged.
- **Counter resets:** the window itself must be restart-free to be clean; the
  two restart edges (flip at open, restore at close) are the only intended
  restarts and fall at the 09:00 trough.
- **Two-slot figures are a baseline, not a verdict.** Condition (a) is already
  met at two slots; do not read the baseline as evidence for or against the
  single-slot mechanism.

## 9. Deploy item rescheduling

- `LP-0MXBDSTUG0075B2Z` (`Deploy and hold the single-slot 24h window`):
  `startOn` set to **2026-12-29T09:00:00Z**; its description's pre-registration
  section carries this new span and points to this record; it has a dependency
  edge on `LP-0MY7JQKT8007RPYP`. The abort/revert trigger and two-slot baseline
  carry forward unchanged.
- Comments on the parent `LP-0MW3FSMVQ008PGK8` (plan changelog) and on
  `LP-0MXBDSTUG0075B2Z` record the lapse and the new span.

## 10. Evidence files

- `docs/dev/slot-steal-preregistration-demand-2026-12-15-to-12-27.json` —
  per-day and per-hour-of-day demand from the 12 nightly reports, sources and
  conclusions.
- `docs/dev/slot-steal-preregistration-readiness-2026-12-10.json` — Prometheus
  readiness, series presence, `up` coverage, exact-query values (from an
  earlier registration, unchanged).
- `docs/dev/slot-steal-preregistration-baseline-2slot-2026-12-10.json` — full
  `slot_steal_verdict.py` payload for the two-slot baseline (unchanged).
- `docs/dev/slot-steal-preregistration-window-2026-12-21.md` — the lapsed
  record, retained for the audit trail.
- This file — the named span, the lapse record, the trigger and the close-state
  options.
