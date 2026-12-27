# Pre-registration: single-slot 24 h steal/reuse window (2026-12-21)

Status: **PRE-REGISTERED — window not open**. No configuration was changed and
no restart was performed by this re-registration item. Live geometry stays 2
slots.

- Work item: `LP-0MXRHGIKP00992IV` (parent `LP-0MW3FSMVQ008PGK8`,
  `discovered-from:LP-0MVWPK2VH008YWBD`)
- Recorded: 2026-12-17T11:38Z (local = GMT)
- Supersedes the **lapsed** 2026-12-14 record:
  `docs/dev/slot-steal-preregistration-window-2026-12-14.md` and its evidence
  JSON `docs/dev/slot-steal-preregistration-demand-2026-11-28-to-12-10.json`.
  The lapsed span **never opened** and **no measurement was taken** in it (see
  §2).
- Decision rule (source of truth, unchanged): `.pi/skills/proxy-usage-analysis/REFERENCE.md`,
  section "Pre-registered steal threshold" — 24 h window, `[24h]` query,
  condition (a) `>= 5` steals per 100 local turns, condition (b) `<= 50 %`
  size-filtered reconsideration (aggregate prefix reuse for prompts
  `> 20,000` tokens sustained across at least two sessions).
- Executable evaluator (unchanged): `scripts/slot_steal_verdict.py` (pinned
  `increase()`-based expressions, `tests/test_slot_steal_verdict.py`).
- Demand evidence: `docs/dev/slot-steal-preregistration-demand-2026-12-04-to-12-16.json`.

## 1. The named span

| Field | Value |
|---|---|
| Start (UTC) | **2026-12-21T06:00:00Z** (epoch `1797832800`) |
| Start (local) | **2026-12-21 06:00 GMT** (`Europe/London`, UTC+0 in December) |
| End (UTC) | **2026-12-22T06:00:00Z** (epoch `1797919200`) |
| End (local) | **2026-12-22 06:00 GMT** |
| Length | 24 h exactly (86,400 s) |
| Weekday | Monday 06:00 → Tuesday 06:00 |
| Quietest hour | 06:00–07:00 (41.25 local served/h) |

The window opens at the start instant and closes at the end instant. The
deploy item must not open it early, must not extend it, and must not restore
two slots before the end unless the abort trigger fires. The whole span must be
restart-free to be certifiable (see §6).

## 2. The lapsed 2026-12-14 span (recorded missed, never opened)

The previously pre-registered span
`2026-12-14T07:00:00Z → 2026-12-15T07:00:00Z` (epoch `1797231600` →
`1797318000`) **lapsed unused and is recorded as missed / never opened**:

- The pre-registered deploy item `LP-0MXBDSTUG0075B2Z` never ran a visit-1
  session inside the span: no commit and no visit/window comment exist, and no
  Arm B flip or proxy restart occurred in the span.
- Automatic downtime dispatch was disabled before the span:
  `.herdr-downtime-disabled` at the repo root was created **2026-12-08 20:12Z**
  and the last entry in `.worklog/downtime-dispatches.log` is **2026-12-08
  19:50Z**, so the item's `startOn` never produced a session.
- `proxy/config.yaml` still has `session_slot_pool_size: 2`, the live
  `llama-server` command line still runs `--parallel 2 --ctx-size 655360`
  (`2 × 327,680`), and `/llama/local/status` reports `total_slots: 2`.
- Consequently **no measurement was taken in the lapsed span**; nothing in this
  record claims otherwise. This re-registration exists precisely because the
  pre-registration's own rule requires re-registering a fallback span *before*
  the flip, never opening unregistered.

## 3. Why this span — the demand evidence

Method (same as the lapsed pre-registration): the per-hour
`## Summary by hour` table (`Requests started` / `Local attempts` /
`Local served` / `Local dispatch`) was read from the **latest 12 consecutive
24 h nightly reports** under `~/proxy-usage-reports/`, covering
`2026-12-04 05:00:01 → 2026-12-16 05:00:01` (report dirs `2026-12-06`,
`2026-12-07`, `2026-12-07_2`, `2026-12-08_2`, `2026-12-10`, `2026-12-10_2`,
`2026-12-12`, `2026-12-13`, `2026-12-14`, `2026-12-15`, `2026-12-16`,
`2026-12-17`). Per-day figures come from each report's `| Totals |` row; the
hour-of-day means average the 24 hourly rows across the 12 reports. The report's
`GPU computing (attributable)` column is included only as corroboration (not
every hour has a numeric value on every day, so its observed-day count is
shown).

### Per-hour-of-day demand (12 days, local = UTC)

| Hour (local = UTC) | Local served/h | Local attempts/h | Requests started/h | Local dispatch/h | GPU attributable % (days) |
|---|---:|---:|---:|---:|---:|
| 00:00-01:00 | 117.42 | 123.00 | 759.42 | 144.33 | 42.4 % (11) |
| 01:00-02:00 | 107.08 | 116.17 | 120.00 | 129.58 | 42.6 % (11) |
| 02:00-03:00 | 51.33 | 58.33 | 58.33 | 69.67 | 26.8 % (11) |
| 03:00-04:00 | 76.92 | 84.75 | 84.75 | 93.33 | 30.3 % (11) |
| 04:00-05:00 | 103.92 | 114.00 | 884.92 | 138.08 | 41.0 % (11) |
| 05:00-06:00 | 100.83 | 109.17 | 550.83 | 123.08 | 31.9 % (11) |
| 06:00-07:00 | **41.25** | **44.42** | **44.58** | **52.33** | **14.5 % (11)** |
| 07:00-08:00 | 63.33 | 66.50 | 66.50 | 69.75 | 18.3 % (11) |
| 08:00-09:00 | 81.17 | 85.58 | 85.58 | 90.58 | 26.0 % (11) |
| 09:00-10:00 | 54.83 | 59.83 | 59.83 | 64.75 | 21.3 % (11) |
| 10:00-11:00 | 117.50 | 132.25 | 931.92 | 156.17 | 39.7 % (11) |
| 11:00-12:00 | 125.92 | 136.42 | 883.58 | 163.17 | 38.3 % (12) |
| 12:00-13:00 | 110.58 | 121.75 | 743.83 | 145.25 | 43.9 % (12) |
| 13:00-14:00 | 122.42 | 132.75 | 773.42 | 163.75 | 43.1 % (12) |
| 14:00-15:00 | 134.25 | 149.75 | 885.00 | 183.25 | 50.4 % (12) |
| 15:00-16:00 | 154.17 | 164.00 | 761.92 | 177.00 | 44.3 % (12) |
| 16:00-17:00 | 106.75 | 118.00 | 806.50 | 145.42 | 37.0 % (12) |
| 17:00-18:00 | 117.50 | 125.08 | 670.50 | 142.17 | 42.2 % (11) |
| 18:00-19:00 | 94.67 | 107.33 | 582.33 | 120.33 | 33.3 % (11) |
| 19:00-20:00 | 134.33 | 143.83 | 713.08 | 159.75 | 42.6 % (11) |
| 20:00-21:00 | 108.75 | 120.50 | 863.00 | 138.33 | 42.8 % (11) |
| 21:00-22:00 | 119.75 | 126.08 | 628.83 | 138.42 | 35.8 % (11) |
| 22:00-23:00 | 132.08 | 139.92 | 608.17 | 153.33 | 40.5 % (11) |
| 23:00-00:00 | 136.58 | 143.42 | 747.67 | 155.92 | 42.4 % (11) |

The single quietest hour is **06:00–07:00** (41.25 local served/h, 44.42
attempts/h, 44.58 requests/h, 52.33 dispatch/h, 14.5 % GPU attributable across
11 observed days). The next lowest hours are 02:00–03:00 (51.33 served/h) and
09:00–10:00 (54.83 served/h). That is the hour chosen for both edges.

### Per-day demand (12 consecutive nightly 24 h windows)

| Window start (local = UTC) | Weekday | Local served/day | Local attempts/day | Requests/day | Local dispatch/day |
|---|---|---:|---:|---:|---:|
| 2026-12-04 05:00:01 | Friday | 2498 | 2789 | 17647 | 3197 |
| 2026-12-05 05:00:01 | Saturday | 3523 | 3894 | 18342 | 4303 |
| 2026-12-06 05:00:01 | Sunday | 2404 | 2695 | 12998 | 2994 |
| 2026-12-07 05:00:01 | Monday | 1459 | 1592 | 13492 | 1862 |
| 2026-12-08 05:00:01 | Tuesday | 694 | 792 | 7246 | 995 |
| 2026-12-09 05:00:01 | Wednesday | 786 | 1071 | 7899 | 1281 |
| 2026-12-10 05:00:01 | Thursday | 5665 | 6183 | 22719 | 6864 |
| 2026-12-11 05:00:01 | Friday | 4827 | 5129 | 14824 | 5837 |
| 2026-12-12 05:00:01 | Saturday | 1069 | 1143 | 10052 | 1387 |
| 2026-12-13 05:00:01 | Sunday | 1520 | 1552 | 10484 | 1739 |
| 2026-12-14 05:00:01 | Monday | 3003 | 3069 | 12029 | 3474 |
| 2026-12-15 05:00:01 | Tuesday | 2712 | 2766 | 12046 | 3480 |

Weekday means (local served/day): **Mon 2231.0, Tue 1703.0, Wed 786.0** vs Thu
5665.0, Fri 3662.5, Sat 2296.0, Sun 1962.0 (12-day mean 2513.3/day).

### The choice

- **A full 24 h span contains every hour-of-day bucket exactly once, so total
  expected local demand is invariant to the start hour.** The per-hour table is
  therefore used for the restart edges, not to "lower the total": both edges
  are placed at 06:00, the quietest hour, so the two unavoidable restarts (flip
  at open, restore at close) land in the trough.
- **The day is chosen from the per-day table using the unchanged cluster rule:**
  the lapsed registration's low-demand weekday cluster is Mon/Tue/Wed, and from
  2026-12-17 (Thursday) the earliest future day in that cluster is **Monday
  2026-12-21**. Wednesday is the lowest weekday mean (786.0), Tuesday 1703.0,
  Monday 2231.0; Sunday's mean (1962.0) now sits below Monday in this sample and
  is recorded candidly, but the method's cluster rule (Mon/Tue/Wed vs
  Thu/Fri/Sat/Sun) is unchanged and Sunday is not in the cluster.
- Rejected: Friday 2026-12-18 and Saturday 2026-12-19 (outside the cluster;
  Friday mean 3662.5, Saturday 2296.0); Thursday 2026-12-17 is the current day
  (mean 5665.0, the highest weekday).

## 4. Readiness evidence (Prometheus can take the measurement)

Checked 2026-12-17T11:38Z (read-only; the lapsed readiness JSON remains at
`docs/dev/slot-steal-preregistration-readiness-2026-12-10.json`, and the
Prometheus configuration is unchanged).

| Check | Result |
|---|---|
| Prometheus | `http://127.0.0.1:9090`, `/-/ready` = "Prometheus Server is Ready." |
| `up{job="llama-proxy"}` | `1` (instant query, `instance="localhost:8000"`) |
| Live geometry | `session_slot_pool_size: 2`, `local_model_ctx_size: 655360`; `/llama/local/status` `total_slots: 2`; live `llama-server` `--parallel 2 --ctx-size 655360` (`2 × 327,680`) |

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

Machine-readable copy (unchanged, from the lapsed registration):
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

## 6. Abort / revert trigger (pre-registered before the window opens, unchanged)

**Service trigger — abort the window and restore two slots if any of:**

1. Local contention visibly queues: `local_dispatch_denied` exceeded 10/h in
   two consecutive hourly buckets (the two-slot baseline in the latest nightly
   report is 2.3/h; 10/h is a 4× excursion, not the ordinary two-slot rate).
2. A user is waiting on a slot: p90 local time-to-first-byte more than 3× the
   two-slot baseline for two consecutive hourly buckets.
3. The operator/on-call needs the second slot for expected concurrent work.
4. The proxy or llama-server becomes unstable (crash loop, or a restart the
   deploy item cannot attribute to an intentional operation).

**Who acts:** the operator/on-call (Richard) directly, or the driving agent on
the operator's explicit instruction. The deploy item's hold visits check the
trigger at least once per working session and record each check.

**Mechanism (default action = restore two slots):**

```bash
scripts/slot_geometry_arm.py apply --arm A --write   # restore the shipped two-slot geometry
/skill:start-proxy --restart                        # controlled restart; never killall/pkill
scripts/slot_geometry_arm.py verify --arm A --json  # confirm 2 slots before leaving the session
```

Record the abort cause, the trigger condition that fired and the restore
timestamp on the deploy item; do not extend the window past abort.

**Measurement-validity guard (not an abort):** a proxy restart inside the
window resets the counters, so a naive `increase` is not clean. The deploy item
must record every restart inside the window; the verdict item must report the
restart count and state the effect on measurability. A restart-free window is
required for a certifiable verdict.

## 7. Close-state options (producer Q4 = b, unchanged)

- **Keep one slot** only if the verdict favours it *and* cites the recorded
  figures against the two-slot baseline above.
- **Otherwise restore the shipped two-slot configuration** (default). After an
  abort the default is always restore two slots.
- The choice is recorded by the close item (`LP-0MXBDSXBF007MOWU`) with the
  reason; this pre-registration does not decide it.

## 8. Caveats and open items for the deploy item

- **Geometry drift (must be stated, not silently assumed).** The live shipped
  geometry is `session_slot_pool_size: 2` / `local_model_ctx_size: 655360`
  (2 × 327,680). The committed arm definitions in
  `scripts/slot_geometry_arm.py` still encode Arm A = 2 × 131,072 and
  Arm B = 1 × 262,144, so `apply --arm B` as currently written would set the
  total context to 262,144 — halving the live total. The "pool of one" property
  this measurement needs is `session_slot_pool_size: 1`; the deploy item must
  state and record which total context the window runs, and must not let the
  arm tool silently change the total context relative to what is pre-registered
  here. `scripts/slot_geometry_arm.py show --json` at registration time:
  `matching_arm: A`, `slots: 2`, `per_slot_ctx: 327680`.
- **Scheduling caveat (operator-owned).** `.herdr-downtime-disabled` (repo
  root, created 2026-12-08 20:12Z) disables automatic downtime dispatch, so
  the deploy item's `startOn` will not by itself produce a visit-1 session.
  Visit 1 needs an explicit session / `implement.py start` at the new span
  start (or the operator re-enabling downtime); the marker must not be deleted
  by an agent.
- **Counter resets:** 11 proxy restarts occurred inside the trailing 24 h of
  the lapsed baseline measurement. The baseline figures above are `increase()`
  values that tolerate resets, but the window itself must be restart-free to be
  clean.
- **Two-slot figures are a baseline, not a verdict.** Condition (a) is already
  met at two slots; do not read the baseline as evidence for or against the
  single-slot mechanism.

## 9. Deploy item rescheduling

- `LP-0MXBDSTUG0075B2Z` (`Deploy and hold the single-slot 24h window`):
  `startOn` set to **2026-12-21T06:00:00Z**; its description's pre-registration
  section carries this new span and points to this record; it has a dependency
  edge on `LP-0MXRHGIKP00992IV`. The abort/revert trigger and two-slot baseline
  carry forward unchanged.
- Comments on the parent `LP-0MW3FSMVQ008PGK8` (plan changelog) and on
  `LP-0MXBDSTUG0075B2Z` record the lapse and the new span.

## 10. Evidence files

- `docs/dev/slot-steal-preregistration-demand-2026-12-04-to-12-16.json` —
  per-day and per-hour-of-day demand from the 12 nightly reports, sources and
  conclusions.
- `docs/dev/slot-steal-preregistration-readiness-2026-12-10.json` — Prometheus
  readiness, series presence, `up` coverage, exact-query values (from the
  lapsed registration, unchanged).
- `docs/dev/slot-steal-preregistration-baseline-2slot-2026-12-10.json` — full
  `slot_steal_verdict.py` payload for the two-slot baseline (unchanged).
- `docs/dev/slot-steal-preregistration-window-2026-12-14.md` — the lapsed
  record, retained for the audit trail.
- This file — the named span, the lapse record, the trigger and the close-state
  options.
