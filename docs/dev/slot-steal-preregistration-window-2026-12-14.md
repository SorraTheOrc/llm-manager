# Pre-registration: single-slot 24 h steal/reuse window (2026-12-14)

Status: **PRE-REGISTERED — window not open**. No configuration was changed and
no restart was performed by the pre-registration item.

- Work item: `LP-0MXBDST6A008FJ1I` (parent `LP-0MW3FSMVQ008PGK8`, `discovered-from:LP-0MVWPK2VH008YWBD`)
- Recorded: 2026-12-10T21:52Z (local = GMT)
- Decision rule (source of truth): `.pi/skills/proxy-usage-analysis/REFERENCE.md`,
  section "Pre-registered steal threshold" — 24 h window, `[24h]` query,
  condition (a) `>= 5` steals per 100 local turns, condition (b) `<= 50 %`
  aggregate prefix reuse for prompts `> 20,000` tokens sustained across at
  least two sessions.
- Executable evaluator: `scripts/slot_steal_verdict.py` (pinned `increase`-based
  expressions, `tests/test_slot_steal_verdict.py`).

## 1. The named span

| Field | Value |
|---|---|
| Start (UTC) | **2026-12-14T07:00:00Z** (epoch `1797231600`) |
| Start (local) | **2026-12-14 07:00 GMT** (`Europe/London`, UTC+0 in December) |
| End (UTC) | **2026-12-15T07:00:00Z** (epoch `1797318000`) |
| End (local) | **2026-12-15 07:00 GMT** |
| Length | 24 h exactly (86,400 s) |
| Weekday | Monday 07:00 → Tuesday 07:00 |

The window opens at the start instant and closes at the end instant. The
deploy item must not open it early, must not extend it, and must not restore
two slots before the end unless the abort trigger fires. The whole span must be
restart-free to be certifiable (see §5).

## 2. Why this span — the demand evidence

Method: the per-hour `## Summary by hour` table (Requests started / Local
attempts / Local served / Local dispatch) was read from **12 consecutive 24 h
nightly reports** covering `2026-11-28 05:00` → `2026-12-10 05:00`, and
aggregated by hour-of-day. Local busy % is the log-derived
`dispatch → finish` figure from `analyze_proxy_usage.py`; that corroboration
only covers `2026-12-03 21:00` → `2026-12-10 00:00` (proxy-log retention), so
it is labelled as corroboration, not as a 12-day figure.

### Per-hour-of-day demand (12 days, local = UTC)

| Hour (local = UTC) | Local served/h | Local attempts/h | Requests started/h | Log busy % |
|---|---:|---:|---:|---:|
| 00:00-01:00 | 110.1 | 123.2 | 1062.8 | 57.5 % |
| 01:00-02:00 | 122.8 | 136.0 | 140.2 | 54.4 % |
| 02:00-03:00 | 83.8 | 92.4 | 92.4 | 36.3 % |
| 03:00-04:00 | 103.8 | 111.8 | 111.8 | 33.1 % |
| 04:00-05:00 | 79.8 | 92.0 | 838.2 | 49.1 % |
| 05:00-06:00 | 62.3 | 70.1 | 703.8 | 40.0 % |
| 06:00-07:00 | 41.1 | 44.1 | 44.3 | 20.0 % |
| 07:00-08:00 | **28.0** | **30.3** | **30.3** | **14.3 %** |
| 08:00-09:00 | 51.4 | 56.9 | 56.9 | 41.0 % |
| 09:00-10:00 | 42.2 | 45.9 | 45.9 | 24.2 % |
| 10:00-11:00 | 102.1 | 115.0 | 1181.0 | 47.4 % |
| 11:00-12:00 | 115.6 | 128.2 | 1251.8 | 43.4 % |
| 12:00-13:00 | 110.0 | 122.5 | 1058.6 | 48.2 % |
| 13:00-14:00 | 108.7 | 123.2 | 1013.2 | 57.1 % |
| 14:00-15:00 | 117.8 | 134.5 | 1204.6 | 51.6 % |
| 15:00-16:00 | 119.9 | 135.3 | 1060.2 | 50.9 % |
| 16:00-17:00 | 88.6 | 102.2 | 949.7 | 38.7 % |
| 17:00-18:00 | 96.5 | 107.8 | 959.8 | 34.4 % |
| 18:00-19:00 | 86.8 | 97.1 | 806.1 | 23.6 % |
| 19:00-20:00 | 75.6 | 82.8 | 765.2 | 32.3 % |
| 20:00-21:00 | 98.4 | 110.3 | 937.8 | 48.7 % |
| 21:00-22:00 | 100.1 | 113.0 | 922.0 | 36.3 % |
| 22:00-23:00 | 114.2 | 129.0 | 1025.9 | 44.7 % |
| 23:00-00:00 | 113.0 | 124.4 | 1186.9 | 52.7 % |

The trough is **05:00–10:00**, and the single quietest hour is **07:00–08:00**
(28.0 local served/h, 30.3 attempts/h, 30.3 requests/h, 14.3 % log-derived
busy). That is the hour chosen for both edges.

### Per-day demand (12 consecutive nightly 24 h windows)

| Window start (local = UTC) | Weekday | Local served/day | Local attempts/day | Requests/day |
|---|---|---:|---:|---:|
| 2026-11-28 05:00:01 | Saturday | 3126 | 3355 | 40837 |
| 2026-11-29 05:00:01 | Sunday | 2377 | 2694 | 33549 |
| 2026-11-30 05:00:01 | Monday | 1848 | 2055 | 13295 |
| 2026-12-01 05:00:01 | Tuesday | 2464 | 2776 | 16460 |
| 2026-12-02 05:00:01 | Wednesday | 2360 | 2623 | 13615 |
| 2026-12-03 05:00:01 | Thursday | 2533 | 2801 | 14018 |
| 2026-12-04 05:00:01 | Friday | 2498 | 2789 | 17645 |
| 2026-12-05 05:00:01 | Saturday | 3523 | 3894 | 18342 |
| 2026-12-06 05:00:01 | Sunday | 2404 | 2695 | 12998 |
| 2026-12-07 05:00:01 | Monday | 1459 | 1592 | 13492 |
| 2026-12-08 05:00:01 | Tuesday | 694 | 792 | 7246 |
| 2026-12-09 05:00:01 | Wednesday | 786 | 1071 | 7898 |

Weekday means (local served/day): **Mon 1653.5, Tue 1579.0, Wed 1573.0** vs
Thu 2533, Fri 2498, Sun 2390.5, Sat 3324.5. The last three days are
32–68 % below the 12-day mean of 2148/day.

### The choice

- **A full 24 h span contains every hour-of-day bucket exactly once, so total
  expected local demand is invariant to the start hour.** The per-hour table is
  therefore used for the restart edges, not to "lower the total": both edges
  are placed at 07:00, the quietest hour, so the two unavoidable restarts (flip
  at open, restore at close) land in the trough.
- **The day is chosen from the per-day table**, not from the hour table:
  Mon/Tue/Wed are the low-demand weekday cluster (1573–1654 served/day), while
  Thu/Fri are the highest weekdays (2498–2533) and Sat/Sun the highest days
  (2390–3325). **Monday 2026-12-14 is the earliest day in the low-demand
  cluster**, chosen to minimise the wait without opening over a higher-demand
  day. Tuesday 12-15 (mean 1579) is statistically indistinguishable and is the
  fallback if Monday is unavailable (a fallback requires re-registering this
  span *before* the flip, never opening unregistered).
- Rejected: the next 24 h (Thu 12-11 → Fri 12-12) — Thursday is the
  highest-mean weekday in the table; the weekend — Saturday/Sunday are the
  highest-demand days.

## 3. Readiness evidence (Prometheus can take the measurement)

Checked 2026-12-10T21:44:01Z (machine-readable copy:
`docs/dev/slot-steal-preregistration-readiness-2026-12-10.json`).

| Check | Result |
|---|---|
| Prometheus | `http://127.0.0.1:9090`, `/-/ready` = "Prometheus Server is Ready.", v3.15.1 |
| Scrape interval | **15 s** (`monitoring/prometheus.yml` `global.scrape_interval: 15s`; `/api/v1/targets` `llama-proxy` `scrapeInterval: 15s`) |
| Retention | **90 d** (`/api/v1/status/flags` `storage.tsdb.retention.time = 90d`) |
| Target | job `llama-proxy`, `http://localhost:8000/metrics`, health `up` |
| `llama_prefix_cache_reuse_total` | present, `{outcome="reused"}`, `{outcome="cold"}` |
| `llama_slot_steal_total` | present, `{reason="slot_assignment_freed"\|"tenancy_lease_expired"\|"lease_evicted"}` |
| `up{job="llama-proxy"}` | `1` at check; trailing 24 h at 15 s step = 5,761 samples, 598 zero samples in 11 contiguous down-runs (proxy restarts), **no scrape-configuration gap** |
| Exact query — reuse share | `0.9722` (numeric) |
| Exact query — steals/100 turns | `21.61` (numeric) |

Queries executed (the committed `[24h]` shape, as pinned by
`scripts/slot_steal_verdict.py`):

```promql
# reuse share
sum(increase(llama_prefix_cache_reuse_total{outcome="reused"}[24h]))
  / clamp_min(sum(increase(llama_prefix_cache_reuse_total[24h])), 1)

# steal/eviction events per 100 local turns
100 * sum(increase(llama_slot_steal_total[24h]))
  / clamp_min(sum(increase(llama_prefix_cache_reuse_total[24h])), 1)
```

## 4. Pre-window baseline (two slots) — taken at 2 slots, not as a verdict

Machine-readable copy:
`docs/dev/slot-steal-preregistration-baseline-2slot-2026-12-10.json`
(produced by `scripts/slot_steal_verdict.py --json --label "pre-window baseline (2 slots)"`).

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

## 5. Abort / revert trigger (pre-registered before the window opens)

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

## 6. Close-state options (producer Q4 = b)

- **Keep one slot** only if the verdict favours it *and* cites the recorded
  figures against the two-slot baseline above.
- **Otherwise restore the shipped two-slot configuration** (default). After an
  abort the default is always restore two slots.
- The choice is recorded by the close item (`LP-0MXBDSXBF007MOWU`) with the
  reason; this pre-registration does not decide it.

## 7. Caveats and open items for the deploy item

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
- **Counter resets:** 11 proxy restarts occurred inside the trailing 24 h
  (598 down samples). The baseline figures above are `increase()` values that
  tolerate resets, but the window itself must be restart-free to be clean.
- **Two-slot figures are a baseline, not a verdict.** Condition (a) is already
  met at two slots; do not read the baseline as evidence for or against the
  single-slot mechanism.

## 8. Evidence files

- `docs/dev/slot-steal-preregistration-readiness-2026-12-10.json` — Prometheus readiness, series presence, `up` coverage, exact-query values.
- `docs/dev/slot-steal-preregistration-baseline-2slot-2026-12-10.json` — full `slot_steal_verdict.py` payload for the two-slot baseline.
- `docs/dev/slot-steal-preregistration-demand-2026-11-28-to-12-10.json` — per-day and per-hour-of-day demand, sources and conclusions.
- This file — the named span, the trigger and the close-state options.
