# Downtime idle-gate hazard — re-measurement (window 2026-12-12 20:00 → 2026-12-14 20:00 GMT)

Proxy-side measurement artefact for work item **WL-0MXNNWE9C005QDZO** (child of
WL-0MXNILW22002O3BC), produced by
`scripts/idle_gate_hazard_analysis.py` (landed with this slice). It is the
*Hazard table and volume* section that WL-0MXNNWGP1005CFLF integrates into the
ContextHub dated report
(`docs/dev/idle-gate-hazard-remeasurement-2026-12-14.md`).

Everything below is read-only measurement over retained proxy logs; no proxy or
dispatcher behaviour was changed.

## Window, source and cache configuration

- **Window (48 h, exact):** `2026-12-12 20:00:00` → `2026-12-14 20:00:00`
  (host clock on `sorra-agents-1`, GMT) — the canonical window pinned by
  WL-0MXNNWBTB008YXY0.
- **Source:** the verified archive
  `sorra-agents-1:~/proxy-usage-reports/idle-gate-hazard-2026-12-14/raw`
  (23 covering proxy segments, no gaps), copied byte-for-byte to
  `/tmp/idle-gate-hazard-2026-12-15/raw` for the run and re-verified with
  `sha256sum -c SHA256SUMS` (28/28 segments `OK`). The archive's supplementary
  tail segments (after `20:00:00`) are outside the `[--start, --end)` window and
  contribute nothing.
- **Cache configuration in effect over the window** (from the sibling section,
  read from the proxy host's `~/projects/llm` checkout at `c4b570585`):

  | Setting | Value |
  |---|---|
  | `cache-ram` | `40960` MiB |
  | `ctx-checkpoints` | `32` |
  | `local_model_ctx_size` | `655360` tokens (327,680/slot) |
  | `session_slot_pool_size` | `2` |
  | `local_max_concurrent_prefills` | `1` |
  | `local_idle_admit_enabled` / `local_idle_admit_seconds` | `true` / `60` |
  | `local_idle_lease_reuse_enabled` | `true` |
  | model alias / slots | `Qwen`, `total_slots: 2` |

## Hazard table

Command (run from the `llm-manager` checkout, against the verified local copy
of the archive):

```bash
python3 scripts/idle_gate_hazard_analysis.py \
    --log-dir /tmp/idle-gate-hazard-2026-12-15/raw \
    --start "2026-12-12 20:00:00" --end "2026-12-14 20:00:00" \
    --thresholds 30,45,60,90,180 --json
```

Totals over the window: **3,722 returns** from **353 returning sessions**
(4,098 local turns / 373 local sessions in window), **844** pool-level quiet
windows.

| Threshold (s) | Still quiet (%) | Still-quiet count / 3,722 | Mid-task (%) | Mid-task count / still-quiet | Pool quiet ≥ T (%) | Pool quiet windows ≥ T / 844 |
|---:|---:|---:|---:|---:|---:|---:|
| 30 | 7.63 | 284 | 85.92 | 244 | 9.72 | 82 |
| 45 | 5.70 | 212 | 87.26 | 185 | 8.06 | 68 |
| 60 | 4.65 | 173 | 87.28 | 151 | 7.58 | 64 |
| 90 | 3.57 | 133 | 84.96 | 113 | 6.99 | 59 |
| 180 | 2.90 | 108 | 84.26 | 91 | 5.69 | 48 |

**Definitions** (pinned by `tests/test_idle_gate_hazard_analysis.py`, and the
contract this table is computed under):

- *Return*: a local `Stream finished` for session S paired with the next local
  `Stream started` for S inside the window; the return gap is the elapsed time.
- *Still quiet at T*: of all returns, the share whose gap is **strictly
  greater** than T seconds.
- *Mid-task at T*: of the returns still quiet at T, the share whose returning
  turn is followed by at least one further local turn for the same session.
- *Pool quiet ≥ T*: a pool-level quiet window opens when the **last** active
  local stream finishes and closes at the next local `Stream started` (or at
  `--end`); leading quiet before the first start is not a window. The share is
  the count of quiet windows of at least T seconds over all quiet windows.

### Supporting distribution

- Return gaps (3,722): p50 2.9 s, p75 7.4 s, p90 20.6 s, p95 53.1 s,
  p99 2,688 s, max 31,296 s.
- Pool quiet windows (844): p50 2.8 s, p75 6.9 s, p90 26.2 s, p99 1,046 s.
  They total **12.23 h = 25.47 %** of the 48 h window; the 64 windows ≥ 60 s
  hold **11.11 h** (23.16 % of the window), so the long tail of pool quiet time
  sits in a few long (overnight) quiet blocks, not in many medium gaps.

## Did the hazard curve move under the current cache?

Against the pre-cache-change 48 h local-Qwen study quoted in the parent brief
(WL-0MX4UR6LO009OIC1: 5,022 local turns / 451 sessions):

| Threshold (s) | Still quiet — prior study | Still quiet — this window | Mid-task — prior study | Mid-task — this window | Pool quiet ≥ T — prior study | Pool quiet ≥ T — this window |
|---:|---:|---:|---:|---:|---:|---:|
| 30 | 4.1 % | **7.63 %** | 61 % | **85.92 %** | 17.3 % | **9.72 %** |
| 45 | 3.3 % | **5.70 %** | 59 % | **87.26 %** | — | **8.06 %** |
| 60 | 3.1 % | **4.65 %** | 59 % | **87.28 %** | 10.1 % | **7.58 %** |
| 180 | 1.5 % | **2.90 %** | 64 % | **84.26 %** | — | **5.69 %** |

**Reading.** On the pinned definitions the hazard curve is in the same band as
the pre-cache-change study, not order-of-magnitude different, but it has moved
in both directions:

- **Still-quiet share is higher at every comparable threshold** (7.63 % vs
  4.1 % at 30 s; 4.65 % vs 3.1 % at 60 s). A 60 s idle gate therefore waits on
  a slightly larger share of returning sessions than the earlier study
  measured.
- **Pool-level quiet share is lower** at 30 s (9.72 % vs 17.3 %) and 60 s
  (7.58 % vs 10.1 %): under the current 2-slot pool with per-session slot
  save/restore the pool is quiet *less often* in short windows, while a larger
  share of pool quiet time sits in the long ≥60 s windows (23.2 % of the
  window is in 64 windows ≥60 s).
- **Mid-task share given a return is higher** (85–87 % vs 59–64 %): on the
  pinned definition, almost every owner who returns still has work in flight,
  which strengthens the case that interrupting a returning session is costly.
- The curve is flat from 30 s to 90 s in the shape it shares with the prior
  study: the still-quiet share keeps falling (7.63 → 3.57 % by 90 s) and the
  mid-task share barely changes (85.9 → 85.0 %), i.e. moving the gate later
  keeps buying a lower interruption probability without changing *who* is
  interrupted.

**Comparison caveats (important).** The prior study's pipeline is not archived
(no script or fixture survives; its figures are quoted from the WL-0MX4UR6LO009OIC1
brief), so this is a directional comparison, not a like-for-like replication:

1. The prior study measured "owner's stream finish → next request arrival";
   this window pairs a local `Stream finished` with the session's next local
   `Stream started` (the contract's definition).
2. The prior mid-task definition is not reconstructable. The contract's
   definition ("a later local turn for the same session exists") counts a
   session whose later turn falls anywhere in the 48 h window, which is a more
   generous "still mid-task" test than a next-turn-within-a-turn definition and
   is the most likely reason for the 85–87 % vs 59–64 % gap.
3. The session population is all local sessions in the proxy log (interactive
   pi sessions plus downtime-dispatched agent and audit sessions), matching the
   prior study's "5,022 local turns / 451 sessions" framing, but without the
   prior study's interactive/non-interactive split.

The numbers that do not depend on the population definitions — the pool-level
quiet-window shares (9.72 % at 30 s, 7.58 % at 60 s) — are the most directly
comparable and are lower than the pre-cache-change figures.

## Dispatch volume over the same window

Source: `~/projects/ContextHub/.worklog/downtime-dispatches.log` (read-only),
whose ring keeps the last 100 lines. At read time (2026-12-15 ~05:35Z) those
lines span `2026-12-13T23:28:05Z` → `2026-12-15T05:12:04Z`, so inside the
`2026-12-12 20:00` → `2026-12-14 20:00` window the log covers **20.53 h**
(`2026-12-13T23:28:05Z` → `2026-12-14T20:00:00Z`). The earlier 27.5 h of the
window is no longer in the ring; `downtime-coordination.log{,.1,.2,.3}` covers
only `2026-12-14T03:34Z` → `2026-12-14T19:57Z` of the window (70 `dispatch`
decision entries alongside 1,333 `no-dispatch` and 19
`audit-budget-divergence` entries) — rotation has dropped the earlier
coordination segments.

| Volume measure | Value |
|---|---|
| Dispatch records in window (non-enrichment, `dispatchedAt` inside window) | **30** (17 distinct work items) |
| By kind | implement 9, audit 8, plan 7, intake 4, scheduled 2 |
| Audit share | **26.7 %** (8 of 30) |
| Dispatches/day over the 20.53 h of log coverage inside the window | **35.1 / day** |
| Audit dispatches/day over the same coverage | **9.4 / day** |
| Lower bound if spread over the full 48 h window | 15.0 / day (audit 4.0 / day) |

Local preference: 29 of the 30 dispatches carry
`localPreferenceReason: operator-setting`; the remaining 1 has no preference
field. The log also holds 28 pane-enrichment records (the same dispatch
re-emitted with a `paneId`) and 20 `wl-error` records, all 20 of them inside
the window.

**Expected benefit stated in dispatches/day.** At 35.1 dispatches/day (26.7 %
audit, 9.4 audit/day):

- **60 s → 45 s** lets a local dispatch start 15 s sooner, and exposes 39 more
  returning sessions per 48 h (still quiet 4.65 % → 5.70 %, 173 → 212 of
  3,722; all 39 have return gaps in the 45–60 s band) — ~0.81 more potentially
  interrupted returns per day. Of those 39, 34 had a further local turn
  (mid-task counts 185 at 45 s vs 151 at 60 s), so the extra exposure is almost
  entirely mid-task work.
- **60 s → 90 s** avoids 40 still-quiet returns per 48 h (4.65 % → 3.57 %,
  173 → 133 of 3,722, ~0.83 per day) and costs 5 pool quiet windows per 48 h
  (64 → 59 of 844, 0.59 percentage points) that a 60–90 s gate would have been
  eligible to use.

At 35 dispatches/day a threshold change moves the expected interruption count
by well under one session per day, so the threshold is a marginal lever — the
free-slot band and the mid-task share (85–87 % of still-quiet returns are
still mid-task) are the larger terms, which is what WL-0MXNNWFVD007OJAM and
WL-0MXNNWGP1005CFLF weigh.

Reproducible volume command:

```bash
python3 - <<'EOF'
import json, collections, datetime as dt
START, END = "2026-12-12T20:00:00", "2026-12-14T20:00:00"
recs = [json.loads(l) for l in open(
    "/home/rgardler/projects/ContextHub/.worklog/downtime-dispatches.log") if l.strip()]
disp = [r for r in recs if r.get("dispatchedAt")]
inw = [r for r in disp if START <= r["dispatchedAt"][:19] < END]
base = [r for r in inw if r.get("itemId") and not r.get("enrichment")]
kinds = collections.Counter(r["kind"] for r in base)
hours = (dt.datetime.fromisoformat(END + "+00:00")
         - dt.datetime.fromisoformat(min(r["dispatchedAt"] for r in inw).replace("Z", "+00:00"))
        ).total_seconds() / 3600
print("dispatches", len(base), dict(kinds),
      "audit_share_pct", round(100 * kinds["audit"] / len(base), 1),
      "covered_hours", round(hours, 2),
      "dispatches_per_day", round(len(base) / hours * 24, 1))
EOF
```

## Reproducibility and limitations

- Hazard command above; JSON output is the schema pinned in the test contract
  (`window`, `thresholds_s`, `totals`, `hazard`) and the Markdown rendering is
  the default (non-`--json`) output.
- The archive copy is verified against the archive's own `SHA256SUMS`; segment
  coverage (`coverage.json`, no gaps) is the sibling slice's record.
- Timestamps are taken at the proxy log's millisecond resolution for ordering
  and gap arithmetic (the shared `lib.proxy_logs.parse_line_timestamp`
  truncates to seconds; the start/finish lines routinely share a second).
- The dispatch volume for the first ~27.5 h of the 48 h window is unrecoverable
  from the ring-capped dispatch log; the reported 35.1 dispatches/day is over
  the 20.53 h that is inside the window and is the figure to quote.
- The comparison with the pre-cache-change study is directional (see caveats
  above); the pinned definitions are the contract this tool enumerates.
