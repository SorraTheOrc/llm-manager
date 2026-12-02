# Residency-retention post-deploy 24 h measurement — 2026-11-30T23:42Z → 2026-12-01T23:42Z

**Work item:** LP-0MVZ9U8E7007AXPL — *Measure residency-retention impact over a
24 h post-deploy window (local tokens + GPU busy %)*
**Deploy measured:** LP-0MVZ9TQX4000DPTS residency retention — proxy restart
**2026-11-29T23:41:37Z** (pid 4126901, loaded build `e37e3da30`)
**Dataset:** [`residency-retention-postdeploy-window-2026-11-30-to-12-01.json`](residency-retention-postdeploy-window-2026-11-30-to-12-01.json)
**Report:** `~/proxy-usage-reports/residency-retention-postdeploy-2026-12-01/report.md`
**Raw archive:** `~/proxy-usage-reports/residency-retention-postdeploy-2026-12-01/raw`
(8 segments, `SHA256SUMS`, all verified)

## Verdict

**WINDOW DECLARED INVALID — AC4(a) fails — the token rise is a correlation, not
a credited residency-retention win; the window must be re-run.**

| AC | Metric | Baseline | This window | Δ | Verdict |
|---|---|---|---|---|---|
| **AC2 (primary)** | **Local tokens processed** | **37,954,924** | **57,620,812** | **+51.8 %** | number clears the +15 % bar, but **not creditable** (AC4a) |
| AC2 (detail) | — prompt (input) | 37,517,955 | 57,218,220 | +52.5 % | the win is almost entirely **input**, as expected |
| AC2 (detail) | — completion (output) | 436,969 | 402,592 | −7.9 % | output is flat-to-down: residency adds context, not turns per answer |
| **AC3 (secondary)** | **GPU busy % (power-based)** | **66.4 %** | **45.7 %** | **−20.7 pp** | **not met** (bar: ≥ +5 pp) |
| AC3 (corroboration) | local busy, log-derived | 41.7 % | 44.4 % | +2.7 pp | local busy did **not** follow the hardware figure down |
| **AC4(a) validity** | measured-ratio share | 0.7 % | **1.84 %** (118 / 6,425) | +1.14 pp | **FAIL** (gate: ≥ 5 %) |
| AC4(b) validity | local-routing config change in window | — | none effective | — | pass |
| AC4(c) validity | local `Streams without usage` | 11 | 4 | −7 | pass |
| AC4(d) validity | multi-hour proxy outage | — | none (0 restarts) | — | pass |

**What is nonetheless established:** residency retention is **live and working
behaviourally** — resident admits **1,627 vs 49** (+3,220 %), evicted denials
**3,539 vs 8,134** (−56.5 %), `resident_prefix_insufficient` skips **3,528 vs
7,764** (−54.6 %), wasted prefill tokens **104,109 vs 796,993** (−86.9 %),
post-acceptance evictions **115 vs 254** (−54.7 %). What cannot be claimed is
that the token rise is *caused* by it, because only 1.84 % of residency
decisions carried a measured ratio — the mechanism is not observable at the
required coverage.

## 1. Window and restart integrity (AC1)

| Fact | Value |
|---|---|
| Window | `2026-11-30 23:42:00` → `2026-12-01 23:42:00` (UTC), 24.0 h, half-open |
| Window start basis | **deploy + 24 h 00 m 23 s** (deploy `2026-11-29T23:41:37Z`) — precondition 3 |
| Measurement anchor | proxy pid **230038**, `ps -o lstart` **2026-11-30T14:46:24Z**; anchor marker `2026-11-30 14:46:25,988 - INFO - Logging initialised … pid=230038`; restart attribution `source=manual actor=unknown reason=LP-0MW3ED85H001AX7Z live-probe verification` |
| Loaded build at the anchor | **`2373b5181`** — carries the residency-retention epic `e37e3da30` as an ancestor |
| Proxy restarts **inside** the window | **0** (`wasted_compute.proxy_restarts_in_window = 0`, `backend_restarts_in_window = 0`, `restart_free = true`); no `Logging initialised` / `Starting LLama Proxy Server` / `Shutting down` markers between 23:42:00 and 23:42:00 |
| Backend restarts inside the window | **0** — llama-server pid 230116 (started 2026-11-30T14:46:27Z) served the whole window, so the prompt cache was warm after the anchor |
| Log coverage | **24.0 h of 24.0 h (100 %), no gaps** — `scripts/proxy_usage_window_archive.py coverage`: `complete`, lead-in 0, tail 0 |
| Segments carrying the window | `proxy.log-2026-12-01_00` (5,442 lines), `proxy.log.2026-11-30_20` (30,316), `proxy.log.2026-12-01_02` (30,885), `proxy.log.2026-12-01_08` (112,554), `proxy.log.2026-12-01_14` (72,334), `proxy.log` (60,995) |
| Local activity in every hour | yes — all 24 whole hours report `local_served > 0`; no multi-hour local outage (AC4d) |

### Why this window and not the calendar's anchor-form window

This is the window the item was **first armed to** (`docs/dev/measurement-
windows.md` § 3.1a: *armed to `2026-11-30T23:42:00Z`*), and it is the only one
that satisfies precondition 3.

§ 3.1b then re-armed the item to the anchor-form window
`2026-11-30T14:47:00Z → 2026-12-01T14:47:00Z` (§ 2 formula: window start = first
whole minute after the restart, close at +24 h), on the reading that the
2026-11-30T14:46:24Z restart superseded the original arm. That restart landed
**8 h 56 m before** this window opened, and § 1 is explicit that a restart
*after* a window closes does not void it — the same lenient rule applies to a
restart before it opens. The original arm therefore still stands, and the
anchor-form replacement window does not satisfy precondition 3: it starts
**15 h 05 m** after the residency-retention deploy and **1 minute** after the
anchor restart, which also restarted `llama-server` (cold KV/prompt cache), so
it would measure inside the anchor's own warm-up.

`2026-11-30T23:42:00Z` is the earliest instant that satisfies precondition 3
(deploy + 24 h 00 m 23 s) while staying restart-free (anchor + 8 h 56 m; no
restart inside the window), so it is the window measured here. The calendar is
updated in the same change set so it no longer advertises an unmeasurable
replacement window.

## 2. Deploy and effective configuration (gating preconditions 1–2)

Effective values are read back from the **running process**, not from the
config file:

| Fact | Evidence (read back) |
|---|---|
| Residency-retention code is loaded | `/metrics` exposes `llama_slot_persistence_attempts_total{action=save,outcome=success} 529`, `{action=save,outcome=failure} 42`, `{action=restore,outcome=success} 394`, `{action=restore,outcome=failure} 2` — counters that do not exist in the pre-epic build |
| Tenancy hold is active | `proxy/config.yaml` `server.local_session_tenancy_idle_seconds: 180` (the epic's shipped value), and resident admits rose to 1,627 in-window |
| Slot geometry (unchanged in window) | startup line `2026-11-30 14:46:25,992 - INFO - Large-context routing thresholds: cold=38000 warm=120000 (ctx=262144 slots=2 per_slot_cap=126976 economic_ceiling=120000)` |
| `/slots` surface healthy at read-back | `/health`: `slots_surface_status=ok`, `slots_stale=false`, `slots_snapshot_age_seconds≈4.7`, `slots_max_snapshot_age_seconds=300.0`, `llama_server_running=true` |
| Deploy provenance | `2026-11-29 23:41:41,550 - INFO - Proxy restart attribution: source=manual actor=unknown reason=LP-0MVZ9TQX4000DPTS: residency retention deploy (tenancy idle 180 s, tenant bound derived from slot pool, slot save/restore instrumentation) …` (`proxy.log-2026-11-30_00.gz`) |

### Config/code changes that landed *inside* the window but were not effective

The checkout `HEAD` moved during the window (agents commit continuously); the
**running process kept the modules it imported at 2026-11-30T14:46:24Z**, and
no restart occurred, so none of these were loaded:

| Commit | Time (UTC) | Touched | Effective? |
|---|---|---|---|
| `5a145b22a` | 2026-12-01T11:51:02 | `proxy/config.yaml` (+`server.local_lease_hosts_max: 256`), `proxy/proxy/lease_hosts.py`, `proxy/proxy/server.py` | **no** — new key is unknown to the loaded build; no restart |
| `a80d3d3b8` | 2026-12-01T12:48:27 | `proxy/proxy/audit_budget.py`, `proxy/proxy/handlers.py` | **no** — modules already imported |
| `f568d7713` | 2026-12-01T14:21:58 | `proxy/proxy/router_helpers.py` | **no** — module already imported |
| `563f24ba8`, `9d6d1b61b`, `bfeb7e94a`, `903a6c929`, `b7072b2c1`, `0121e6a26` | in window | tests/docs only | n/a |

No **local-routing** knob (residency, slot geometry, admission pricing,
`local_model_ctx_size`) changed in the running configuration, so AC4(b) holds on
the effective-runtime reading; the added `local_lease_hosts_max` key is a
status-payload bound, not a routing knob. This is recorded rather than silently
assumed because a future auditor reading only `git log` would see a
`config.yaml` commit inside the window.

## 3. Primary metric — tokens processed locally (AC2)

Source: authoritative `tokens=prompt/completion/total` on `Stream finished`
lines (LP-0MVMBM6N400541EH); `Streams without usage`: 733 total, **local 4**
(AC4c baseline 11), so the token totals are not depressed by uncounted streams.

| Field | Baseline | This window | Δ |
|---|---|---|---|
| **Prompt (input)** | 37,517,955 | **57,218,220** | **+52.5 %** |
| Completion (output) | 436,969 | 402,592 | −7.9 % |
| **Total processed locally** | **37,954,924** | **57,620,812** | **+51.8 %** |

Verdict rule: **met** ≥ +15 %, partially met +5…+15 %, not met < +5 %.
The measured **+51.8 %** clears the bar three times over, and the split is the
one a residency win predicts — the gain is in **input** tokens (more resident
context served locally per turn), while output is flat.

**But the verdict is not creditable:** AC4(a) fails (see § 5), so per the item's
Notes this is recorded as a **correlation**. The confound normalisation in § 6
shows what actually moved.

## 4. Secondary metric — GPU busy % (AC3)

| Field | Baseline | This window | Δ |
|---|---|---|---|
| **GPU busy (power-based, `avg_over_time(gpu:computing:bool[24h])`)** | **66.4 %** (57,400 s / 86,400 s) | **45.7 %** (39,458 s / 86,400 s) | **−20.7 pp** |
| Local busy, log-derived (dispatch → finish) | 41.7 % (36,029 s) | 44.4 % (38,355 s) | +2.7 pp |
| of which prefill / decode | — | 24,265 s / 14,090 s | — |

Verdict rule: **met** ≥ +5 pp. Measured **−20.7 pp** → **not met**.

The two figures diverge in the direction the item warns about: the *hardware*
figure counts **any** GPU draw ≥ 90 W, and total workload composition changed
wildly (remote input tokens rose to 1.158 B in-window while local tokens are
57.6 M, i.e. 4.9 % of total tokens versus 3.9 % at baseline). The
hardware figure is dominated by non-proxy GPU work and by total demand, so the
log-derived local busy figure is the corroborating one — and it **rose**
slightly (+2.7 pp) rather than following the hardware figure down.

## 5. Validity gate (AC4)

| Gate | Requirement | Measured | Result |
|---|---|---|---|
| **(a) measurement coverage** | ≥ **5 %** of residency decisions carry a measured ratio (producer-confirmed 2026-11-05, ≈7× the 0.7 % baseline) | **1.84 %** (118 measured of 6,425 decisions) | **FAIL** |
| (b) no local-routing config change in window | none effective | none (see § 2) | pass |
| (c) local `Streams without usage` comparable to 11 | comparable | **4** | pass |
| (d) no multi-hour proxy outage | none | 0 restarts, local activity in every hour | pass |

### AC4(a) — why coverage is still short, by cause

| `measurement=` reason | Decisions | Share of 6,425 | Baseline share |
|---|---|---|---|
| `unavailable:no_slot` | 3,504 | 54.5 % | 58.0 % |
| `unavailable:no_prior_measurement` | 1,546 | 24.1 % | 2.8 % |
| `unavailable:stale_view` | 1,257 | 19.6 % | 39.2 % |
| **measured** | **118** | **1.84 %** | 0.7 % |

`stale_view` (the `/slots` freshness defect) halved as a share, but
`no_prior_measurement` rose from 2.8 % to 24.1 % of all decisions — those are
decisions where the session had no prior measurement to reuse, which the
current gate counts against coverage even though there is nothing to measure.
`no_slot` (54.5 %) remains the largest bucket: a session holding no slot has no
prefix to measure. Against a denominator of *measurable* decisions
(6,425 − 3,504 `no_slot` − 1,546 `no_prior_measurement` = 1,375) coverage would
be 8.6 %, i.e. above the gate — the shortfall is a **denominator definition**
issue as much as a measurement availability issue. That is a producer question
(the 5 % threshold was confirmed against the all-decisions denominator), so the
gate is reported as it stands rather than re-based unilaterally.

The anchor startup also logged
`slots_child_port_unavailable: … falling back to router port 8080 — every
proxy-initiated /slots poll will traverse the router and can 500 during giant
prefill`, which is the mechanism behind the remaining `stale_view` share.

## 6. Confound normalisation (AC5)

Local tokens are demand-driven, so the raw total is not the whole story.

| Metric | Baseline | This window | Δ |
|---|---|---|---|
| Requests | 30,230 | 16,798 | **−44.4 %** (beyond ±20 % → flagged) |
| Sessions | 569 | 378 | −33.6 % |
| Local requests | 1,814 | 3,051 | +68.2 % |
| **Local request share** | 6.0 % | **18.2 %** | +12.2 pp |
| Local turns (answered / unanswered) | 1,811 / 3 | 3,051 / 329 | +68.5 % turns |
| **Local turn share** | 16.1 % | **24.7 %** | +8.6 pp |
| Local tokens per request | 1,256 | 3,430 | +173 % |
| **Local tokens per local turn** | 20,958 | 18,886 | **−9.9 %** |
| Total tokens (all providers) | 968,358,454 | 1,165,478,925 | +20.4 % |
| Local share of all tokens | 3.9 % | 4.9 % | +1.0 pp |

**Which metric moved:** the **local share**, not demand and not per-turn
context. Total requests fell 44.4 % while total tokens rose 20.4 % (remote
audit traffic with very large contexts), so this window ran *less* request
volume but *more* token volume than the baseline. Local tokens rose because
local turns rose 68.5 % and the local request share tripled — consistent with
residency retention admitting more local work — while context per local turn
actually fell ~10 %. A pure demand swing cannot explain a 3× local share with
demand down 44 %.

## 7. Supporting metrics (AC6) — reported, not gated

| Metric | Baseline | This window | Δ | Reading |
|---|---|---|---|---|
| Post-acceptance evictions | 254 | 115 | −54.7 % | improved |
| — by cause | prefill_deadline 126, measured_cache_deficit 99, watchdog 21, idle 6, lease 2 | prefill_eta_exceeded 103, prefill_deadline 3, measured_cache_deficit 3, prefill_stalled 2, idle_timeout 3, lease_evicted 1 | — | `prefill_eta_exceeded` is the renamed/derived deadline class; watchdog evictions gone |
| **Within-budget ETA/deadline refusals** | **429** (frozen baseline; description said 1,865) | **766** | **+78.6 %** | **regression → follow-up** |
| Over-budget `prefill_budget_exceeded` refusals | 4,415 | 3,204 | −27.4 % | improved (these are token-budget refusals, excluded from the row above) |
| Wasted prefill tokens | 796,993 | 104,109 | −86.9 % | improved |
| `resident_prefix_insufficient` skips | 7,764 (description said 7,912) | 3,528 | −54.6 % | improved |
| Resident admits | 49 | 1,627 | +3,220 % | the retention hold is working |
| Evicted denials | 8,134 | 3,539 | −56.5 % | improved |
| Tenant-limit denials | 42 | 0 | — | none |
| **Local turns unanswered** | **3** of 1,811 (0.17 %) | **329** of 3,051 (10.8 %) | — | **regression → follow-up** |

The description's baseline figures for the two rows annotated above
(`1,865` within-budget refusals, `7,912` skips) do not reproduce from the frozen
baseline module (`scripts/residency_baseline.py`: 429 and 7,764), which was
captured from the same archived window. The frozen values are used here because
they are what the same CLI computes for both windows — a like-for-like
comparison — and the discrepancy is recorded rather than smoothed over.

**Local stream errors:** 330 local `Stream finished: reason=error` lines, all
`stream_exception / Local stream error (ReadError)` (`llama-server` dropping the
connection), plus 33 `slot_save_error`. That is what the 329 unanswered local
turns are: the local turn was started and died, not answered. The rate is
~10.1–10.8 % of local turns in **both** the preceding 24 h slice
(2026-11-30T14:47→2026-12-01T14:47: 280 of 2,769) and this window, so it is not
a property of this window — it is a standing local-stream stability regression
against the 0.17 % baseline, and it materially weakens a residency win (resident
turns that die deliver no tokens).

## 8. Follow-ups (AC6/AC4 directions: separate `discovered-from` items)

1. **LP-0MX5CMQY1005FDLM** — raise the measured-ratio share above the AC4(a)
   5 % gate (current 1.84 %; 54.5 % `no_slot`, 24.1 % `no_prior_measurement`,
   19.6 % `stale_view`) and **re-run this 24 h post-deploy measurement** on a
   valid window. Includes re-confirming the denominator the producer intended
   for the 5 % threshold.
2. **LP-0MX5CN1ST00631Q7** — within-budget ETA/deadline refusals rose
   **429 → 766** on this window (+78.6 %); call out as a regression and
   diagnose.
3. **LP-0MX5CN15F003KJUR** — local `ReadError` rate ~10 % of local turns
   (330 of 3,051; 329 unanswered local turns vs 3 at baseline); standing
   local-stream stability regression.

All three are separate `discovered-from:LP-0MVZ9U8E7007AXPL` items (the
producer-confirmed direction for AC6 follow-ups), not children of this task.

## 9. Reproduction (AC1)

```bash
# coverage + restart integrity
python3 scripts/proxy_usage_window_archive.py coverage \
    --log-dir /var/log/llama-proxy \
    --start "2026-11-30 23:42:00" --end "2026-12-01 23:42:00"

# raw evidence (verified copies, SHA256SUMS)
python3 scripts/proxy_usage_window_archive.py archive \
    --log-dir /var/log/llama-proxy \
    --dest ~/proxy-usage-reports/residency-retention-postdeploy-2026-12-01/raw \
    --start "2026-11-30 23:42:00" --end "2026-12-01 23:42:00"

# the measurement (same CLI, same log dir, same 24 h length as the baseline)
python3 .pi/skills/proxy-usage-analysis/scripts/analyze_proxy_usage.py \
    --log-dir /var/log/llama-proxy \
    --start "2026-11-30 23:42:00" --end "2026-12-01 23:42:00" \
    --output-dir ~/proxy-usage-reports/residency-retention-postdeploy-2026-12-01 \
    --no-metrics-update --no-discord --json
```

Baseline (unchanged, authoritative): `~/proxy-usage-reports/2026-11-03/report.md`
— generated 2026-11-02 11:09:54, window `2026-11-01 11:09:07 → 2026-11-02 11:09:07`
(24.0 h), 569 sessions / 30,230 requests. `--no-metrics-update` keeps this
measurement out of the daily `performance_metrics_state.yaml` history (the 05:00
cron owns that series).

## 10. Limitations

- **Perfectly like-for-like is impossible**: the baseline's raw logs have
  rotated out, so only its archived report can be compared; the CLI version is
  the same, but two CLI fields (within-budget refusals, skips) have drifted from
  the figures quoted in the item description — both are reported, with the
  frozen-module values used for the comparison.
- **Demand composition differs** (audit traffic with 100 k+ context prompts):
  total requests −44.4 %, total tokens +20.4 %. Every share-based figure in
  § 6 is therefore more trustworthy than any raw total.
- **The upstream llama-server was restarted** with the anchor (2026-11-30T14:46:27Z),
  so the first hour of the window ran against a cache that was cold at the
  anchor but ~9 h warm by the window start; no restart happened inside the
  window itself.
- **AC4(a) fails**, so no metric in this window can credit or roll back the
  residency fixes on numbers; the behavioural evidence in § 7 says the retention
  hold is live, and the token/share movement is consistent with it — that is a
  correlation, and it is recorded as one.
