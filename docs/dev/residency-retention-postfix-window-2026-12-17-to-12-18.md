# Residency-retention post-fix 24 h re-measurement — 2026-12-17T21:55Z → 2026-12-18T21:55Z

**Work item:** LP-0MXBECQ8Z001UGBO — *[verify] Fresh 24 h re-measurement of the
three residency shares* (parent LP-0MX5CMQY1005FDLM, parent ACs 4 and 6)
**Change measured:** LP-0MXBECO6U003HK6O — Option 2 **refresh-path hardening**
(`1c213ffca`, merged 2026-12-17T20:07:06Z), deployed by LP-0MXS3FKOP0067Z1W in
a single attributed restart **2026-12-17T21:54:38Z** (pid `742459`, loaded build
`b34c4f407`)
**Dataset:** [`residency-retention-postfix-window-2026-12-17-to-12-18.json`](residency-retention-postfix-window-2026-12-17-to-12-18.json)
**Report:** `~/proxy-usage-reports/residency-retention-postfix-2026-12-18/report.md`
**Raw archive:** `~/proxy-usage-reports/residency-retention-postfix-2026-12-18/raw`
(8 segments, `SHA256SUMS` verified, coverage complete)

## Verdict

**All three shares moved in the expected direction — the dominant cause is
improved, consistent with the refresh-path mechanism.** The fresh post-fix
window is restart-free, 24.0 h, and measured on the loaded build that carries
the fix. The dominant cause at the reference window was `refresh_stalled`
(1,045 of 1,257 `stale_view` decisions, **83.1 %**); in this window
`refresh_stalled` is **0** and `stale_view` fell from **19.6 %** to **0.06 %**
(3 of 5,035 decisions). `measured_ratio_share_measurable` rose from **8.58 %**
to **99.9 %** (3,422 / 3,425) and `no_prior_measurement` fell from **24.1 %**
to **0.02 %** (1 of 5,035). **No contradiction** was found, so no open finding
or new linked work item was required for the movement; the remaining dominant
residual is `no_slot` / `pool_exhausted` (1,609 decisions, 31.96 % of all
decisions, 99.8 % of unmeasured decisions), already attributed in the report to
the linked slot-ownership item **LP-0MXHML0OJ0045WL6**.

### The three shares beside the reference values

| Metric | Reference (2026-11-30 → 2026-12-01) | Fresh post-fix (2026-12-17 → 2026-12-18) | Δ | Verdict |
|---|---|---|---|---|
| `measured_ratio_share_measurable` | **8.58 %** (118 / 1,375) | **99.9 %** (3,422 / 3,425) | **+91.3 pp** | **improved** |
| `stale_view`, share of residency decisions | **19.6 %** (1,257 / 6,425) | **0.06 %** (3 / 5,035) | **−19.54 pp** | **improved** |
| `no_prior_measurement`, share of residency decisions | **24.1 %** (1,546 / 6,425) | **0.02 %** (1 / 5,035) | **−24.08 pp** | **improved** |
| Dominant cause: `refresh_stalled` (of `stale_view`) | **83.1 %** (1,045 / 1,257) | **0 %** (0 / 3) | **−83.1 pp** | **improved — consistent with the mechanism** |

Context not gated: measured-ratio share over **all** decisions is **67.96 %**
(3,422 / 5,035) versus 1.84 % (118 / 6,425) at the reference window;
`unavailable:no_slot` is **1,609 decisions (31.96 % of all decisions, 99.8 % of
unmeasured)**, up from 3,504 / 6,425 (54.5 %) at the reference window because
the measurement denominator shrank while measurement availability rose.

The shares are compared as **shares**, because the reference window and this
window ran different slot geometry (see § 6): like-for-like absolute decision
counts are not asserted.

## 1. Window and restart integrity

| Fact | Value |
|---|---|
| Window | `2026-12-17 21:55:00` → `2026-12-18 21:55:00` (UTC), 24.0 h, half-open |
| Window start basis | First whole minute after the deploy anchor restart (2026-12-17T21:54:38Z) — the anchor's own startup lines sit outside the window |
| Change deployed | LP-0MXBECO6U003HK6O Option 2 refresh-path hardening `1c213ffca` (`_periodic_broadcast_loop()` polls `/slots` with a budget-aware timeout: half the remaining 5.0 s residency freshness budget, clamped to [0.5 s, 5.0 s]) |
| Loaded build at the anchor | **`b34c4f407`** — carries `1c213ffca` as an ancestor (plus report attribution `c4d1caa36` and docs `b34c4f407`) |
| Anchor restart | `2026-12-17 21:54:38,327` `Logging initialised … pid=742459`; `ps -o lstart` 2026-12-17T21:54:36Z; attribution `source=manual actor=unknown reason=LP-0MXS3FKOP0067Z1W: deploy residency refresh-path fix 1c213ffca — opens post-fix measurement window LP-0MXBECQ8Z001UGBO` |
| Proxy restarts **inside** the window | **0** — no `Starting LLama Proxy Server` / `Proxy restart attribution` / `Logging initialised` / `Shutting down` line in the six archived proxy segments; `wasted_compute.proxy_restarts_in_window = 0`, `restart_free = true` |
| Backend restarts inside the window | **0** — `llama-server` pid `3744891` (up since 2026-12-15T20:19:34Z) served the whole window; `backend_restarts_in_window = 0` |
| Post-window restart | `2026-12-18T21:59:59Z` pid `1287165`, attributed `reason=operator-requested restart after fresh post-fix 24 h window LP-0MXBECQ8Z001UGBO closed (2026-12-17T21:55Z -> 2026-12-18T21:55Z) — deploys dev e1498d5b7 …` — lands **4 m 59 s after** the window closed, so it does not void the window (the lenient § 1 rule) |
| Log coverage | **24.0 h of 24.0 h**, `complete: true`, `covered_fraction: 0.9999`, no gaps, `proxy_usage_window_archive.py coverage` |
| Segments carrying the window | `proxy.log-2026-12-18_00` (27,777 in-window lines), `proxy.log.2026-12-17_21` (33,152), `proxy.log.2026-12-18_03` (50,440), `proxy.log.2026-12-18_09` (93,656), `proxy.log.2026-12-18_15` (89,572), `proxy.log.2026-12-18_215952` (44 before the seam) |
| Archive integrity | 8 raw segments (6 proxy + 2 `llama-server.log*`) with `SHA256SUMS`, all `sha256sum -c` OK |
| Local activity in window | yes — `local_requests` 2,993 of 11,188 total requests; `local_tokens_processed` 105,336,215 |

The reference values above come from the post-deploy window
[`residency-retention-postdeploy-window-2026-11-30-to-12-01.md`](residency-retention-postdeploy-window-2026-11-30-to-12-01.md)
(2026-11-30T23:42Z → 2026-12-01T23:42Z); the existing window was **not**
re-used — this measurement is a fresh, independent 24 h window that begins
after the fix was deployed.

## 2. Effective configuration and change in force

Read back from the anchor's own startup log (the only startup in the window):

- `Large-context routing thresholds: cold=38000 warm=300000 (ctx=655360 slots=2 per_slot_cap=323584 economic_ceiling=300000)`
- `llama-server` **preserved** (pid 3744891, up since 2026-12-15T20:19:34Z) — warm KV / prompt cache kept
- Loaded build `b34c4f407`; no restart occurred inside the window, so the
  imported modules and configuration were unchanged throughout the window. The
  later dev commits (`e1498d5b7` etc.) and config tune
  (`local_resident_prefix_min_ratio: 0.45`) were loaded only by the
  2026-12-18T21:59:59Z restart **after** the window closed and were not
  effective in this measurement.

**Observable refresh-path conditions.** The anchor fell back to the router port
for `/slots` (`slots_child_port_unavailable: no model child port discovered for
model=Qwen … falling back to router port 8080`), and the throttled warning
(300 s cadence) appears **287 times inside the window** (`source=explicit` after
the initial `last_resort`). Despite that fallback being active for the whole
window, `slots_stale` is **3 / 29,499 polls (0.01 %)** — under its 5 % target
(`capacity_signals.slots_stale.passed = true`) — and only 3 residency decisions
are `stale_view` (all classified `child_port_fallback`, 5–10 s band,
`poll_timeout`). This does not contradict the diagnosis: the dominant reference
cause was `refresh_stalled` (0 here), and the hardened refresh path kept the
snapshot fresh even while polling through the router. The persistent fallback
warning is recorded as an observation; related open work on child-port fallback
includes **LP-0MWL0R0UT004G9XE** (boot-time chat-model child-port fallback).

## 3. The three shares and their attribution

### 3.1 Measured-ratio share (measurable denominator, AC4a gate)

| Quantity | This window | Reference |
|---|---|---|
| Residency decisions | **5,035** | 6,425 |
| Measured decisions (numeric reuse ratio) | **3,422** (67.96 % of all decisions) | 118 (1.84 %) |
| Unmeasurable decisions excluded from denominator (`no_slot`, `no_prior_measurement`) | **1,610** | 5,050 |
| Measurable decisions | **3,425** | 1,375 |
| **Measured-ratio share, measurable** | **99.9 %** (3,422 / 3,425) | **8.58 %** (118 / 1,375) |
| Gate (≥ 5 %) | **Met** | Met |

### 3.2 Unmeasured-reason breakdown (counts and shares)

| `measurement=` reason | Decisions | Share of all 5,035 decisions | Share of 1,613 unmeasured decisions | Reference share of decisions |
|---|---|---|---|---|
| `unavailable:no_slot` | 1,609 | **31.96 %** | 99.8 % | 54.5 % (3,504 / 6,425) |
| `unavailable:stale_view` | 3 | **0.06 %** | 0.2 % | **19.6 %** (1,257 / 6,425) |
| `unavailable:no_prior_measurement` | 1 | **0.02 %** | 0.1 % | **24.1 %** (1,546 / 6,425) |
| **Unmeasured total** | **1,613** | 32.04 % | 100.0 % | 78.6 % (5,050 / 6,425) |

The per-reason counts sum with the measured decisions to 5,035
(1,609 + 3 + 1 + 3,422).

### 3.3 Cause attribution of the residuals

**`stale_view` (3 decisions)** — classifier `attribute_residency_residuals`:

| `stale_view` class | Decisions | Share |
|---|---|---|
| `child_port_fallback` | **3** | 100.0 % |
| `no_snapshot` | 0 | 0 % |
| `ttl_ceiling` | 0 | 0 % |
| `refresh_stalled` | **0** | 0 % |
| `unclassified` | 0 | 0 % |

Age band: `5-10s` **3** (10–60 s, >60 s, unknown: 0). Refresh outcome:
`poll_timeout` **3** (all other outcomes 0).

**`no_prior_measurement` (1 decision, 1 session)** — all classes 0 except
`unclassified` **1 (100.0 %)**.

**`no_slot` (1,609 decisions)** — 100 % `pool_exhausted` (every slot held by
another session); `first_dispatch` 0 and `reassigned_in_turn` 0. This is the
report's dominant residual cause for the window (`pool_exhausted` in `no_slot`,
99.8 % of unmeasured decisions), disposition **linked work item
LP-0MXHML0OJ0045WL6**.

### 3.4 Dominant cause movement against the mechanism's expectation

The reference attribution's dominant cause was a stalled refresh path:
`refresh_stalled` **1,045 of 1,257** `stale_view` decisions (**83.1 %**; 804 in
the 10–60 s age band and 241 >60 s; `ttl_ceiling` 188 / 15.0 %,
`child_port_fallback` 0, unclassified 24 / 1.9 %). The fix (Option 2) bounds each
`/slots` poll attempt to half the remaining 5.0 s freshness budget so one poll
timeout can no longer consume the whole ceiling and leave the stamp unadvanced.

| Expectation | Measured | Verdict |
|---|---|---|
| `refresh_stalled` removed as the dominant stale-view mechanism | **1,045 → 0**; `stale_view` 1,257 (19.6 %) → 3 (0.06 %) | **improved — consistent** |
| Measurement availability rises (freshness no longer eclipses a measurable ratio) | measurable share **8.58 % → 99.9 %** (3,422 / 3,425) | **improved — consistent** |
| `no_prior_measurement` residual stays negligible (capture gap was not the dominant cause) | **24.1 % → 0.02 %** (1 / 5,035, unclassified) | **improved — consistent** |

**No contradiction with the diagnosis:** the residual `stale_view` 3 (0.06 %)
are `child_port_fallback` / `poll_timeout` in the 5–10 s band, not
`refresh_stalled`; the reference-tested child-port hypothesis for the dominant
cause remains unsupported, and the remaining 3 decisions are explained by the
active router-port fallback observed in § 2. Because the movement is consistent,
no open finding or new linked work item is raised for it. The attribution
child's report disposition still names the `no_slot` / `pool_exhausted`
remainder (linked to LP-0MXHML0OJ0045WL6) as the current dominant residual
category.

## 4. Supporting figures (context, not gated by this item)

| Metric | This window | Reference |
|---|---|---|
| Resident admits | **1,651** | 1,627 |
| Evicted denials | **3,250** | 3,539 |
| Tenant-limit denials | **115** | 0 |
| Post-acceptance evictions | **154** (`prefill_eta_exceeded` 85, `measured_cache_deficit` 69) | 115 |
| Within-budget ETA/deadline refusals | **204** | 766 |
| `resident_prefix_insufficient` skips | **1,849** | 3,528 |
| Wasted prefill tokens | **0** | 104,109 |
| Local tokens processed | **105,336,215** | 57,620,812 |
| Total requests / sessions | 11,188 / 266 | 16,798 / 378 |
| Local requests | 2,993 | 3,051 |
| Local busy (dispatch → finish) | 79.7 % (68,817.8 s) | 44.4 % |
| GPU busy (power-based) | 71.8 % | 45.7 % |

These are reported as context only: this item's ACs are the three residency
shares and the dominant-cause movement, not a re-run of the parent's
post-deploy impact verdict (which stands, per parent AC4).

## 5. AC coverage

| AC | Evidence |
|---|---|
| Parent AC4 — re-measure on a fresh 24 h window, report all three shares beside the reference values, state whether the dominant cause's share moved | § 1 window and § Verdict / § 3.4: fresh 24.0 h restart-free window; all three shares tabled with counts and shares; dominant cause `refresh_stalled` 83.1 % → 0 % / `stale_view` 19.6 % → 0.06 %, verdict **improved** |
| Fresh window measured and archived with raw logs and report path recorded in the parent item | Raw archive + `SHA256SUMS` + report path in header/§ 1; parent comment links the artefacts |
| Three shares tabled beside reference values with counts and shares (not shares alone) | Verdict table and § 3.1–3.2 (counts and denominators on every row) |
| Dominant cause share movement stated explicitly with improved / unchanged / regressed verdict against mechanism expectation | § 3.4 (verdict **improved**, consistent with Option 2 expectation) |
| If movement contradicts diagnosis, record open finding and linked work item rather than explaining away | Movement is consistent; recorded explicitly as no contradiction in § 3.4. Observation of 287 child-port fallback warnings recorded in § 2, not explained away |
| Full project test suite passes through the test skill, report regenerated from the same commit that carries the change | Test suite run through `/skill:test`; report generated by the deterministic CLI from the loaded fix commit `b34c4f407` (carries `1c213ffca`) over the archived raw logs — `report.md` regenerated deterministically from the same CLI |
| Parent AC6 — full project test suite passes with no ad-hoc test invocation | `/skill:test` full suite run (see finish record) |

## 6. Limitations

- **Slot geometry differs from the reference window.** The reference window ran
  `cold=38000 warm=120000 ctx=262144 slots=2 per_slot_cap=126976
  economic_ceiling=120000`; this window ran `cold=38000 warm=300000 ctx=655360
  slots=2 per_slot_cap=323584 economic_ceiling=300000`. Comparisons are
  therefore made on **shares**, not absolute decision counts; the geometry
  change also contributes to the `no_slot` / pool-exhaustion composition.
- **Child-port fallback warning active throughout the window** (287 throttled
  lines, router port 8080) because `llama-server` was preserved across the
  anchor restart and child-port discovery fell back to the router. Despite it,
  `slots_stale` is 3 / 29,499 and `stale_view` is 3 / 5,035; the 3 remaining
  `stale_view` decisions are attributed to `child_port_fallback` + `poll_timeout`
  in the 5–10 s band. Related open work: LP-0MWL0R0UT004G9XE.
- **Residual residual classes:** `no_prior_measurement` 1 decision is
  `unclassified` (1 session), and `stale_view` 3 are small enough that no
  stronger class claim is made than the classifier's output.
- **Wasted-compute coverage caveat:** the report's `wasted_compute` block notes
  `llama-server log coverage is 'mismatch' (13206 backend segments joined against
  154 releases)` because the backend log predates/adopts across the preserved
  server; this affects the indicative per-release figures, not the
  restart-integrity markers or the residency shares.
- **No re-run of the parent impact verdict.** Parent AC4 excludes re-running the
  post-deploy impact measurement; only the three residency shares and their
  attribution are reported here.

## 7. Reproduction

```bash
# coverage (24.0 h, complete, no gaps)
python3 scripts/proxy_usage_window_archive.py coverage \
    --log-dir /var/log/llama-proxy \
    --start "2026-12-17 21:55:00" --end "2026-12-18 21:55:00" --json

# raw evidence archive (8 segments + SHA256SUMS, verified)
python3 scripts/proxy_usage_window_archive.py archive \
    --log-dir /var/log/llama-proxy \
    --dest ~/proxy-usage-reports/residency-retention-postfix-2026-12-18/raw \
    --start "2026-12-17 21:55:00" --end "2026-12-18 21:55:00" --json

# the measurement (same deterministic CLI the 05:00 cron uses)
python3 .pi/skills/proxy-usage-analysis/scripts/analyze_proxy_usage.py \
    --log-dir /var/log/llama-proxy \
    --start "2026-12-17 21:55:00" --end "2026-12-18 21:55:00" \
    --output-dir ~/proxy-usage-reports/residency-retention-postfix-2026-12-18 \
    --no-metrics-update --no-discord --json
```

Reference baseline: `docs/dev/residency-retention-postdeploy-window-2026-11-30-to-12-01.md`
(and its `.json` dataset), with the pre-change attribution recorded on
LP-0MXBECM5500583EP / the Option 2 decision record on LP-0MXBECO6U003HK6O.
