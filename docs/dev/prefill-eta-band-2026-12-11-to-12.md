# Measured-basis prefill ETA — 24 h before/after band (2026-12-11 16:06:08 → 2026-12-12 16:44:19 UTC)

**Work item:** LP-0MXHNIIZD006EFWH — *[verification] 24h before/after ETA band on a window with live residency measurement and non-zero resident admissions*
**Parent:** LP-0MWRQ6LSV009DVP4 — *[bug] Prefill-ETA prices from predicted cache ratio while a measured resident prefix is available and discarded*
**Dataset:** [`prefill-eta-band-2026-12-11-to-12.json`](prefill-eta-band-2026-12-11-to-12.json)
**CSV:** [`prefill-eta-band-2026-12-11-to-12.csv`](prefill-eta-band-2026-12-11-to-12.csv)

## Verdict

- **AC1 precondition: met.** The window records **87 measured resident admissions** (> 0) and states the measured-basis share over **all** local admission decisions: **48.56 %** (2 821 / 5 809) of all `local_admission_guard` decisions, with the residency-decision measurement share **36.13 %** (1 578 / 4 368) and the unmeasured `unavailable:*` causes reported separately. The pair-based figure (83.9–89.0 %) is shown only as a secondary breakdown, never as the headline.
- **AC2 band: met.** Against the recorded pre-change 2026-11-21 baseline, the LP-0MWRQ6LSV009DVP4 AC5 band passes all three thresholds: local request share **24.67 %** (≥ 18.3 %), ETA guard refusal rate **61.17 %** (≤ 61.3 %, margin 0.13 pp), post-acceptance evictions **39** (≤ 57).
- **AC2 accuracy: recorded, and it did not improve.** `prefill_eta_accuracy` is **p50 7 116.5 % / p90 8 831.6 %** on 2 157 matched pairs, worse than the recorded pre-change baseline p50 **863.4 %** (8.24×) and the field-review comparator **172.1 %**. The guard over-predicts: predicted p50 8.4 s vs observed p50 0.12 s. The band passing is an admission/refusal-shape result, not an accuracy improvement.
- **AC3 refusal path:** captured for the same window — `local_admission_reserve admit=false` **505** (prefill_budget_exceeded **484**, eta_exceeds_budget **20**, prefill_eta_exceeds_deadline **1**) and `local_dispatch_outcome outcome=remote` **6 668**.

---

## 1. Window and restart integrity

| Fact | Value |
|---|---|
| Window | `2026-12-11 16:06:08` → `2026-12-12 16:44:19` UTC (24.6364 h) |
| Anchor restart | `2026-12-11 16:06:07,056` — `Proxy restart attribution: source=manual actor=unknown reason=LP-0MXIXXGIU001MEBY: sidecar pairing attribution (logging-only, 7d68e842a)` |
| Loaded build | **`7d68e842a`** (2026-12-11T12:56:06Z); contains the measured-basis ETA change `af0e39273` (`git merge-base --is-ancestor af0e39273 7d68e842a` → yes) |
| Next restart (window close) | `2026-12-12 16:44:19,471` — deploy of `dev` through `c99d18d33` |
| Restart-free proof | `wasted_compute`: **0 proxy restarts**, **0 backend restarts**, `restart_free=true` |
| Log files read | `proxy.log.2026-12-11_16.gz`, `proxy.log-2026-12-12_00.gz`, `proxy.log.2026-12-11_22.gz`, `proxy.log.2026-12-12_04.gz`, `proxy.log.2026-12-12_10.gz`, `proxy.log.2026-12-12_164413.gz` |
| Coverage | complete across the window; longest quiet gap 749 s (12.5 min), no restart marker inside |
| Why this window | It is the **only ≥ 24 h restart-free proxy interval** in the logs retained at run time (2026-12-08 → 2026-12-15): frequent deploys after 2026-12-12 close every later interval well inside 24 h |

**Configuration-era guard for later readers.** These numbers belong to
build `7d68e842a` served continuously over the window above. They must not be
re-run or re-compared against later builds without opening a new window: the
proxy restarted at `2026-12-12 16:44:19` (`c99d18d33`) and many times after
(including `LP-0MXHMXRI0009E2QK` on 2026-12-14). Re-running the command against
today's `proxy.log` will select a different era.

## 2. AC1 — precondition asserted before measuring

| Check | Value | Gate / note |
|---|---:|---|
| Resident admissions | **87** | > 0 — **met** (`routing_resident_prefix` measured admits, i.e. the report's "Resident admissions (ratio at/above threshold)") |
| Residency admit decisions (all) | 2 430 | includes 2 343 `unavailable:no_prior_measurement` admits |
| Measured-basis share — **all local admission decisions** | **48.56 %** (2 821 / 5 809) | all `local_admission_guard` decisions (admit 2 419 + reject 3 390; measured 2 821, predicted 2 988, unknown 0) |
| — adjudicated decisions (excl. 267 inert admits) | 47.47 % (2 631 / 5 542) | guard decisions that actually priced an admission |
| — admitted ETA-priced (`basis_split`, report key) | 83.9 % (2 030 / 2 419) | secondary; includes inert/unmatched admits |
| — matched pairs | 88.97 % (1 919 / 2 157) | secondary context only — **not the headline** (parent AC8) |
| Residency decisions measured share (like-for-like vs 2.3 % baseline) | **36.13 %** (1 578 / 4 368) | measured 1 578; `unavailable:no_prior_measurement` 2 343, `unavailable:stale_view` 406, `unavailable:no_slot` 41 |
| Measured share over measurable residency decisions | 79.54 % (1 578 / 1 984) | excludes `no_slot` + `no_prior_measurement` (2 384) |

Both preconditions are met, so the window is **not** `inconclusive`; the
numbers above are the measured result and the refusal-path mix below is
recorded with them.

## 3. AC2 — before/after band

### 3.1 `prefill_eta_accuracy` and measured-basis share vs recorded baselines

| Figure | 2026-11-21 pre-change baseline | 2026-12-08→09 field-review comparator | **This window (2026-12-11→12)** |
|---|---:|---:|---:|
| `prefill_eta_accuracy` p50 | 863.4 % | 172.1 % | **7 116.5 %** |
| `prefill_eta_accuracy` p90 | not recorded | not recorded | **8 831.6 %** |
| Matched pairs | — (4 902 adjudicated) | — | 2 157 |
| Predicted p50 / observed p50 | 34.95 s / 3.44 s | 19.1 s / 5.68 s | 8.4 s / **0.12 s** |
| Measured-basis share (honest headline) | 2.3 % (residency decisions; 103 / 4 457) | 65.1 % (matched pairs) | **48.56 %** of all guard decisions; **36.13 %** of residency decisions |
| Measured-basis share (admitted ETA-priced) | — | 65.1 % of matched pairs | 83.9 % (2 030 / 2 419) |

The error figure **worsened** against both baselines: p50 7 116.5 % is
+6 253.1 pp (8.24×) over the recorded 2026-11-21 baseline, because observed
first bytes are far faster than the enrolled ETA (observed p50 0.12 s vs
predicted 8.4 s). This is the known over-prediction regime (prompt-cache warmth
not visible to the ETA — LP-0MWRQ6ZID000HZAZ), not an accuracy win; the
comparison is reported explicitly rather than presented as an improvement.

### 3.2 LP-0MWRQ6LSV009DVP4 AC5 band

| Criterion | Baseline (2026-11-21) | Threshold | This window | Met? |
|---|---:|---|---:|---|
| Local request share | 20.3 % (2 148 / 10 572) | ≥ 18.3 % | **24.67 %** (2 183 / 8 849) | **yes** (+6.37 pp over threshold) |
| ETA guard refusal rate | 58.3 % (2 857 / 4 902) | ≤ 61.3 % | **61.17 %** (3 390 / 5 542) | **yes** (margin 0.13 pp; 267 inert admits excluded from adjudicated) |
| `local_eviction_after_acceptance` | 57 events | ≤ 57 | **39 events** (1.58/h; all `prefill_eta_exceeded`) | **yes** (−18 events) |

**Band verdict: MET (all three thresholds).** The band's own baseline
(2026-11-21) is recorded in
[`prefill-admission-conversion.md`](prefill-admission-conversion.md); the band
reports admission shape, not ETA calibration. The accuracy result in § 3.1 is
recorded alongside it and is not an improvement.

## 4. AC3 — interaction with the refusal path

Same window, parsed from `local_admission_reserve` and `local_dispatch_outcome`
lines (the analysis CLI does not expose these two surfaces):

| Measure | Count |
|---|---:|
| `local_admission_reserve admit=false` total | **505** |
| — `reason=prefill_budget_exceeded` | **484** (95.8 %) |
| — `reason=eta_exceeds_budget` | 20 |
| — `reason=prefill_eta_exceeds_deadline` | 1 |
| `local_admission_reserve admit=true` | 140 |
| `local_dispatch_outcome outcome=remote` | **6 668** |
| `local_dispatch_outcome outcome=local_accepted` | 2 239 |
| `local_dispatch_outcome outcome=local_refused` | 306 |
| Guard reject reasons (context) | `prefill_budget_exceeded` 3 351; `eta_exceeds_budget_direct` 29; `prefill_eta_exceeds_deadline` 8; `eta_exceeds_budget` 2 |
| Guard admit reasons (context) | `eta_exceeds_budget_direct` 2 123; `inert_admit` 267; `within_budget` 29 |

The refusal path is dominated by `prefill_budget_exceeded` on both the guard
and the reserve side, and 6 668 dispatches still went downstream remote against
2 183 local requests: an ETA-accuracy change that does not alter who is served
locally is visible here as such.

## 5. Reproduction

Window bounds come from the two restart attribution lines in § 1. The report
figures come from the deterministic CLI:

```bash
python3 .pi/skills/proxy-usage-analysis/scripts/analyze_proxy_usage.py \
  --start "2026-12-11 16:06:08" --end "2026-12-12 16:44:19" \
  --output-dir /tmp/eta-band-window --no-metrics-update --no-discord --json \
  > /tmp/eta-band-window/summary.json
```

`local_admission_reserve` and `local_dispatch_outcome` counts are a direct scan
of the same six log files restricted to `[2026-12-11 16:06:08,
2026-12-12 16:44:19]` (timestamp prefix matched, exact-line dedupe across the
overlapping rotation segments). All figures are reproduced in the committed
JSON/CSV pair; the CSV is the flat view of the same numbers.

## 6. Caveats

- The window is the only ≥ 24 h restart-free interval retained in the logs; the
  proxy restarts every few hours after 2026-12-12, so no later ≥ 24 h window
  exists to cross-check this era.
- `wasted_compute` notes `llama-server log coverage is 'mismatch'` for the
  backend attributions; that caveat applies to backend accounting, not to the
  proxy-log counts above (and the window reports 0 backend restarts).
- The 2026-11-21 baseline has no recorded p90, so the p90 comparison is
  first-recorded here rather than a before/after claim.
