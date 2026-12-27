# Prefill-deadline residual V3 — never-started 7-day window: voided arm, live-regime finding

**Work item:** LP-0MWM0CRPQ000E2LJ (V3, never-started 7-day window; parent
LP-0MWM0B7IQ008W2FP).
**Kind:** evidence / finding. This document and its JSON artefact change no
proxy behaviour, threshold or configuration.
**Artefact:** [`prefill-deadline-residual-v3-never-started-7d.json`](prefill-deadline-residual-v3-never-started-7d.json).
**Band:** [`never-started-regression-band-2026-12-04.json`](never-started-regression-band-2026-12-04.json).

## 0. Result at a glance

V3's armed 7-day restart-free window
(`2026-12-07T21:25:00Z → 2026-12-14T21:25:00Z`, loaded build `1059511f2`,
anchor pid `3076712`) was **truncated at 23 h 01 m** by two unattributed
restarts on `2026-12-08` (`20:26:39Z` and `20:27:29Z`). Per
`docs/dev/measurement-windows.md` § 1 a partial window never yields a PASS, and
per § 3.1h the producer decision of `2026-12-08T22:15Z` took no re-arm: it
deferred the run to `startOn 2026-12-17T22:00:00Z` to measure the then-live
regime and state it explicitly.

At run time (2026-12-18) **no ≥ 7-day restart-free span existed** — the longest
restart-free gap between consecutive retained restart markers was **24.35 h**
(2026-12-16T00:31:59Z → 2026-12-17T00:53:16Z). The declared window is therefore
recorded as **void / not certified** (AC1, AC7).

So that the window is not a bare "cannot measure", the live regime was measured
on the most recent restart-free 24 h window that satisfies the same anchor and
ancestry rules: `2026-12-17T21:55:00Z → 2026-12-18T21:55:00Z` (anchor restart
`2026-12-17T21:54:38Z`, pid `742459`, **loaded build `b34c4f407`**, local
dispatch **enabled**). This is a **finding**, not a 7-day PASS. Against the
re-derived 2026-12-04 band:

| # | Metric | Boundary | Reading | Verdict |
|---|---|---|---|---|
| P1 | Never-started share (`task_id_not_started` / post-acceptance evictions) | ≤ 15.64 % | **35.06 %** (54/154) | **not met** |
| P2 | User-class stall-weighted rate (all reasons) | ≤ 180.692 s/h | **77.192 s/h** (1 852.6 s / 24 h) | met |
| P3 | User-class `prefill_deadline` rate | ≤ 0.138/h | **0/h** (0 events) | met |
| P4 | Local share of requests | 14.91–24.91 % | **26.75 %** (2 993/11 188) | **finding outside band** |
| P5 | Admission refusal rate (% of requests) | ≤ 21.05 % (one-sided) | **13.21 %** (1 478/11 188) | met |
| P6 | Event base (user-class aborts) | ≥ 10 | **154** | met |
| P7 | Relabelling contract (`lease_released` ↔ `local_eviction_after_acceptance`) | contract holds | 154/154/0; `prefill_queue_wait_exceeded` 0 | met |

The never-started class **did not fall** (35.06 % vs the 10.64 % pre-fix W4
reading) and **was not relabelled** into `prefill_queue_wait_exceeded` (0
events). It rose, driven by 51 short-latency `measured_cache_deficit` events
(p50 0.2 s, max 29.9 s). P4 is above the band's ceiling and, per the declared
confound, is attributed to the co-loaded cheap-refusal conversion rather than
reported as a clean V3 result.

## 1. Window certification (AC1, AC7) — void, not measured

The declared 7-day span cannot be certified.

| Check | Evidence | Result |
|---|---|---|
| Declared window | `2026-12-07 21:25:00` → `2026-12-14 21:25:00`, 168.0 h | armed |
| Declared anchor | restart `2026-12-07T21:23:59Z`, pid `3076712`, loaded build `1059511f2` | — |
| Gate commit ancestry | `git merge-base --is-ancestor babdafd08 b34c4f407` → 0 | met |
| Truncation | restarts `2026-12-08T20:26:39Z` and `2026-12-08T20:27:29Z`, both `source=manual actor=unknown reason=manual (no reason provided)` | window void at **23 h 01 m** |
| Prior arm (also truncated) | `2026-12-04T16:26:00Z → 2026-12-07T21:23:59Z`, ran **3 d 4 h 59 m**, truncated by the `2026-12-07T21:23:59Z` restart | recorded, never measured |
| Longest restart-free gap at run time | **24.35 h** (`2026-12-16T00:31:59.810Z → 2026-12-17T00:53:16.547Z`), between retained `Proxy restart attribution` markers | 7× short of 7 d |
| Re-anchor rule | § 1: any in-window restart re-anchors and a partial window never yields a PASS; § 3.1h: no arm taken, deferred to `startOn 2026-12-17T22:00:00Z` | applied |

`certified: false`; `status: void`. The 2026-12-04 arm is recorded as truncated
and is never measured.

## 2. The live-regime window measured (a finding, not a PASS)

| Field | Value |
|---|---|
| Window | `2026-12-17 21:55:00` → `2026-12-18 21:55:00`, **24.0 h** |
| Anchor | restart `2026-12-17T21:54:38Z`, pid `742459` |
| Loaded build | **`b34c4f407`** (carries the never-started gate `babdafd08` as an ancestor) |
| `restarts_in_window` | 0 (analyser `source.restarts_in_window = []`) |
| Post-window restart | `2026-12-18T21:59:59Z` (pid `1287165`), landed 4 m 59 s after the window closed — does not void it |
| Routing regime | local dispatch **enabled**; 2 993 local of 11 188 requests |
| Local-dispatch volume | 3 634 admits, 1 478 rejects, 154 evictions, 187 converted sessions |

The window's loaded build `b34c4f407` is a **co-loaded regime**: it includes the
cheap-refusal conversion (`LP-0MX4UR1ET006Q4XF`) and the residency/admission
changes merged between `babdafd08` and the 2026-12-17 anchor. Its delta is
declared in § 3.1g. This finding asserts the never-started metrics on that
regime and attributes P4/P5 movement to the co-loaded delta.

## 3. Exact commands (AC2)

```bash
python3 proxy/scripts/analyse_prefill_deadline_residual.py --start "2026-12-17 21:55:00" --end "2026-12-18 21:55:00" --deadline-seconds 180 --json --output /tmp/v3-residual.json
python3 proxy/scripts/analyse_never_started_mechanism.py --start "2026-12-17 21:55:00" --end "2026-12-18 21:55:00" --json --output /tmp/v3-mechanism.json
python3 .pi/skills/proxy-usage-analysis/scripts/analyze_proxy_usage.py --log-dir /var/log/llama-proxy --llama-log-dir /var/log/llama-proxy --start "2026-12-17 21:55:00" --end "2026-12-18 21:55:00" --output-dir /tmp/v3-usage --no-discord --no-metrics-update --json --quiet
python3 scripts/prefill_admission_conversion.py --since "2026-12-17 21:55:00" --until "2026-12-18 21:55:00" --json
```

## 4. P1–P7 findings

### P1 — never-started share (not met)

`task_id_not_started` / post-acceptance evictions = **54 / 154 = 35.06 %**
against the **≤ 15.64 %** ceiling (pre-fix W4 reading 10.64 %). Event base 154.
Breakdown by reason: `measured_cache_deficit` 51, `prefill_eta_exceeded` 3;
never-started stall 61.7 s = 2.571 s/h.

On a per-1,000-local-admits basis: 58.9 evictions, 20.7 never-started.

### P2 / P3 — stall and deadline lines (met), beside W4 and V1

| Metric | V3 (this 24 h finding) | W4 (pre-fix) | V1 (label split) | Pre-lever control |
|---|---|---|---|---|
| P2 user-class stall-weighted (s/h) | **77.192** (1 852.6 s / 24 h) | 159.992 | 88.567 | 180.692 |
| P3 user-class `prefill_deadline` (/h) | **0** (0 events) | 0.083 (2 events) | 0.0 (0 events) | 0.138 (3 events) |

Both are inside the re-derived band ceilings. The usage CLI's
`prefill_deadline_events` counter reads the release-side line (1, user 1), not
the post-acceptance eviction population (0); the band uses the eviction
population, as for W4/V1.

### P4 / P5 — workload (P4 finding outside band, P5 met), attributed to the co-loaded delta

| Metric | V3 | Band | W4 reference |
|---|---|---|---|
| P4 local share of requests | **26.75 %** (2 993 / 11 188, remote 8 195) | 14.91–24.91 % | 19.906 % |
| P5 admission refusal rate (% of requests) | **13.21 %** (1 478 / 11 188; admits 2 615) | ≤ 21.05 % (one-sided) | 16.0524 % |

P4 is **1.84 pp above the 24.91 % ceiling**. The declared confound
(`docs/dev/measurement-windows.md` § 3.1g) states that the co-loaded
cheap-refusal conversion is intended to raise local share and lower refusals,
so P4 is **attributed to the co-loaded delta** and a band re-derivation is
raised on the item rather than asserting a clean V3 result. P5 is one-sided:
fewer refusals is favourable.

### P6 / P7 — evidence base and relabelling (met)

- **P6:** 154 user-class post-acceptance aborts ≥ the 10-event guard.
- **P7:** the two-line `lease_released` ↔ `local_eviction_after_acceptance`
  contract reconciles cleanly: 154 events, 154 with release context, 0 without.
  `prefill_queue_wait_exceeded` is counted as its own bucket: **0 events**.

**Fell or relabelled?** The never-started class did not fall and was not relabelled into prefill_queue_wait_exceeded: it rose to 35.06 % (54 of 154), driven by 51 short-latency measured_cache_deficit events (p50 0.2 s, max 29.9 s).

The mechanistic contrast with W4 (10 of 94 post-acceptance evictions =
10.64 %, never-started stall 1148.9 s — ~115 s mean; evidenced 10,
unattributable 68) is that V3's 54 evidenced never-started events are
overwhelmingly short-lived `measured_cache_deficit` cuts (51 of 54; p50 0.2 s,
max 29.9 s), not the deadline-shaped stall W4 measured. Evidenced mechanism buckets: `queue_wait_behind_other_prefill` 8,
`admission_could_not_complete` 6, `blind_progress_signal` 0,
`unclassifiable` 40. The mechanism population also has 12 unattributable
never-started events (66 total never-started of 154 post-acceptance aborts =
42.86 %).

## 5. Limitations

1. The declared 7-day window is **void**; no 7-day PASS exists. This report is
   a 24 h live-regime finding and cannot substitute for the 7-day window.
2. The 24 h finding runs on a co-loaded build (`b34c4f407`), not the gate-only
   build (`babdafd08`); P4/P5 movement is attributed to the co-loaded delta.
3. The retained log history limits the certified restart-free bound to the
   observed restart markers (longest 24.35 h); even the documented 12-10 anchor
   to the earliest retained restart is ~43.75 h, far below 168 h.
4. P1's 54-event evidenced set excludes 12 unattributable never-started events
   (66 total), matching the W4 `release_context_split` basis.

## 6. Reproduction

The committed JSON carries every figure and the four verbatim commands (§ 3);
`tests/test_never_started_v3_seven_day_finding.py` recomputes the shares and
rates from the recorded counts and pins the void certification, the band
verdicts and the fell-or-relabelled sentence — a hand-edited finding fails the
suite.

## Gap statement (recorded 2026-12-26)

Per-reason Σ `elapsed_s`/h, **p95 elapsed** and the **`task_started` split** are
not reported because the armed 7-day restart-free window is **void** (longest
restart-free gap 24.35 h): the JSON records only `p50`/`max` (`json:177-180`),
and `by_reason` carries counts only (`json:70-73`). No valid 7-day data exists
to compute them from; the void certification is the honest result.

## Named baselines (recorded 2026-12-27)

For AC4, the three named baselines quoted from the source work item:

| Window | Rate | Events |
|---|---|---|
| Group-1 window (watchdog) | 0.160/h | 4 events |
| Group-2 window (user) | 6.411/h | 173 events |
| 2026-11-06 post-change | 0.125/h | — |

Answer to "did the class fall or get relabelled": **the class rose, did not
fall, and was not relabelled** (see the comparison table above).
