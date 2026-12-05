# Never-started regression band — re-derived from the post-lever measurements (2026-12-04)

**Work item:** LP-0MX91FJF10023JRN (parent LP-0MWM0CR18001SB1U, AC3).
**Consumer:** V3, `LP-0MWM0CRPQ000E2LJ` — its 7-day window is asserted against
this band (pass/fail line in § 6).
**Kind:** process / record — this document and its JSON artefact change no
proxy behaviour, threshold or configuration. They replace the *stale* group-2
band with one derived from the code that is actually deployed.
**Artefact:**
[`never-started-regression-band-2026-12-04.json`](never-started-regression-band-2026-12-04.json).

## 0. Result at a glance

The band the earlier chain carried was the **group-2** band: local share
21.88 % → 22.92 %, floor 16.88 %, and `prefill_deadline` **1 event / 0.037 h**.
It was measured on 2026-11-16/17, **before** the runaway-ETA lever
(`6b036f043`, deployed 2026-12-02) and before the residency-retention deploy,
and its `prefill_deadline` figure is now **lower than the deployed code's own
measured level** (2–3 user events per window, 0.083–0.138/h). It cannot certify
a window on today's build. Re-derived from the post-lever measurements:

| Boundary | Group-2 band (superseded where marked) | **Re-derived 2026-12-04** | Anchor |
|---|---|---|---|
| Local share — floor | 16.88 % (*superseded*) | **14.91 %** | post-lever 19.91 % − 5.00 pp |
| Local share — ceiling | none | **24.91 %** | post-lever 19.91 % + 5.00 pp |
| Admission refusal rate — ceiling | no threshold recorded | **21.05 %** of requests | post-lever 16.05 % + 5.00 pp |
| Never-started share — ceiling | V1 9.18 %, group-2 premise 10.87 % | **15.64 %** | post-lever 10.64 % + 5.00 pp |
| `prefill_deadline` (user) — ceiling | **1 event, 0.037/h** (*superseded*) | **0.138/h** | same-day envelope max (0.083 / 0.138) |
| User-class stall-weighted rate — ceiling | not in the group-2 band | **180.692 s/h** | same-day envelope max (159.992 / 180.692) |
| Event base | — | **≥ 10 user-class aborts** | V3's minimum-n guard |

The 5.00 pp share tolerance is the **existing producer decision** (2026-11-08,
Appendix Q2), not a new allowance: the two same-day reference windows used here
already differ by **4.84 pp** on the refusal rate, **1.94 pp** on local share
and **1.71 pp** on the never-started share with **no code change between them**
— a narrower tolerance would fail on workload alone.

## 1. Why the group-2 band cannot be reused

Three things moved after it was measured:

1. **The runaway-ETA lever deployed** (2026-12-02T21:44:17Z, `6b036f043`). It
   suppresses the early `prefill_eta_exceeded` cut when measured progress makes
   completion timeable, so the abort mix is not comparable to group 2's.
2. **The population changed shape.** Group 2 carried 184 umbrella
   `no_progress_watchdog` aborts on a 26.987 h window; the post-lever windows
   carry 94 and 81 post-acceptance aborts on 24.0 h and 21.683 h, split by a
   reason vocabulary that did not exist in group 2.
3. **The group-2 `prefill_deadline` figure is unreachable.** Its 1 event /
   0.037 h sits *below* the current code's own measured level (W4: 2 user events
   / 0.083 h; pre-lever control: 3 / 0.138 h). Asserting it would fail every
   window measured on the deployed build, for a reason unrelated to the gate.

Per this item's method, the band is therefore re-derived **inside W4's terms**,
from the measurements already committed beside the W4 report.

## 2. Source windows — one tool, one corpus, two adjacent windows

| | **Post-lever: W4** (the anchor) | **Pre-lever control** (the noise envelope) |
|---|---|---|
| Window | `2026-12-02 21:45:00` → `2026-12-03 21:45:00` | `2026-12-02 00:03:00` → `2026-12-02 21:44:00` |
| Length | 24.000 h, certified restart-free (W4 § 1) | 21.683 h, a **control**, not a certified window |
| Loaded build | `6b036f043` (the lever) | `0121e6a26` (its immediate predecessor) |
| Residual dataset | `docs/dev/prefill-deadline-residual-w4-runaway-eta-24h.json` | `docs/dev/prefill-deadline-residual-w4-prelever-control.json` |
| Admission dataset | `docs/dev/prefill-deadline-residual-w4-admission-conversion.json` | `docs/dev/prefill-deadline-residual-w4-prelever-admission-conversion.json` |

The pair is the only **same-day** reference available: both windows are on
2026-12-02, one before and one after the lever restart, so they bracket the
diurnal and workload variation that a band must tolerate. The control is
strictly a **noise reference** — it is *pre*-lever, so it is the conservative
edge, never the anchor.

Two tools, used identically on both windows:

- **Reason and stall figures** — `proxy/scripts/analyse_prefill_deadline_residual.py`
  (the population the b2 criterion and V3 count: post-acceptance evictions, with
  the release context on the same lines).
- **Local coverage and admission refusals** — the repository's own proxy-usage
  CLI, `.pi/skills/proxy-usage-analysis/scripts/analyze_proxy_usage.py`, invoked
  with identical flags and only `--start`/`--end`/`--output-dir` differing
  (commands in § 8). The residual analyser publishes no routing or coverage
  fields, so these three metrics cannot come from it.

## 3. The reference figures the band is derived from

| Figure | Post-lever **W4** | Pre-lever control | Same-day movement |
|---|---:|---:|---:|
| Post-acceptance evictions | 94 | 81 | — |
| **Never-started** (`task_id_not_started`) | **10 = 10.64 %** | 10 = 12.35 % | +1.71 pp |
| Never-started stall | 1 148.9 s = 47.871 s/h | 1 089.9 s = 50.264 s/h | — |
| **`prefill_deadline`, user class** | **2 = 0.083/h** | 3 = 0.138/h | +0.055/h |
| **User-class stall-weighted rate** (all reasons) | **159.992 s/h** | 180.692 s/h | +12.94 % |
| — user-class events | 67 | 65 | — |
| **Total requests** | 11 911 | 11 415 | — |
| Local requests | 2 371 | 2 051 | — |
| **Local share** | **19.91 %** | 17.97 % | −1.94 pp |
| Remote fallbacks (rate) | 5 332 (44.77 %) | 7 606 (66.63 %) | — |
| Local admissions (guard `admit`) | 2 207 | 1 964 | — |
| **Admission refusals (rate of requests)** | **1 912 = 16.05 %** | 2 385 = 20.89 % | +4.84 pp |
| Refusals per hour | 79.67/h | 109.99/h | — |
| Local requests per hour | 98.79/h | 94.59/h | — |

Two details that matter for reproduction:

- The usage CLI's `prefill_deadline_events` counter reads the release-side
  `prefill_deadline_exceeded` log line (5 in W4, 7 in the control), **not** the
  post-acceptance eviction population (4 and 4). The band uses the eviction
  population — the basis the b2 criterion and V3 use — and records the CLI
  figure as a cross-check only.
- "Local share" is `local requests / all requests`, the usage report's own
  header figure and the producer's threshold definition (group-2 verdict § 9.2).

## 4. The derivation, boundary by boundary

**Two tolerance rules, both pre-existing or measured — neither invented here.**

- **Share metrics** (local share, never-started share, refusal rate): the
  post-lever anchor **± 5.00 percentage points** — the producer decision of
  2026-11-08 (Appendix Q2), the same rule group 2 used.
- **Rate metrics** (`prefill_deadline`/h, stall-weighted s/h): the
  **same-day envelope** — the larger of the two adjacent windows. Why not a
  percentage tolerance: the `prefill_deadline` base is 2–3 events, and one
  event is 33–50 % of that base, so no proportional allowance would mean
  anything. The envelope is the smallest bound the evidence supports, and it is
  **strictly tighter** than inventing a percentage.

| Boundary | Arithmetic | Value |
|---|---|---|
| Local share floor | 19.91 % − 5.00 pp | **14.91 %** |
| Local share ceiling | 19.91 % + 5.00 pp | **24.91 %** |
| Admission refusal rate ceiling | 16.05 % + 5.00 pp | **21.05 %** |
| Never-started share ceiling | 10.64 % + 5.00 pp | **15.64 %** |
| `prefill_deadline` (user) ceiling | max(2/24.0 h, 3/21.683 h) | **0.138/h** |
| User-class stall ceiling | max(159.992, 180.692) | **180.692 s/h** |
| Event base | V3's guard (the W4-family smallest workable base) | **≥ 10** user aborts |

### 4.1 Why the refusal-rate band is one-sided

A **fall** in admission refusals is not a regression: it means more local
admissions were priced as affordable. Only the adverse direction is bounded. The
floor is therefore not a pass/fail gate; a refusal rate *below* the envelope is
reported as a finding (it would imply an admission-policy change, which the V3
constraints forbid) and investigated, never failed.

### 4.2 Why local share is two-sided

The floor carries the producer's coverage rule (local serving must not collapse
by more than 5 pp). The **ceiling** is new and is a real gate for this fix,
because the gate can *retain* work that the previous policy shed: a local share
more than 5 pp above the measured level would mean the gate is holding
capacity for queues that never start, which is a cost to other callers even
when it looks like "more local work". Anything outside the ceiling is a finding
for the closure verdict, not an automatic rollback.

### 4.3 Why the group-2 figures are shown as superseded

Per AC3, each moved boundary names the figure it replaces. None of the group-2
numbers is rewritten: the group-2 verdict remains the historical record and its
own windows remain valid for what they measured.

| Boundary | Group-2 figure | Re-derived | Why it moved |
|---|---|---|---|
| Local share floor | 16.88 % (group-1 21.88 % − 5 pp) | 14.91 % | the anchor was group-1's 2026-11-10/11 window, three weeks and two builds before the lever; the post-lever measurement is 19.91 % |
| `prefill_deadline` | 1 event, 0.037/h | 0.138/h | the deployed code measures 2–3 user events per window; the group-2 figure is below the code's own level and cannot certify any window |
| Never-started share | V1 9.18 %, group-2 premise 10.87 % | 15.64 % ceiling | measured post-lever share is 10.64 % on 10 events; the ceiling is that measurement + 5 pp |
| Stall-weighted rate | group-1 60.572 / group-2 230.556 s/h | 180.692 s/h ceiling | group 2 is the pre-relabel umbrella era; V3's ceiling is the post-lever envelope |
| Admission refusals | 32.48 % → 17.77 % observed, no threshold | 21.05 % ceiling | no threshold existed; one is derived now on the same definition |

## 5. What the band is not

- It is **not** the abort-class gate. The reason-agnostic ≤ 6.06 s/h gate is
  W4's finding (159.992 s/h, 26.4× above), and the gate redesign
  (`LP-0MWM0CSDL008RB1E`) owns its replacement. V3 certifies the never-started
  **fix**, not the class's absolute cost.
- It is **not** a claim that the gate reduces aborts. The gate converts
  "released before it started" into "waited, then started — or waited the
  budget and was released with its own reason". A flat abort count with a
  falling never-started share is the expected shape (§ 6 P1/P7).
- It is **not** comparable to the group-2 traffic mix. Both reference windows
  are on one working day (2026-12-02) on the current build family; a band is a
  regression tolerance for that family, not a benchmark against group 2.

## 6. The pass/fail line V3 will use

| # | Metric | Boundary | Direction / note |
|---|---|---|---|
| **P1** | Never-started share — `llama_task_id_reason=task_id_not_started` over post-acceptance evictions | **≤ 15.64 %** | expected to **fall** from 10.64 %; the fix's primary metric |
| **P2** | User-class stall-weighted rate — all reasons, Σ `elapsed_s` / window hours | **≤ 180.692 s/h** | adverse direction only |
| **P3** | User-class `prefill_deadline` rate | **≤ 0.138/h** | supersedes the group-2 0.037/h figure (§ 4.3) |
| **P4** | Local share of requests | **14.91 % ≤ x ≤ 24.91 %** | two-sided (§ 4.2) |
| **P5** | Admission refusal rate (% of requests) | **≤ 21.05 %** | one-sided (§ 4.1) |
| **P6** | Event base | **≥ 10 user-class aborts** | below this the per-hour rates are not asserted |
| **P7** | Relabelling — `prefill_queue_wait_exceeded` counted as its own bucket, reconciled on the two-line `lease_released` ↔ `local_eviction_after_acceptance` contract | **contract holds** | the measurement must say whether the never-started class **fell** or was **relabelled** into the new reason |

Producer decision point recorded rather than assumed: AC1 of this item carries
the group-2 `prefill_deadline` figure (1 event, 0.037/h) in its wording. That
figure is **superseded** here because the deployed code measures 2–3 events per
window (§ 4.3). Keeping 0.037/h would make V3 unpassable irrespective of the
gate, so P3 uses the re-derived 0.138/h. If the producer prefers the stricter
historical figure, the gate redesign must first attribute or eliminate the
`prefill_deadline` reason — V3 cannot do it.

## 7. Limitations, stated

1. **One working day.** Both references are on 2026-12-02. The band is the
   measured variation on that day; a 7-day window spans week/work patterns this
   pair does not sample. The 5 pp share tolerance is the compensating control,
   and it is not widened here on that account.
2. **Small `prefill_deadline` base.** 2 and 3 user events. The ceiling is an
   envelope, not a statistic; one extra event in a 7-day window moves the rate
   far less than it moves a 24 h one, so the rate bound is comparatively more
   robust in V3 than in either reference.
3. **Reason vocabulary grew.** `prefill_queue_wait_exceeded` did not exist in
   either reference window. It is a **new** bucket in V3, which is why P7 is a
   gate rather than a note: without it, a class "reduction" could be a
   relabelling.
4. **Build, not workload, isolation.** The control is on `0121e6a26` and W4 on
   `6b036f043`; the only runtime difference is the lever (W4 § 1), so the
   envelope carries the lever's effect as headroom. That is conservative for a
   regression band and is the honest alternative to pretending the two windows
   are identical.
5. **V3 starts cold.** Both reference windows ran with a **warm**
   `llama-server` (pid `850802`, preserved across the lever deploy), whereas the
   gate deploy restarted the backend (pid `151937`) because the merged-config
   hash changed with the gate's new key. Cold prefill is slower, so the first
   hours of V3 are not workload-equivalent to either reference and can raise the
   stall figures independently of the gate. The measurement should report the
   cold→warm transition (at minimum the first 24 h separately) and the closure
   verdict must read P2/P3 with that in mind; the band is not widened for it.

## 8. Reproduction

```bash
# local coverage + admission refusals (identical flags; only the window differs)
python3 .pi/skills/proxy-usage-analysis/scripts/analyze_proxy_usage.py \
  --log-dir /var/log/llama-proxy --llama-log-dir /var/log/llama-proxy \
  --start "2026-12-02 21:45:00" --end "2026-12-03 21:45:00" \
  --output-dir /tmp/lt-band/w4 --no-discord --no-metrics-update --json --quiet

python3 .pi/skills/proxy-usage-analysis/scripts/analyze_proxy_usage.py \
  --log-dir /var/log/llama-proxy --llama-log-dir /var/log/llama-proxy \
  --start "2026-12-02 00:03:00" --end "2026-12-02 21:44:00" \
  --output-dir /tmp/lt-band/control --no-discord --no-metrics-update --json --quiet

# reasons, never-started classification and stall cost — committed datasets,
# commands quoted verbatim in docs/dev/prefill-deadline-residual-w4-runaway-eta-24h.md § 2
```

`tests/test_never_started_regression_band.py` pins the artefact against the two
committed residual datasets and recomputes every boundary in § 4 — a
hand-edited band, a re-chosen window or a silently changed tolerance fails the
suite.

## 9. Where this is consumed

- **V3 (`LP-0MWM0CRPQ000E2LJ`)** — re-armed to the deploy restart of this item
  (`2026-12-04T16:25:02Z`): window start `2026-12-04T16:26:00Z`, earliest close
  `2026-12-11T16:26:00Z`; its measurement asserts P1–P7.
- **Calendar** — `docs/dev/measurement-windows.md` § 2 (live anchor), § 3.1f
  (this deploy) and the restart history.
- **Deploy record** —
  [`never-started-gate-deploy-2026-12-04.md`](never-started-gate-deploy-2026-12-04.md)
  (AC2: the delta carries the gate and one bounded status-endpoint change).
