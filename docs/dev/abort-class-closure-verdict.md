# Abort-class remediation — closure verdict against the redesigned residual gate

**Work item:** LP-0MWM0CTPX002K0Z3 (closure verdict, child of the abort-class
remediation epic LP-0MWM0B7IQ008W2FP).
**Gate:** `proxy/scripts/prefill_residual_gate.py` (LP-0MWM0CSDL008RB1E,
[prefill-residual-gate.md](prefill-residual-gate.md)).
**Verdict:** **NOT CERTIFIED — the redesigned gate's all-reasons user-stall line
is NOT MET on every measured window.** The best measured window (V3 live
regime, **77.192 s/h**) is still **12.7×** the ≤ **6.06 s/h** threshold, and
that threshold is owned by **ETA pricing / admission**, not by abort policy.

This is a reporting/verdict document. It changes no proxy behaviour, threshold,
configuration or log field, consumes no restart, and re-tunes nothing. Every
figure below is reproducible from the committed datasets with the commands in
§ 8.

## 0. Verdict at a glance — every baseline, absolute figures side by side

All-reasons **user-class** post-acceptance evictions (`local_eviction_after_acceptance`),
measured at the 180 s prefill deadline.

| Window | Span (UTC) | h | User events n | Rate /h | Per 1 000 admits | Σ `elapsed_s` | Σ `elapsed_s`/h | p95 (s) | Gate verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **group-1** | `2026-11-10 14:18:26 → 2026-11-11 15:18:26` | 25.0 | 23 | 0.920 | n/a (no denominator) | **1 514.3** | **60.572** | **188.33** | **fail** (recorded stall; gate input lacks stall block + umbrella label) |
| **group-2** | `2026-11-16 15:20:47 → 2026-11-17 18:20:00` | 26.987 | 180 | 6.670 | 37.847 | **6 222.0** | **230.556** | **125.17** | **fail** (`threshold_not_met`, `umbrella_label_present`) |
| **V1** | `2026-11-26 10:18:00 → 2026-11-27 10:18:00` | 24.0 | 51 | 2.125 | 18.156 | **2 125.6** | **88.567** | **174.00** | **fail** (`threshold_not_met`) |
| **W4** | `2026-12-02 21:45:00 → 2026-12-03 21:45:00` | 24.0 | 67 | 2.792 | 25.720 | **3 839.8** | **159.992** | **184.41** | **fail** (`threshold_not_met`) |
| **V3 live regime** | `2026-12-17 21:55:00 → 2026-12-18 21:55:00` | 24.0 | 154 | 6.417 | 42.378 | **1 852.6** | **77.192** | **41.485** | **fail** (`threshold_not_met`) |

The four published baselines in every gate report are group-1 **60.572 s/h**,
group-2 **230.556 s/h** (published watchdog-class basis **38.7** per 1 000
admits; all-reasons 37.847 above), V1 **88.567 s/h** (**31.3** published /
18.156 all-reasons) and W4 **159.992 s/h** (**32.25** published / 25.720
all-reasons); the per-window `window` block carries the absolute figures above
beside them. No relative-only claim is used.

Group-1's absolute figures are the earlier same-analyser stall-block recompute
recorded in [prefill-deadline-residual-group2-verdict.md](prefill-deadline-residual-group2-verdict.md)
§ 3.1–3.2 (`n=23`, 1 514.3 s / 25.0 h = 60.572 s/h, p95 188.33 s). The
committed `group1-prefill-deadline-residual.json` predates both the stall block
and the per-reason phase cross-tab, and the Nov 10–11 raw proxy logs have
rotated away, so the redesigned gate cannot re-derive that block from the
committed input (see § 2.2).

### 0.1 V3's measured figures beside the earlier windows

V3's **declared 7-day window is void** (LP-0MWM0CRPQ000E2LJ, truncated at
23 h 01 m by unattributed restarts); its **24 h live-regime finding**
`2026-12-17 21:55:00 → 2026-12-18 21:55:00` (build `b34c4f407`, 0 restarts) is
a finding, not a 7-day PASS, and is shown beside W4 and V1:

| Figure | V3 live regime | W4 (pre-gate) | V1 |
|---|---:|---:|---:|
| All-reasons user stall (s/h) | **77.192** | 159.992 | 88.567 |
| User `prefill_deadline` rate (/h) | **0** (0 events) | 0.083 (2 events) | 0 |
| Never-started share (`task_id_not_started` / evictions) | **35.06 %** (54/154) | 10.64 % (10/94) | 9.18 % (9/98) |
| User abort base | 154 | 67 | 51 |
| Local share of requests | **26.75 %** (2 993/11 188) | 19.906 % | — |
| Admission refusal rate | 13.21 % (1 478/11 188) | 16.0524 % | — |
| `prefill_queue_wait_exceeded` | 0 | 0 | 0 |

V3 band evaluation: P1 never-started ≤ 15.64 % **not met** (35.06 %); P2 stall
≤ 180.692 s/h **met**; P3 `prefill_deadline` ≤ 0.138/h **met** (0); P4 local
share 14.91–24.91 % **finding outside band** (26.75 %, attributed to the
co-loaded cheap-refusal conversion in `b34c4f407`); P5 refusal ≤ 21.05 %
**met**; P6 event base ≥ 10 **met**; P7 relabelling contract **met**
(154/154/0, `prefill_queue_wait_exceeded` 0). The never-started class did not
fall and was not relabelled; it rose to 35.06 % driven by 51 short-latency
`measured_cache_deficit` events (p50 0.2 s, max 29.9 s).

## 1. Gate component verdicts, ownership and minimum-n

The redesigned gate has four evaluated parts. Each line below states **met or
not met** and the **lever that owns it**:

| Gate component | Threshold and binding rule | Owning lever | Result on this corpus |
|---|---|---|---|
| **All-reasons user stall** (`all_reasons_user_stall_s_per_hour`) | **≤ 6.06 s/h**, binds at n ≥ 30 | **`eta_pricing_admission`** — explicitly **not** `abort_policy` / **not an abort-policy gate** | **NOT MET** in every window: group-1 60.572; group-2 230.556; V1 88.567; W4 159.992; V3 77.192 s/h |
| **Occupancy attribution share** (`attribution_occupancy_share`) | **< 0.25**, binds at n ≥ 30 | `eta_pricing_admission` (admission while pool occupied) | **`insufficient_n`** in all windows: group-1 2/4 = 50 %; group-2 1/1 = 100 %; V1 2/2 = 100 %; W4 4/4 = 100 %; V3 n=0 |
| **Capacity attribution share** (`attribution_capacity_share`) | **< 0.50**, binds at n ≥ 30 | `eta_pricing_admission` (honest cold price larger than deadline) | **`insufficient_n`** in all windows: group-1 2/4 = 50 %; group-2 0/1 = 0 %; V1 0/2 = 0 %; W4 0/4 = 0 %; V3 n=0 |
| **Per-reason diagnostic lines** | no independent threshold; count, rate, Σ`elapsed_s`/h, p95; published per reason × before-start / mid-prefill | **`abort_policy`** (cost and population cut) | **reported** where n ≥ 30, **`insufficient_evidence`** where n < 30 (see § 3) |

- **Referential contract:** every `local_eviction_after_acceptance` reason is
  its own bucket; the retired umbrella `no_progress_watchdog` is forbidden.
  The historical group-1 (4 user events) and group-2 (173 user events) windows
  carry that label and **fail** `umbrella_label_present` (owned by
  `abort_policy` / the label-split observability change). V1, W4 and V3 carry
  zero umbrella events.
- **Relabelling contract:** no window satisfies the gate by moving events
  between labels; group-2 is the recorded failure case — its counted `(b2)`
  pair fell to 0.148/h while the uncounted class rose to 230.556 s/h.
- **Lever-live declaration:** all recomputes passed
  `--lever-live abort_policy,eta_pricing_admission`; no `lever_not_live`
  failure occurred. This declares the **existing** levers live in those
  windows — it is **not** a verification of the conservative pricing change
  `5233dab02` (see § 4).
- **Never-started bucket (`task_id_not_started`)** is published as its own
  bucket and not double-counted: V1 9 events (9 user, 222.8 s / 9.283 s/h);
  W4 10 events (6 user / 4 audit, 1 148.9 s / 47.871 s/h); V3 **54 events**
  (all user, 61.7 s / 2.571 s/h; 51 `measured_cache_deficit` + 3
  `prefill_eta_exceeded`; 35.06 % of 154 evictions). group-1 and group-2
  predate the field and report 0 (`unavailable_legacy_dataset`).
- **Minimum evidence (n = 30):** below n = 30 a line reports
  `insufficient_evidence` / `insufficient_n` and cannot fail certification on
  the share alone. This binds every attribution share here (max n = 4, so the
  100 % occupancy shares in group-2/V1/W4 are arithmetic on tiny bases, not a
  population estimate) and group-1's all-reasons base (`n=23` < 30, so its
  aggregate line would be `insufficient_evidence` if its stall block were
  present). V1 (51), W4 (67), V3 (154) and group-2 (180) satisfy n ≥ 30 for the
  aggregate.

## 2. Recomputation against the redesigned gate (AC1)

### 2.1 Commands (same command shape for every window)

```bash
# group-1 — committed dataset (recorded stall block is not in the committed input)
python3 proxy/scripts/prefill_residual_gate.py \
  --dataset proxy/docs/validation/group1-prefill-deadline-residual.json \
  --lever-live abort_policy,eta_pricing_admission --json

# group-2
python3 proxy/scripts/prefill_residual_gate.py \
  --dataset docs/dev/prefill-deadline-residual-group2-24h.json \
  --admissions docs/dev/prefill-deadline-residual-group2-admission-conversion.json \
  --lever-live abort_policy,eta_pricing_admission --json

# V1
python3 proxy/scripts/prefill_residual_gate.py \
  --dataset docs/dev/prefill-deadline-residual-v1-label-split-24h.json \
  --admissions docs/dev/prefill-deadline-residual-v1-admission-conversion.json \
  --lever-live abort_policy,eta_pricing_admission --json

# W4
python3 proxy/scripts/prefill_residual_gate.py \
  --dataset docs/dev/prefill-deadline-residual-w4-runaway-eta-24h.json \
  --admissions docs/dev/prefill-deadline-residual-w4-admission-conversion.json \
  --lever-live abort_policy,eta_pricing_admission --json

# V3 live-regime finding — analyser from the retained archive, then the gate
python3 proxy/scripts/analyse_prefill_deadline_residual.py \
  --log-dir ~/proxy-usage-reports/residency-retention-postfix-2026-12-18/raw \
  --start "2026-12-17 21:55:00" --end "2026-12-18 21:55:00" \
  --deadline-seconds 180 --json \
  --output docs/dev/prefill-deadline-residual-v3-live-regime-24h.json
python3 scripts/prefill_admission_conversion.py \
  --since "2026-12-17 21:55:00" --until "2026-12-18 21:55:00" --json \
  > docs/dev/prefill-deadline-residual-v3-live-regime-admission-conversion.json
python3 proxy/scripts/prefill_residual_gate.py \
  --dataset docs/dev/prefill-deadline-residual-v3-live-regime-24h.json \
  --admissions docs/dev/prefill-deadline-residual-v3-live-regime-admission-conversion.json \
  --lever-live abort_policy,eta_pricing_admission --json
```

Every report publishes the four baselines side by side, the occupancy-basis
statement with the LP-0MX5CBOE6007SFA0 accuracy result, and
`reason_accounting.complete = true` (per-reason user events sum to the
aggregate on all five windows).

### 2.2 Non-comparability, stated explicitly

1. **group-1 committed input lacks the stall block and the phase cross-tab.**
   Its gate report returns `unavailable_no_stall_cost` for the aggregate (raw
   logs rotated away; the earlier same-analyser recompute recorded 60.572 s/h,
   1 514.3 s, p95 188.33 s), no admission denominator (`n/a`), `n=23` below the
   n = 30 minimum, `unknown` for every per-reason phase, and an inferred
   legacy `in_flight_count` occupancy basis.
2. **Pre-split windows (group-1, group-2) carry no per-reason
   before-start/mid-prefill split** (`unavailable_pre_cross_tab_dataset` /
   `unavailable_legacy_dataset`): the phase rows are `unavailable`, never
   fabricated as `unknown` values.
3. **All pre-V3 committed datasets use the legacy `in_flight_count` occupancy
   basis** (`legacy_inferred_pre_LP-0MX5CBOE6007SFA0`). The preferred basis is
   `session_intervals`; the LP-0MX5CBOE6007SFA0 V2 both-ways re-read changed
   7/10 events and moved occupancy share from 10/10 (100 %) to 3/10 (30 %).
   V3's freshly analysed window carries `session_intervals` stream-start lines
   (2 993) but has **0 `prefill_deadline` events**, so the attribution guards
   have n=0 and price nothing (the gate's legacy caveat is printed as the
   default for an empty basis).
4. **Deadline change:** `local_prefill_deadline_seconds` moved 120 → 180 on
   2026-11-04; all five windows are at 180 s. Previous older-window figures in
   the baseline corpus are not compared here.
5. **V3 is a 24 h live-regime finding, not a 7-day PASS.** Its declared 7-day
   window is void; the finding ran on co-loaded build `b34c4f407` (includes the
   cheap-refusal conversion and residency/admission changes merged after
   `babdafd08`). P1/P4 movements are therefore attributed to the co-loaded
   regime, not to the never-started gate alone.
6. **Lever-live declaration is not a treatment-control design.** All windows
   are observational; the pre-lever control (`0121e6a26`, 180.692 s/h) is used
   only for the runaway-ETA rollback cost in § 5.

## 3. Per-reason absolute lines (gate output)

Each line carries the user-class count, rate/h, Σ`elapsed_s`/h and p95; status
is `reported` at n ≥ 30 and `insufficient_evidence` below n = 30. All lines are
owned by `abort_policy` (diagnostic; no independent threshold).

**group-2** (pre-split, phase `unknown`):

| Reason | n | /h | Σ s/h | p95 (s) | Status |
|---|---:|---:|---:|---:|---|
| `no_progress_watchdog` (forbidden umbrella) | 173 | 6.410 | 220.069 | 121.10 | reported |
| `prefill_deadline` | 1 | 0.037 | 6.674 | 180.10 | insufficient_evidence |
| `measured_cache_deficit` | 3 | 0.111 | 0.170 | 3.29 | insufficient_evidence |
| `idle_timeout` | 2 | 0.074 | 3.231 | 48.91 | insufficient_evidence |
| `lease_evicted` | 1 | 0.037 | 0.411 | 11.10 | insufficient_evidence |

**V1** (pre-split, phase `unknown`):

| Reason | n | /h | Σ s/h | p95 (s) | Status |
|---|---:|---:|---:|---:|---|
| `prefill_eta_exceeded` | 41 | 1.708 | 51.575 | 87.60 | reported |
| `prefill_stalled` | 3 | 0.125 | 22.921 | 185.96 | insufficient_evidence |
| `measured_cache_deficit` | 3 | 0.125 | 5.763 | 123.15 | insufficient_evidence |
| `idle_timeout` | 2 | 0.083 | 2.837 | 34.905 | insufficient_evidence |
| `lease_evicted` | 2 | 0.083 | 5.471 | 97.555 | insufficient_evidence |

**W4** (pre-split, phase `unknown`):

| Reason | n | /h | Σ s/h | p95 (s) | Status |
|---|---:|---:|---:|---:|---|
| `prefill_eta_exceeded` | 56 | 2.333 | 120.521 | 164.35 | reported |
| `prefill_stalled` | 3 | 0.125 | 22.817 | 185.07 | insufficient_evidence |
| `prefill_deadline` | 2 | 0.083 | 15.379 | 188.465 | insufficient_evidence |
| `measured_cache_deficit` | 4 | 0.167 | 0.358 | 6.38 | insufficient_evidence |
| `lease_evicted` | 2 | 0.083 | 0.917 | 11.09 | insufficient_evidence |

**V3 live regime** (phase cross-tab available):

| Reason | Phase | n | /h | Σ s/h | p95 (s) | Status |
|---|---|---:|---:|---:|---:|---|
| `prefill_eta_exceeded` | mid-prefill | 73 | 3.042 | 67.237 | 50.96 | reported |
| `prefill_eta_exceeded` | before-start | 12 | 0.500 | 7.617 | 31.25 | insufficient_evidence |
| `measured_cache_deficit` | before-start | 54 | 2.250 | 0.833 | 0.47 | reported |
| `measured_cache_deficit` | mid-prefill | 15 | 0.625 | 1.504 | 6.34 | insufficient_evidence |

Group-1's recorded per-reason user stall recompute (same analyser, § 0):
`prefill_deadline` n=4 29.768 s/h p95 198.535 s; `no_progress_watchdog` n=4
29.724 s/h p95 188.295 s; `measured_cache_deficit` n=14 0.676 s/h p95 5.47 s;
`lease_evicted` n=1 0.404 s/h p95 10.1 s.

## 4. Ownership of every unmet line and pricing's certification-time status

- **All-reasons ≤ 6.06 s/h:** owned by **ETA pricing / admission**
  (`eta_pricing_admission`), explicitly **not an abort-policy gate**. It is
  unmet in every window (V3 77.192 s/h, the lowest, is still 12.7× the line).
  Abort-policy levers are spent; no abort threshold can reach this line while
  mispriced dispatches are admitted.
- **Occupancy and capacity attribution shares:** also owned by
  `eta_pricing_admission`; all are `insufficient_n` (do not bind) on this
  corpus.
- **Per-reason diagnostics:** owned by `abort_policy` (no threshold); published
  above.
- **Umbrella label failures in group-1/group-2:** owned by `abort_policy` /
  the observability label split already shipped as `989358278`; they are
  historical non-comparability, not a live regression.
- **Pricing fix LP-0MWM0CT2J006H0RX — status at certification time:**
  `completed` / `in_review`, implementation commit **`5233dab02`**
  (2026-12-19, conservative unmeasured-residency pricing:
  `ASSUMED_UNMEASURED_CACHED_RATIO = 0.0`, config
  `local_eta_pricing_basis: measured`). **Its acceptance criteria are unmet
  and no post-change restart/window has measured it.** Its own deploy child
  **LP-0MXU99WT60079XBW** is **open** (earliest restart `2026-12-19T22:00:00Z`)
  and its validation child **LP-0MXU9A2RY006CGQS** is **blocked**. Therefore
  pricing is **not verified** at certification time: a "done" status on that
  item must not be read as "pricing verified", and this verdict does not claim
  the ≤ 6.06 s/h line has been tested with the conservative price live.

## 5. Rollback note (AC3)

Nothing in the verdict changes configuration; this is the rollback record if a
regression is judged unacceptable. **Rollback is not indicated for the
runaway-ETA lever or the never-started gate on the present measured figures**;
the decision owner for any rollback is the **producer** (epic
LP-0MWM0B7IQ008W2FP), with the pricing line owned by LP-0MWM0CT2J006H0RX.

| Change to revert | Commit / config key | What it restores | Measured cost of reverting | Decision |
|---|---|---|---|---|
| **Runaway-ETA lever** (LP-0MWNRBUUX0015S4A) | revert **`6b036f043`** (`proxy/proxy/router_helpers.py` projected-completion bound; no config key changed, only comments) | the pre-lever aggressive `elapsed > local_prefill_eta_factor × ETA` cut on measurably progressing dispatches | Immediate pre-lever control `0121e6a26`: **180.692 s/h** vs W4 **159.992 s/h** (+13.0 %); abort→first-byte p50 **51.119 s** vs **25.962 s**; 81 aborts/21.683 h vs 94/24 h | **Not indicated** — reverting is worse on both stall and dead-air |
| **Never-started release gate** (LP-0MX91FB4U003EV5J) | kill switch **`server.local_dispatch_queue_wait_budget_seconds: 0`** (no code change; reverts `babdafd08`'s abort-path change) | the pre-change decision exactly: not-started dispatches are cut by the attrition reasons instead of waiting ≤45 s and expiring as `prefill_queue_wait_exceeded` | V3 live regime current: **77.192 s/h**, `prefill_deadline` **0/h**, never-started **35.06 %** (54/154) vs band ≤ **15.64 %**; pre-gate W4 was **159.992 s/h** with never-started 10/94 = 10.64 % | **Not indicated on stall**, but P1 is **not met** and confounded by co-loaded cheap-refusal; rollback would also void/re-anchor any open window (fresh 7 days for V3) |
| **Label split / observability** (LP-0MWKQJHSM000CI6W) | revert **`989358278`** (no proxy admission behaviour) | umbrella `no_progress_watchdog` label | group-2 had **173** user events hidden in the umbrella (230.556 s/h); gate fails `umbrella_label_present`; no user-experience gain | **Not indicated** — analysis-only |
| **Conservative unmeasured-residency pricing** (LP-0MWM0CT2J006H0RX) — *not certified here* | **`server.local_eta_pricing_basis: predicted`** restores pre-change predicted-ratio pricing byte-for-byte; implementation **`5233dab02`** | the pre-change predicted/credited warm pricing | Pre-change defect: group-2 dispatch priced 43 319 tokens as 228 new (99.5 % warm), forecast 89.4 s vs **180.1 s** stall; no post-change window exists yet, so rollback cost from the new change is unmeasured | Rollback lever exists; decision belongs to LP-0MWM0CT2J006H0RX/producer after its own window |

**Regression detection and trigger:**

- Every future restart-free window is re-read with the same gate command. A
  red all-reasons line (> 6.06 s/h) keeps the gate **not met**; it is not by
  itself a rollback trigger because the gate is already red.
- Runaway-ETA trigger: with the lever live, all-reasons user stall above the
  pre-lever control **180.692 s/h**, or dead-air p50 above **51.119 s**.
- Never-started gate trigger: never-started share above the band ceiling
  **15.64 %** alongside a rise in user `prefill_deadline` above **0.138/h** (or
  a relabelling into `prefill_queue_wait_exceeded`). Current V3 P1 is 35.06 %
  (not met) but P3 is 0/h and the build is co-loaded, so this is a finding for
  the producer, not a clean lever rollback trigger.
- Pricing trigger: its own AC3 floor is local share ≥ **16.88 %** against the
  group-2 window and no material refusal rise; its validation child owns the
  check.

## 6. Predecessor and successor links (AC4)

- **Predecessor tracking item LP-0MVO8H7VQ003B12I** — loop closed with a
  verdict comment: neither AC3 path (a) (a certified post-landing window with
  zero user `prefill_deadline` evictions) nor path (b) (a producer-re-scoped
  threshold met) is satisfied. V3's 24 h live-regime finding reads **0/h**
  user `prefill_deadline`, but its declared 7-day window is **void** and is not
  a certified PASS; the redesigned re-scoped gate is **not met** (77.192 s/h
  against ≤ 6.06 s/h).
- **Predecessor verdict item LP-0MVRMOV8K0007NFO** — verdict comment recorded
  with this document; its closure condition remains unmet on the same basis.
- **Open second-slot decision:** **LP-0MW0KZVRX005VPMT** (canonical id; the
  closure task's prose wrote `LP-0MWKZVRX005VPMT`, which does not resolve).
  Still open at `plan_complete`.
- **Remaining occupancy / HOL follow-ups:** **LP-0MXQ2WXYP0005OA1** (open —
  reconcile stale local occupancy when fresh `/slots` proves capacity free),
  **LP-0MXRJZFJJ0076UNP** (open — investigate `resident_prefix_insufficient`
  rise after virtual-slot rollout), and **LP-0MXHML0OJ0045WL6** (completed /
  `in_review` — residency/slot ownership residual, including `no_slot`
  31.96 % of residency decisions in the 2026-12-17→18 post-fix window).
- **Pricing deploy/validation successors:** **LP-0MXU99WT60079XBW** (open
  deploy) and **LP-0MXU9A2RY006CGQS** (blocked validation).
- **Epic LP-0MWM0B7IQ008W2FP:** verdict recorded on the epic. It cannot advance
  to `in_review` while its open children LP-0MXU99WT60079XBW and
  LP-0MXU9A2RY006CGQS remain non-terminal — per the parent-stage rule all
  children must be terminal before advancing.

## 7. Certification statement

The redesigned gate does **not** certify any measured window: the
all-reasons user-stall line (owned by ETA pricing/admission) is **not met**
everywhere, the attribution guards are `insufficient_n` and cannot bind, and
V3's 7-day window is void while its 24 h live-regime finding still reports
**77.192 s/h** (12.7× the line) and a never-started share of **35.06 %**
against ≤ 15.64 %. The abort-class remediation is therefore **NOT CERTIFIED**;
the next test is the conservative unmeasured-residency pricing's own
restart-free window under LP-0MXU99WT60079XBW / LP-0MXU9A2RY006CGQS.
