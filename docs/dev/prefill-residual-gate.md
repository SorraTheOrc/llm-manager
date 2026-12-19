# Prefill residual gate — redesigned all-reasons criterion

**Work item:** LP-0MWM0CSDL008RB1E (child of the abort-class remediation epic
LP-0MWM0B7IQ008W2FP).
**Gate tool:** `proxy/scripts/prefill_residual_gate.py`.
**Input:** a committed dataset from
`proxy/scripts/analyse_prefill_deadline_residual.py` (JSON), plus an optional
admission-conversion JSON for the per-1 000-admits denominator, an optional
previous-window dataset for the relabelling/movement checks, and an explicit
`--lever-live` declaration.
**Exercised by:** the closure verdict LP-0MWM0CTPX002K0Z3.

This document records the criterion, the producer thresholds and the lever that
owns each of them, the retired `(b2)` history, the published baselines with
their reproduction commands, the occupancy attribution basis and the
comparability caveats for older datasets. The gate is **analysis-only**: it
reads committed datasets, writes only its own report, changes no proxy
behaviour, consumes no restart, and introduces no new log field.

## 1. The criterion

The retired `(b2)` criterion counted only two labels
(`prefill_deadline` + `measured_cache_deficit`, user class) and was
**satisfied by relabelling**: group 2 met it at **0.148 events/h** (≤ 0.5/h)
while the uncounted umbrella class `no_progress_watchdog` rose **4 → 173** user
events and all-reasons user stall rose **×3.81** (**60.572 → 230.556 s/h**).
A criterion whose pass depends on which label a defect carries is not a
criterion, so `(b2)` is retired and **not evaluated** by this gate.

The redesigned gate has four parts.

1. **All pre-first-byte reasons counted.** Every
   `local_eviction_after_acceptance` reason in the window is its own published
   bucket — the known reasons (`prefill_deadline`, `measured_cache_deficit`,
   `prefill_eta_exceeded`, `prefill_stalled`, `prefill_max_exceeded`,
   `prefill_queue_wait_exceeded`, `idle_timeout`, `lease_evicted`,
   `orphan_cleanup`, `backend_restart`, `no_first_byte_hold_cap`,
   `slot_assignment_freed`) get an explicit row even at zero, and any successor
   label present in the data is published without a code change. The retired
   umbrella `no_progress_watchdog` is **forbidden**: if any event carries it
   the gate fails (`umbrella_label_present`). `task_id_not_started`
   (`llama_task_id_reason`) is published as its own never-started bucket (a
   subclass of `task_started=no`, not double-counted). Each reason is split
   into **before-start** (`task_started=no`) and **mid-prefill**
   (`task_started=yes`), and each published line carries:

   - a **count** and event base `n`,
   - a rate **per hour** and **per 1 000 dispatched local attempts**
     (`admission_verdicts.admit` from the admission-conversion dataset),
   - a stall cost **Σ `elapsed_s`/h** and **p95**.

   The aggregate criterion is the sum over **all** reasons, so moving events
   between labels cannot satisfy it.

   The gate's ≤ **6.06 s/h** line is explicitly not an abort-policy gate: it
   is an ETA-pricing/admission target (see § 2).
2. **Count + stall cost, minimum-n = 30.** Each line carries its count, stall
   cost and event base; below **n = 30** the line reports
   `insufficient_evidence` (attribution shares report `insufficient n`) rather
   than passing or failing. **Statistical basis:** below 30 independent
   observations a single event moves an attribution share by more than 3.3 pp,
   the 95 % normal-approximation confidence interval on a share near 50 % is
   wider than ±17.9 pp (`1.96·√(0.25/30)`), and the count-based rate's relative
   standard error is `1/√n ≈ 18 %` at n = 30 (35 % at n = 8). On a 10-event base
   one event moves a share by 10 pp, so attribution shares only bind at
   n ≥ 30 and cannot fail certification on the share alone below it.
3. **Relabelling test.** Fixture windows exercise the failure mode directly:
   a window in which the counted `(b2)` reasons fall while the umbrella class
   rises **fails** (`relabelling_counted_fell_class_rose`), and a window in
   which the umbrella class falls while total stall rises **fails**
   (`relabelling_umbrella_fell_total_stall_rose`). Any fall in a reason count
   accompanied by a rise in all-reasons stall also fails
   (`relabelling_total_stall_rose`), and any umbrella label fails
   (`umbrella_label_present`). See
   `proxy/tests/test_prefill_residual_gate.py`.
4. **Lever attribution.** Every thresholded line names the lever that owns it
   (`abort_policy` or `eta_pricing_admission`). A window that moves a line — or
   passes a threshold — without its owning lever declared live via
   `--lever-live` **fails** (`lever_not_live`).

## 2. Thresholds, rationale and owning lever

Recorded verbatim in the gate's `thresholds` block (pinned by a test):

| Threshold id | Line | Threshold | Owning lever | Explicitly not | Rationale |
|---|---|---|---|---|---|
| `all_reasons_user_stall_s_per_hour` | all-reasons user stall | **≤ 6.06 s/h** | **ETA pricing / admission** (`eta_pricing_admission`) | **abort policy** | Producer decision 2026-11-08 (Appendix Q1): ≥ 90 % reduction vs the group-1 60.572 s/h baseline (`60.572 × 0.10 = 6.0572 → 6.06`). Re-attributed by the producer decision 2026-11-27: V1 measured 88.567 s/h, 58.2 % of it the runaway-ETA cut on a dispatch priced ~820 tok/s while contended prefill ran 235–295 tok/s, so no abort-policy threshold can reach it. This line is an ETA-pricing/admission target and **not an abort-policy gate**. |
| `attribution_occupancy_share` | occupancy-attributed share of `prefill_deadline` events | **< 0.25**, binds at **n ≥ 30** | ETA pricing / admission | — | Producer decision 2026-11-02 (b2 guard, retained as a share-level guard). Owned by admission (whether a dispatch is admitted while the pool is occupied), not abort duration. Below n = 30: `insufficient n`, cannot fail on the share alone. |
| `attribution_capacity_share` | capacity-attributed share of `prefill_deadline` events | **< 0.50**, binds at **n ≥ 30** | ETA pricing / admission | — | Producer decision 2026-11-02 (b2 guard, retained share-level guard). Owned by admission/ETA pricing (an honest cold price admitted a prefill larger than the deadline can deliver). Below n = 30: `insufficient n`, cannot fail on the share alone. |

**Retired, not evaluated:** `(b2)` counted-pair rate ≤ 0.5 events/h (producer
decision 2026-11-02 option b2). Recorded in the gate's `retired_thresholds`
block with its retirement rationale — group 2 met it by relabelling.

The gate's per-reason diagnostic lines are owned by **abort policy**
(`abort_policy`) — the lever that governs how much an abort costs and which
population is cut — and have no independent threshold; they are published for
diagnosis with the same count, rate and stall-cost shape.

## 3. Published baselines (side by side in every gate report)

The gate publishes all four baselines together in `baselines`, with sources. A
window's own absolute figures are published beside them in `window` and
`lines` — never relative-only.

| Baseline | Window (UTC) | Hours | User all-reasons Σ`elapsed_s`/h | Per 1 000 admits | Source |
|---|---|---:|---:|---:|---|
| group-1 | `2026-11-10 14:18:26 → 2026-11-11 15:18:26` | 25.0 | **60.572** | — (no denominator recorded) | `proxy/docs/validation/group1-prefill-deadline-residual.json`; `prefill-deadline-residual-group2-verdict.md` §3.2 |
| group-2 | `2026-11-16 15:20:47 → 2026-11-17 18:20:00` | 26.987 | **230.556** | **38.7** (watchdog class 184 / 4 756 admits; all evictions 40.6) | `docs/dev/prefill-deadline-residual-group2-24h.json` |
| V1 | `2026-11-26 10:18:00 → 2026-11-27 10:18:00` | 24.0 | **88.567** | **31.3** (watchdog class 88 / 2 809 admits; all evictions 34.9) | `docs/dev/prefill-deadline-residual-v1-label-split-24h.json` |
| W4 | `2026-12-02 21:45:00 → 2026-12-03 21:45:00` | 24.0 | **159.992** | 32.25 (watchdog class 84 / 2 605 admits; all evictions 36.1) | `docs/dev/prefill-deadline-residual-w4-runaway-eta-24h.json` |

### 3.1 Reproducing each baseline

The analyser commands that produced the committed datasets (raw logs are
retained for V1/group-2; the Nov 10–11 and Dec 2–3 live logs have rotated
away, so those two are reproduced from the committed dataset with the gate):

```bash
# group-1 (from committed dataset; live logs rotated away)
python3 proxy/scripts/prefill_residual_gate.py \
  --dataset proxy/docs/validation/group1-prefill-deadline-residual.json \
  --json

# group-2
python3 proxy/scripts/prefill_residual_gate.py \
  --dataset docs/dev/prefill-deadline-residual-group2-24h.json \
  --admissions docs/dev/prefill-deadline-residual-group2-admission-conversion.json \
  --json

# V1
python3 proxy/scripts/prefill_residual_gate.py \
  --dataset docs/dev/prefill-deadline-residual-v1-label-split-24h.json \
  --admissions docs/dev/prefill-deadline-residual-v1-admission-conversion.json \
  --json

# W4
python3 proxy/scripts/prefill_residual_gate.py \
  --dataset docs/dev/prefill-deadline-residual-w4-runaway-eta-24h.json \
  --admissions docs/dev/prefill-deadline-residual-w4-admission-conversion.json \
  --json
```

The original analyser commands for the same windows:

```bash
# group-1 (recompute of the stall block; the committed dataset predates it)
python3 proxy/scripts/analyse_prefill_deadline_residual.py \
  --start "2026-11-10 14:18:26" --end "2026-11-11 15:18:26" \
  --deadline-seconds 180 --json --output /tmp/group1-stall.json

# group-2
python3 proxy/scripts/analyse_prefill_deadline_residual.py \
  --start "2026-11-16 15:20:47" --end "2026-11-17 18:20:00" \
  --deadline-seconds 180 \
  --llama-log "/var/log/llama-proxy/llama-server*.log" \
  --json --output /tmp/group2-24h.json

# V1 (from the retained raw archive)
python3 proxy/scripts/analyse_prefill_deadline_residual.py \
  --log-dir ~/proxy-usage-reports/slots-stale-postfix-24h-2026-11-26-to-27/raw \
  --start "2026-11-26 10:18:00" --end "2026-11-27 10:18:00" \
  --deadline-seconds 180 --json --output /tmp/v1.json

# W4
python3 proxy/scripts/analyse_prefill_deadline_residual.py \
  --start "2026-12-02 21:45:00" --end "2026-12-03 21:45:00" \
  --deadline-seconds 180 --json --output /tmp/w4.json
```

The per-1 000-admits denominators were produced by
`scripts/prefill_admission_conversion.py` (`--since`/`--until` as the window,
`--json`; group-2 from the retained raw archive
`~/proxy-usage-reports/contention-queue-postflip-7d/raw`).

## 4. Occupancy attribution basis (LP-0MX5CBOE6007SFA0)

Every gate report states which occupancy attribution basis it prices:

- **`session_intervals`** — the preferred basis. Each session's local stream
  interval is reconstructed from `Stream started: provider=local` to the
  matching `Stream finished … provider=local` (or the eviction); another tenant
  means a **different** session's overlapping interval, lease extension or
  local completion. The global in-flight count is corroboration only and cannot
  set `tenant_present`.
- **`in_flight_count`** — the named legacy fallback for windows captured before
  the stream-start grammar. The gate attaches the caveat that the global
  `local_in_flight_requests >= 2` count cannot distinguish a neighbouring
  session from the evicted session's own draining prefill.

The gate **consumes the accuracy result** of LP-0MX5CBOE6007SFA0 (reported in
every report as `occupancy_basis.accuracy_result`): on the V2 both-ways re-read
(10 `prefill_deadline` events, `2026-11-27 21:26:00 → 2026-11-29 23:41:30`)
the contract `in_flight_count` basis attributed **10/10 (100 %)** occupancy
while the `session_intervals` basis attributed **3/10 (30 %)** — 7 of 10 events
changed class (3 occupancy, 6 capacity, 1 predicted-warmth), showing the
historical share was seven-tenths self-drain/saturation artefact. The gate
therefore publishes `uses_preferred_basis` and never reads an attribution share
without stating the basis that produced it. No threshold moves for the basis
(the share guard is stated against the published basis).

## 5. Comparability caveats for older datasets

Stated in the report, never hidden:

1. **No per-reason phase cross-tab before this change.** Committed datasets
   recorded before LP-0MWM0CSDL008RB1E carry `release_context_split.by_reason`
   totals and `by_task_started` totals, but not the per-reason split. The gate
   publishes those reasons' totals under `unknown` with the caveat
   `unavailable_pre_cross_tab_dataset` / `unavailable_legacy_dataset` and marks
   the before-start and mid-prefill lines `unavailable` — it never fabricates a
   split. Datasets produced by the updated analyser carry
   `release_context_split.by_reason[reason].by_task_started.{yes,no,unknown}`
   with user count, user stall cost and user p95, and the split is exact.
2. **Pre-split windows (group-1, group-2)** carry no `task_started` /
   `progress_observed` / `queue_wait_s` fields at all; absence is reported as
   `unknown`, never inferred as `no`.
3. **Occupancy basis before LP-0MX5CBOE6007SFA0.** Older committed datasets
   carry no `occupancy_basis` field; the gate marks them
   `legacy_inferred_pre_LP-0MX5CBOE6007SFA0` on the `in_flight_count` basis
   with the legacy caveat. Re-reading on `session_intervals` requires the raw
   logs.
4. **No admission denominator for group-1.** There is no admission
   denominator recorded for group-1 — its per-1 000-admits figure is `null`
   and the published baseline is the absolute 60.572 s/h.
5. **Deadline change.** `local_prefill_deadline_seconds` moved 120 → 180 on
   2026-11-04, so `elapsed_s` is not comparable across that change; all four
   published baselines above are at the 180 s deadline.
6. **Per-1 000 admits figure basis.** The published group-2 38.7 and V1 31.3
   per 1 000 admits are the watchdog-class count over
   `local_admission_guard` admits (184/4 756 and 88/2 809); the gate also
   computes each window's own all-reasons per-1 000 rate from
   `admission_verdicts.admit` and states the denominator basis.

## 6. Relabelling, minimum-n and lever-live checks (test coverage)

`proxy/tests/test_prefill_residual_gate.py` pins the contract:

- every reason (including a successor label) is published as its own bucket,
  split before-start / mid-prefill, with count, per-hour rate, per-1 000-admits
  rate, Σ`elapsed_s`/h and p95;
- a line or attribution share below n = 30 reports `insufficient_evidence` /
  `insufficient n` and cannot fail certification (100 % occupancy on a 10-event
  base passes as `insufficient n`);
- a fixture where the counted `(b2)` reasons fall while the umbrella class
  rises fails, and a fixture where the umbrella class falls while total stall
  rises fails;
- the ≤ 6.06 s/h threshold is owned by `eta_pricing_admission`, explicitly not
  `abort_policy`, and a window that passes or moves a line without its owning
  lever live fails;
- all four baselines (group-1 60.572, group-2 230.556 / 38.7, V1 88.567 / 31.3,
  W4 159.992) appear together in every gate report;
- the occupancy basis is stated and the LP-0MX5CBOE6007SFA0 accuracy result is
  consumed;
- the gate imports no proxy runtime module and makes no proxy behaviour change.

## 7. Command and outputs

```bash
python3 proxy/scripts/prefill_residual_gate.py \
  --dataset <analyser-dataset.json> \
  [--admissions <admission-conversion.json>] [--admits N] \
  [--previous <earlier-analyser-dataset.json>] \
  [--lever-live abort_policy,eta_pricing_admission] \
  [--json] [--output <report.json>]
```

`--json` emits the full report (also written to `--output`): `verdict`
(`pass` / `fail` / `insufficient_evidence`), `window`, `minimum_evidence`,
`thresholds`, `retired_thresholds`, `baselines`, `lines` (aggregate + every
reason × phase), `reason_accounting`, `never_started`, `attribution`,
`occupancy_basis`, `relabelling`, `lever_attribution` and `failures`. Exit code
is `1` when the gate fails, `0` otherwise. `--lever-live` declares the levers
that were actually live in the window; the gate refuses to credit a line's
movement or pass to a lever that was not live.
