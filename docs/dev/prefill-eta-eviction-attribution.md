# Prefill-ETA eviction attribution

LP-0MXIW5Y69002FRRC. `lease_released … reason=prefill_eta_exceeded` names a
session and an `elapsed_s`, but not the rule that let the request onto the GPU.
That made `prefill_eta_exceeded` a single undifferentiated counter — it could
not answer "did the residency ladder admit lost work?", and it could not
separate two defects that need completely different fixes.

`scripts/prefill_eta_eviction_attribution.py` joins each eviction to the
session's nearest preceding admission decision (lookback 600 s) and classifies
the result.

## Classification

| class | meaning | fix |
|---|---|---|
| `oversized` | admitted even though `eta_prefill_s` already exceeded `deadline_s` | an admission rule |
| `eta_error` | prediction said it would finish; the prefill overran | ETA calibration |
| `no_prediction` | rule known, no `eta_prefill_s`/`deadline_s` on the decision | instrumentation |
| `unattributed` | no decision in range | instrumentation |

Attribution never guesses. A decision outside the lookback is not used, and an
eviction with no join is reported as `unattributed` rather than assigned to the
nearest line regardless of distance.

A **refusal** is labelled `refused:<reason>`, not attributed as an admission:
when the nearest decision before an eviction is a refusal, the work ran locally
anyway through a fallback path — the case where the ladder said no and the GPU
was used regardless, which is the most interesting row rather than one to hide.

## Measured 2026-12-11 (3 h window, 79 evictions)

```
admission_guard:eta_exceeds_budget_direct   54   median 15.6 s   eta_error 54
admission_guard:inert_admit                 22   median 32.8 s   eta_error 22
refused:guard_local_admission_guard          2   median 120.7 s  no_prediction 2
refused:foreign_lease                        1   median 174.5 s  no_prediction 1
```

Two conclusions, both actionable:

1. **96 % (76/79) are `eta_error`, not `oversized`.** The admission rule is not
   admitting prompts it knows cannot finish; the prefill ETA under-predicts for
   this population. The fix is calibration, not a tighter gate.
2. **The guard is inert on the dominant path.** 54 of 79 evictions came through
   `reason=eta_exceeds_budget_direct` with `enforced=false` — the guard logged
   the decision and admitted anyway. Across 09:00–11:30 every `decision=admit`
   carried `enforced=false` (600 admits, 0 enforced), with
   `reason_inert=insufficient_samples` on 115 of them. Enforcement is therefore
   the first lever, and its sample threshold the second.

## A confound this tool exists to prevent

On 2026-12-11 an ad-hoc **session-to-session** join (evictions grouped by
session, then matched to any admit for that session) reported that 6 of 10
`recorded_prefix`-admitted sessions were evicted at the prefill-ETA deadline —
and that finding was **false**. The evictions had happened *before* those
sessions were ever admitted; joining without time order attributed them forward.

The time-ordered join used here reports **0 of 165 evictions following a
residency admit**. The lesson is in the join, not in the data: an attribution
that ignores ordering will always manufacture a correlation between "admitted"
and "evicted" for any sufficiently active session, because both events recur.

Regression tests pin it: an eviction before the admit is `unattributed`, an
eviction after the admit names the admit **source**
(`residency_admit:recorded_prefix` vs `residency_admit:routing_credit`, so the
two credited rungs are judged separately), and an admit older than the 600 s
lookback does not claim the eviction.

The residency ladder is *not* responsible: on the same day, 68 of 72 evictions
involved sessions whose residency decision was a refusal or unmeasured, not an
admit (recorded on LP-0MXI6I52V0027124).

## Usage

```bash
./scripts/prefill_eta_eviction_attribution.py              # since last restart
./scripts/prefill_eta_eviction_attribution.py --hours 3
./scripts/prefill_eta_eviction_attribution.py --json
```

Read-only against `/var/log/llama-proxy/`; it never writes a log.

## Baseline and fresh 24 h re-measurement

**Baseline (2026-12-11, 3 h window):** 79 evictions = **26.3 evictions/h**
(the table above).

**Fresh 24 h window (2026-12-22 23:30 → 2026-12-23 23:30 UTC, restart-free):**
241 evictions = **10.0 evictions/h** across 132 sessions, median lease 9.9 s of
discarded work — **0.38× the documented baseline**. Reproduce with:

```bash
python3 scripts/prefill_eta_eviction_attribution.py --log-dir /var/log/llama-proxy \
    --since "2026-12-22 23:30:00" --until "2026-12-23 23:30:00" --markdown
```

| admitting rule | count | median s | max s | oversized | eta_error | no prediction |
|---|---:|---:|---:|---:|---:|---:|
| refused:post_deadline_terminal | 125 | 10.4 | 75.5 | 0 | 0 | 125 |
| admission_guard:eta_exceeds_budget_direct | 85 | 9.3 | 94.0 | 0 | 85 | 0 |
| residency_admit:measured | 13 | 9.9 | 59.8 | 0 | 0 | 13 |
| residency_admit:measured_last_dispatch | 12 | 12.4 | 30.4 | 0 | 0 | 12 |
| residency_admit:recorded_prefix | 2 | 20.2 | 30.6 | 0 | 0 | 2 |
| unattributed | 2 | 8.9 | 12.1 | 0 | 0 | 0 |
| refused:guard_local_admission_guard | 1 | 6.8 | 6.8 | 0 | 0 | 1 |
| refused:abandoned_slot_drain | 1 | 23.3 | 23.3 | 0 | 0 | 1 |

### Predicted-vs-observed error (evicted population, AC3)

85 evictions carry both a predicted `eta_prefill_s` and an observed `elapsed_s`:
median predicted **2.0 s**, median observed **9.3 s**, median error
(observed − predicted) **7.5 s**, p90 error **15.7 s**.

| prompt shape (new_tokens) | evictions | median error s | p90 error s |
|---|---:|---:|---:|
| 10k_30k | 3 | 31.0 | 50.2 |
| lt_10k | 82 | 7.4 | 12.0 |

### The `predicted_ratio` rung and the same-second tie-break

The ordinary predicted-ratio admission path (a `routing_check` line with no
guard/residency line) is now its own named rung, `predicted_ratio`, rather than
falling through to `unattributed`. Because `routing_check` is emitted 1 ms
before the guard decision and timestamps are second-granular, a specific rule
(guard or residency) wins the same-second tie.

### AC5 finding (posted on LP-0MXI6I52V0027124)

Posted 2026-12-24 (comment `LP-C0MY1R13VC009K857`): "did the residency
admits cause the evictions? **No** for the 2026-12-11 window (0 of 79 from a
residency admit). In the fresh 24 h window (2026-12-22 23:30 → 2026-12-23
23:30 UTC) 241 evictions: **27 (11.2 %)** followed a residency admit
(`residency_admit:measured` 13, `measured_last_dispatch` 12,
`recorded_prefix` 2); 125 followed `refused:post_deadline_terminal`; 85
`admission_guard:eta_exceeds_budget_direct`."
