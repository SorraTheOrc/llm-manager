# Never-local → never-warm loop: return-path trade-off analysis

**Work item:** LP-0MXRHC7HQ005FJGH — *Break the never-local → never-warm loop
(sessions with zero local turns) — queue-gated at p50 ≤ 2 ms*.
**Parent epic:** LP-0MXRHBZN2001IRBE.
**Evidence window:** 2026-12-16 00:32:00 → 2026-12-17 00:32:00 UTC (24.0 h,
restart-free, proxy build `44b45e8f9`, the window of record from
[`local-retention-measurement-2026-12-16-to-12-17.md`](local-retention-measurement-2026-12-16-to-12-17.md)).
**Derivation:** [`scripts/analyze_never_local_sessions.py`](../../scripts/analyze_never_local_sessions.py)
(deterministic, log-only; synthetic `audit-*` sessions excluded).

## Verdict

**NO IMPLEMENTATION — the queue gate cannot be met by any candidate that stays
within the cold cap and the cold-prefill budget guard, and the data refutes the
premise that a cheap return path exists for these sessions.** Every
never-local turn starts above the 38,000-token cold cap (minimum 38,978), so
the "serve a first turn locally while its prompt ≤ cold threshold" bootstrap
applies to **zero** of the 1,044 decisions. The idle-admit rung already fires
for them; 100 % of its refusals are the shared prefill-budget guard rejecting a
cold prompt whose p50 is 205,975 tokens. Forcing admission would cold-prefill
prompts of 39k–300k tokens at 156–254 tok/s (154–1,900 s per turn) against a
180-second deadline and a 1.1 ms queue-wait p50 — a queue/prefill breach of
several orders of magnitude. Per AC2's explicit trade-off branch: the analysis
is recorded here and on the work item, no return-path code/config is merged,
and the item stops for a producer decision.

## 1. Quantification of the never-local population (AC1)

Re-derived from the window's proxy logs (5 segments, 269,737 lines). The
re-derived figures differ from the item's headline evidence (2,678 decisions
over 80 sessions; 1,047 from 30 never-local sessions) by 0.3 % — 2,672
decisions / 78 sessions, **1,044 decisions from 29 never-local sessions**
(boundary/filter difference only; no direction or conclusion changes).

| Fact | Value |
|---|---:|
| Never-local sessions (0 local completed turns, ≥ 1 `resident_prefix_insufficient` decision) | **29** |
| Their `resident_prefix_insufficient` decisions | **1,044** (39.1 % of 2,672) |
| First-prompt tokens: min / p50 / p90 / max | **38,978 / 44,730 / 96,128 / 150,748** |
| All decision prompt tokens: total / p50 / p90 / p99 | **153,919,700 / 133,773 / 258,566 / 294,876** |
| Decisions with prompt ≤ 38,000 (cold cap) | **0** (0 sessions) |
| Decisions with prompt ≤ 25,000 (cold prefill budget) | **0** |
| Never-local `routing_skip_local … resident_prefix_insufficient` by client preference | **1,037 `remote-ok`, 0 `local-preferred`** |
| Idle-admit refusals observed for never-local sessions | **231**, 100 % `prefill_budget_exceeded` (tokens p50 205,975 / p90 279,809) |
| Idle-admit admits for never-local sessions | 7 — **all 7 then refused by `local_admission_guard reason=prefill_budget_exceeded`**, 0 local turns |

The smallest never-local prompt is 38,978 tokens — 978 tokens above the cold
cap — so no never-local session ever had an eligible ≤ 38 k turn: these
sessions are born above the threshold and their remote history keeps the local
reuse ratio at measured zero, which is the permanence this item set out to
break.

## 2. Candidate return paths evaluated (AC1)

| Candidate | Sessions / decisions helped | Verdict |
|---|---:|---|
| **A. First-turn local bootstrap while prompt ≤ 38 k** | **0 / 0** | Inapplicable: minimum first prompt is 38,978 > 38,000; 0 of 1,044 decisions are ≤ 38 k. |
| **B. Idle-admit tuning (`local_idle_admit_seconds`)** | **0** as shipped | The idle tier already fires (231 refusals, 7 admits-then-guard-rejects). The barrier is the shared `local_admission_guard` (`local_cold_prefill_budget_tokens: 25000`, `local_prefill_deadline_seconds: 180`, safety 0.95 → 171 s), not the idle threshold. Tuning the idle seconds cannot change the guard's verdict. |
| **C. Client `local-preferred` at session start** | 0 | All 1,037 never-local skip lines are `remote-ok`; preference does not override the residency or budget gates, and only 38 / 2,457 (1.5 %) of all skip lines in the window were `local-preferred`. |
| **D. Break diversion permanence** | Requires a cold bootstrap | The reuse ratio needs a local prefix that never exists. The only way to break permanence is to serve a cold turn locally — which is candidate B, subject to the same guard. (Warm-prefix credit coverage is the sibling item LP-0MXRHC78N009URL9.) |

## 3. Why the queue and prefill gates fail (AC2)

Cold-prefill time at the measured engine rates
([`compaction-benefit-estimate-2026-11-01.md`](compaction-benefit-estimate-2026-11-01.md):
253.8 tok/s for 20–40 k, 156.2 tok/s above 40 k):

| Hypothetical return path | Added cold prefill | Against the gate |
|---|---:|---|
| Smallest never-local turn (38,978 tokens) | 153.6 s | Below the 180 s deadline only at the 20–40 k rate; already a slot occupancy of 2.5 minutes. |
| p50 never-local decision (133,773 tokens) | **856.4 s (14.3 min)** | 4.8× the 180 s deadline; ~10^5× the 1.1 ms queue p50 for any arrival behind it. |
| One forced cold bootstrap turn per session (29 turns, candidate B′ — the most optimistic bounded path) | **10,572.6 s (2.94 slot-hours)** | **+168 % on the window's 6,284.8 s (1.75 slot-hours) prefill busy**; breaches the ±5 % prefill-per-turn gate. Adds only 29 local turns = +0.35 pp local share, and most sessions would still fail the 45 % reuse ratio on the next turn (a 44 k prefix against a 133 k prompt is ~33 % reuse). |
| All 1,044 never-local decisions served locally | **984,721.2 s (273.5 slot-hours)** | **5.7× the 48 slot-hours available** in 2 slots × 24 h — physically impossible. |

The queue-wait gate is p50 ≤ 2 ms / p90 ≤ 5 ms with no material >100 ms tail
(baseline p50 1.1 ms, p90 2.5 ms, 0.4 % >100 ms). The window saw 1,837 local
dispatches over 24 h (≈ 76.5/h). A single admitted p50 cold prefill occupies a
slot for 856 s, during which ≈ 18 dispatches arrive on average and queue behind
it: queue waits move from millisecond scale to minutes, a violation by ~5
orders of magnitude. Nothing in candidates A–D avoids this, because the prompt
sizes themselves — not the admission routing — are the cost.

## 4. The trade-off for the producer

- **Status quo cost:** 1,044 decisions × p50 133,773 prompt tokens = **153.9 M
  prompt tokens per 24 h** go to a paid remote provider (all `remote-ok`
  clients) instead of local.
- **Local cost to take them:** 153.9 M cold-prefill tokens at 156.2 tok/s =
  **273.5 slot-hours per 24 h**, 5.7× the entire 2-slot × 24 h capacity and
  156× the window's measured prefill busy (1.75 slot-hours). Even a single
  forced bootstrap turn per session costs +168 % prefill busy for +0.35 pp
  local share.
- **Verdict:** the queue and prefill gates cannot be met. Do not implement a
  return path. The never-local population is a *prompt-size* phenomenon (all
  prompts above the 38 k cold cap, p50 133 k), not an admission-routing
  phenomenon; the residency gate, cold cap and prefill-budget guard are doing
  what they were built to do.
- **Options if the producer wants to revisit:** (a) accept the remote cost for
  prompts above the cold cap; (b) attack prompt size instead — compaction of
  agent sessions below the 38 k cold cap is the only lever that makes a
  session eligible without cold-prefilling it
  ([`compaction-benefit-estimate-2026-11-01.md`](compaction-benefit-estimate-2026-11-01.md));
  (c) remote prompt-cache pricing for the large agent sessions; or (d) revisit
  the physical/queue geometry (out of scope here, pool-4 is NO-GO).

No return-path code, config key or rollback key was added: nothing was
implemented, so there is nothing to roll back. The 38 k cold cap,
`local_unmeasured_residency_cold_enabled`, the 2-slot × 655,360 geometry and
the idle-admit settings are unchanged.

## 5. Reproduce

```bash
python3 scripts/analyze_never_local_sessions.py \
  --log-dir /var/log/llama-proxy \
  --start '2026-12-16 00:32:00' --end '2026-12-17 00:32:00' \
  --segment proxy.log.2026-12-16_00.gz \
  --segment proxy.log.2026-12-16_06.gz \
  --segment proxy.log.2026-12-16_12.gz \
  --segment proxy.log.2026-12-16_18.gz \
  --segment proxy.log-2026-12-17_00.gz \
  --json
```

Hermetic parsing tests: `tests/test_analyze_never_local_sessions.py`.
