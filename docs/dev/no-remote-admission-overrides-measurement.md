# No-remote admission overrides and last-resort deadline — measurement

**Work item:** LP-0MXQ2WYXM006ZMSY — *Measure no-remote admission overrides and
last-resort deadline impact* (epic LP-0MXQ2S74L0063ED9, *Reclaim local slots
promptly when work cannot go remote*).
**Kind:** measurement + verdict (no admission-policy change).
**Dataset:** [`no-remote-admission-overrides-measurement.json`](no-remote-admission-overrides-measurement.json)
(derivation output; every figure in this document is in it or a rounded
rendering of it).
**Derivation script:** [`scripts/measure_no_remote_admission_overrides.py`](../../scripts/measure_no_remote_admission_overrides.py)
**Methodology tests:** [`proxy/tests/test_measure_no_remote_admission_overrides.py`](../../proxy/tests/test_measure_no_remote_admission_overrides.py).

---

## Verdict (AC3)

**KEEP BOTH RULES — no-go for the proposed fixes with the evidence below.**
Neither the `eta_exceeds_budget_direct` override when the remote chain is
empty nor the 600 s last-resort prefill deadline is creating a meaningful slot
hold, and neither is causing meaningful refusal harm:

- **Override** (`local_admission_guard_local_wait`): 8 admissions in 16.8 days
  of available logs, **0** prefill evictions, 4 served turns; total slot hold
  1 156 s = **0.08 %** of wall-clock. Removing it would have refused work that
  was actually served.
- **Last resort** (`local_last_resort_admit`): 14 admissions, **1** served;
  5 prefill-evicted by `measured_cache_deficit` after ~1 s each (5.0 s of
  wasted slot time in total) and 8 released by `decode_stalled` /
  `idle_timeout` after the turn had been running 3–8 minutes. **No admission
  was released by `prefill_eta_exceeded`**, so the 600 s last-resort deadline
  never bound in any observed event — tightening it would have changed the
  outcome of none of the 14 admissions. Displaced gate waits: 0 (the rung only
  fires on a provably idle GPU, so displacement is structurally excluded).

**Revisit only if the rate grows:** the keep verdict rests on frequency
(22 events / 16.8 days) and on zero deadline-bound releases. If either rule
reaches ≥ 10 events in a 24 h window **and** actually holds slots to the
deadline (`prefill_eta_exceeded` releases with majority eviction), re-open the
fix; the script's verdict flips to FIX at that point
(`MIN_EVENTS_FOR_STRONG_VERDICT = 10`, `MEANINGFUL_SLOT_HOLD_S = 600`).

## Coverage caveat — the 2026-12-15/16 window is no longer retained

The work item's original observation was that neither rule fired in the
**2026-12-16 no-remote window**, while both had fired in the *older
2026-12-15 logs*. Those logs have rotated out: the oldest available proxy log
is **2026-12-12** (archived raw snapshot), and no copy of 2026-12-15 or
2026-12-16 exists under `/var/log/llama-proxy`, in the daily usage-report
directories, or in any archived raw snapshot. The Dec 15/16 finding **cannot be
re-confirmed** from logs.

The measurement therefore covers **every available log day**:

| Source | Days covered |
|---|---|
| `/var/log/llama-proxy` (retained) | 2026-12-22 → 2026-12-29 |
| `~/proxy-usage-reports/idle-gate-hazard-2026-12-14/raw` | 2026-12-12 → 2026-12-14 |
| `~/proxy-usage-reports/residency-retention-postfix-2026-12-18/raw` | 2026-12-17 → 2026-12-18 |

Gaps with no logs at all: **2026-12-15, 2026-12-16, 2026-12-19 → 2026-12-21**.
The combined window is **2026-12-12 16:44:25 → 2026-12-29 11:49:04** (16.8
days). The retained-only sub-window (Dec 22–29) is reported alongside.

## Methodology

- **Rule events.** `local_admission_guard_local_wait` (override) and
  `local_last_resort_admit` (last resort). Both can only fire when the remote
  chain is empty at decision time — that is a code precondition, not an
  inference — so every counted admission is a no-remote admission. No-remote
  windows are the maximal merges of those markers within 3600 s; they are a
  measurement aid, not a continuous remote-empty claim.
- **Slot hold.** For each admission, the **time-ordered** join takes the first
  `lease_released` for the same session within a 900 s lookback
  (`LOOKBACK_S`); `hold_s` = release − admission. An eviction that happened
  *before* an admission is never attributed to it (the 2026-12-11 confound,
  see [`prefill-eta-eviction-attribution.md`](prefill-eta-eviction-attribution.md)),
  and an admission with no terminal release is reported `open`, never guessed.
- **Outcome categories.** `served` = `virtual_slot_turn_end`; `evicted` =
  prefill-level release (`prefill_eta_exceeded`, `measured_cache_deficit`,
  `prefill_queue_wait_exceeded`); `released other` = every other release reason
  (`decode_stalled`, `idle_timeout`, `fairness_yield`, `session_evicted`, …);
  `open` = no terminal within the lookback.
- **Deadline binding.** `deadline_bound` counts admissions released by
  `prefill_eta_exceeded` — the release a tightened prefill deadline would
  actually change.
- **Displaced queued work.** `displaced_gate_waits` counts
  `prefill_gate_wait_ms` lines of **other** sessions with a positive wait or
  non-`none` saturation inside the admission's hold window.
- `audit_lease_released` lines share the substring and are excluded from the
  slot-lease accounting.

## Results — all available logs (2026-12-12 → 2026-12-29, 16.8 days)

### `eta_exceeds_budget_direct` override (`local_admission_guard_local_wait`)

| Metric | Value |
|---|---|
| Admissions | **8** (7 sessions) |
| Served (`virtual_slot_turn_end`) | 4 |
| Prefill-evicted | **0** |
| Released other (`decode_stalled` ×2, `fairness_yield` ×1) | 3 |
| Open | 1 |
| Total slot hold | **1 156 s** (p50 49 s; **0.08 %** of wall-clock) |
| Prefill-deadline-bound releases | **0** |
| Displaced gate waits (other sessions) | 3 |

| Admission (UTC) | Session | Outcome | Hold (s) | Note |
|---|---|---|---|---|
| 2026-12-14 07:23:02 | `audit-WL-0MXHSMQH40011TG4-pare…` | `decode_stalled` | 634 | remote-ok |
| 2026-12-18 01:15:26 | `01a286b6-…` | `decode_stalled` | 333 | remote-ok |
| 2026-12-18 03:55:55 | `01a2874a-…` | `fairness_yield` | 49 | 2 displaced gate waits |
| 2026-12-18 08:00:52 | `herdr-1797580827-1670193-28085` | open | — | no release in lookback |
| 2026-12-18 09:40:00 | `01a28885-…` | served | 20 | |
| 2026-12-18 09:40:39 | `01a28885-…` | served | 0 | 1 displaced gate wait |
| 2026-12-27 02:51:31 | `audit-AH-0MY058T11009BCYE-verd…` | served | 0 | |
| 2026-12-29 01:09:47 | `herdr-1798505266-3388607-24306` | served | 120 | local-preferred, warm 0.989 |

**Reading:** the override admits work that is then served or decodes for
minutes before a stall/yield — 0 prefill evictions means it is not burning
slot time on hopeless prefills. Its share of all local dispatches
(34 612) is 0.02 %.

### Last-resort rung (`local_last_resort_admit`, `deadline_s=600.0`)

| Metric | Value |
|---|---|
| Admissions | **14** (12 sessions) |
| Served (`virtual_slot_turn_end`) | 1 |
| Prefill-evicted (`measured_cache_deficit` ×5) | 5 |
| Released other (`decode_stalled` ×4, `idle_timeout` ×4) | 8 |
| Open | 0 |
| Total slot hold | **2 818 s** (p50 258 s; **0.19 %** of wall-clock) |
| Evicted slot hold | **5.0 s** total (≈1 s per eviction) |
| Prefill-deadline-bound releases | **0** |
| Displaced gate waits (other sessions) | 0 |

- The 5 prefill-evicted admissions are all cold prompts (77 k–247 k estimated
  tokens) aborted by `measured_cache_deficit` after **~1 s** each (Dec 14
  ×2, Dec 24, Dec 27, Dec 29).
- The 8 `released other` events are the turn running for **172–466 s** and
  then released by `decode_stalled` or `idle_timeout` — the longest hold is
  466 s, below the 600 s deadline.
- **Zero admissions were released by `prefill_eta_exceeded`**: the 600 s
  last-resort deadline never bound. A tighter deadline (e.g. 300 s) would not
  have changed the (already-elapsed) eviction timing — the holds ended by
  cache-deficit abort at 1 s, or by decode stall / client idle at 172–466 s.
- The rung requires a provably idle GPU, which is why displaced gate waits are
  0: it fires only when nothing else is queued.

## Results — retained-only sub-window (2026-12-22 → 2026-12-29, 7.5 days)

| Rule | Admissions | Served | Prefill-evicted | Released other | Open | Slot hold | Deadline-bound |
|---|---|---|---|---|---|---|---|
| override | 2 | 2 | 0 | 0 | 0 | 120 s | 0 |
| last resort | 4 | 1 | 3 (≈1 s each) | 0 | 0 | 211 s | 0 |
| **Baseline** | 26 810 local dispatches; 1 345 `prefill_eta_exceeded` (5.0 %), 61 `measured_cache_deficit` (0.2 %), 20 685 `virtual_slot_turn_end` (77.2 %) | | | | | | |

The post-Dec-22 retained window shows the same shape as the full dataset, with
the extra detail that `measured_cache_deficit` now aborts cold last-resort
admissions in ~1 s (its `evicted_slot_hold_s` is 3.0 s over 4 admissions).

## AC coverage

- **AC1** — counts, durations and slot-time per rule in no-remote windows:
  § Results (per-rule tables with admission counts, hold durations, total slot
  hold, wall-clock share, no-remote window list in the JSON).
- **AC2** — per-rule evidence whether each rule creates a meaningful slot hold
  or refusal harm: § Verdict and § Results (prefill evictions, deadline-bound
  releases, displaced gate waits, served counts).
- **AC3** — follow-up verdict recorded on LP-0MXQ2WYXM006ZMSY: § Verdict
  (KEEP both; no-go for override removal / deadline tightening; revisit
  conditions named).
- **AC4** — script + tests: `scripts/measure_no_remote_admission_overrides.py`
  and `proxy/tests/test_measure_no_remote_admission_overrides.py` (13 tests:
  counting, time-ordered join, eviction vs other release, lookback bound,
  displacement, window merge, window filtering, `audit_lease_released`
  exclusion, deadline binding, verdict thresholds).
