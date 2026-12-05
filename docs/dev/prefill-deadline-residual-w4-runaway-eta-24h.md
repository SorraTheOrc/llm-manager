# Prefill-deadline residual: W4 ≥ 24 h restart-free window (runaway-ETA lever)

**Work item:** LP-0MWZDLRBH006XCPQ (W4, child 4 of the abort-class remediation
epic LP-0MWM0B7IQ008W2FP; AC1–AC7).
**Code under test:** the **runaway-ETA lever** LP-0MWNRBUUX0015S4A (commit
`6b036f043`, *projected-completion prefill bound, option ii*) — the only proxy
runtime change in the deploy delta over `0121e6a26`.
**Measurement tool:** `proxy/scripts/analyse_prefill_deadline_residual.py`
(per-reason split, user/audit split, stall-weighted cost, release-context
classification, never-started share, retry-outcome join).
**Datasets (committed beside this document):**

- `docs/dev/prefill-deadline-residual-w4-runaway-eta-24h.json` — the W4 window.
- `docs/dev/prefill-deadline-residual-w4-prelever-control.json` — the immediate
  **pre-lever control** window on build `0121e6a26` (see § 4).
- `docs/dev/prefill-deadline-residual-w4-admission-conversion.json` — W4
  admission denominators.
- `docs/dev/prefill-deadline-residual-w4-prelever-admission-conversion.json` —
  pre-lever control admission denominators.

**Window:** `2026-12-02 21:45:00` → `2026-12-03 21:45:00` UTC, exactly 24.000 h,
anchored on the single restart that deployed the lever
(`2026-12-02T21:44:17Z`, pid `1241475`).

This is an **evidence** document. It changes no admission decision, no abort
policy, no threshold and no configuration; it ships no proxy code. The
certification verdict on these numbers is owned by the closure chain
(`LP-0MWM0CSDL008RB1E` gate redesign → `LP-0MWM0CTPX002K0Z3` verdict).

## 0. Result at a glance

The `prefill_eta_exceeded` cut still dominates the class. Measured against the
V1 baseline the AC3 figure set is built on, the **all-reasons user-class
stall-weighted rate roughly doubled** (88.567 → 159.992 s/h). Measured against
its **immediate pre-lever predecessor** (build `0121e6a26`, the only clean
control for the lever's own effect), the lever **helped modestly**: the user
rate fell 11.5 %, the median abort→first-byte dead-air fell 49 %, and the abort
count was essentially flat. The gate is nowhere near met either way.

| Figure (user class) | **V1 baseline**<br>`989358278`, 24 h | **Pre-lever control**<br>`0121e6a26`, 21.683 h | **W4 (lever)**<br>`6b036f043`, 24 h |
|---|---|---|---|
| All-reasons stall-weighted rate (the 2026-11-25 gate ≤ 6.06 s/h) | **88.567 s/h** | **180.692 s/h** | **159.992 s/h** |
| Aborts (all reasons) | 98 (4.083/h) | 81 (3.736/h) | 94 (3.917/h) |
| User aborts (all reasons) | 51 (2.125/h) | 65 (2.998/h) | 67 (2.792/h) |
| Watchdog class (eta + stalled + max + umbrella) | 88 (3.667/h) | 75 (3.459/h) | 84 (3.500/h) |
| …user only | 44 (1.833/h) | 60 (2.767/h) | 59 (2.458/h) |
| `prefill_eta_exceeded` — user events | 41 | 59 | 56 |
| `prefill_eta_exceeded` — user Σ s/h | 51.6 | 145.955 | 120.521 |
| `prefill_eta_exceeded` — user p50 | 15.3 s | 41.0 s | 30.85 s |
| `prefill_stalled` — user events | 3 | 1 | 3 |
| `prefill_stalled` — user Σ s/h | 22.9 | 8.615 | 22.817 |
| Class per 1 000 `local_admission_guard` admits | 31.33 (user 15.66) | 32.77 (user 26.21) | 32.25 (user 22.65) |
| Never-started (`task_id_not_started`) | 9/98 = 9.18 % | 10/81 = 12.35 % | 10/94 = 10.64 % |
| Not attributable (`slot_id=unknown`) | 81/98 = 82.65 % | 54/81 = 66.67 % | 68/94 = 72.34 % |
| Audit share of the class | 47/98 = 47.96 % | 16/81 = 19.75 % | 27/94 = 28.72 % |
| Abort→first-byte p50 / mean | not published | 51.119 / 495.463 s | 25.962 / 329.642 s |

Read in one line: **the lever works, but only on the ~7 % of aborts that carry
measurable progress.** `progress_observed=yes` on just **7 of 94** evictions
(7.45 %); `task_started=no` on **78 of 94** (82.98 %) and `slot_id=unknown` on
**68 of 94** (72.34 %). The projected-completion test cannot act on a
progress-blind record — those keep the conservative early cut — so the class
stays pinned by the never-started / unattributable mass, not by progressing
dispatches the lever can rescue (§ 4.2).

### 0.1 The pass/fail line (the 2026-11-25 producer gate)

| Gate | Threshold | W4 | Verdict |
|---|---|---|---|
| All-reasons **user-class** Σ`elapsed_s`/h | **≤ 6.06 s/h** | **159.992 s/h** | **NOT met** — 26.4× the threshold |
| Event base / noise guard | ≥ 10 user-class aborts | **67** | met |
| Escalation trigger | first window above 30.29 s/h → report as a finding, do not re-measure | **159.992 s/h** | **escalated** — this report is the finding |
| `b2` pair (diagnostic) | — | `prefill_deadline` user 2 + `measured_cache_deficit` user 4 = 6 events | diagnostic only |
| `prefill_deadline` attribution (diagnostic) | occupancy < 25 %, capacity < 50 % | occupancy 4, capacity 0, predicted-warmth 0 | diagnostic |

The honest headline for the downstream verdict: **the reason-agnostic criterion
is not met, by 26×.** The dominant member is still `prefill_eta_exceeded`
(56 user events, 120.521 s/h), and — decisively — the lever's own comparison
(§ 4) shows it moved the cost by only −11.5 % because it can reach only the
measurable-progress minority.

## 1. Window certification (AC1, AC2)

The anchor is the **restart that loaded the lever**, not a commit date. Per the
calendar rule (`docs/dev/measurement-windows.md` § 1) the window starts at the
**first whole minute after the restart**, so the boot line sits outside it.

| Check | Evidence | Result |
|---|---|---|
| Restart (AC1) | `2026-12-02 21:44:18,196` rotated the pre-restart segment aside; `Logging initialised … pid=1241475` at `21:44:18,654`; `Starting LLama Proxy Server` at `21:44:18,658` | one restart |
| Restart attribution (AC1) | `reason=LP-0MWZDLRBH006XCPQ: deploy runaway-ETA lever (6b036f043, LP-0MWNRBUUX0015S4A projected-completion prefill bound) — opens W4 window >=24h restart-free` | attributed to this deploy |
| Lever commit is an ancestor of the running tree (AC1) | `git merge-base --is-ancestor 6b036f043 HEAD` → **exit 0** | met |
| Only one runtime change in the deploy delta (AC1) | `git log --oneline 0121e6a26..6b036f043` = 6 commits; the only changed proxy runtime file is `proxy/proxy/router_helpers.py` (`+67/−4`). `proxy/config.yaml` (`+15/−?`, comment text only), `proxy/docs/routing.md`, the analyser, `.pi/` tooling and tests are not proxy runtime | no second behaviour change |
| llama-server at the anchor (AC1) | `Adopted running llama-server (model=router parallel=1 router_mode=True); preserving warm prompt cache`; `llama-server pid 850802` | **preserved** — warm KV/prompt cache survived |
| Window (AC2) | `2026-12-02 21:45:00` → `2026-12-03 21:45:00`, **24.000 h** | ≥ 24 h → met |
| Proxy restarts in window (AC2) | analyser `source.restarts_in_window` = **`[]`**; the only `Starting LLama Proxy Server` marker in the covering segments is `2026-12-02 21:44:18`, 42 s *before* the window | **0** re-bases |
| Log continuity (AC2) | segments `proxy.log-2026-12-03_00.gz` (→ 23:59:59), `proxy.log.2026-12-02_21.gz` (00:00:06 → 03:44:13), `proxy.log.2026-12-03_03.gz` (03:44:20 → 09:44:18), `proxy.log.2026-12-03_09` (→ 15:44:28), `proxy.log.2026-12-03_15` (→ 21:44:27), `proxy.log.2026-12-03_224436` (21:44:30 → 21:45:00); seams 7 s + 7 s + 11 s + 1 s + 3 s = **29 s** ≈ **99.97 % coverage**; 49 files / 237 613 in-window lines / 404 duplicate lines dropped | continuous |
| llama-server death / self-heal (AC2) | 0 `llama-server process died`, 0 `self-heal`, 0 `watchdog router self-heal` lines in the window | none |
| TTS death (AC2) | 0 TTS death lines in the window | none |
| Config reload (AC2) | 0 `Configuration reloaded` lines in the window | none |
| The restart that ended the run | `2026-12-03T22:44:38Z` (pid `1601849`, the lease-gauge deploy) landed **after** the window closed — the anchor ran **25 h 0 m 21 s** restart-free | window unaffected |

Two honest notes:

1. **The window's own proxy (pid `1241475`) is no longer running at measurement
   time** — it was replaced by the `2026-12-03T22:44:38Z` restart, which landed
   after the window closed. That does not void the window (§ 1); the analyser is
   proxy-log-only and consumes no in-process counter.
2. **A subsequent, later restart** (`2026-12-04T09:15:55Z`, pid `8234`,
   `reason=manual (no reason provided)`) exists at measurement time and also
   restarted `llama-server` (new pid `8314`). It is unrelated to this window and
   post-dates it. It is recorded in the calendar (§ 7 / § 3.1f) so the "live
   anchor" is not left stale.

## 2. Exact commands (AC3/AC5/AC6)

The W4 dataset was produced by this command, verbatim, from the repository root
of the implementation worktree:

```bash
python3 proxy/scripts/analyse_prefill_deadline_residual.py \
  --start "2026-12-02 21:45:00" --end "2026-12-03 21:45:00" \
  --deadline-seconds 180 \
  --json --output docs/dev/prefill-deadline-residual-w4-runaway-eta-24h.json
```

The pre-lever control dataset (§ 4) was produced by:

```bash
python3 proxy/scripts/analyse_prefill_deadline_residual.py \
  --start "2026-12-02 00:03:00" --end "2026-12-02 21:44:00" \
  --deadline-seconds 180 \
  --json --output docs/dev/prefill-deadline-residual-w4-prelever-control.json
```

The admission denominators (AC3's "per 1 000 admits") were produced by:

```bash
python3 scripts/prefill_admission_conversion.py \
  --since "2026-12-02 21:45:00" --until "2026-12-03 21:45:00" \
  --json > docs/dev/prefill-deadline-residual-w4-admission-conversion.json

python3 scripts/prefill_admission_conversion.py \
  --since "2026-12-02 00:03:00" --until "2026-12-02 21:44:00" \
  --json > docs/dev/prefill-deadline-residual-w4-prelever-admission-conversion.json
```

No `--llama-log` was supplied, so the release→backend-cancel joiner reports
`abandoned_prefill_windows.basis = legacy_rate_estimate`,
`measured_available = false`, `reason = no_llama_log`, and
`seconds_basis.tok_s = null`. That is honest and intentional: the
`llama-server` backend has been up since `2026-11-22 13:47` and its log stream
is not aligned to the 24 h window boundary, so the joiner's coverage would be a
`mismatch` (the same limitation V1 recorded). Every pass/fail figure here is
derived from **proxy log only** (the stall cost reads `reason`/`session`/
`elapsed_s`; the classification reads the eviction line), so the missing joiner
moves nothing that is used for the gate.

## 3. Classification of every post-acceptance abort (AC3)

94 evictions, **all 94 carrying the release context** (`events_with_release_context = 94`,
`events_without_release_context = 0`). Reconciliation: 2 + 4 + 4 + 80 + 4 = **94**,
and the admission-conversion script independently counts **94 evictions** for the
same window.

### 3.1 By emitted reason

| Reason | Total | user | audit | total/h | user/h | Σ elapsed_s | Σ elapsed_s/h (all) | user Σ s/h |
|---|---|---|---|---|---|---|---|---|
| `prefill_eta_exceeded` | 80 | **56** | 24 | 3.333 | **2.333** | 4 110.0 | 171.250 | **120.521** |
| `prefill_stalled` | 4 | **3** | 1 | 0.167 | 0.125 | 734.8 | 30.617 | **22.817** |
| `prefill_deadline` | 4 | 2 | 2 | 0.167 | 0.083 | 762.8 | 31.783 | 15.379 |
| `measured_cache_deficit` | 4 | 4 | 0 | 0.167 | 0.167 | 8.6 | 0.358 | 0.358 |
| `lease_evicted` | 2 | 2 | 0 | 0.083 | 0.083 | 22.0 | 0.917 | 0.917 |
| `prefill_max_exceeded` | 0 | 0 | 0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| **Total** | **94** | **67** | **27** | **3.917** | **2.792** | **5 638.2** | **234.925** | **159.992** |

The watchdog class AC3 is about (`prefill_eta_exceeded` + `prefill_stalled` +
`prefill_max_exceeded` + the umbrella remainder) is **84 events = 3.500/h**
(user 59 = 2.458/h), **Σ 4 844.8 s = 201.867 s/h** (user Σ 3 440.1 s = 143.338 s/h).

### 3.2 User per-hour rate by reason (AC3 explicit ask)

| Reason | user events | user/h |
|---|---|---|
| `prefill_eta_exceeded` | 56 | 2.333 |
| `prefill_stalled` | 3 | 0.125 |
| `prefill_deadline` | 2 | 0.083 |
| `measured_cache_deficit` | 4 | 0.167 |
| `lease_evicted` | 2 | 0.083 |
| **Total user** | **67** | **2.792** |

### 3.3 Stall shape (user class)

| Figure | W4 | V1 | Pre-lever control |
|---|---|---|---|
| Σ stalled seconds / h (all reasons, user) | **159.992** | 88.567 | 180.692 |
| p50 / p90 / p95 / p99 (all reasons, user) | **30.6 / 180.14 / 184.41 / 189.9 s** | 18.1 / 133.0 / 174.0 / 184.2 s | not published |
| `prefill_eta_exceeded` user p50 / p95 | **30.85 / 164.35 s** | 15.3 / 87.6 s | 41.0 s |
| `prefill_stalled` user p50 / p95 | **182.1 / 185.07 s** | 182.0 / 185.96 s | 186.8 s |
| Aborts under 1 s | 3 of 94 (3.19 %, all `measured_cache_deficit` user) | 10 of 98 (10.2 %) | — |
| Aborts at/near the 180 s deadline | 11 of 94 (11.7 %) | 7 of 98 (7.1 %) | — |

The `prefill_eta_exceeded` p50 is **30.85 s** and p95 **164.35 s** — later than
V1's 15.3 s cut but earlier than the pre-lever control's 41.0 s. That is the
lever's signature: the progressing minority is kept until its projection misses
the deadline (cut later), while the progress-blind majority still takes the
conservative early cut. The genuine "no progress at all" wedge remains the
`prefill_stalled` class at a **182 s** median.

### 3.4 Class rate per 1,000 admitted local dispatches (AC3)

Denominator: `local_admission_guard decision=admit` — the routing gate's admitted
local dispatches. W4: **2 605 admits** (and 1 912 rejects); pre-lever: **2 289**
admits (and 2 385 rejects); V1: 2 809.

| Normalised figure | V1 | Pre-lever control | **W4** |
|---|---|---|---|
| Admitted local dispatches | 2 809 | 2 289 | **2 605** |
| Watchdog class per 1 000 admits | 31.33 | 32.77 | **32.25** |
| …user only | 15.66 | 26.21 | **22.65** |
| All evictions per 1 000 admits | 34.89 | 35.39 | **36.08** |

The all-traffic class rate is **stable inside the band** (31.3–32.8 per 1 000
admits across all three). The user-only rate is **below the pre-lever control**
(22.65 vs 26.21, −13.6 %) — the lever's modest real effect — but **above V1**
(15.66), because the user share of the class is higher than V1's (67/94 = 71.3 %
vs 51/98 = 52.0 %; the audit share fell from 47.96 % to 28.72 %). Normalising per
admitted attempt removes the volume effect and leaves the mix effect, which is
why both rows are published.

**Deviation explained, and its limit stated:** the W4 tree carries every commit
between V1's `989358278` (2026-11-26) and `6b036f043` (2026-12-02), so the
V1→W4 movement is **not** the lever's own share. § 4 isolates the lever against
its immediate predecessor; nothing here claims a V1→W4 improvement attributable
to the lever.

### 3.5 Never-started and attributability (AC3)

| Figure | W4 | V1 | Pre-lever control |
|---|---|---|---|
| `llama_task_id_reason=task_id_not_started` | **10 of 94 = 10.64 %** (user 6, audit 4) | 9 of 98 = 9.18 % (all user) | 10 of 81 = 12.35 % (user 8) |
| …by reason | eta 5, stalled 2, deadline 1, mcd 2 | eta 7, mcd 2 | — |
| …Σ elapsed_s | **1 148.9 s = 47.871 s/h** | 222.8 s | — |
| Whole prompt priced as new compute (`new_tokens >= estimated_tokens`) | **11 of 94 = 11.7 %** (user 6, audit 5) | 11 of 98 = 11.22 % | — |
| Not attributable (`slot_id=unknown`) | **68 of 94 = 72.34 %** (user 46, audit 22) | 81 of 98 = 82.65 % | 54 of 81 = 66.67 % |
| `task_started=no` | 78 of 94 = 82.98 % (user 52) | 90 of 98 = 91.84 % | — |
| `progress_observed=no` | 87 of 94 = 92.55 % (user 63) | — | — |

The never-started share is **stable** (10.64 % vs V1's 9.18 % vs the control's
12.35 %) on a 10-event base. Attributability improved versus V1 (72.34 % vs
82.65 % unknown) but is still the majority — the stronger never-started
diagnostic is available for only 10 events, and the never-started fix
(`LP-0MWM0CR18001SB1U`) cannot be measured on the other 68.

## 4. The lever's own question (AC4)

The lever only changes the `prefill_eta_exceeded` branch: when measured progress
makes completion *timeable*, the elapsed > factor×ETA test becomes only a
trigger and the cut fires only on a **projected miss** of
`local_prefill_deadline_seconds`; a dispatch on track for the deadline is kept;
a progress-blind record (no measured tokens) and a disabled deadline keep the
conservative elapsed bound
(`proxy/proxy/router_helpers.py::_projected_prefill_completion_s`).

**Why the pre-lever control is the right comparison, and V1 is not.** V1 ran six
days and dozens of implementation commits earlier on build `989358278`. The
immediate predecessor anchor (`2026-12-02T00:02:19Z`, pid `850718`, loaded
build `0121e6a26`) ran until the lever deploy; the delta `0121e6a26..6b036f043`
carries **exactly one** proxy runtime change (the lever, § 1). Measuring the
same day's pre-lever run (`2026-12-02T00:03:00Z → 2026-12-02T21:44:00Z`,
21.683 h) therefore isolates the lever's effect far better than V1. It is a
**control window**, not a certified ≥ 24 h measurement window.

### 4.1 (a) abort count, (b) stall cost, (c) dead-air before fallback

| Question | Pre-lever `0121e6a26` (21.683 h) | W4 `6b036f043` (24 h) | Movement |
|---|---|---|---|
| **(a) abort count** — all evictions / h | 81 / 21.683 = **3.736/h** | 94 / 24 = **3.917/h** | +4.8 % |
| …watchdog class / h | 75 / 21.683 = **3.459/h** | 84 / 24 = **3.500/h** | +1.2 % |
| …user evictions / h | 65 / 21.683 = **2.998/h** | 67 / 24 = **2.792/h** | **−6.9 %** |
| **(b) stall cost** — user all-reasons Σ s/h | **180.692** | **159.992** | **−11.5 %** |
| …user watchdog class Σ s/h | 154.570 | 143.338 | −7.3 % |
| …user `prefill_eta_exceeded` Σ s/h | 145.955 | 120.521 | **−17.4 %** |
| …user `prefill_stalled` Σ s/h | 8.615 | 22.817 | +164.9 % |
| …user class per 1 000 admits | 26.21 | 22.65 | −13.6 % |
| **(c) dead-air before fallback** — abort→first-byte p50 | **51.119 s** | **25.962 s** | **−49.2 %** |
| …abort→first-byte mean | 495.463 s | 329.642 s | −33.5 % |
| …abort→first-byte p95 | 1 414.354 s | 2 425.931 s | +71.5 % (outlier-driven) |

So the honest answer to the lever's own question is: **(a) the abort count did
not fall** (essentially flat, user down 6.9 % but total up 4.8 %); **(b) the
stall cost fell modestly** (−11.5 % on the headline user rate, −17.4 % on the
reason it targets); and **(c) the median dead-air before fallback roughly
halved** (51.1 → 26.0 s), though the tail widened. The lever is a real but
**small** improvement, and it does not approach the gate.

### 4.2 Why the lever's reach is structurally limited

The projection returns `None` — and the lever falls back to the conservative
early cut — when the record has no measured token progress. In this window that
majority is overwhelming:

| Signal | Count (share) |
|---|---|
| `progress_observed=yes` (the lever can act) | **7 of 94 = 7.45 %** (user 4, audit 3) |
| `progress_observed=no` (lever inert) | **87 of 94 = 92.55 %** (user 63, audit 24) |
| `task_started=no` | 78 of 94 = 82.98 % |
| `slot_id=unknown` (cannot attribute the backend task) | 68 of 94 = 72.34 % |

This is the decisive design finding: **the runaway-ETA lever cannot move a class
that is dominated by progress-blind / never-started / unattributable aborts.**
It rescues at most the ~7 % with measurable progress. Improving slot attribution
and the never-started path (the next item in the chain) is the higher-leverage
work; pricing changes alone cannot reach the 6.06 s/h gate while 83 % of the
class never starts.

### 4.3 Retry-outcome join (LP-0MWM0CPQN009SHJR) — **live**

The retry-outcome join is **live** for this window: the analyser reports
`retry_join` with 94 aborts joined to their `local_dispatch_outcome` /
`dispatch_first_byte_ms` / `ttft_seconds` lines.

| Figure | W4 | Pre-lever control |
|---|---|---|
| Aborts / retried | 94 / **92 (97.87 %)** | 81 / 79 (97.53 %) |
| Reached a first byte (`completed`) | **91 (96.81 %)** | 79 (97.53 %) |
| Never completed | **3 (3.19 %)** | 2 (2.47 %) |
| Outcome — `local_accepted` / `local_refused` / `remote` / `none` | 52 / 13 / 27 / 2 | 42 / 5 / 32 / 2 |
| Retry route — local / OpenCode | **57 (62.64 %) / 34 (37.36 %)** | 36 (45.57 %) / 43 (54.43 %) |
| Same prompt retried | 89 of 92 (96.74 %) | 76 of 79 (96.20 %) |
| Abort→first byte p50 / p95 (all) | 25.962 / 2 425.931 s | 51.119 / 1 414.354 s |

Per reason, the retry behaviour that matters for the lever:

- `prefill_eta_exceeded`: 80/80 retried; `local_accepted` 52, `local_refused` 6,
  `remote` 22; abort→first-byte p50 **29.385 s**, p95 1 580.248 s; retry route
  local 54 / OpenCode 26.
- `prefill_stalled`: 4/4 retried; p50 **142.192 s**; remote 3 / local_refused 1.
- `prefill_deadline`: 4/4 retried; 1 never completed; p50 3.9 s.
- `measured_cache_deficit`: 4/4 retried; p50 1 967.132 s (a late retry, not a
  stall cost — the abort itself was sub-second).
- `lease_evicted`: **0/2 retried**; both `none` (the lease was gone, no
  fallback), both never completed.

The headline read: **97.9 % of aborts recover a first byte** (96.8 %), and the
median fallback dead-air halved. The 2 `lease_evicted` aborts are the only ones
with no recovery at all — a separate lease-lifecycle matter, not the ETA lever.

## 5. No relabelling (AC5)

The counted-reason reconciliation has two independent checks.

**(i) Total reconciliation.** The analyser's eviction count equals the
admission-conversion script's eviction count, **94 = 94**, and the per-reason
split sums to 94 (2 + 4 + 4 + 80 + 4). No event is double-counted or dropped.

**(ii) The two-line contract.** The `lease_released` ↔
`local_eviction_after_acceptance` reconciliation is asserted by
`proxy/tests/test_watchdog_reason_split.py`
(`test_after_acceptance_reason_equals_lease_released_reason`,
`test_mixed_window_reconciles_the_two_breakdowns`): every watchdog release that
produces an eviction line carries the **same** reason on both lines. The lever
changed *when* `prefill_eta_exceeded` fires, not *what label* it emits.

**(iii) Did the lever move work into another label?** Partly — and it is
reported rather than hidden:

| User reason | Pre-lever | W4 | Δ |
|---|---|---|---|
| `prefill_eta_exceeded` | 59 | 56 | **−3** |
| `prefill_stalled` | 1 | 3 | **+2** |
| `prefill_deadline` | 3 | 2 | −1 |
| `measured_cache_deficit` | 2 | 4 | +2 |
| `lease_evicted` | 0 | 2 | +2 |
| **Total user** | **65** | **67** | **+2** |

The lever's user `prefill_eta_exceeded` count fell by 3 while user
`prefill_stalled` rose by 2: exactly the pattern the lever predicts — a
dispatch whose progress is measurable is kept past the early cut, and if it then
stops making progress it is caught by the **no-progress watchdog**
(`prefill_stalled`) instead. This is a genuine outcome shift, not a cosmetic
relabelling, and the total cost still fell (−11.5 %), so the counted-reason
improvement is not merely work moving between labels. AC5 is satisfied **with
the shift disclosed**: the eta reduction is small (−3 events), and a meaningful
part of it reappears under `prefill_stalled`.

## 6. Evidence committed (AC6)

- `docs/dev/prefill-deadline-residual-w4-runaway-eta-24h.json` — W4 dataset.
- `docs/dev/prefill-deadline-residual-w4-prelever-control.json` — pre-lever
  control dataset.
- `docs/dev/prefill-deadline-residual-w4-admission-conversion.json` — W4
  admission denominators.
- `docs/dev/prefill-deadline-residual-w4-prelever-admission-conversion.json` —
  pre-lever control admission denominators.
- This document.

The analyser commands are quoted verbatim in § 2.

## 7. Re-anchoring (AC7)

**This item (W4).** Window measured and closed:
`2026-12-02T21:45:00Z → 2026-12-03T21:45:00Z`. The restart anchor is
`2026-12-02T21:44:17Z` (pid `1241475`, loaded build `6b036f043`). The item's
`run-not-before` marker `2026-12-03T21:45:00Z` is satisfied; no re-arm of this
item — it advances to review, not to a new window.

**Later window in the sequence (V3, `LP-0MWM0CRPQ000E2LJ`).** V3 stays a
**placeholder** re-arm: its own never-started fix (`LP-0MWM0CR18001SB1U`) is
still not deployed. W4 was the blocker for that fix; this measurement clears it,
so the fix can now be worked, and V3 will be re-armed **again** when the fix
deploys. Per the dated-title discipline the placeholder marker is moved to the
current live anchor (`2026-12-04T09:15:55Z` + 7 d = **`2026-12-11T09:16:00Z`**,
old → new), recorded in the calendar and on the item.

**Calendar (`docs/dev/measurement-windows.md`).** Refreshed in this session:
§ 2 live anchor moved to the `2026-12-04T09:15:55Z` restart; § 3.1a / § 3.1d /
§ 3.1e W4 rows marked **Measured**; a § 3.4 measured-windows row added; the
restart history gains the `2026-12-04T09:15:55Z` entry.

The "new restart anchor" in the sequence is the `2026-12-03T22:44:38Z` restart
that ended the W4 run (already documented) and, live at measurement time, the
`2026-12-04T09:15:55Z` manual restart. Neither opens a behavioural window:
`2026-12-03T22:44:38Z` deployed the observability-only lease gauge fix, and
`2026-12-04T09:15:55Z` is `reason=manual (no reason provided)` with no runtime
delta over the `3ed9f5cc8` checkout tip.

## 8. Rollback (LP-0MWNRBUUX0015S4A AC5)

**Rollback is NOT indicated by this window.** The lever is a behaviour change
inside `_watchdog_release_reason` only; it does not alter any admission
decision, threshold, timeout or ceiling, and it can only *suppress* an early
`prefill_eta_exceeded` cut (letting `prefill_stalled` / `prefill_deadline` /
successful completion take over). Measured against its immediate predecessor it
reduced the user stall cost by 11.5 % and halved the median dead-air; it did not
exacerbate the class. Reverting it would restore the earlier, more aggressive
`prefill_eta_exceeded` cut, which the pre-lever control shows is **worse** on
every headline figure (180.692 vs 159.992 s/h; dead-air p50 51.1 vs 26.0 s).

The finding that *does* warrant action is not a rollback but a **redirection of
effort**: the class remains 26× above the 6.06 s/h gate because 83 % of it is
progress-blind / never-started / unattributable, which the lever cannot touch.
The next decision is therefore the never-started fix + slot attribution
(`LP-0MWM0CR18001SB1U` and the attribution prerequisite), not a pricing or
lever rollback.
