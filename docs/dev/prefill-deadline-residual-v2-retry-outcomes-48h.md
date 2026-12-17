# Prefill-deadline residual: V2 retry-outcome window (50 h 15 m restart-free)

**Work item:** LP-0MWM0CQDM004M2BQ (V2, child of the abort-class remediation epic
LP-0MWM0B7IQ008W2FP; AC1–AC6).
**Code under test:** the retry-outcome join LP-0MWM0CPQN009SHJR (commit
`c9c3a2f49`) — observability only. No admission decision, abort policy,
threshold or configuration changed in the window.
**Measurement tool:** `proxy/scripts/analyse_prefill_deadline_residual.py`
(`stall_cost`, `retry_join`), extended in this session with the retry
**route split** and the user/audit split of the join (AC3).
**Dataset (committed beside this document):**
`docs/dev/prefill-deadline-residual-v2-retry-outcomes-48h.json`.
**Window:** `2026-11-27 21:26:00` → `2026-11-29 23:41:30` UTC — **50.258 h**
(50 h 15 m 30 s), restart-free, anchored on the `2026-11-27T21:25:28Z` restart
(pid `2883701`, loaded build `c9c3a2f`) and terminated by the residency-retention
deploy restart at `2026-11-29T23:41:37Z` (pid `4126901`, loaded build `e37e3da30`).

This is an **evidence** document. It changes no admission decision, threshold or
configuration; the analyser change that produces its route and class splits is
offline tooling and cannot move what the proxy emits.

## 0. Result at a glance

The join answers the question the group-2 verdict could not: **an abort is
almost always absorbed, but not for free.** Of **196** post-acceptance aborts,
**193 (98.5 %)** were re-dispatched by the same session and **189 (96.4 %)**
reached a first byte; **7 (3.6 %)** never completed in the window. The retry
cost a further **median 21.3 s** to first byte (**p95 4 564.9 s**), and **57.7 %**
of completed retries still landed on the **local** route.

| Figure (this window) | Group-2 baseline | V1 baseline | Reading |
|---|---:|---:|---|
| Post-acceptance evictions | **196** (3.900/h) | 193 (7.152/h) | 98 (4.083/h) |
| `prefill_eta_exceeded` | **166** (3.303/h; user 116) | — | 83 (3.458/h; user 41) |
| `prefill_stalled` | **11** (0.219/h; user 11) | — | 5 (0.208/h; user 3) |
| `prefill_deadline` | **10** (0.199/h; user 6) | 1 | 0 |
| `measured_cache_deficit` | **9** (0.179/h; user 7) | 4 | 14 (0.519/h) |
| (b2) combined user event rate | **0.259/h** (13) | 0.148/h | 0.125/h (3) |
| (b2) occupancy guard, `prefill_deadline` | **100 %** (10/10) | 100 % (1/1) | — (0 events) |
| User stalled seconds | **9 405.0 s = 187.133 s/h** | 6 221.0 s = 230.556 s/h | 2 125.6 s = 88.567 s/h |
| Total stalled seconds (user + audit) | 12 116.3 s = 241.1 s/h | 6 342.2 s = 235.0 s/h | 4 619.8 s = 192.492 s/h |
| Retried share (all / user) | **98.5 % / 97.9 %** | not measured | not measured |
| Never completed (all / user) | **3.6 % / 2.1 %** | not measured | not measured |
| Abort → retry first byte p50 / p95 | **21.3 s / 4 564.9 s** | not measured | not measured |
| Retry route: local / remote | **57.7 % / 42.3 %** | not measured | not measured |

**Headline.** The (b2) event rate is **met** (0.259/h ≤ 0.5/h) and the occupancy
guard **fails again** (100 % of the 10 `prefill_deadline` events were
occupancy-attributed), so the certified criterion is still **not certified** —
unchanged from group 2. The stall-weighted picture is worse than V1 and better
than group 2: **187.133 s/h user vs 88.567 s/h (×2.11) vs 230.556 s/h (×0.81)**.
The join shows why the cost did not fall with the count: the aborts are cheap to
*complete* (96.4 % are re-served) but expensive to *start* (median 21.3 s, p95
1 h 16 m to the retry's first byte), and `prefill_stalled` — 11 events, 2.9 % of
the population — carries **2 037 s of the 9 405 s (21.7 %) of user stall**.

## 1. The window and its certification (AC1, AC2)

### AC1 — one restart, proven, carrying the change under test

| Fact | Value |
|---|---|
| Previous proxy | pid `2364780`, `ps -o lstart` **2026-11-26T10:17:48Z**, loaded build `989358278` |
| **Window anchor** | pid **`2883701`**, `ps -o lstart` **2026-11-27T21:25:28Z** |
| Restart attribution | `2026-11-27 21:25:31,911 Proxy restart attribution: source=manual actor=unknown reason=LP-0MWM0CPQN009SHJR retry-outcome deploy — opens V2 window LP-0MWM0CQDM004M2BQ, >=48h restart-free` |
| Deployed HEAD at the anchor | `c9c3a2f49` (`LP-0MWM0CPQN009SHJR: Implementation complete`) |
| Ancestry, re-checked today | `git merge-base --is-ancestor c9c3a2f49 dev` → exit 0; `c9c3a2f49` is likewise an ancestor of the current loaded build `2373b5181` (§ 2 of `measurement-windows.md`) |
| Change actually live | **84 451** `local_dispatch_outcome` lines in the window (vs **0** before the deploy), plus `prompt_fp=`/`turn=` on every eviction line — the join ran for the whole window |
| llama-server | **preserved** — pid `3779734` up since `2026-11-22T13:47:48Z`; the restart log records `Adopted running llama-server … preserving warm prompt cache`; **0** `Starting llama-server` lines in the corpus |
| `/health` at window open (recorded 2026-11-27) | `status=healthy, ready=true, llama_server_running=true, backend_reachable=true, tts_server_running=true, tts_server_healthy=true` |
| `/health` at measurement time (2026-12-01T22:4x Z) | `status=healthy, ready=true, llama_server_running=true, backend_reachable=true, self_healing_in_progress=false, gpu_wedge_detected=false` — raw `curl http://localhost:8000/health` |
| Config | unchanged for the window (`local_prefill_deadline_seconds=180`, `local_cold_prefill_budget_tokens=25000`); merged-config signature matched → llama-server preserved |

The anchor pid is gone now because the deploy that **closed** the window restarted
the proxy; its `ps -o lstart` and the `/health` snapshot were captured on
2026-11-27, before this session, and are quoted from the item's own comment. The
restart-free proof below is re-derived from the archived logs in this session.

### AC2 — restart-free ≥ 48 h, certified

| Check | Evidence in the window | Result |
|---|---|---|
| Window length | 50.258 h ≥ 48 h | **met** |
| `Starting LLama Proxy Server` | **1** in the whole corpus, at `2026-11-27 21:25:31.911` — 28.1 s **before** the window opens | 0 in-window |
| `Proxy restart attribution` | same pre-window line | 0 in-window |
| Analyser's own marker | `source.restarts_in_window = []` | 0 |
| Process death (`process died`) | 0 | 0 |
| `death_window` | **1**, at `2026-11-29 23:41:34.597` (`label=tts_server cause=exit code 0`), i.e. **4.6 s after** the window closes, as part of the deploy teardown | 0 in-window |
| `TTS server died` / `TTS self-heal` | 1 / 1, both `23:41:34.597–599` — the same teardown | 0 in-window |
| Config reload (`Config reloaded`, `config reload`, `Reloaded`, `Config changed`) | 0 | 0 |
| SIGKILL / forced kill | 0 | 0 |
| llama-server restart | `Starting llama-server` 0; one `Adopted running llama-server` at the anchor (pre-window) | 0 in-window |

**Coverage.** 12 proxy segments from `~/proxy-usage-reports/residency-retention-2026-11-29/raw`,
`SHA256SUMS` verified at archive time; **1 776 416** in-window lines and
**2 547** duplicate lines dropped (rotation keeps copies across segments).
Segment boundaries inside the window are ≤ 17 s apart at three seams ≥ 5 s
(17 s, 6 s, 5 s) plus five ≤ 2 s, so **≥ 99.98 %** of the window's wall clock is
covered — the earlier 99.9 % note counted only the two ≥ 4 s seams.

**Why the window ends at `23:41:30`, not `23:41:35`.** The deploy teardown
begins at `23:41:34.597` (`TTS watchdog: TTS server died`) and runs into the
proxy restart at `23:41:37`. Ending the window at the last clean boundary before
that sequence keeps the "no restart, death, self-heal" rule literally true and
still leaves 50 h 15 m — 2 h 15 m of margin over AC2's ≥ 48 h.

## 2. Method

The window is measured by the analyser from the archive only (no live counter,
no config read):

- **Population** — every `local_eviction_after_acceptance` line in the window,
  by reason and by session class (`audit-` prefix = audit, everything else =
  user), with `stall_cost` = Σ`elapsed_s` ÷ window hours.
- **Join** — each abort is joined to its session's **next dispatch**
  (`local_dispatch_outcome`, same `session`) and that retry's first byte
  (`dispatch_first_byte_ms` for local, `ttft_seconds` for remote, matched on
  `turn`). Terminal-outcome collapse, same-prompt tolerance and the
  window-bounded caveat are the documented
  [`prefill-deadline-residual-retry-join.md`](prefill-deadline-residual-retry-join.md)
  rules; this session added `route_split` (which provider served the retry) and
  `by_session_class` (the same aggregate for the user and audit populations) to
  that block.
- **No `--llama-log`.** The backend surfaces (`release_cancel_accounting`,
  `backend_prefill_accounting`) require a llama-server log covering exactly the
  window, and the archive holds fragments only (Nov 27 and Nov 29 partials,
  while llama-server ran continuously from Nov 22). The dataset therefore
  publishes `measured_available=False`, `basis=legacy_rate_estimate` for the
  abandoned-prefill windows and `seconds_basis=unavailable`. None of AC3/AC4
  reads those surfaces; the omitted block was measured in the V1 window and its
  numbers are not comparable across a llama-server log gap. Backend-free is the
  honest choice, not a silent degradation.

## 3. What the aborts cost (AC3)

### 3.1 Per abort reason — retried share, abort→first-byte, never completed, route

All classes (the dataset's `retry_join.by_reason`):

| Reason | Aborts | Retried | abort→first byte p50 | p95 | Never completed | Retry route (share of completed) |
|---|---:|---:|---:|---:|---:|---|
| `prefill_eta_exceeded` | 166 | 163 (98.2 %) | 22.021 s | 456.309 s | 3 (1.8 %) | local 107 (65.6 %), OpenCode 45 (27.6 %), MunitoAI 9 (5.5 %), deepseek 2 (1.2 %) |
| `prefill_stalled` | 11 | 11 (100 %) | 3 497.903 s | 12 439.642 s | 0 (0 %) | OpenCode 8 (72.7 %), local 2 (18.2 %), MunitoAI 1 (9.1 %) |
| `prefill_deadline` | 10 | 10 (100 %) | 2.334 s | 7 212.634 s | 3 (30 %) | OpenCode 4 (57.1 %), MunitoAI 2 (28.6 %), deepseek 1 (14.3 %) |
| `measured_cache_deficit` | 9 | 9 (100 %) | 10.534 s | 7 507.904 s | 1 (11.1 %) | OpenCode 6 (75 %), MunitoAI 2 (25 %) |
| **All reasons** | **196** | **193 (98.5 %)** | **21.343 s** | **4 564.925 s** | **7 (3.6 %)** | local 109 (57.7 %), OpenCode 63 (33.3 %), MunitoAI 14 (7.4 %), deepseek 3 (1.6 %) |

Read down the columns: **`prefill_stalled` is the expensive class.** Its 11
events (2.9 % of the population) wait a median **58 minutes** for the retry's
first byte and end **72.7 % remote**; `prefill_deadline` is the class that
actually loses requests (**30 %** never completed); `measured_cache_deficit` is
the cheap early detector (median **10.5 s**, never local — the retry is pushed
off the local route); `prefill_eta_exceeded` is the bulk and is mostly absorbed
(98.2 % retried, 65.6 % still local) at a median **22 s**.

### 3.2 The same four figures for the user population

The user cost is not the audit cost, so the dataset publishes the whole
aggregate for each class (`retry_join.by_session_class`):

| Class | Aborts | Retried | abort→first byte p50 | p95 | Never completed | Retry route (share of completed) | Same prompt |
|---|---:|---:|---:|---:|---:|---|---:|
| **user** | **140** | **137 (97.9 %)** | **26.485 s** | **4 886.007 s** | **3 (2.1 %)** | local 78 (56.9 %), OpenCode 47 (34.3 %), MunitoAI 9 (6.6 %), deepseek 3 (2.2 %) | 121 (88.3 %) |
| audit | 56 | 56 (100 %) | 15.855 s | 108.774 s | 4 (7.1 %) | local 31 (59.6 %), OpenCode 16 (30.8 %), MunitoAI 5 (9.6 %) | 53 (94.6 %) |

Audit sessions never lose their retry to the window (0 `none`) but are 3.3× more
likely to have no first byte at all inside it (7.1 % vs 2.1 %) — their retries
land later, which is also why their p95 is 45× smaller than the user p95: the
user tail is made of joins whose next dispatch is hours away.

User class, per reason (same classifier, derived from `retry_join.rows` — see
§ 7):

| Reason | Aborts | Retried | p50 | p95 | Never completed | Route of completed retries |
|---|---:|---:|---:|---:|---:|---|
| `prefill_eta_exceeded` | 116 | 113 (97.4 %) | 28.132 s | 664.032 s | 3 (2.6 %) | local 76, OpenCode 29, MunitoAI 6, deepseek 2 |
| `prefill_stalled` | 11 | 11 (100 %) | 3 497.903 s | 12 439.642 s | 0 (0 %) | OpenCode 8, local 2, MunitoAI 1 |
| `prefill_deadline` | 6 | 6 (100 %) | 2.300 s | 7 726.857 s | 0 (0 %) | OpenCode 4, MunitoAI 1, deepseek 1 |
| `measured_cache_deficit` | 7 | 7 (100 %) | 3.738 s | 7 634.058 s | 0 (0 %) | OpenCode 6, MunitoAI 1 |

**The seven never-completed aborts** are 3 `none` (no next dispatch observed)
and 4 `local_refused` (the next dispatch was refused and produced no first
byte inside the window) — the join cannot distinguish "abandoned" from
"answered after the window closed", so this is an **upper bound** (§ 6).

### 3.3 Stall cost, and the (b2) certification this window also yields

| Measure | Value |
|---|---|
| User stall | **9 405.0 s over 140 events = 187.133 s/h** (mean 67.179 s/abort; p50 27.85 s, p95 186.61 s) |
| Audit stall | 2 711.3 s over 56 events = 53.947 s/h |
| Total stall | 12 116.3 s = 241.1 s/h |
| Stall by reason (user) | `prefill_eta_exceeded` 6 208.9 s (123.5 s/h), `prefill_stalled` 2 037.0 s (40.5 s/h), `prefill_deadline` 1 155.1 s (23.0 s/h), `measured_cache_deficit` 4.0 s (0.1 s/h) |
| (b2) combined user events (`prefill_deadline` + `measured_cache_deficit`) | **13 / 50.258 h = 0.259/h** ≤ 0.5/h → **rate met** |
| (b2) occupancy guard on `prefill_deadline` | **10/10 = 100 %** (capacity 0 %, predicted-warmth 0 %) → **≥ 25 %, guard fails** ⇒ **(b2) NOT CERTIFIED** |
| Zero-progress lease expiries inside a same-session drain window | 164/196 (basis `legacy_rate_estimate`, no llama log) |
| Never-started releases (`task_id_not_started`) | 28/196 = 14.3 % |

The occupancy guard failing on a 10-event base is the same one-event-base
qualifier group 2 carried; it is reported, not argued away.

## 4. The ×3.81 translated into user terms (AC4)

The group-2 verdict priced **all-reasons user stall at 230.556 s/h** (×3.81 over
group 1's 60.572 s/h) but could not say what a second of stall *meant* to a
caller, because the join did not exist. This window's measured conversion
factors make that translation:

| Conversion factor (this window, user class) | Value | Source |
|---|---:|---|
| C1 — share of aborts re-dispatched | **0.9786** (137/140) | `retry_join.by_session_class.user.retried` |
| C2 — share that reached a first byte | **0.9786** (137/140) | `…completed` |
| C2′ — share never completed in-window | **0.0214** (3/140) — **upper bound** | `…never_completed` |
| C3 — extra time to first byte on the retry | **p50 26.485 s**, p95 4 886.007 s, mean 760.793 s | `…abort_to_first_byte_s` |
| C4 — route of the completed retries | **local 56.93 %**, remote 43.07 % | `…route_split` |
| C5 — mean stall per user abort | **67.179 s** | `stall_cost.total.by_session_class.user` |

**Estimate (labelled as such).** Applying C1–C5 to group 2's 230.556 s/h:

| Translated quantity | Value | How |
|---|---:|---|
| User-visible aborts per hour | **≈ 3.43/h** | 230.556 s/h ÷ 67.179 s/abort (C5) |
| …that were re-served | **≈ 3.36/h** | 3.43 × C1 |
| …that never came back | **≈ 0.073/h ≈ 1.8/day** | 3.43 × C2′ |
| Extra first-byte delay added to the re-served requests | **≈ +89 s/h at the median** (≈ +2 555 s/h at the mean, ≈ +16 407 s/h if every retry sat at p95) | 3.36 × C3 |
| Stall followed by a served retry | **225.6 s/h** | 230.556 × C1 |
| Stall on a request that never completed | **4.9 s/h** | 230.556 × C2′ |
| Re-serves still served locally | **≈ 1.91/h** | 3.36 × 56.93 % (C4) |
| Re-serves pushed remote | **≈ 1.45/h** | 3.36 × 43.07 % (C4) |

**In one sentence:** the group-2 ×3.81 (230.556 s/h) would have read as *"about
three and a half user requests an hour were aborted, nearly all of them still
got served — 57 % of them locally — but the caller waited a further typical
26 s and, for one in twenty, a further 1 h 20 m for the first byte, while roughly
two requests a day never came back at all."*

**Sensitivity.** The abort-count conversion uses this window's mean stall per
abort; group 2's own mean was 34.567 s, which would put the same 230.556 s/h at
**≈ 6.67 aborts/h**, **≈ 6.53 re-served/h**, **≈ 0.14 never/h (3.4/day)** and
**≈ +173 s/h** of median extra first-byte delay. The two readings bracket the
translation: **3.4–6.7 aborts/h**, **1.8–3.4 requests/day never answered**.

**Assumptions (explicit).**
1. The join did **not** run in group 2 — its committed dataset has no
   `retry_join` block and its build predates the emission. Group-2's retry
   behaviour is therefore *assumed* to match this window's mix. This is an
   estimate from a different (later) window, not a re-measurement of group 2.
2. C1–C4 are measured on a *different abort mix* (this window is 85 %
   `prefill_eta_exceeded`; group 2 was 96 % `no_progress_watchdog`, a class that
   no longer exists on the eviction line). Applying one window's mix to another
   window's cost is the estimate's main weakness; the class table in § 3.1 shows
   how much the per-reason figures differ.
3. The retry is assumed to be the *same prompt* (88.3 % of user retried aborts
   were `prompt_fp`-identical; a changed prompt would make the extra wait a new
   request rather than a repeated one).
4. Window-bounded join (§ 6): C2′ is an **upper bound**, so "1.8–3.4 per day
   never answered" is an upper bound too.
5. Audit sessions are excluded (not user-visible); 196 − 140 = 56 aborts.
6. Group 2's 230.556 s/h is itself Σ`elapsed_s`/h, not a wall-clock measurement
   of perceived latency; the translation inherits that definition.

## 5. Why the count fell but the cost did not

- **The aborts are absorbed, not eliminated.** 98.5 % of them are followed by a
  re-dispatch of the same session within the window; the user is rarely left
  with nothing. That is the join's good news, and it is invisible to a
  count-based gate.
- **The cost moved into the tail, not the body.** `prefill_stalled` — 11 events
  (5.6 % of events) — supplies 21.7 % of user stall and a 58-minute median wait
  to the retry's first byte. `prefill_eta_exceeded` (85 % of events) supplies
  66.0 % of stall at a 22 s median.
- **The local route is usually restored.** Nearly six retries in ten end local,
  so the abort costs time, not local capacity, for the majority — which is also
  why the local-share metrics used elsewhere read healthy while user stall is at
  187 s/h.
- **The 7 % that lose the request concentrate on `prefill_deadline`** (30 %
  never completed) — the class the (b2) criterion counts, and the class whose
  guard failed on occupancy.

## 6. Caveats inherited from the join

- **Window-bounded.** A retry after `2026-11-29 23:41:30` is reported as
  never-completed, not escaped — the "never" shares are upper bounds.
- **No correlation across a client restart.** The session id is half the join
  key; a client that restarts cannot be joined, and would appear as `none`.
- **`none` = no next dispatch observed**, not proven abandonment (3 of 196).
- **Long-gap joins inflate the tail.** The user p95 (4 886 s) and the maximum
  (14 915.41 s = 4 h 9 m) are sessions whose next dispatch of the same session
  came hours later; they are real user waits, but they are not "the retry
  latency" in a queueing sense.
- **Terminal-outcome collapse** attributes one turn's several outcome lines to
  its terminal outcome (`remote > local_accepted > local_refused`), so
  in-turn refusal counts are not per-attempt.
- **No backend accounting** in this window (`--llama-log` omitted, § 2).

## 7. Reproduce

```bash
# The dataset (AC5) — run from the repository root, writes the committed JSON.
python3 proxy/scripts/analyse_prefill_deadline_residual.py \
  --log-dir ~/proxy-usage-reports/residency-retention-2026-11-29/raw \
  --log-glob 'proxy.log*' \
  --start "2026-11-27 21:26:00" --end "2026-11-29 23:41:30" \
  --deadline-seconds 180 \
  --json --output docs/dev/prefill-deadline-residual-v2-retry-outcomes-48h.json

# The text summary quoted in § 3.3 (same command, no --json/--output).
python3 proxy/scripts/analyse_prefill_deadline_residual.py \
  --log-dir ~/proxy-usage-reports/residency-retention-2026-11-29/raw \
  --log-glob 'proxy.log*' \
  --start "2026-11-27 21:26:00" --end "2026-11-29 23:41:30" \
  --deadline-seconds 180
```

The only figure in this document **not** published by the analyser block is the
user-class per-reason table in § 3.2, which is `retry_join.rows` filtered with
the analyser's own classifier:

```bash
python3 - <<'EOF'
import json
d = json.load(open("docs/dev/prefill-deadline-residual-v2-retry-outcomes-48h.json"))
rows = [r for r in d["retry_join"]["rows"] if not r["session"].startswith("audit-")]
for reason in sorted({r["reason"] for r in rows}):
    rs = [r for r in rows if r["reason"] == reason]
    print(reason, len(rs), sum(r["retried"] for r in rs),
          sum(1 for r in rs if not r["completed"]))
EOF
```

Window-manifest re-derivation (AC2): per-segment first/last timestamp plus a
`zgrep`/`grep` count of `Starting LLama Proxy Server`, `Proxy restart
attribution`, `death_window`, `TTS server died`, `Starting llama-server` and
`Config reloaded` over the same 12 segments — commands and counts in § 1's
table.

## 8. Re-anchoring (AC6)

The window was closed by an **attributed** deploy restart, not voided by it:
`2026-11-29T23:41:37Z`, pid `4126901`, loaded build `e37e3da30`
(`reason=LP-0MVZ9TQX4000DPTS: residency retention deploy … — re-anchors
restart-free windows V2 … / V3 … / W4 …`). Per § 1 of
[`measurement-windows.md`](measurement-windows.md), a restart **after** a window
has closed does not void it, so:

| Item | Anchor / state recorded by this session |
|---|---|
| **This item (V2, ≥ 48 h)** | **No re-arm.** `startOn` stays `2026-11-29T21:26:00Z` (already elapsed); the window is closed and now measured. Measured span 50.258 h. |
| `measurement-windows.md` § 3.1a | V2 row updated: measured, with the report pointer and the measured span. |
| `measurement-windows.md` § 3.4 | New row: this window, its anchor, its loaded build and its outcome. |
| **V3 `LP-0MWM0CRPQ000E2LJ`** (7-day) | Re-armed by the 2026-11-30 session to the **live** anchor and verified today: `startOn = 2026-12-07T14:47:00Z`. |
| **`LP-0MVZ9U8E7007AXPL`** (residency-retention 24 h post-deploy) | Verified today: `startOn = 2026-12-01T14:47:00Z` (live anchor + 24 h). |
| **W4 `LP-0MWZDLRBH006XCPQ`** (≥ 24 h) | Closed restart-free on the same `2026-11-27T21:25:28Z` anchor at `2026-11-28T21:26:00Z`; **no re-arm** (measurable from the same archive, per § 3.1a). |

**The anchor this chain must now be read against is the live one, not the
window's closing restart.** Two further restarts followed the deploy
(`2026-11-30T10:24:24Z` burst → `10:31:20Z` manual, then
`2026-11-30T14:46:24Z` pid `230038`, loaded build `2373b5181`, llama-server
restarted so the warm KV cache was **not** preserved). The live anchor and its
calendar — window start `2026-11-30T14:47:00Z`, earliest 24 h close
`2026-12-01T14:47:00Z`, earliest 7-day close `2026-12-07T14:47:00Z` — are § 2 of
`measurement-windows.md`, already refreshed by the 2026-11-30 session; this
session re-verified the two downstream `startOn` values above against `wl`.

## 9. Verdict

- **AC1** — one restart, attributed, carrying `c9c3a2f49`; the emission is
  present in 84 451 lines of the window. **Met.**
- **AC2** — 50.258 h restart-free with zero in-window restart, death, self-heal
  or config reload; ≥ 99.98 % coverage; 48 h closed at `2026-11-29T21:26:00Z`
  and the run continued another 2 h 15 m. **Met.**
- **AC3** — per-reason retried share, abort→first-byte p50/p95, never-completed
  share and retry route split are in the dataset (`retry_join.by_reason`) and
  § 3, with the user/audit split beside them. **Met.**
- **AC4** — the ×3.81 is translated with this window's factors, labelled an
  estimate with its assumptions and a sensitivity bracket. **Met.**
- **AC5** — dataset + this report under `docs/dev/prefill-deadline-residual-*`,
  analyser command quoted verbatim. **Met.**
- **AC6** — the item and the downstream windows are recorded against the live
  anchor; V2 itself is closed and not re-armed. **Met.**

**Finding for the gate owners (not a re-measure):** the count-based (b2)
criterion is met on rate and fails on the occupancy guard for the second window
running, while the all-reasons user stall is 187.133 s/h — 31× the 6.06 s/h
stall gate. The join does not change that verdict; it explains the shape of the
cost the gate cannot see: **absorbed aborts, expensive restarts, and a 58-minute
median for the `prefill_stalled` class.** The verdict itself remains owned by
LP-0MWM0CTPX002K0Z3.

## 10. Occupancy attribution basis re-read — pointer (2026-12-17)

This report's published occupancy figures above use the contract count basis
(`local_in_flight_requests >= 2`) and are **not rewritten**. The session-scoped
both-ways re-read of this same window (`session_intervals` basis) is recorded
in [prefill-deadline-residual.md § 10](prefill-deadline-residual.md#10-occupancy-attribution-basis-and-the-v2-both-ways-re-read-lp-0mx5cboe6007sfa0)
(LP-0MX5CBOE6007SFA0): 10/10 occupancy on the count basis becomes **3/10
occupancy / 6 capacity / 1 predicted-warmth**, with every changed event named
and the analyser command quoted verbatim there.
