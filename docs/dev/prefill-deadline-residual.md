# Prefill-deadline residual: post-fix window measurement and cause attribution

**Work item:** LP-0MVRMOT0N005136O (child of the AC3 tracking item
LP-0MVO8H7VQ003B12I; consumed by the closure verdict item
LP-0MVRMOV8K0007NFO).
**Measurement tool:** `proxy/scripts/analyse_prefill_deadline_residual.py`.
**Datasets:** `prefill-deadline-residual-2026-10-29.json` (the measured
window), `prefill-deadline-residual-baseline-2026-10-25.json` (the 22-event
baseline), `prefill-deadline-residual-fixwindow-2026-10-26.json` (the 114-event
fix-item window).

This is an **evidence** document. It records a measured window, the provenance
of every number, and the per-event cause attribution the AC3 closure verdict
needs. It changes no admission decision: the analyser only reads logs.

## 1. Window and deploy evidence (AC1)

| Item | Value |
|---|---|
| Measured window | `2026-10-29 14:08:10` → `2026-10-30 14:08:10` UTC (24.0 h) |
| Post-F4 restart (Option D live) | `2026-10-29 00:10:19` (log-rotation restart; first `prefill_progress_measured` line ever recorded is `2026-10-29 00:10:30`) |
| Scheduler epic | `8b7ab7a2` — LP-0MVOFVCA2008DQVE occupancy-aware admission, committed `2026-10-25T23:44:00Z`, in `HEAD` throughout |
| Option D (measured `prompt_progress` capture + early abort) | `1908f431` — LP-0MVR7IN0O000DPXN, committed `2026-10-28T05:49:43Z`, live from the `2026-10-29 00:10:19` restart |
| Retry-amplifier fix | `1911e2ec` — LP-0MVQITN6P008DPLB, committed `2026-10-27T10:09:42Z` |

The window start is deliberately 75 s before the `14:09:25` restart so the
window is **exactly 24 h** and byte-comparable with the ≥24 h post-deploy
measurement already published for the same window family
(LP-0MVS03KCV005BTGE, which measured `2026-10-29T14:08:10Z →
2026-10-30T14:08:10Z`).

### Re-base events inside the window (recorded, not discarded)

| Restart | Dev tip running afterwards |
|---|---|
| `2026-10-29 14:09:25` (75 s in) | `5026ec24` — LP-0MVT2KVVS002YZT8, additive cooldown-skip metrics |
| `2026-10-30 10:35:09` (20.4 h in) | `5d295fd0` — `dev` tip at that instant |

Admission-affecting commits that landed **inside** the window and only took
effect at the `10:35:09` restart: `0e270c1f` (LP-0MVT2PY3J00077W6,
`measured_last_dispatch` admission rung), `d463a35a` (LP-0MVT2QFAP0082BKR,
measurement invalidation on eviction/slot release/model switch), `793eceea`
(LP-0MVT2KWF0000QTSM, narrowed cooldown).

Because every figure below is derived from the **on-disk log stream** — no
in-process counter is consumed — a restart does not invalidate the window; it
segments it. Both segments are reported, so the re-base is visible rather than
averaged away:

| Segment | Hours | `prefill_deadline` | user | user/h | `measured_cache_deficit` | attribution (occ/cap/warmth) |
|---|---|---|---|---|---|---|
| `14:09:25 → 10:35:09` | 20.43 | 49 | 36 | 1.76 | 210 | 9 / 6 / 34 |
| `10:35:09 → 14:08:10` | 3.55 | 11 | 11 | 3.10 | 38 | 0 / 2 / 9 |

Config live in the window (`proxy/config.yaml`, `server:` section):
`local_prefill_deadline_seconds=120`, `local_cold_prefill_budget_tokens=25000`,
`local_measured_cache_abort_enabled=True`,
`local_measured_cache_abort_bound_tokens=2000`,
`local_measured_cache_abort_min_deficit_ratio=0.25`, slot pool = 2. No
slot-count change and no config reload occurred inside the window.

## 2. Reproduction

```bash
python3 proxy/scripts/analyse_prefill_deadline_residual.py \
  --start "2026-10-29 14:08:10" --end "2026-10-30 14:08:10" \
  --json --output /tmp/ac3-new.json

# the two comparison windows, same command and same classifier
python3 proxy/scripts/analyse_prefill_deadline_residual.py \
  --start "2026-10-25 11:46:50" --end "2026-10-25 19:11:00" \
  --json --output /tmp/ac3-baseline.json
python3 proxy/scripts/analyse_prefill_deadline_residual.py \
  --start "2026-10-26 09:06:07" --end "2026-10-27 09:06:07" \
  --json --output /tmp/ac3-fixwindow.json

# optional backend accounting cross-check: the llama-server day file that
# covers exactly 2026-10-29 00:00 → 2026-10-30 00:00
python3 proxy/scripts/analyse_prefill_deadline_residual.py \
  --start "2026-10-29 00:00:00" --end "2026-10-30 00:00:00" \
  --llama-log /var/log/llama-proxy/llama-server.log-2026-10-30 --json

# per-local-turn answered vs unanswered + remote-exit duration (Markdown)
python3 proxy/scripts/analyse_prefill_deadline_residual.py \
  --start "2026-12-16 00:00:00" --end "2026-12-16 06:00:00" --markdown
```

Source files are read from `/var/log/llama-proxy/proxy.log*` (`.gz` handled
transparently); identical lines are de-duplicated because rotation keeps a
pre-restart copy of the same file. The 24 h window read 52 files / 353 286
in-window lines and dropped 318 duplicate lines.

**Cross-validation of the tool.** Run over the two documented windows it
reproduces their published figures exactly: the 22-event/7.4 h baseline
(12 user / 10 audit, `eta_prefill_s` max 201.5, `elapsed_s` max 133.8) and the
114-event fix window (`estimated_tokens` p10/p50/p90 = 2 478 / 35 008 / 66 958
and `new_tokens` p10/p50/p90 = 150 / 2 384 / 14 302, matching
LP-0MVQIT9QY007QU27's recorded table).

## 3. Eviction counts and the Option D conversion (AC5)

| reason | baseline 7.4 h | fix window 24 h | measured window 24 h |
|---|---|---|---|
| `prefill_deadline` | 22 | 114 | **60** |
| `measured_cache_deficit` | — (not deployed) | — (not deployed) | **248** |
| `no_progress_watchdog` | — | — | 60 |
| `lease_evicted` | 0 | 4 | 7 |
| `idle_timeout` | 0 | 2 | 0 |
| `slot_assignment_freed` | 94 (instrumentation false positive, fixed by `fc3c6e2e`) | 0 | 0 |

Counting is eviction-scoped: the same `reason=` string also appears on the
`measured_cache_abort` line of one event, so a raw `grep -o 'reason=' | wc -l`
over-counts. `count_evictions_by_reason()` in the analyser is the eviction-scoped
form, and a test pins it.

**The conversion is real and must not be read as the residual disappearing.**
248 dispatches in the window were released early by Option D instead of being
dragged to the 120 s deadline. The fall in `prefill_deadline` from 114 to 60 is
therefore *partly* a reason conversion, not a pure reduction.

## 4. User-traffic vs audit split (AC2, AC3)

Classifier: the parent AC4 one — a session id beginning `audit-` is agent audit
traffic, every other session is user traffic
(`reporting.AUDIT_SESSION_PREFIX`, mirrored as
`AUDIT_SESSION_PREFIX` in the analyser and pinned by a test).

| Metric | baseline 7.4 h | fix window 24 h | measured window 24 h |
|---|---|---|---|
| `prefill_deadline` total | 22 | 114 | 60 |
| user / audit | **12 / 10** | 83 / 31 | **47 / 13** |
| user per hour | **1.62** | 3.46 | **1.96** |
| audit per hour | 1.35 | 1.29 | 0.54 |
| distinct sessions | 12 | 60 | 22 |

Reading:

- the 22-event baseline's published split (12 user / 10 audit) reproduces
  exactly, so the two reports are comparable (AC2);
- the user-traffic rate fell from 3.46/h (fix window) to **1.96/h**, i.e. −43 %
  — but it is **not zero**, and it is *above* the 1.62/h pre-Option-D baseline;
- the residual therefore survives the scheduler epic **and** Option D, in the
  same shape: the `progress=0` signature is present in **60 of 60** events
  (717 `lease_extended_during_prefill` lines with `progress=None` and 70
  `prefill_wait_exceeds_threshold … progress=0` lines for the 60 victims,
  i.e. at least one per event), exactly as in the baseline (22 of 22).

### Classifier caveat for the verdict item

Under the parent AC4 classifier, "user traffic" means **every non-`audit-`
session**, which on this host is agent traffic: the 47 non-audit events come
from 20 `herdr-*` worker sessions and 27 `pi` session ids (`01a1…`); there is no
human-facing traffic in the window. AC3(a)'s "zero user-traffic evictions"
therefore reads, in practice, as "zero agent-session evictions". A producer
re-scope (path (b)) should say which of the three session families it intends
to gate on — the 22-event baseline's own prose treated a `drive` session as
audit while the classifier in the code does not.

## 5. Distributions (AC3)

`prefill_deadline` events only; percentiles use linear interpolation over the
in-window samples.

| Column | baseline 7.4 h (n=22) p10 / p50 / p90 | fix window (n=114) | measured window (n=60) |
|---|---|---|---|
| `estimated_tokens` (prompt) | 3 589 / 23 152 / 59 923 | 2 478 / 35 008 / 66 958 | **20 111 / 78 213 / 113 555** |
| `new_tokens` (priced compute) | 3 587 / 5 574 / 14 658 | 150 / 2 384 / 14 302 | **254 / 2 348 / 16 521** |
| `eta_prefill_s` | 7.6 / 51.2 / 190.5 | 4.8 / 34.2 / 91.7 | 9.5 / 46.4 / 76.1 |
| `elapsed_s` | 120.1 / 120.1 / 121.0 | 120.1 / 120.1 / 133.8 | 120.0 / 120.2 / 124.6 |
| priced `cached_ratio` (`1 − new/est`) | 0.0 / 0.166 / 0.928 | 0.0 / 0.892 / 0.998 | **0.0 / 0.946 / 0.996** |

The window is now dominated by **large warm-priced prompts**: the median event
is a 78 k-token prompt admission priced at 2 348 new tokens (96.9 % of the
prompt declared cached) and cancelled at the 120 s deadline having produced no
first byte. That is the same class the fix item identified as "fake-warm", but
larger (p50 prompt +123 % vs the fix window) and with an even more optimistic
price (p50 priced cached ratio 0.946 vs 0.892).

## 6. Cause attribution per event (AC4)

Rules are deterministic, ordered, and recorded in the report payload
(`attribution.rules`); every event carries the evidence its verdict consumed.

1. **occupancy** — another tenant occupied the slot pool inside the dispatch
   window: a `lease_extended_during_prefill` from a *different* session, or a
   different session's `provider=local` stream finishing inside the window, or a
   status poll reporting `local_in_flight_requests >= 2`.

   > **Basis note (LP-0MX5CBOE6007SFA0, 2026-12-17).** The rule above is the
   > original global-count rule under which §§ 6–9 were published; those
   > figures are recorded history and are not rewritten. The current rule
   > attributes occupancy from session-scoped evidence first and demotes the
   > global count to a named legacy fallback — see § 10 for the bases,
   > precedence and the V2 both-ways re-read.
2. **predicted-warmth** — no other tenant, and admission priced ≤ 10 % of the
   prompt as new compute (a warmth *prediction*), while the evidence contradicts
   that price: the backend reported **no** prefill progress at all inside the
   window, or the same prompt cluster measured a re-prefill ≥ 4× the priced
   compute.
3. **capacity** — no other tenant and an honest cold price (> 10 %): the GPU
   could not deliver the priced prefill inside the deadline.

| window | occupancy | capacity | predicted-warmth | capture available |
|---|---|---|---|---|
| baseline 7.4 h | 6 | 13 | 3 | no (pre-F4) |
| fix window 24 h | 17 | 49 | 48 | no (pre-F4) |
| **measured window 24 h** | **9** | **8** | **43** | **yes** |

Measured window by session class: user 7 occupancy / 5 capacity / 35
predicted-warmth; audit 2 / 3 / 8.

**The occupancy share is the direct test of this item's original hypothesis:
9 of 60 (15 %).** Zero events had another session's *lease* extended inside
their window; all 9 qualified through `local_in_flight_requests` reaching 2 and
4 of those also had another session's local stream finishing inside the window.
Second-slot head-of-line blocking is therefore a minority cause, not the
residual's shape — consistent with LP-0MVQIT9QY007QU27's earlier finding for
the 2026-10-26 window.

**Predicted warmth is the dominant class (43 of 60, 72 %)** — and it is
*measured*, not inferred, for the first time: 0 of 60 events produced a single
`prefill_progress_measured` line inside their own dispatch window, so the
backend never reported a first `prompt_progress` event, and the warmth the
admission priced was never realised. Where a retry of the same prompt had
measured, the priced compute was wrong by two orders of magnitude (e.g. priced
173 → measured 35 267).

### Contributing mechanism: the abandoned-prefill backlog

> **Superseded model, retained.** The figures in the first half of this
> section were computed with the **legacy** estimator, under which an
> abandoned window lasts `tokens / 43.1 tok/s`. Per-release measurement
> ([abandoned-prefill-release-cancel.md](abandoned-prefill-release-cancel.md),
> child `LP-0MVW8S7QY002S7DV` of `LP-0MVVEQW5Y00962T2`) shows the backend
> stops the abandoned prefill in p90 **6.6 s**, so the legacy basis overstates
> the backlog by two to three orders of magnitude. Both bases are stated
> below; neither replaces the other.

**Legacy basis (as originally measured).** 58 of the 60 events' dispatches
started inside an abandoned-prefill window: an earlier dispatch from the same
burst had been released (49 of the 58 by `measured_cache_deficit`, 9 by
`prefill_deadline`) and, on this estimator, the backend was still evaluating
its prompt, so the retry was queued behind it and reported no progress for its
whole lease. The evidence is the release ledger joined on
`measured_new_tokens / 43.1 tok/s` (F5's replay rate); the median remaining
backlog at the retry's start is **667 s** (min 8.5 s, max 1 932 s).

The same window at the backend, exactly-aligned calendar day
`2026-10-29 00:00 → 2026-10-30 00:00`:

| Backend vs proxy (legacy basis) | Count |
|---|---|
| `llama-server` completed prompt evaluations (`prompt eval time` lines) | 1 092 |
| local streams the proxy actually consumed (`Stream finished … provider=local`) | 807 |
| post-acceptance releases the proxy made in the same day | 389 |
| **prefills computed and thrown away** | **285 (26 %)** |

**Measured basis (correction).** Re-measured per release over a day-aligned
48 h window (`2026-10-29 00:00 → 2026-10-31 00:00`):

| Metric | Legacy basis | Measured basis |
|---|---|---|
| `prefill_deadline` events starting inside an abandoned-prefill window | **58 / 60 (96.7 %)** | **2 / 60 (3.3 %)** over 24 h; **1 / 105 (1.0 %)** over 48 h |
| Backend completions not consumed by a proxy stream | 285 / 1 092 = 26 % (single day) | **215 / 1 833 = 11.7 %** (48 h); a further 277 of 2 581 launches (10.7 %) are not attributable to any proxy dispatch |
| Waste per release | the whole remaining prompt at 43.1 tok/s (667 s median backlog) | **≤ 1 ubatch** — p90 cancel→stop **6.6 s**, ≤ 1 746 tokens evaluated after the cancel |

So the early abort detours the *client* in under a second **and** the abandoned
prefill is cancelled within one `ubatch` of the release; what it costs is that
bounded tail plus the prefix the retry re-prefills. The residual starvation
shape is real but rare — 2 of 375 releases over 24 h — not systematic.
The mechanism's verdicts (H1 refuted, H2 confirmed, H3 partly confirmed, H4
refuted, H5 supported) and the chosen fix are recorded in
[abandoned-prefill-release-cancel.md](abandoned-prefill-release-cancel.md).
Related items these measured statements depend on: the upstream cancel
(`LP-0MVRMI5HK00558TB`, `LP-0MVT2KSN3007QYFK`), the Option D early release
(`LP-0MVR7IN0O000DPXN`), the draining-slot annotation (`LP-0MVUTYHG7001S6BM`)
and the per-path identity/stream plumbing that made the Option D path
attributable (`LP-0MVUVHAQP001IRKK`).
The original observation was filed as
`discovered-from:LP-0MVRMOT0N005136O` because cancelling or queuing against
abandoned backend work is an admission/dispatch change, which that evidence
item explicitly out-scoped.

## 7. What the AC3 verdict can conclude (AC6)

Path **(a)** — "the scheduler epic lands and a post-landing window shows **zero
user-traffic** `prefill_deadline` evictions":

- **not met.** 47 user-class evictions / 24 h (1.96/h) in a window where the
  scheduler epic, the budget/deadline work and Option D are all live.
- The occupancy-only residue that (a) was written for is 9 events (0.38/h of
  all traffic classes); the remaining 51 are predicted-warmth (43) and capacity
  (8), i.e. a different failure mode than the one the epic targeted.

Path **(b)** — producer re-scopes parent AC4 with an agreed threshold. The
evidence supporting a re-scope:

1. The residual is no longer occupancy-shaped: 15 % occupancy, 72 %
   predicted-warmth, 13 % capacity.
2. There is a measurable, restart-stable rate to gate on: 1.96 user-class/h
   over 24 h (1.76/h and 3.10/h in the two restart segments), against 1.62/h
   pre-fix and 3.46/h at the fix item's window.
3. The dominant class is *already* being converted (248 early releases), so a
   bare `prefill_deadline` threshold can be gamed by the conversion — any
   re-scoped criterion must count both reasons together (AC5).
4. The abandoned-prefill backlog — **285 thrown-away prefills/day on the
   legacy 26 % basis; 215 / 1 833 (11.7 %) of backend completions over a
   day-aligned 48 h window on the measured basis** — is the mechanism that
   turns an early release into the *next* event. Per-release measurement puts
   the overlap at **2 / 60 (3.3 %)** rather than 58 / 60 once the observed
   cancel→stop (p90 6.6 s) replaces the `tokens / 43.1` estimate (see
   [abandoned-prefill-release-cancel.md](abandoned-prefill-release-cancel.md)),
   so a fix owned by the dispatch path can move this residual only at the
   margin — it is neither a GPU-capacity floor nor the dominant term.

## 8. Limitations

- `llama-server.log` carries no wall-clock timestamp, so per-event attribution
  is proxy-log-only; the backend accounting cross-check is window-level and
  valid only for the exactly-aligned day file.
- The abandoned-prefill window has two bases. The **legacy** basis is an
  *estimate* (`tokens ÷ 43.1 tok/s`), not an observation of the backend's
  queue. The **measured** basis (`basis="measured_stop"`) uses the observed
  `cancel → stop processing` latency and the tokens actually evaluated after
  the cancel, joined per release; the overlap share is reported on both. On
  the analysed corpus the measured basis yields 2 / 60 (24 h) and 1 / 105
  (48 h) against the legacy 58 / 60 and 99 / 105 — see
  [abandoned-prefill-release-cancel.md](abandoned-prefill-release-cancel.md).
  The window is recorded as an evidence column, never as a verdict class.
- In the two comparison windows no `prefill_progress_measured` line exists (the
  capture shipped with F4), so their `predicted-warmth` share rests on the
  admission price plus the `progress=0` signature, not on measured deficits.
  The report says so explicitly (`attribution.capture_available` /
  `capture_caveat`) rather than implying a measurement that was never taken.
- `slot_id` is `unknown` on every post-F4 eviction line, so slot-level
  occupancy (which of the two slots was occupied) cannot be attributed; pool
  level (`local_in_flight_requests`, other-session leases) is used instead.

## 9. Post-change window (same baseline, re-measured after the abandoned-drain fix)

The window above is the **pre-change** baseline. It has now been re-measured
against a restart-free post-change window on a build containing the
abandoned-drain starvation fix (`9f3b9c06`, `eac04d96`):

[prefill-deadline-residual-postchange.md](prefill-deadline-residual-postchange.md)
(`2026-11-06 14:15:56` → `2026-11-07 14:15:56` and the whole 44.73 h
restart-free span; datasets `prefill-deadline-residual-postchange-*-2026-11-06.json`).

Headline, stated here only as a pointer so that the two windows are never
confused: user-class `prefill_deadline` + `measured_cache_deficit` falls from
**5.875/h** to **2.500/h** (24 h) / **1.833/h** (44.73 h) — still 3.7–5× the
agreed ≤ 0.5/h gate — the measured-basis abandoned-window share falls from
**3.3 %** to **2.8 % / 1.5 %**, and the pre-change figures in this document
remain the pre-change column, unchanged and still visible. One confounder
travels with the comparison: `local_prefill_deadline_seconds` moved 120 → 180
on 2026-11-04 (`31c842157`), so `elapsed_s` is not comparable across the change.

## 10. Occupancy attribution basis and the V2 both-ways re-read (LP-0MX5CBOE6007SFA0)

Measurement-only change (no proxy behaviour, no restart, no `(b2)` threshold or
window definition moved). The analyser now attributes occupancy from
session-scoped evidence first and publishes which basis produced every verdict.

### 10.1 Bases and precedence

The basis is chosen per event, in this order:

1. **`session_intervals`** — the window carries `Stream started: provider=local`
   lines. Each session's local stream interval is reconstructed from its
   `Stream started: provider=local` line to the matching `Stream finished …
   provider=local` line (joined by `turn`, else FIFO per session); a start with
   no finish inside the window stays open to the eviction. `tenant_present` is
   true only from session-scoped evidence: a **different** session's interval
   overlapping `[dispatch_start, eviction_ts]`, a different session's
   `lease_extended_during_prefill`, or a different session's `provider=local`
   stream finishing in that window. The global in-flight count and
   `local_owner_session_id` are published as corroboration but cannot set
   `tenant_present` — so the evicted session's own draining prefill no longer
   reads as a neighbour.
2. **`in_flight_count`** — legacy fallback for a window captured before the
   stream-start grammar existed (no `Stream started: provider=local` lines). The
   two session-scoped signals above still apply, plus
   `max(local_in_flight_requests, measured_in_flight_requests) >= 2` or a
   different session's `local_owner_session_id`. The report publishes the
   caveat that this count cannot separate a neighbour from the victim's own
   drain.
3. **`no_polls`** — a legacy window where the event's dispatch window has no
   status poll at all.
4. **`mixed`** — the aggregate value when a window's events used more than one
   basis.

Published fields: every event row carries `occupancy_basis` and evidence
`other_session_stream_overlaps`, `other_session_leases`,
`other_session_local_completions`, `status_poll_owner_sessions`,
`other_session_owner_ids`, `in_flight_requests_max`, `available_slots_min`;
the aggregate `attribution.occupancy_basis` is
`{basis, counts: {session_intervals, in_flight_count, no_polls},
stream_start_lines, caveat}`. A legacy window renders `in_flight_count` (or
`no_polls`) with the caveat so old datasets stay comparable; no existing block
of a dataset is rewritten.

### 10.2 V2 both-ways re-read

Reproduced from the archived V2 logs with the analyser command (verbatim):

```bash
python3 proxy/scripts/analyse_prefill_deadline_residual.py \
  --log-dir ~/proxy-usage-reports/residency-retention-2026-11-29/raw \
  --log-glob 'proxy.log*' \
  --start "2026-11-27 21:26:00" --end "2026-11-29 23:41:30" \
  --deadline-seconds 180 \
  --json --output /tmp/v2-occupancy-session-basis.json
```

Both readings side by side (same 10 `prefill_deadline` events, same window):

| Basis | occupancy | capacity | predicted-warmth | occupancy share |
|---|---:|---:|---:|---:|
| contract count basis (`in_flight_count`, published V2) | **10** | 0 | 0 | **100 %** |
| session basis (`session_intervals`, re-read 2026-12-17) | **3** | **6** | **1** | **30 %** |

By session class on the session basis: user 2 occupancy / 3 capacity / 1
predicted-warmth; audit 1 occupancy / 3 capacity.

Per event (each changed class and why):

| ts (UTC) | session class | count → session | session-scoped evidence in the event window |
|---|---|---|---|
| 2026-11-27 22:01:22 | user | occupancy → **predicted-warmth** | no overlap/lease/completion; priced new ratio 0.09998 ≤ 0.10 and no backend progress observed |
| 2026-11-28 01:05:55 | audit | occupancy → **capacity** | no overlap/lease/completion; priced ratio 1.0 |
| 2026-11-28 07:24:32 | user | occupancy → **capacity** | no overlap/lease/completion; priced ratio 1.0 |
| 2026-11-28 09:40:48 | audit | occupancy → **capacity** | no overlap/lease/completion; priced ratio 1.0 |
| 2026-11-28 13:05:30 | user | occupancy → occupancy (unchanged) | overlapping stream `01a2223e-ac64-7559-8109-e33fad163df5` + lease + completion (owner id agrees) |
| 2026-11-28 18:23:31 | user | occupancy → occupancy (unchanged class, **new evidence**) | overlapping stream `audit-RISE-0MWR0QDZU0034ZSI-parent-57f57ccb` (owner id agrees); priced ratio 0.385 would have been capacity without it |
| 2026-11-29 06:05:38 | audit | occupancy → **capacity** | no overlap/lease/completion; priced ratio 1.0 |
| 2026-11-29 11:10:54 | audit | occupancy → occupancy (unchanged) | overlapping stream `herdr-1795949991-3743214-29750` + lease + completion (owner id agrees) |
| 2026-11-29 18:20:26 | user | occupancy → **capacity** | no overlap/lease/completion; priced ratio 0.441 |
| 2026-11-29 23:34:38 | user | occupancy → **capacity** | no overlap/lease/completion; priced ratio 0.376 |

**Reading.** Seven of the ten events change class; all seven fired on the
global count alone (`local_in_flight_requests = 2`, `available_slots_min = 0`)
and had no other session's stream overlap, lease extension or local completion
in their dispatch window. Three retain occupancy on session-scoped evidence:
the original independent pair (`13:05:30` and `11:10:54`, lease + completion)
and one event (`18:23:31`) whose overlapping neighbour stream is newly named.
The historical 100 % occupancy share was therefore **seven-tenths self-drain /
saturation artefact, three-tenths real contention (30 %)**. The session basis
still exceeds the 25 % value (3/10, one event = 10 pp on this base), so whether
the gate binds to this basis — and what threshold it uses — remains a producer
decision; no threshold moved here.

**Byte-identity check.** Re-running the pre-change analyser at the dev tip
(`4de1c6eb5`) and the changed analyser over the same V2 inputs leaves every
non-attribution block identical (`window`, `source`, `evictions`,
`reason_split`, `release_context_split`, `retry_join`, `stall_cost`,
`distributions`, `abandoned_prefill_windows`, `seconds_basis`, `local_turn_outcomes`,
`abandoned_drain`), the 10-event population unchanged, and every per-event field
identical except `attribution`, the new `occupancy_basis` and the new evidence
fields listed in § 10.1.

## 11. Residual gate redesign and per-reason phase cross-tab (LP-0MWM0CSDL008RB1E)

The `(b2)` counted-pair certification criterion is retired (it was satisfied by
relabelling in group 2) and replaced by the all-pre-first-byte-reasons gate at
`proxy/scripts/prefill_residual_gate.py`; the criterion, thresholds and owning
levers, published baselines with reproduction commands, the occupancy-basis
consumption of LP-0MX5CBOE6007SFA0 and the comparability caveats are recorded
in [prefill-residual-gate.md](prefill-residual-gate.md).

Additive analyser surface: `release_context_split.by_reason[reason]` now
also carries `by_task_started.{yes,no,unknown}`, each with the existing
release-context aggregate plus `user_stall_seconds`,
`user_stall_seconds_per_hour`, `audit_stall_seconds` and `user_p95`. This lets
the gate split every reason into *before-start* (`task_started=no`) and
*mid-prefill* (`task_started=yes`) without re-parsing raw logs; no pre-existing
key is rewritten and no proxy behaviour, log field, threshold or restart is
consumed.


