# Prefill-deadline recovery — live verification (2026-10-23)

Live, post-deploy verification of the fix chain for
[LP-0MVKN9IRP003XJH6](../worklog) (wedged prefill lease loop holding the local
dispatch gate ~4 h on 2026-10-23 02:00-06:00). The measurement item is
**LP-0MVKUKGER000TW2W** (child C7).

The verification answers one operational question: after a local dispatch is
cancelled by the prefill deadline (or stalls with no observable progress), does
the local gate recover in minutes and does local serving resume — instead of
re-dispatching the same giant prompt for hours?

> **Concurrent 24 h windows are coordinated in
> [`measurement-windows.md`](measurement-windows.md).** That file is the shared
> restart-free calendar: the open measurement items, the current proxy anchor,
> the batching convention (deploy before a window opens, never inside one) and
> the manual-restart investigation convention. Use it together with the
> deployed-anchor rule below (*a pushed commit is not a deployed fix*).

> **Later measurements live in their own sections.** The 2026-10-30
> post-deadline **re-dispatch** fix (LP-0MVSAMN14001DMTY) is verified by
> **LP-0MVSAMS5O006OAIS** — see
> [Post-deadline re-dispatch fix — deployment anchor, evidence and the 24 h post-deploy measurement](#post-deadline-re-dispatch-fix-lp-0mvsamn14001dmty--deployment-anchor-evidence-and-the-24-h-post-deploy-measurement-lp-0mvsams5o006oais).
> That section also explains why a *pushed* commit is not a *deployed* fix and
> how the measurement anchors on the proxy restart, not on the push. The
> deployment restart happened at **2026-10-30 23:10:47** and the resulting
> window (**2026-10-30 23:10:47 → 2026-10-31 23:10:47**, a full 24 h) was
> measured on 2026-10-31: **every AC1 gate field is met**
> ([artefact](prefill-recovery-verification-post-deadline-24h-2026-10-31.json),
> LP-0MVVJYJQ9001I8QK).

## Deployment under test

| Item | Value |
|---|---|
| Code | `dev` @ `a4d2b233` (C5 lease/accounting) and earlier C1-C4, `a6…` config |
| Proxy restart | 2026-10-23 **20:08:53** (PID 1903525, detached) — the running process before this (00:29) predated every fix commit |
| Restart command | `cd proxy && bash scripts/start-proxy.sh --restart` |
| Config defaults | `local_prefill_deadline_seconds: 90`, `local_prefill_thrash_cooldown_seconds: 600`, `local_admission_guard_eta_percentile: 75` |
| Post-fix window measured | 20:08:53 → 21:03:06 (54 min) plus later spot checks |

## Result summary

| AC | Claim | Result |
|---|---|---|
| AC1 | post-fix: no wedge (an owner holding the gate with no first byte starves everyone) | **MET (restated 2026-10-25)** — 0 wedge denials over the completed 24 h window, longest unproductive hold 164 s < the 300 s bound; the same code reports 567 / 55 wedge denials on the pre-fix and incident windows (controls below). The report diagnostics still show 14 thrash hours and 93 `local_lease_active` fallbacks — admission-side, tracked by LP-0MVN1IQTF0037WTG |
| AC2 | a deliberately stalled prefill releases the gate in <=5 min | **MET — 0 s (streaming/deadline path) and 189 s (non-streaming/watchdog path)**; confirmed at scale in the 24 h window: 525/525 deadline releases at 0.0 s, none unreleased |
| AC3 | local serving resumes after recovery | **MET** — local stream served at 22:04:25 (first byte 2.85 s, tokens delivered); 90 local streams completed inside the 24 h window, but the last one was 21:18:13 — the final ~2 h 46 m served nothing (see the 24 h section) |
| AC4 | evidence + regressions filed | this document + comment; bounded-regression items filed (see below) |

## AC2 — gate release after a deliberately stalled prefill

### Streaming dispatch (primary deadline path)

A 45k-token novel prompt (`X-Session-ID: prefill-recovery-1792785079`,
`X-Local-Preference: local-only`, `stream: true`) was admitted, because the
admission guard is inert until a (model, bucket) window holds
`local_admission_guard_min_samples` observations after the restart
(`reason: insufficient_samples` from `/llama/local/reserve`, fail-open by
design). The prefill exceeded the 90 s deadline:

```text
2026-10-23 20:51:19,xxx - INFO - [local] POST http://127.0.0.1:8000/v1/chat/completions ... session_id=prefill-recovery-1792785079 ... slot=0
2026-10-23 20:52:58,342 - WARNING - prefill_deadline_exceeded session=prefill-recovery-1792785079 deadline=90s → cancelling local dispatch and detouring to the next provider
2026-10-23 20:52:58,342 - INFO  - prefill_thrash_cooldown_started session=prefill-recovery-1792785079 cooldown_s=600
2026-10-23 20:52:58,342 - INFO  - lease_released session=prefill-recovery-1792785079 reason=prefill_deadline endpoint=default
```

- **Deadline → lease release: 0 s** (identical timestamps) — before the fix the
  deadline cancellation left the record and marker behind and the same session
  re-dispatched for ~4 h.
- Client received the retryable `503` at **+99.1 s** (deadline + detour).
- `/llama/local/status` reported the gate free (`local_prefills_in_flight=0`,
  `available_slots>0`) at **+142.9 s**.
- The 600 s `/v1` cooldown was armed for the session, so a retry skips local
  (`routing_skip_local ... reason=prefill_thrash_cooldown`).

### Non-streaming dispatch (watchdog path)

A 55k-token prompt with `stream: false` (headers return before the prefill
completes, so the deadline's first-byte wait is not the bound) was held by a
genuinely progress-less prefill and released by the no-progress watchdog:

```text
2026-10-23 20:19:17,590 - INFO - [local] POST ... session_id=prefill-recovery-1792783157 ... slot=0
2026-10-23 20:22:26,978 - WARNING - lease_released session=prefill-recovery-1792783157 reason=no_progress_watchdog endpoint=default
```

- **Dispatch → release: 189 s** (<= 300 s bound). llama-server still completed
  the prompt evaluation (`prompt eval time = 435798.21 ms / 56795 tokens`) and
  generated its 8 tokens (`eval time = 256.31 ms / 8 tokens`) — the "GPU busy,
  nothing delivered" shape that the report now labels
  `prefill-only-no-decode`.

### Live production session (unplanned)

The verifier's own agent session hit the deadline repeatedly right after the
restart and every cancellation produced the same inline release + cooldown:

```text
2026-10-23 20:11:46,488 - WARNING - prefill_deadline_exceeded session=01a16a1c-... deadline=90s → cancelling local dispatch and detouring to the next provider
2026-10-23 20:11:46,488 - INFO  - prefill_thrash_cooldown_started session=01a16a1c-... cooldown_s=600
2026-10-23 20:11:46,488 - INFO  - lease_released session=01a16a1c-... reason=prefill_deadline endpoint=http://localhost:8080
... (20:13:25, 20:15:06, 20:43:24, 20:41:44, 20:38:22 — same 0 s shape)
2026-10-23 20:17:59,084 - INFO - routing_skip_local provider=local-qwen3 ... session=01a16a1c-... cooldown_remaining=427s reason=prefill_thrash_cooldown → skipping local, routing to next remote provider
```

The incident re-dispatched 41 local POSTs for one wedged session (35 inside
02:00-03:00); post-fix the same session is kept off local for 600 s after each
deadline, and the observed local POST count for the whole post-fix window was
14 (all deliberate or deadline-cancelled dispatches).

## AC1 — post-fix report figures (diagnostics) and the restated verdict

> **Restated 2026-10-25 (LP-0MVLHMCN6003GAMD AC1, producer decision).** The
> original wording — "no thrash hour and zero `reason=local_lease_active`
> fallbacks" — conflated the fix's own property (a *wedge*: an owner holding
> the gate with no first byte) with an admission-side one (a *productive*
> holder: normal on a 2-slot pool at multi-session demand, and never zero).
> The verdict is now **wedge attribution**; the report figures below and in
> the 24 h section are kept as diagnostics. See
> [AC1 restated](#ac1-restated--wedge-attribution-lp-0mvlhmcn6003gamd-ac1).

`analyze_proxy_usage.py` over the post-fix window (20:08:53 → 21:03:06),
hourly activity (`report.md` in the run's output directory):

| Hour | Local dispatch attempts | Local served | Lease denials | `reason=local_lease_active` fallbacks | State |
|---|---|---|---|---|---|
| 20:00 | 14 | 0 | 3 | **0** | prefill-only-no-decode+lease-blocked |
| 21:00 | 2 | 0 | 2 | **0** | prefill-only-no-decode+lease-blocked |

For contrast, the same report over the 24 h **pre-fix** window
(2026-10-22 20:04 → 2026-10-23 20:04) contains six thrash hours and 766
`local_lease_active` fallbacks:

| Hour | Attempts | Served | `local_lease_active` |
|---|---|---|---|
| 2026-10-22 23:00 | 166 | 0 | 26 |
| 2026-10-23 02:00 | 173 | 0 | 14 |
| 2026-10-23 03:00 | 82 | 0 | 6 |
| 2026-10-23 06:00 | 79 | 0 | 27 |
| 2026-10-23 10:00 | 46 | 0 | 21 |
| 2026-10-23 11:00 | 151 | 0 | 116 |

The post-fix hours with >=10 attempts are **not** the incident's thrash shape:
each dispatch was either this verification's deliberate stall or a large-prompt
dispatch cancelled at the deadline, and llama-server evaluated real batches in
every case (e.g. `prompt eval time = 435798.21 ms / 56795 tokens` +
`eval time = 256.31 ms / 8 tokens`; `prompt eval time = 65408.55 ms / 20626
tokens` + `eval time = 190.76 ms / 8 tokens`). A zero-eval thrash hour did not
occur, and no request fell back with `reason=local_lease_active`.

The literal "24 h post-fix window" cannot exist until 24 h after the 20:08:53
restart; the follow-up window item reruns the same measurement
(`python3 scripts/prefill_recovery_verification.py --measure --since … --until …`)
over the full window.

### AC1 restated — wedge attribution (LP-0MVLHMCN6003GAMD AC1)

`--measure` now classifies every `local_dispatch_denied` event by the state of
the named lease owner at that instant, measured on the owner's **continuous
prefill-hold chain** (`lease_extended_during_prefill` every ~10 s, ended only by
a genuine `lease_released`; deadline / `lease_renewed` churn deliberately does
**not** end a chain, because that is the incident's shape):

| Class | Meaning |
|---|---|
| `wedge_denials` | owner held ≥ `--wedge-bound-seconds` (default 300 = the AC's ≤5 min bound) with **no client-visible first byte** — the verdict metric |
| `productive_holder_denials` | owner had already delivered a local first byte (fairness/monopoly shape) |
| `short_hold_denials` | unproductive owner, hold shorter than the bound (fresh prefill — admission-side) |
| `stale_owner_denials` | denial names an owner with no live hold (lease already released/expired) |

`verdict_met = (wedge_denials == 0)`. The per-hour thrash count and the
`reason=local_lease_active` fallback volume stay in
`ac1.diagnostics` — they are admission-side signals owned by
LP-0MVN1IQTF0037WTG / LP-0MVO8H7VQ003B12I / LP-0MVOFVCA2008DQVE.

Sensitivity controls (same code, same log set — the metric must fail the
incident): `docs/dev/prefill-recovery-wedge-controls-2026-10-25.json`

| Window | `wedge_denials` | denials examined | longest unproductive hold | Verdict |
|---|---|---|---|---|
| 2026-10-21 20:00 → 2026-10-22 20:00 (pre-fix 24 h) | **567** | 1,554 | 1,512 s | NOT MET |
| 2026-10-23 00:00 → 08:00 (incident day) | **55** | 655 | 338 s | NOT MET |
| 2026-10-23 02:00 → 03:00 (incident hour) | 0 | 141 | 300 s | MET |
| 2026-10-23 22:04 → 2026-10-24 22:04 (24 h post-fix) | **0** | 449 | 164 s | MET |

The single incident hour scores 0 because that hour's leases were recycled by
`idle_timeout` roughly every four minutes — no *single* hold exceeded the
5-minute bound, even though the gate was starved continuously for hours by a
rolling handover between wedged sessions. That shape is caught by the
day-window count (55), by the thrash-hour diagnostics (14 zero-service hours)
and by the lease-release bound (AC2: every deadline releases in 0.0 s), which
is why the 24 h verdict uses the whole window rather than one hour.

## AC3 — local serving resumes

After the deliberate stalls and the recovery window, a fresh small request
(`stream: true`, `X-Local-Preference: local-only`, `X-Session-ID:
ac3-serving-220422`) was admitted immediately and served locally with tokens
delivered:

```text
2026-10-23 22:04:22,699 - INFO - [local] POST ... session_id=ac3-serving-220422 ... slot=0
2026-10-23 22:04:25,544 - INFO - Stream started: provider=local model=Qwen3 session=ac3-serving-220422
2026-10-23 22:04:25,545 - INFO - dispatch_first_byte_ms=2845.6 dispatch_to_first_byte_ms=2845.4 cache_state=cold cached_ratio=0.000 queue_wait_ms=0.2 session=ac3-serving-220422 model=Qwen3 estimated_tokens=5
2026-10-23 22:04:25,702 - INFO - Stream finished: reason=length session=ac3-serving-220422 provider=local model=Qwen3
```

First byte in 2.85 s, `queue_wait_ms=0.2`, no deadline detour and no lease
denial — the gate is fully usable after recovery. `llama-server.log` also shows
continued local decode after each earlier recovery (`eval time = 256.31 ms / 8
tokens` for the stalled dispatch itself).

Earlier attempts in the same window (21:00-21:20) were refused with
`reason=local_lease_active` because the backend was saturated by the concurrent
slot-sweep benchmark and by the deliberately abandoned test prefills still
being processed by llama-server — it was a capacity condition, not a leak: the
same request succeeded the moment a slot was free, and the 22:04 stream shows
the clean steady state.

## Regression observed (filed)

A dispatch whose **client dies mid-prefill** retained its
`local_prefill_in_flight` marker/lease for ~5.5-6 minutes (dispatch 20:58:36 →
marker cleared ~21:04), refusing other sessions with
`local_dispatch_denied ... reason=local_lease_active` and
`local_owner_session_id=null`. Bounded (not the incident's ~4 h), but longer
than the 5-minute bound. Filed as **LP-0MVLFVY6K003VYEL** with a blocking edge
on the parent epic.

## Full-window follow-up — coverage audit and intact-window measurement

The 24 h follow-up (**LP-0MVLGNUDJ009NRX2**) needs a window the log set can
actually cover. Audited on 2026-10-23 22:30, `/var/log/llama-proxy` does not
cover the nominal window:

| File | First timestamp | Last timestamp |
|---|---|---|
| `proxy.log.2026-10-23_12` | 2026-10-23 12:29:16 | 2026-10-23 18:29:12 |
| *(no file covers this span)* | — | — |
| `proxy.log` (birth 18:29:18, truncated) | 2026-10-23 22:04:16 | live |

**3 h 35 m (18:29:12 → 22:04:16) is missing from every rotated and live file**,
including the fix go-live (20:08:53) and the whole C7 window quoted above. The
nominal `--since '2026-10-23 20:08:53'` window therefore cannot be measured in
full. The window is **re-anchored to the 22:04:14 proxy restart** (PID 1934147,
`dev` @ 60715de4 — a superset of C1-C5), so the full 24 h sample runs
**2026-10-23 22:04:14 → 2026-10-24 22:04:14**. The log loss and the concurrent
dual `uvicorn` processes that share `proxy.log` (PID 1923906 from 21:33 plus
PID 1934147, only the latter owning `:8000`) are filed as **LP-0MVLHMAWV008EKTI**
(critical, blocks the 24 h item).

Measurement over the intact window (22:04:14 → 22:29:00):

```json
"ac1": {"min_attempts": 10, "thrash_hours": [], "lease_active_fallbacks": 9,
        "hours_checked": 1, "verdict_met": false}
"ac2": {"pairs": 5, "unreleased_sessions": [], "max_release_seconds": 0.0,
        "verdict_met": true}
"ac3": {"local_finishes_after_last_release": 15, "verdict_met": true}
```

`analyze_proxy_usage.py` over 20:08:53 → 22:12:00 (only the 22:00 hour has
log data — the gap shows up as two `idle` hours):

| Hour | State | Busy | Requests | Local attempts | Local served | Lease denials | Fallbacks |
|---|---|---|---|---|---|---|---|
| 20:08-21:00 | idle (no log data — see gap) | 0s | 0 | 0 | 0 | 0 | 0 |
| 21:00-22:00 | idle (no log data — see gap) | 0s | 0 | 0 | 0 | 0 | 0 |
| 22:00-22:12 | serving+lease-blocked | 1m 45s | 69 | 4 | 4 | 12 | 60 |

What the intact window shows:

- **No thrash hour**: `thrash_hours: []`, and llama-server evaluated real
  batches throughout (`eval time = 2318.24 ms / 81 tokens`, …), unlike the
  incident's zero-eval hours.
- **Recovery still bounded**: 5 `prefill_deadline_exceeded` events, each
  releasing its lease in **0.0 s**, none unreleased.
- **Local serving works**: 20 local `Stream finished` events (15 after the
  last release).
- **`reason=local_lease_active` denials are NOT zero**: 9 in 25 min (3
  `Fallback triggered … reason=local_lease_active` + 6
  `contention_queue_fallback_after_queue … reason=local_lease_active`), 12
  `local_dispatch_denied` against `owner=<other herdr session> active=1`.
  One session (`herdr-1792789684-1790656-13656`) held the lease ~19 min with
  continuous `lease_extended_during_prefill progress=None alive=False
  in_flight=True` renewal while three others queued 60 s and fell back. The
  holder did decode (so this is monopoly/fairness, not the wedge), but the
  literal "zero `local_lease_active` fallbacks" AC is not satisfiable under
  4-6 concurrent agent sessions on a 2-slot pool. Filed as
  **LP-0MVLHMCN6003GAMD** with a decision (restate the AC to the wedge shape,
  or scope a lease-fairness fix).

Resume command for the full window once it exists (after 2026-10-24 22:04:14):

```bash
python3 scripts/prefill_recovery_verification.py --measure \
    --log-dir /var/log/llama-proxy \
    --since '2026-10-23 22:04:14' --until '2026-10-24 22:04:14' --json
python3 .pi/skills/proxy-usage-analysis/scripts/analyze_proxy_usage.py \
    --start '2026-10-23 22:04:14' --end '2026-10-24 22:04:14' --json
```

## 24 h post-deploy window (completed 2026-10-24 22:04:14)

Full-window measurement for **LP-0MVM83F6X0005V8S** (feeding
**LP-0MVLGNUDJ009NRX2**), run on 2026-10-25 against the complete log set:

```bash
python3 scripts/prefill_recovery_verification.py --measure \
    --log-dir /var/log/llama-proxy \
    --since '2026-10-23 22:04:14' --until '2026-10-24 22:04:14' --json
# deterministic: two runs produced byte-identical output (md5 a95c5dad…)
python3 .pi/skills/proxy-usage-analysis/scripts/analyze_proxy_usage.py \
    --start '2026-10-23 22:04:14' --end '2026-10-24 22:04:14' --json --quiet
```

Artifacts: [`prefill-recovery-verification-24h-2026-10-24.json`](prefill-recovery-verification-24h-2026-10-24.json)
(verbatim measurement, all 525 deadline→release pairs) and
[`prefill-recovery-usage-24h-2026-10-24.json`](prefill-recovery-usage-24h-2026-10-24.json)
(report figures: `hourly_activity`, local busy/prefill, deadline events,
admission-guard decisions).

### Log coverage — MET

9 files cover the window with no interior gap (LP-0MVLHMAWV008EKTI, the
restart-safe logging fix, holds across four mid-window restarts and three
rotations):

| File | First | Last | Lines |
|---|---|---|---|
| `proxy.log.2026-10-23_234827.gz` | 2026-10-23 22:04:16 | 2026-10-23 23:48:27 | 30,026 |
| `proxy.log-2026-10-24_00.gz` | 2026-10-23 23:48:31 | 2026-10-23 23:59:59 | 4,063 |
| `proxy.log.2026-10-24_000838.gz` | 2026-10-24 00:00:00 | 2026-10-24 00:08:38 | 2,039 |
| `proxy.log.2026-10-24_003357.gz` | 2026-10-24 00:08:42 | 2026-10-24 00:33:57 | 6,664 |
| `proxy.log.2026-10-24_00.gz` | 2026-10-24 00:34:00 | 2026-10-24 06:33:56 | 22,425 |
| `proxy.log.2026-10-24_103459.gz` | 2026-10-24 06:34:02 | 2026-10-24 10:34:59 | 14,557 |
| `proxy.log.2026-10-24_10.gz` | 2026-10-24 10:35:06 | 2026-10-24 16:35:05 | 135,096 |
| `proxy.log.2026-10-24_173748.gz` | 2026-10-24 16:35:06 | 2026-10-24 17:37:48 | 18,420 |
| `proxy.log.2026-10-24_17.gz` | 2026-10-24 17:37:52 | 2026-10-24 22:04:13 | 43,524 |

`gaps: []`, `window_start_gap_seconds: 2.0` (the lost pre-22:04:16 span),
`window_end_gap_seconds: 1.0`, **`coverage.verdict_met: true`** — this closes
AC3 of LP-0MVLHMAWV008EKTI: the 24 h re-anchored window is fully covered.

#### Measurement safety — the llama log may be a rotated sibling

A restart that **preserves** llama-server (the `--keep-llama-server` default)
used to rotate `llama-server.log` while the adopted backend still held the
**pre-rotation inode**, so its output continued in `llama-server.1.log` and the
watched `llama-server.log` froze (`/health`:
`llama_log_source_healthy: false`). Rotation is now deferred while a live
writer holds the file (LP-0MVZ4UDF10029NDS), but a window measured on an older
build can still have its llama-side data in a rotated sibling. Before reading a
window's llama log, resolve the file the running backend is actually writing:

```bash
readlink /proc/$(pgrep -f 'llama-server.*--models-preset' | head -1)/fd/1
```

If that is not `…/llama-server.log`, take the window's llama data from the
reported sibling and record the substitution alongside the evidence. Do **not**
restart llama-server merely to restore the log — the warm prompt cache is
deliberately preserved; restart only via `/skill:start-proxy`.

### Verdicts

| AC | Verdict | Evidence |
|---|---|---|
| AC2 — deadline → lease release within 300 s | **MET** | 525 pairs, `max_release_seconds: 0.0`, `unreleased_sessions: []`. Every cancellation released its lease in the same second (e.g. `2026-10-24 00:36:36,644 prefill_deadline_exceeded session=01a16b1b…` immediately followed by `lease_released session=01a16b1b… reason=prefill_deadline`). The incident's ~4 h retention did not recur. |
| AC3 — local serving resumes | **NOT MET as scored** | `local_finishes_after_last_release: 0` within 3,600 s of the last release (2026-10-24 22:01:40). 90 local streams did complete inside the window, so recovery works request-by-request, but the last one was at 2026-10-24 21:18:13 — the final ~2 h 46 m delivered no local stream, and no local stream followed the last deadline release. |
| AC1 — wedge attribution (restated) | **MET** | `wedge_denials: 0` of 449 denials examined; longest unproductive hold **164 s** (bound 300 s). Breakdown: 2 productive-holder, 306 short-hold, 141 stale-owner. Pre-fix/incident controls report 567 / 55 wedge denials with the same code. |
| AC1 — report diagnostics | see diagnostics | 14 thrash hours (≥10 dispatch attempts, 0 served) and 93 `reason=local_lease_active` fallbacks over 25 hour buckets — admission-side, LP-0MVN1IQTF0037WTG. |

### Hourly report (state is the C6 prefill-only/lease-blocked classification)

| Hour | State | Requests | Local dispatch attempts | Local served | `local_lease_active` fallbacks | Fallbacks |
|---|---|---|---|---|---|---|
| 10-23 22:00 | serving+lease-blocked | 624 | 76 | 20 | 10 | 542 |
| 10-23 23:00 | prefill-only-no-decode+lease-blocked | 1,443 | 86 | 0 | 4 | 1,351 |
| 10-24 00:00 | prefill-only-no-decode+lease-blocked | 792 | 54 | 0 | 13 | 747 |
| 10-24 01:00 | prefill-only-no-decode+lease-blocked | 291 | 65 | 0 | 0 | 255 |
| 10-24 02:00 | serving+lease-blocked | 69 | 22 | 7 | 0 | 54 |
| 10-24 03:00 | prefill-only-no-decode+lease-blocked | 66 | 16 | 0 | 1 | 58 |
| 10-24 04:00 | prefill-only-no-decode+lease-blocked | 6 | 7 | 0 | 0 | 2 |
| 10-24 05:00 | prefill-only-no-decode+lease-blocked | 91 | 42 | 0 | 0 | 76 |
| 10-24 06:00 | prefill-only-no-decode+lease-blocked | 320 | 102 | 0 | 0 | 290 |
| 10-24 07:00 | prefill-only-no-decode | 82 | 19 | 0 | 0 | 67 |
| 10-24 08:00 | prefill-only-no-decode+lease-blocked | 40 | 11 | 0 | 0 | 23 |
| 10-24 09:00 | serving+lease-blocked | 105 | 44 | 25 | 0 | 71 |
| 10-24 10:00 | serving+lease-blocked | 892 | 49 | 2 | 7 | 825 |
| 10-24 11:00 | prefill-only-no-decode+lease-blocked | 1,775 | 69 | 0 | 21 | 1,664 |
| 10-24 12:00 | serving+lease-blocked | 1,692 | 72 | 1 | 13 | 1,591 |
| 10-24 13:00 | prefill-only-no-decode+lease-blocked | 860 | 47 | 0 | 4 | 783 |
| 10-24 14:00 | serving+lease-blocked | 602 | 56 | 19 | 2 | 540 |
| 10-24 15:00 | serving+lease-blocked | 730 | 49 | 1 | 4 | 664 |
| 10-24 16:00 | serving+lease-blocked | 1,322 | 59 | 13 | 0 | 1,259 |
| 10-24 17:00 | prefill-only-no-decode+lease-blocked | 983 | 44 | 0 | 6 | 944 |
| 10-24 18:00 | prefill-only-no-decode+lease-blocked | 486 | 32 | 0 | 0 | 456 |
| 10-24 19:00 | prefill-only-no-decode+lease-blocked | 527 | 40 | 0 | 3 | 468 |
| 10-24 20:00 | prefill-only-no-decode+lease-blocked | 336 | 31 | 0 | 4 | 310 |
| 10-24 21:00 | serving+lease-blocked | 426 | 32 | 2 | 1 | 374 |
| 10-24 22:00 | prefill-only-no-decode | 46 | 1 | 0 | 0 | 42 |

Window totals: **14,606 requests, 1,125 local dispatch attempts, 90 local
streams served (8 %), 525 `prefill_deadline_exceeded` events (503 user-class,
22 audit-class ≈ 22/h), 314 admission-guard rejects vs 92 admits, 449
`local_dispatch_denied`, 93 `reason=local_lease_active` fallbacks, decode-based
local busy 3.7 % (2,238.8 s of 86,400 s).**

### What the window shows

1. **The wedge itself is fixed.** The failure mode of 2026-10-23 — leases
   retained for ~4 h after a cancelled dispatch — does not appear: every one
   of the 525 deadline cancellations releases its lease in 0.0 s and no
   session is left `unreleased`. Lease starvation is down 88 % (93 vs the
   766 `local_lease_active` fallbacks in the 24 h pre-fix baseline).
2. **The dispatch side still thrashes.** One dispatch attempt in twelve was
   served and 16 of 25 hour buckets served no local stream at all, 14 of them
   with ≥10 attempts. Each attempt is individually bounded, but the aggregate
   is the incident's wasted-prefill regime: the local slots spend most of the
   window re-prefilling prompts that the deadline then cancels. Example
   (hour 19):

   ```text
   2026-10-24 18:17:01,427 routing_check provider=local-qwen3 estimated_tokens=78972 … cache_state=cold session=herdr-1792836930-4186830-6977
   2026-10-24 18:17:01,687 [local] POST … session=herdr-1792836930-4186830-6977
   2026-10-24 18:18:32,646 prefill_deadline_exceeded session=herdr-1792836930-4186830-6977 deadline=90s → cancelling local dispatch and detouring
   2026-10-24 18:18:32,646 prefill_thrash_cooldown_started session=herdr-1792836930-4186830-6977 cooldown_s=600
   2026-10-24 18:18:32,646 lease_released session=herdr-1792836930-4186830-6977 reason=prefill_deadline
   ```

   i.e. a 78,972-token cold prompt was admitted although its prefill cannot
   complete inside 90 s at the measured 400-750 tok/s. The same hour shows a
   second dispatch for that session 0.29 s after its own cooldown armed
   (`18:18:32,932 [local] POST`, lease extensions for the same session from
   `18:18:42`) with no `routing_skip_local reason=prefill_thrash_cooldown` and
   no `routing_check`/`local_admission_guard` line in between — a dispatch
   path that bypasses both the cooldown and the admission bound. Worth
   verifying against **LP-0MVNBJYE3003MF6J** (ETA-guard/deadline interaction
   review) rather than assumed from one event.
3. **The admission bound (epic AC5) did not hold in this window.** 525
   deadline cancellations in 24 h means the guard let through prompts whose
   projected prefill exceeded `local_prefill_deadline_seconds`, and in the
   hours with zero service it was not even consulted (`local_admission_guard`
   decision lines are absent for the whole 18:00 hour and for 23:00-01:00,
   while dispatch attempts and cancellations continue).
4. **Report visibility works.** Every zero-service hour is labelled
   `prefill-only-no-decode` (+`lease-blocked` where applicable), so the state
   is no longer rendered as plain "idle" — the C6 half of the parent's AC3 is
   satisfied and this window is the first 24 h sample where the outage shape
   is self-evident in the report.

### Why this is not a new incident, and what it is not comparable to

- The remaining waste is the admission/scheduling residual, tracked by
  **LP-0MVN1IQTF0037WTG** (slot tenancy + resident-prefix admission; its
  evidence is the 2026-10-24 window itself: 160 cancellations in 5.4 h ≈ 93 %
  of local compute wasted), with residuals **LP-0MVO8H7VQ003B12I** (second-slot
  head-of-line deadline evictions) and **LP-0MVOFVCA2008DQVE** (occupancy-aware
  deadline admission). No duplicate item is filed from this measurement.
- The measured configuration is the 90 s-deadline one. The current tree
  (2026-10-25) ships `local_prefill_deadline_seconds: 120` plus
  `local_cold_prefill_budget_tokens: 25000`
  (LP-0MVN3KMGI009BZ0D, LP-0MVN4LBZ500281Z7), with its own 24 h verification
  scheduled at LP-0MVN4LD2F006B76I (window closes 2026-10-26 20:17 UTC). These
  figures are therefore historical evidence for the C1-C5 deploy, not a
  statement about the current build.
- Thrash-hour counts are **not** directly comparable with the earlier pre-fix
  "six thrash hours": the `prefill-only-no-decode` classification landed with
  C6 after that measurement, so the pre-fix figure used a weaker signal
  (attempts>0 with zero local streams only, no llama-server eval check).

## Post-deadline re-dispatch fix (LP-0MVSAMN14001DMTY) — deployment anchor, evidence and the 24 h post-deploy measurement (LP-0MVSAMS5O006OAIS)

This section covers a **different** fix from the C1-C5 chain above, verified by
**LP-0MVSAMS5O006OAIS** (parent LP-0MVPUBQLQ008GJOV): the 2026-10-26 shape where
the **same request** re-dispatching after a deadline cancellation re-armed a
fresh local lease ~150 ms after the release, so the cooldown never suppressed
anything.

### What changed

1. **Terminal for the request.** A local dispatch cancelled before its first
   byte (`prefill_deadline_exceeded`, and the measured cache-deficit early
   abort) marks the *request* object; that request can never acquire a fresh
   dispatch lease for the rest of its life. The scope is the request, not the
   session — a concurrent request from the same session keeps its own admission
   decision.
2. **Session cooldown enforced at every acquisition choke point.** The
   post-deadline thrash window (`local_prefill_thrash_cooldown_seconds`,
   default 600 s at the time of this verification; **120 s** since 2026-10-31,
   `LP-0MVWC8JCG007GAPW`) is consulted at `proxy_to_local` **before any local resource is
   acquired** and again in `_try_acquire_local_dispatch` **before the lease
   record is created**, so the paths that never consult the provider chain
   (in-request retries, `ui.py`'s direct dispatch, the contention-queue
   re-dispatch) are covered too. Both sites share one helper,
   `_local_dispatch_gate`.
3. **Hold bound.** A post-deadline cancellation releases its lease in the same
   second (`lease_released … reason=prefill_deadline`, 0.0 s) and cannot be
   re-extended, so the <=300 s (5 min) bound on any unproductive local hold
   holds by construction; the remaining unproductive holds (cold prefills,
   deadline evictions of *other* requests, the no-progress watchdog at
   `local_dispatch_no_progress_timeout_seconds` = 180 s) are each individually
   inside that bound. Operator-facing behaviour, rollback knobs and the
   evidence-line vocabulary are in
   [`proxy/README.md`](../../proxy/README.md#post-deadline-local-dispatch-gate-terminal-detour--thrash-cooldown)
   and the routing mechanics in
   [`proxy/docs/routing.md`](../../proxy/docs/routing.md).

### Log evidence this measurement relies on

The measurement (`scripts/prefill_recovery_verification.py --measure`) reads
only lines that already existed (`prefill_deadline_exceeded`,
`lease_released … reason=prefill_deadline`, `local_dispatch_denied`,
`routing_skip_local`, `prefill_thrash_cooldown_started`, local
`Stream finished`). The fix **adds fields and one reason value** to existing
lines; nothing was renamed, so older log consumers keep working:

| Line | Field / value | Meaning |
|---|---|---|
| `routing_skip_local session=… reason=<r> cooldown_remaining=<n>s entry=<site>` | `reason=post_deadline_terminal` (**new value**) | this request was already cancelled post-deadline; local is terminal for it |
| same line | `reason=prefill_thrash_cooldown` | the session's post-deadline window is armed for this prompt |
| same line | `entry=router_dispatch` / `entry=lease_acquire` (**new field**) | which choke point refused: `proxy_to_local` or `_try_acquire_local_dispatch` |
| `lease_released session=… reason=prefill_deadline` | unchanged | a cancelled dispatch released its lease (0.0 s is the healthy shape; a long gap is the wedge signature) |
| `local_dispatch_denied session=… owner=… active=…` | unchanged | another session held the gate; classify by the owner's hold duration |

`reason=post_deadline_terminal` and the `entry=` field **on the
`routing_skip_local` line** are absent from every pre-fix build (the unrelated
`entry=<provider>` field on `Stream started`/`Stream finished` lines is not
this one), so their presence in `proxy.log` is how an operator confirms a
deployed process actually runs the fix (see the deployment anchor below).

### Deployment anchor — a pushed commit is not a deployed fix

Unlike the C1-C5 chain above (which was measured after a deliberate
`start-proxy.sh --restart`), the fix was **pushed** to `dev` at
**2026-10-30 21:47:02** (commit `5b35dd80`) but the running proxy was **not
restarted**. The process serving requests was started at **2026-10-30
10:35:07** (PID 3224511, `uvicorn proxy.server:app`), i.e. from a checkout
that predates the fix — and uvicorn imports its modules at start, so the
running build keeps the pre-fix behaviour:

- `proxy/proxy/router_helpers.py` mtime 2026-10-30 21:46:13, **after** the
  process start;
- zero `reason=post_deadline_terminal` lines and zero `routing_skip_local …
  entry=router_dispatch|lease_acquire` lines in `proxy.log` after the push (a
  deployed fix logs `entry=<choke point>` on every refusal).

**Therefore the post-fix measurement window starts at the proxy restart that
loads the fix, never at the push.** A window anchored on the push measures the
pre-fix build and would misattribute the fix's effect.

#### Deployment completed — 2026-10-30 23:10:47 (the measurement anchor)

LP-0MVVJYJQ9001I8QK performed the controlled restart
(`/skill:start-proxy --restart`, i.e.
`cd proxy && bash scripts/start-proxy.sh --restart`) and anchored the 24 h
window on it:

| Field | Value |
|---|---|
| Deploy (proxy process start) | **2026-10-30 23:10:47** local (GMT) |
| New proxy process | PID 3797968, `.venv/bin/python3 -m uvicorn proxy.server:app --host 0.0.0.0 --port 8000` |
| Outgoing (pre-fix) process | PID 3224511, started 2026-10-30 10:35:07 — i.e. 11 h **before** the fix commit, the reason no post-fix window existed |
| Restart attribution | `Proxy restart attribution: source=manual actor=unknown reason=LP-0MVVJYJQ9001I8QK deploy post-deadline re-dispatch fix (5b35dd80) — 24h measurement anchor` (`proxy.log` 2026-10-30 23:10:49) |
| llama-server | **preserved** (PID 1934224, still started 2026-10-23 22:04:16): the local-backend config signature is unchanged, so the warm KV / prompt cache survived the proxy-only restart |
| Logs | the pre-restart log was rotated aside to `proxy.log.2026-10-30_231043`; the fresh `proxy.log` begins 2026-10-30 23:10:48, so the deploy boundary is visible in the log itself |
| Loaded code | `proxy/proxy/router_helpers.py` mtime 2026-10-30 22:51, **before** the 23:10:47 process start — the new process imported the post-fix module |
| Window under measurement | **2026-10-30 23:10:47 → 2026-10-31 23:10:47** (>= 24 h) |

Build-live confirmation uses the fix's own evidence line: the first
`routing_skip_local … reason=post_deadline_terminal` / `… entry=router_dispatch|lease_acquire`
line written after 23:10:47 proves the deployed process runs the fix (those
fields do not exist in any pre-fix build). The window closed at 2026-10-31
23:10:47; LP-0MVVJYJQ9001I8QK measured it and quoted the first evidence line
in [the gate below](#the-ac1-measurement-gate--met-over-the-24-h-post-deploy-window-2026-10-30-231047--2026-10-31-231047).

### Artefacts and what each one proves

| Artefact | Window | What it is | What it proves |
|---|---|---|---|
| [`prefill-recovery-verification-post-deadline-baseline-2026-10-30.json`](prefill-recovery-verification-post-deadline-baseline-2026-10-30.json) | 2026-10-29 21:50 → 2026-10-30 21:50 | **pre-fix baseline** (window ends at the fix push; the running build had no fix) | the pre-fix build was not wedging in this particular 24 h (`wedge_denials: 0`, longest unproductive hold 195 s, `verdict_met: true`) — it does **not** demonstrate the fix, because the fix was not running |
| [`prefill-recovery-verification-post-deadline-partial-2026-10-30.json`](prefill-recovery-verification-post-deadline-partial-2026-10-30.json) | 2026-10-30 21:47:02 → 22:35:00 (48 min) | **post-push, pre-deploy** partial window — the same, still pre-fix build | the transition itself: 3 deadline→release pairs all at 0.0 s, `unreleased: []`, 12 denials examined with 0 wedge denials (max unproductive hold 153 s), 24 local finishes after the last release. Useful as continuity evidence, **not** as fix verification |
| [`prefill-recovery-verification-post-deadline-24h-2026-10-31.json`](prefill-recovery-verification-post-deadline-24h-2026-10-31.json) | 2026-10-30 23:10:47 → 2026-10-31 23:10:47 (24 h) | **post-deploy** window — the build that loaded `5b35dd80`, anchored on the 23:10:47 restart | the AC1 gate (below): **MET** — 0 wedge denials, longest unproductive hold 116 s, all 6 deadline→release pairs at 0.0 s, `unreleased: []`, 15 local finishes after the last release (tally clipped at the window's `until`), coverage met |

### The AC1 measurement gate — MET over the 24 h post-deploy window (2026-10-30 23:10:47 → 2026-10-31 23:10:47)

AC1 of LP-0MVSAMS5O006OAIS requires a **>=24 h post-fix** window satisfying:

| Field | Required | Why |
|---|---|---|
| `ac1.wedge_denials` | `0` | no denial caused by an owner holding the gate >= `wedge_bound_seconds` (300 s) with no client-visible first byte |
| `ac1.max_unproductive_hold_seconds` | `< 300` | the <= 5 min hold bound (epic LP-0MVKN9IRP003XJH6 AC1) |
| `ac2.max_release_seconds` | `<= 300`, `unreleased_sessions: []` | every deadline cancellation releases its lease |
| `ac3.local_finishes_after_last_release` | `> 0` | local serving resumes after the last release |
| `coverage.verdict_met` | `true` | no lost log span inside the window (LP-0MVLHMAWV008EKTI) |
| `ac1.verdict_met` | `true` | the reported AC1 verdict itself |

**Status: MET** — the window closed at 2026-10-31 23:10:47 and was measured
later the same evening (23:31; LP-0MVVJYJQ9001I8QK). The AC3 tally is
window-bounded (LP-0MVX157ZF007QJSU) — clipped at `until` — so no wait for
the 1 h resume window to run out is needed: the committed count is the
settled value for the closed window. The artefact is
[`prefill-recovery-verification-post-deadline-24h-2026-10-31.json`](prefill-recovery-verification-post-deadline-24h-2026-10-31.json).

| Field | Required | Measured | Verdict |
|---|---|---|---|
| `ac1.wedge_denials` | `0` | `0` (of 362 denials examined: 195 stale-owner, 148 short-hold, 19 productive-holder, 0 unleased) | **MET** |
| `ac1.max_unproductive_hold_seconds` | `< 300` | `116.0` | **MET** |
| `ac2.max_release_seconds` | `<= 300` | `0.0` (all 6 deadline→release pairs at 0.0 s) | **MET** |
| `ac2.unreleased_sessions` | `[]` | `[]` | **MET** |
| `ac3.local_finishes_after_last_release` | `> 0` | `15` | **MET** |
| `coverage.verdict_met` | `true` | `true` (10 log files, `gaps: []`, 1 s window-start gap) | **MET** |
| `ac1.verdict_met` | `true` | `true` | **MET** |

`all_verdicts_met: true`. The two earlier artefacts remain in place as the
pre-fix control and the transition sample; neither is presented as fix
verification.

**Build-live confirmation (AC1).** The fix's own evidence line —
`reason=post_deadline_terminal` on the `routing_skip_local` line, with
`entry=router_dispatch` — does not exist in any pre-fix build. It first
appears in the post-deploy log at **2026-10-30 23:32:52**, 22 min after the
23:10:47 restart (the first admitted local dispatch to cross the prefill
deadline), and the 24 h window carries **871** such lines (all
`entry=router_dispatch`), against **0** in the pre-restart log rotated aside
to `proxy.log.2026-10-30_231043`:

```
2026-10-30 23:32:52,016 - INFO - routing_skip_local session=01a18f25-334d-724f-abec-fb739f5550c5 reason=post_deadline_terminal cooldown_remaining=0s entry=router_dispatch → refusing local dispatch, chain falls to next provider
```

An `--stall-test` was deliberately **not** injected inside the window: it
would have added a self-inflicted hold and denial to the very window the gate
judges. The confirmation above comes from live traffic only.

**How the window was captured.** A self-removing one-shot cron
(`# begin-post-deadline-24h`) parsed the closed window at 2026-10-31 23:20
local with the command below; the follow-up `implement` session
(LP-0MVVJYJQ9001I8QK) linked the result here and from LP-0MVSAMS5O006OAIS,
and committed it. The runner is read-only with respect to the proxy — it
reads `/var/log/llama-proxy` and never signals or restarts a process. The
window is closed and the log files are retained, so re-running the same
command reproduces the committed artefact.

One caveat is worth knowing when reproducing it:
`ac3.local_finishes_after_last_release` tallies local stream finishes over
`[last release, until)` — the tally is **window-bounded**
(LP-0MVX157ZF007QJSU), i.e. clipped at the window's `until` even when the
fixed 1 h resume window (`resume_window_seconds: 3600`, which opens at the
**last** deadline→release pair) would extend past it. Here the last pair is
at 2026-10-31 22:30:16 and `until` is 23:10:47, so the tally covers
22:30:16 → 23:10:47 and is stable from the moment the window closes: live
traffic arriving after `until` can no longer keep inflating it (the pre-fix
run drifted 28 at 23:21 → 37 at 23:25 → 45 once the hour after the last
release had elapsed; the committed value is the settled clipped count). The
bound is `> 0`, so the drift could only ever have made AC3 look worse than
it is, never better — and it is now gone.

```bash
python3 scripts/prefill_recovery_verification.py --measure \
    --log-dir /var/log/llama-proxy \
    --since '2026-10-30 23:10:47' --until '2026-10-31 23:10:47' --json \
    > docs/dev/prefill-recovery-verification-post-deadline-24h-2026-10-31.json
```

This closes the deployment finding above: the fix's production behaviour is
now **verified over a full 24 h window anchored on the deploy**, not on the
push. No deployed knob was re-tuned for it (`local_cold_prefill_budget_tokens`
and the other admission settings remain as deployed).

## Lease fairness (LP-0MVOJ6KAW004EBV0) — AC4 post-deploy re-run procedure

The lease-fairness change caps a session's consecutive prefill-lease renewals:

- **No-first-byte hold cap** (`local_dispatch_no_first_byte_hold_seconds`,
default `local_prefill_deadline_seconds + local_dispatch_lease_prefill_buffer_seconds`
= 210 s at the shipped 180 + 30): once a record's total first-byte-less hold
reaches the bound, `_extend_lease_during_prefill` refuses extension for **all**
signals (progress, liveness, in-flight) and releases the dispatch record +
`local_prefill_in_flight` marker (`lease_released reason=no_first_byte_hold_cap`,
`local_eviction_after_acceptance reason=no_first_byte_hold_cap`) so a queued
session is admitted. `0` disables the cap (rollback).
- **Request-boundary fairness yield** (`local_dispatch_fairness_yield_holdoff_seconds`,
default 2 s): a session that has already delivered a first byte and returns for
another turn while another session waits in the contention queue yields the
gate (`local_dispatch_yield`) — releasing its idle lease, waking the queued
waiter and holding off its own re-acquisition for the hold-off window. It never
kills a producing stream (no mid-stream preemption). Retention priority is
preserved, so warm-slot affinity is unchanged when nobody queues. `0` disables
the yield (rollback).

**AC4 baseline** (LP-0MVM83F6X0005V8S 24 h post-fix classification):
`productive_holder_denials = 2`, `short_hold_denials = 306`,
`stale_owner_denials = 141`, `wedge_denials = 0`.

**Post-deploy re-run procedure** (run after the deploy/restart, anchored on the
restart timestamp; the window is the full 24 h from that anchor — see
[measurement-windows.md](measurement-windows.md), never deploy inside another
item's window):

```bash
python3 scripts/prefill_recovery_verification.py --measure \
    --log-dir /var/log/llama-proxy \
    --since '<deploy-restart>' --until '<deploy-restart + 24h>' --json \
    > docs/dev/prefill-recovery-verification-lease-fairness-24h-<date>.json

jq '.ac1 | {wedge_denials, productive_holder_denials,
              fairness_yield_denials, short_hold_denials,
              stale_owner_denials, denials_examined}' \
    docs/dev/prefill-recovery-verification-lease-fairness-24h-<date>.json
```

**AC4 gate:** `ac1.wedge_denials == 0` (hard gate) **and**
`ac1.productive_holder_denials <= 1` (a ≥50 % reduction from the 2 baseline;
the target is directional because 24 h windows are noisy).
`fairness_yield_denials` counts self-denials (`local_dispatch_denied session=X
owner=X`, or the distinct `local_dispatch_yield` line) — they are excluded
from the productive-holder class because they are the returning session giving
way, not a holder denying another session.

**Status:** implementation landed; the 24 h measurement is pending the
post-deploy restart + window. Record the result artefact and the gate verdict
in this section when the window closes.

## Limitations

1. **24 h sample.** The fix went live at 20:08:53 on 2026-10-23, so the
   post-fix window measurable in-session is under an hour; the full-window
   check is tracked separately (see the coverage audit above — the window is
   re-anchored to 22:04:14 because the 18:29→22:04 log span was lost) and was
   completed on 2026-10-25: coverage met, AC2 met, AC1/AC3 not met (see
   [the 24 h section](#24-h-post-deploy-window-completed-2026-10-24-220414)).
2. **Log truncation.** A concurrent benchmark restarted the proxy repeatedly
   from ~21:08, truncating `proxy.log`; the post-fix figures above were captured
   from the analysis run at 21:03, the log excerpts quoted at the time, and a
   snapshot of the stream/lease lines at 22:05. The 18:29:12 → 22:04:16 span
   is absent from every file — see LP-0MVLHMAWV008EKTI.
3. **Guard calibration.** After a restart the admission guard is inert until
   `local_admission_guard_min_samples` observations exist per (model, bucket);
   the deliberately stalled prompts were therefore admitted and exercised the
   deadline/cooldown/watchdog paths rather than the admission refusal
   (`prefill_eta_exceeds_deadline`).
4. **Concurrent workload.** From 21:08 a slot-sweep benchmark held the local
   slots and repeatedly restarted the backend, which delayed the AC3
   client-delivered completion until 22:04 and made several probe admissions
   observe a genuinely saturated pool.

## Reproduce

```bash
# Post-fix window measurement (AC1 wedge attribution + AC2 pairing + AC3)
python3 scripts/prefill_recovery_verification.py --measure \
    --log-dir /var/log/llama-proxy \
    --since '2026-10-23 20:08:53' --until '<window end>' --json

# AC1 sensitivity control — the same measurement must FAIL pre-fix
python3 scripts/prefill_recovery_verification.py --measure --no-pipeline \
    --since '2026-10-21 20:00:00' --until '2026-10-22 20:00:00' --json

# Tighter/looser wedge bound (default: --recovery-bound-seconds, 300 s)
python3 scripts/prefill_recovery_verification.py --measure \
    --wedge-bound-seconds 240 --json

# Deliberate stalled prefill (streaming: deadline path)
python3 scripts/prefill_recovery_verification.py --stall-test --stream \
    --prompt-tokens 45000

# Deliberate stalled prefill (non-streaming: watchdog path)
python3 scripts/prefill_recovery_verification.py --stall-test \
    --prompt-tokens 55000
```

Tests: `python3 -m pytest tests/test_prefill_recovery_verification.py -q`.
