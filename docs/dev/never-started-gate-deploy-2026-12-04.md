# Never-started release gate — deploy record (2026-12-04)

**Work item:** LP-0MX91FJF10023JRN (deploy child of the never-started fix chain;
parent LP-0MWM0CR18001SB1U, epic LP-0MWM0B7IQ008W2FP).
**Code under test:** the **pre-start release gate** `LP-0MX91FB4U003EV5J`
(commit `babdafd08`) — a dispatch whose backend task has **not started** is no
longer cut by the prefill attrition reasons while its
`local_dispatch_queue_wait_budget_seconds` (45 s) is unexpired; expiry releases
it under the distinct reason `prefill_queue_wait_exceeded`.
**Restart anchor:** **2026-12-04T16:25:02Z**, pid **151857**, loaded build
**`babdafd08`**.
**Window it opens:** V3 (`LP-0MWM0CRPQ000E2LJ`), **7-day** restart-free —
window start **2026-12-04T16:26:00Z**, earliest close
**2026-12-11T16:26:00Z**.
**Band it will be measured against:** re-derived in
[`never-started-regression-band-2026-12-04.md`](never-started-regression-band-2026-12-04.md)
(artefact [`never-started-regression-band-2026-12-04.json`](never-started-regression-band-2026-12-04.json)).

This document is the deploy half of the item: it proves **what** was loaded,
**when**, and **whether anything else runtime-visible rode along**.

## 0. Result at a glance

| Fact | Value |
|---|---|
| Deploy restart | **2026-12-04T16:25:02Z**, pid **151857**, `Logging initialised … pid=151857` at `2026-12-04 16:25:03,632` |
| Restart attribution | `Proxy restart attribution: source=manual actor=unknown reason=LP-0MX91FJF10023JRN: deploy never-started release gate (babdafd08, LP-0MX91FB4U003EV5J local_dispatch_queue_wait_budget_seconds=45 + prefill_queue_wait_exceeded) — opens V3 7-day window LP-0MWM0CRPQ000E2LJ` |
| Loaded build | **`babdafd08`** — the checkout tip at launch (`git rev-parse HEAD` in the shared checkout), which carries the gate |
| Gate commit is an ancestor of the loaded build | `git merge-base --is-ancestor babdafd08 babdafd08` → **exit 0** |
| Gate config is live | `server.local_dispatch_queue_wait_budget_seconds: 45` present in the deployed `proxy/config.yaml` (line 2649); ordering `30 < 45 < 180 < 840 < 900` holds |
| llama-server | **restarted** — new pid **151937** at 2026-12-04T16:25:08Z (`Host-first startup succeeded`). The warm KV / prompt cache did **not** survive: the merged-config hash changed because `config.yaml` gained the gate key, so the automatic preservation check correctly refused to adopt the old server |
| Healthy after restart | `/health` → `status=healthy, ready=true, slots_surface_status=ok`; `/llama/local/status` → `total_slots=2, available_slots=2, availability_unknown=false, status_schema_version=10` |
| Previous anchor | pid **8234** ran 2026-12-04T09:15:55Z → 2026-12-04T16:25:02Z (**7 h 09 m 07 s**) restart-free. **No live measurement window was armed on it** (calendar § 2: "no live window is currently armed"), so nothing was forfeited |
| Window start | **2026-12-04T16:26:00Z** — the first whole minute after the restart, so the boot line sits outside the window (calendar § 1) |
| Earliest 7-day close (V3) | **2026-12-11T16:26:00Z** |

## 1. The deploy delta (AC2)

The comparison is the delta from the **previous loaded build** `3ed9f5cc8`
(pid 8234) to the deployed build `babdafd08`:

```bash
git log --oneline 3ed9f5cc8..babdafd08     # 5 commits
git diff --stat 3ed9f5cc8..babdafd08 -- proxy/proxy/ proxy/config.yaml
```

| Commit | Work item | Proxy runtime reach |
|---|---|---|
| `fb439a478` | WL-0MX4ZG17Y00841UW (`/llama/local/status` slot fail-open) | **status response only** — two cold/idle fail-open branches on `GET /llama/local/status` stop advertising a hardcoded pool of 3 and report the configured `session_slot_pool_size` (2) |
| `c5415cfee` | LP-0MX91ERJL0002ER9 (diagnosis) | none — read-only analyser (`proxy/scripts/`), its tests, and committed evidence |
| `f9f98c3a3` | LP-0MX91F2A8008TILN (RED tests) | none — tests only |
| `d02f88c9c` | LP-0MWZDLRBH006XCPQ (W4 evidence) | none — docs and datasets only |
| **`babdafd08`** | **LP-0MX91FB4U003EV5J (the gate)** | **the abort path** — `router_helpers.py` (`_get_queue_wait_budget_seconds`, `_queue_wait_gate`, `_release_prefill_deadline_dispatch`, the watchdog release), `admission_events.py` (reason token), `prefill_eta.py` (suppression), `config.yaml` (45 s budget) |

**The one deviation, stated rather than claimed away.** `fb439a478` is a
*second* runtime-visible commit in the delta. It arrived on `dev` through the
merge commit `bc2a7dfc1` (`Merge remote-tracking branch 'origin/dev' into
wl-0MX4ZG17Y-slot-failopen`) **before this item started**, so it cannot be
excluded from the deployed tree without reverting another item's merged work —
which would itself be a second behaviour change and is out of scope here.

Its reach is bounded and does not touch the abort path:

- it edits **only** `GET /llama/local/status`, in the two branches that run when
  **no model is loaded** or the `/slots` poll failed (fail-open reporting);
- it changes the reported `total_slots` / `available_slots` in those branches
  from a hardcoded 3 to the configured pool (**2**) — the value
  `llama-server --parallel 2` actually serves;
- **nothing in the proxy reads `/llama/local/status`** for an admission, queue,
  routing, dispatch or abort decision: the endpoint is polled by external herdr
  clients (`proxy/proxy/observability.py`: "Every herdr client polls
  /llama/local/status"), and the proxy's own decisions read in-process state —
  `admission_reserve.py` exists precisely because polling the endpoint before
  sending is racy;
- it therefore cannot create, suppress or relabel a pre-first-byte release, so
  it cannot move any figure the band in § 3 measures.

**AC2 verdict:** the deploy delta carries **exactly one abort-path behaviour
change — the gate**. One further runtime-visible change (a status-endpoint
reporting correction) rode in through a pre-existing merge; it is recorded here
with its reach because AC2's literal wording ("nothing else runtime-visible")
does not survive it. Everything else in the delta is docs, evidence or tests.
The producer may rule the deviation material; the measurement consequence is
nil for the four band metrics.

## 2. Attribution and verification

| Check | Evidence | Result |
|---|---|---|
| Restart names this item | startup log line `Proxy restart attribution: … reason=LP-0MX91FJF10023JRN: deploy never-started release gate (babdafd08, …)` | attributed |
| Loaded build carries the gate | checkout tip at launch `babdafd08` = the gate commit (`git rev-parse HEAD` before the restart, `git merge-base --is-ancestor babdafd08 HEAD` → 0) | met |
| Gate config loaded | deployed `proxy/config.yaml` line 2649 `local_dispatch_queue_wait_budget_seconds: 45`; kill switch documented (`0` restores the pre-change decision) | met |
| Ordering constraint | `contention_queue_max_wait_seconds` 30 < `local_dispatch_queue_wait_budget_seconds` 45 < `local_prefill_deadline_seconds` 180 < first-byte ceiling 840 < `local_dispatch_max_prefill_seconds` 900 — asserted at startup by `_startup_validate_prefill_timeout_config` (fatal on violation; boot completed) | met |
| Proxy healthy | `/health` → `status=healthy, ready=true, slots_surface_status=ok`; `/llama/local/status` → `status_schema_version=10`, `total_slots=2` | met |
| New reason is countable | `prefill_queue_wait_exceeded` added to the closed reason vocabulary (`admission_events.py`), documented (`docs/dev/prefill-watchdog-eviction-reasons.md`, `proxy/docs/routing.md`) and counted by `proxy/scripts/analyse_prefill_deadline_residual.py` as its own bucket | met |
| Window restart-free from the first whole minute | restart at `16:25:02`; the `Logging initialised` line is at `16:25:03,632`; window starts `16:26:00` | met |

**Live behaviour of the gate is not asserted here.** The gate's contract is
pinned by `proxy/tests/test_no_progress_watchdog.py`,
`test_prefill_deadline.py` and `test_release_context_split.py` (never-started
release blocked, budget expiry, progress-signal blind spot, distinct reason
token, kill switch), and the 7-day V3 window is where it is measured in
production.

## 3. What V3 measures, and against what

The band is re-derived in
[`never-started-regression-band-2026-12-04.md`](never-started-regression-band-2026-12-04.md)
from the post-lever W4 window and its same-day pre-lever control; it supersedes
the group-2 band. In one table:

| # | Gate | Boundary |
|---|---|---|
| P1 | Never-started share (`task_id_not_started` / post-acceptance evictions) | **≤ 15.64 %** (expected to fall from 10.64 %) |
| P2 | User-class stall-weighted rate (all reasons) | **≤ 180.692 s/h** |
| P3 | User-class `prefill_deadline` rate | **≤ 0.138 / h** (group-2's 0.037 / h superseded) |
| P4 | Local share of requests | **14.91 % – 24.91 %** |
| P5 | Admission refusal rate (% of requests) | **≤ 21.05 %** (one-sided) |
| P6 | Event base | **≥ 10 user-class aborts** |
| P7 | Relabelling contract | `prefill_queue_wait_exceeded` counted as its own bucket and reconciled on the two-line contract |

**Expected direction, stated up front.** The gate does not promise fewer aborts;
it promises **no abort before the backend has started the task**. A dispatch
queued behind another session's prefill now waits (≤ 45 s) and, if the backend
starts it, proceeds; if the budget is spent it is released with its own reason
and a `queue_wait_s`. The never-started share (P1) and the class composition are
therefore expected to move, and the measurement must show whether the class
**fell** or was **relabelled** into `prefill_queue_wait_exceeded` (P7) — the
epic's own relabelling rule.

## 4. Rollback

The gate's kill switch is a configuration value, no code change:
`server.local_dispatch_queue_wait_budget_seconds: 0` restores the pre-change
decision exactly (pinned by a test). Rolling back also **re-anchors V3** (the
calendar's one-rule: any restart inside a window voids it), so a rollback costs
a fresh 7 days.

## 5. Calendar

`docs/dev/measurement-windows.md` was refreshed in the same session: § 2 live
anchor, the restart-history row, a new § 3.1f for this deploy, and the V3 re-arm
(`startOn` = **2026-12-11T16:26:00Z**, title marker moved to match).
