# Remote dispatcher decision logs — 2026-12-17 00:53–11:30 RCA

Work item: **LP-0MXRHA799004ELKG** (child of epic **LP-0MXRHA44K004KD7I**).
Compiled 2026-12-18 UTC on the proxy host `sorra-agents-1` (`192.168.0.199`).

## Scope and provenance

This note collects the **dispatcher-side** half of the post-restart starvation
chain (proxy-side evidence lives on `sorra-agents-1`, dispatcher-side evidence
on `rgardler-AI-Laptop`). It answers three questions:

1. what dispatcher decision-log evidence exists for 2026-12-17 00:53–03:45
   and for the post-00:53 window;
2. what the per-hour refusal reasons were; and
3. why the admission probes stopped after 03:39:28.

### Hosts and access

| Role | Host | Address seen / address | Notes |
|---|---|---|---|
| Proxy host | `sorra-agents-1` | `192.168.0.199` | Proxy `/var/log/llama-proxy`; local `.worklog` dispatcher logs stop 2026-12-16T16:08:51Z (local worker disabled) |
| Dispatcher host | `rgardler-AI-Laptop` (`hostName: rgardler-ai-laptop`, `hostId: e30bbfc0-4f08-44d9-9dcb-1fa719cfa52c`, source commit `2c1a254924264e2106a1d1e92e6487c2b82a6aef`) | proxy sees its traffic from `192.168.0.191` (NAT); own LAN address `192.168.68.57` | Not reachable inbound from the proxy host: no route to `192.168.68.57`, port 22 filtered on `192.168.0.191`, Tailscale key expired/offline since 2026-12-13 |

The remote host's logs were read on 2026-12-17 11:00–12:22 UTC by an RCA
session running on that host (`herdr-1797505135-686427-19681`). Its full tool
outputs were captured by the shared proxy's session recorder (semantic
recording, not log shipping); the excerpts below are verbatim from those
remote-host tool outputs:

```
/home/rgardler/.llm-proxy/session-recordings/herdr-1797505135-686427-19681/
```

on `sorra-agents-1`. The remote files themselves are on `rgardler-AI-Laptop`
under the paths cited per excerpt.

## Remote dispatcher log excerpts

### Leader identity and configuration (post-00:53 window)

`rgardler-AI-Laptop:~/.herdr/downtime/downtime-leader-lease.json` (read
2026-12-17T11:00Z):

```json
{"leaderId":"da34c785-f4f1-44b0-bdec-d13fd2ac4ec5","acquiredAt":"2026-12-17T11:00:31.436Z","ttlSeconds":300}
```

Leader root: `/home/rgardler/projects/tce-the-rising` (herdr pane PID 901545,
instanceId `da34c785-f4f1-44b0-bdec-d13fd2ac4ec5`).

`rgardler-AI-Laptop:~/.herdr/downtime/downtime-coordination.json` (read
2026-12-17T11:00Z):

```json
{"version":2,"entries":[
 {"instanceId":"6b71659d-5bac-4b1f-af78-1fef6f034001","workItemId":"SA-0MX3DNVAQ0094JCB","directory":"/home/rgardler/projects/SorraAgents","worklogRoot":"/home/rgardler/projects/SorraAgents","assignedAt":"2026-12-17T00:40:10.109Z","lastUpdated":"2026-12-17T10:56:38.966Z","offers":[{"kind":"audit","workItemId":"SA-0MX3DNVAQ0094JCB"}],"capabilities":["audit-lease"]},
 {"instanceId":"86aa758b-1ab7-421c-aff1-ee37b84d788b","workItemId":"WL-0MXPCY8XU005ELFX","directory":"/home/rgardler/projects/ContextHub","worklogRoot":"/home/rgardler/projects/ContextHub","assignedAt":"2026-12-17T00:46:30.652Z","lastUpdated":"2026-12-17T10:57:54.076Z","offers":[{"kind":"implement","workItemId":"WL-0MXPCY8XU005ELFX"}],"capabilities":["audit-lease"]},
 {"instanceId":"84d30d4e-5ea0-413f-8a1f-b1577e8321b6","workItemId":"AH-0MXLSXA80002TXNI","directory":"/home/rgardler/projects/AI_Hell","worklogRoot":"/home/rgardler/projects/AI_Hell","assignedAt":"2026-12-16T13:48:59.204Z","lastUpdated":"2026-12-17T11:00:25.557Z","offers":[{"kind":"audit","workItemId":"AH-0MXLSXA80002TXNI"}],"capabilities":["audit-lease"]}],
 "leader":{"instanceId":"da34c785-f4f1-44b0-bdec-d13fd2ac4ec5","worklogRoot":"/home/rgardler/projects/tce-the-rising","lastDecisionReason":"audit-tier-budget-skipped","lastDecisionAt":"2026-12-17T11:00:34.175Z","lastUpdated":"2026-12-17T11:00:34.175Z"}}
```

### Last leader dispatch before the outage

`rgardler-AI-Laptop:~/.herdr/downtime/dispatch-budget.log`:

```json
{"at":"2026-12-17T00:40:00.967Z","op":"reserve","kind":"implement","itemId":"SA-0MXP880D20051J6J","instanceId":"herdr:901545","reason":"dispatch-reserve","actor":"herdr:901545","liveBefore":0,"liveAfter":1}
{"at":"2026-12-17T00:40:01.890Z","op":"confirm","kind":"implement","itemId":"SA-0MXP880D20051J6J","paneId":"w80:p7J","instanceId":"herdr:901545","reason":"dispatch-confirm","actor":"herdr:901545","liveBefore":1,"liveAfter":1}
```

`rgardler-AI-Laptop:/home/rgardler/projects/SorraAgents/.worklog/downtime-dispatches.log`
(100 entries, 2026-12-15T01:19:35.122Z → 2026-12-17T00:40:01.092Z; last entry):

```json
{"hostId":"e30bbfc0-4f08-44d9-9dcb-1fa719cfa52c","hostName":"rgardler-ai-laptop","itemId":"SA-0MXP880D20051J6J","kind":"implement","dispatchedAt":"2026-12-17T00:40:01.092Z","cwd":"/home/rgardler/projects/SorraAgents","title":"Restore the </end_session> end-of-session marker as the final line of skill sessions","stage":"plan_complete","selectionPath":"coordination-offer","selectionReason":"leader-offer","localPreference":"local-preferred","localPreferenceReason":"priority-low","paneId":"w80:p7J"}
```

No leader `reserve`/`confirm` entry appears after 00:40:01.890Z until the
post-fix dispatches at ~11:39Z. `downtime-round-robin-by-root.json` last
recorded SorraAgents at `2026-12-17T00:39:54.926Z`, and
`downtime-run-by-root.json` has `{"root":"/home/rgardler/projects/SorraAgents","runLength":3,"at":"2026-12-17T00:39:54.926Z"}`.

### 02:30–03:45 window: retention gap + surviving entries

The leader decision log is
`rgardler-AI-Laptop:/home/rgardler/projects/tce-the-rising/.worklog/downtime-coordination.log*`.
It rotates at 500 entries/file × 4 files. At 2026-12-17T11:03Z the four retained
files covered **2026-12-17T07:46:32.259Z → 2026-12-17T11:03:27.679Z** (1,761
entries); by 12:00Z the four files covered `08:51:28Z → 12:00:47Z`. Therefore
the **leader decision rows for 00:53–07:46 had already rotated out** when the
07:46-first retained window was inspected at 11:00Z; exact leader reason counts
for 02:30–03:45 are **not recoverable** from that log.

Two dispatcher-side artifacts on the remote host *do* cover the 02:30–03:45
window:

`rgardler-AI-Laptop:/home/rgardler/projects/tce-the-rising/.worklog/downtime-dispatches.log`
(100 entries, 2026-12-12T23:16:03.292Z → 2026-12-17T06:05:00.060Z). The last
three pre-06:05 entries are 3-strike pause records inside the requested window:

```json
{"cwd":"/home/rgardler/projects/tce-the-rising","at":"2026-12-17T02:44:10.983Z","message":"Downtime worker: 3 consecutive wl CLI errors — pausing dispatch for 3600000ms.","error":"Command failed: wl --worklog-dir /home/rgardler/projects/SorraAgents/.worklog update SA-0MX3DNVAQ0094JCB --assignee Audit (D) --if-status completed --if-stage in_review --if-assignee  --json\n","timeoutMs":10000,"workItemId":"SA-0MX3DNVAQ0094JCB","attempt":1,"probeContext":"dispatch-cli"}
{"cwd":"/home/rgardler/projects/tce-the-rising","at":"2026-12-17T02:44:33.086Z","message":"Downtime worker: 3 consecutive wl CLI errors — pausing dispatch for 3600000ms.","error":"Command failed: wl --worklog-dir /home/rgardler/projects/SorraAgents/.worklog update SA-0MX3DNVAQ0094JCB --assignee Audit (D) --if-status completed --if-stage in_review --if-assignee  --json\n","timeoutMs":10000,"workItemId":"SA-0MX3DNVAQ0094JCB","attempt":2,"probeContext":"dispatch-cli"}
{"cwd":"/home/rgardler/projects/tce-the-rising","at":"2026-12-17T05:37:24.988Z","message":"Downtime worker: 3 consecutive wl CLI errors — pausing dispatch for 3600000ms.","error":"Command failed: wl --worklog-dir /home/rgardler/projects/SorraAgents/.worklog update SA-0MX3DNVAQ0094JCB --assignee Audit (D) --if-status completed --if-stage in_review --if-assignee  --json\n","timeoutMs":10000,"workItemId":"SA-0MX3DNVAQ0094JCB","attempt":3,"probeContext":"dispatch-cli"}
```

The same file ends with a scheduled-prompt dispatch at 06:05:00.060Z
(`itemId: "/skill:standup"`, `localPreference: "local-preferred"`,
`selectionPath: "scheduled-prompt"`).

`rgardler-AI-Laptop:/home/rgardler/projects/tce-the-rising/.worklog/downtime-console.log`
(1,440 lines at 10:59Z) is filled with repeated stale-claim failures for the two
audit offers, e.g.:

```
[worklog-plugin] Downtime claim failed for SA-0MX3DNVAQ0094JCB: { "success": false, "id": "SA-0MX3DNVAQ0094JCB", "error": "stale", "message": "Conditional update skipped: SA-0MX3DNVAQ0094JCB no longer matches --if-status/--if-stage/--if-assignee (another process may have claimed it)" } (another pane won the claim race — dispatch aborted)
[worklog-plugin] Downtime claim failed for AH-0MXLSXA80002TXNI: { "success": false, "id": "AH-0MXLSXA80002TXNI", "error": "stale", "message": "Conditional update skipped: AH-0MXLSXA80002TXNI no longer matches --if-status/--if-stage/--if-assignee (another process may have claimed it)" } (another pane won the claim race — dispatch aborted)
```

### Retained leader decision excerpts (07:46–11:03, post-00:53 window)

`rgardler-AI-Laptop:/home/rgardler/projects/tce-the-rising/.worklog/downtime-coordination.log*`:

```json
{
 "sourceCommit": "2c1a254924264e2106a1d1e92e6487c2b82a6aef",
 "sourceStartedAt": "2026-12-15T11:18:09.012Z",
 "hostId": "e30bbfc0-4f08-44d9-9dcb-1fa719cfa52c",
 "hostName": "rgardler-ai-laptop",
 "kind": "decision", "operation": "no-dispatch", "outcome": "no-dispatch",
 "instanceId": "da34c785-f4f1-44b0-bdec-d13fd2ac4ec5",
 "reason": "review-queue-hold",
 "freeSlots": 2, "totalSlots": 2, "ownerPresent": false, "runningPanes": 0,
 "contentionDepth": 0, "capacityHint": "idle", "localIdleSeconds": 3342.445,
 "selectedRoot": "/home/rgardler/projects/ContextHub",
 "offerRejections": [
  {"workItemId":"WL-0MXPCY8XU005ELFX","worklogRoot":"/home/rgardler/projects/ContextHub","gate":"dependency-lookup-failed"}
 ],
 "at": "2026-12-17T10:50:03.613Z"
}
```

Another tick at 11:01:46.183Z carries all three rejections:

```json
"offerRejections": [
 {"workItemId":"WL-0MXPCY8XU005ELFX","worklogRoot":"/home/rgardler/projects/ContextHub","gate":"dependency-lookup-failed"},
 {"workItemId":"AH-0MXLSXA80002TXNI","worklogRoot":"/home/rgardler/projects/AI_Hell","gate":"audit-slot-min"},
 {"workItemId":"SA-0MX3DNVAQ0094JCB","worklogRoot":"/home/rgardler/projects/SorraAgents","gate":"audit-slot-min"}
]
```

```json
{"reason":"audit-tier-budget-skipped","freeSlots":1,"totalSlots":2,"ownerPresent":true,"runningPanes":0,"contentionDepth":0,"effectiveFreeSlots":1,"skippedTier":"audit","at":"2026-12-17T11:01:46.184Z"}
```

### Proxy-side excerpts covering the same window

Host `sorra-agents-1`, `/var/log/llama-proxy/proxy.log.2026-12-17_00`:

```
2026-12-17 02:35:58,418 - INFO - local_admission_reserve admit=false reason=prefill_eta_exceeds_deadline projected_wait_s=996.2 budget_s=0.0 retry_after_s=14 busy_slots=1 session=unknown pricing_basis=cold_assumed new_tokens=9600 cold_budget_tokens=25000
2026-12-17 02:36:00,321 - INFO - local_admission_reserve admit=false reason=prefill_eta_exceeds_deadline projected_wait_s=994.3 budget_s=0.0 retry_after_s=14 busy_slots=1 session=unknown pricing_basis=cold_assumed new_tokens=9600 cold_budget_tokens=25000
2026-12-17 02:36:01,755 - INFO - local_admission_reserve admit=false reason=prefill_eta_exceeds_deadline projected_wait_s=992.9 budget_s=0.0 retry_after_s=14 busy_slots=1 session=unknown pricing_basis=cold_assumed new_tokens=9600 cold_budget_tokens=25000
2026-12-17 03:39:28,215 - INFO - local_admission_reserve admit=false reason=prefill_eta_exceeds_deadline projected_wait_s=1418.7 budget_s=0.0 retry_after_s=15 busy_slots=1 session=unknown pricing_basis=cold_assumed new_tokens=9600 cold_budget_tokens=25000
```

The 03:39:28 refusal coincides with the long-running RISE session
`herdr-1797431566-380963-4462` briefly taking slot 0 with a 144,356-new-token
cold prompt, immediately evicted by `measured_cache_deficit` 0.4s later
(`03:39:28.194 local_accepted` → `03:39:28.572 measured_cache_abort` /
`local_eviction reason=lease_evicted`). The proxy then reported
`available_slots=2 capacity_hint=idle` again at 03:39:41.

Status polling from the dispatcher host never stopped; `status_request` lines
from `client_ip=192.168.0.191` per hour (proxy log) were:

| Hour UTC | status polls | `capacity_hint=idle` | `available_slots=2` | dispatcher reserve grants* | dispatcher reserve refusals* |
|---|---:|---:|---:|---:|---|
| 00:00 (pre+post restart) | 1161 | 1130 | 1001 | 2 | — |
| 01:00 | 885 | 824 | 728 | 0 | — |
| 02:00 | 873 | 782 | 717 | 0 | `prefill_eta_exceeds_deadline=3` |
| 03:00 | 609 | 527 | 511 | 0 | `prefill_eta_exceeds_deadline=1` |
| 04:00 | 1088 | 1088 | 1088 | 0 | — |
| 05:00 | 987 | 987 | 987 | 0 | — |
| 06:00 | 569 | 569 | 535 | 0 | — |
| 07:00 | 553 | 553 | 537 | 0 | — |
| 08:00 | 599 | 599 | 541 | 0 | — |
| 09:00 | 611 | 611 | 599 | 0 | — |
| 10:00 | 625 | 625 | 617 | 0 | — |
| 11:00 | 1233 | 971 | 323 | 39 | `prefill_eta_exceeds_deadline=1` (at 11:17:53) |

\* `session=unknown` `/llama/local/reserve` calls only (the dispatcher probe /
reserve path; client-session reserve calls excluded). Grants resume at
11:39:12Z; the 11:17:53 refusal is the first dispatcher reserve event after
03:39:28.

### Dispatcher-side reason counts per hour (retained leader log)

From `tce-the-rising/.worklog/downtime-coordination.log*` (retained window
07:46→11:03 only), by hour:

| Hour UTC | reason counts |
|---|---|
| 07:00 | `review-queue-hold` 54, `idle-age-qualified` 52 |
| 08:00 | `review-queue-hold` 238, `idle-age-qualified` 201, `audit-tier-budget-skipped` 25, `idle-age-pending` 10 |
| 09:00 | `review-queue-hold` 286, `idle-age-qualified` 268, `audit-tier-budget-skipped` 5, `idle-age-pending` 4 |
| 10:00 | `review-queue-hold` 300, `idle-age-qualified` 281, `audit-tier-budget-skipped` 5 |
| 11:00 | `review-queue-hold` 98, `audit-tier-budget-skipped` 91, `idle-age-pending` 21, `cpu-saturated` 19, `idle-age-qualified` 15 |

Whole retained window totals: `review-queue-hold` 883, `idle-age-qualified`
802, `audit-tier-budget-skipped` 40, `idle-age-pending` 16. The 00:00–07:00
remote decision counts are not retained (rotation; above).

## Root causes on the dispatcher host

1. **Critical ContextHub implement offer refused pre-probe — cross-root
   dependency lookup bug + clobbered ContextHub `.worklog/config.yaml`.**
   `fetchCriticalBlockers(cwd, itemId)` in `packages/herdr/src/index.claim.ts`
   ignored its `cwd` argument and ran `wl dep list` against the leader's module
   default worklog (`tce-the-rising`), so a `WL-` item resolved against the wrong
   store and failed closed as `dependency-lookup-failed`. At the same time
   `ContextHub/.worklog/config.yaml` had been overwritten (uncommitted, mtime
   Dec 16 11:04) from `projectName: Worklog / prefix: WL` to
   `projectName: StatsByTypeTest / prefix: STATS` (with `syncAllowedAuthors`
   removed). Reproduced error:
   `wl --worklog-dir /home/rgardler/projects/tce-the-rising/.worklog dep list WL-0MXPCY8XU005ELFX --json`
   → `{"success": false, "error_code": "unknown_project", "prefix": "WL", ...}`.
2. **Both audit offers refused pre-probe — `audit-slot-min` (1 free slot) /
   permanent stale `Audit (D)` claims.** `SA-0MX3DNVAQ0094JCB` and
   `AH-0MXLSXA80002TXNI` are `completed`/`in_review` with `assignee: "Audit (D)"`
   (updated Dec 15 16:51 and Dec 16 12:13). The audit CAS expects an empty
   assignee and returns `stale`; the 24h stale-claim reaper deliberately skips
   completed/deleted items, so these claims are permanent holds. With one free
   slot the audit gate refuses earlier as `audit-slot-min` (audit needs 2 free
   slots).
3. **Leader's own backlog held — `review-queue-hold`.** `tce-the-rising` had 28
   completed/in_review root items ≥ `DEFAULT_BROWSE_ITEM_COUNT` (20), holding
   non-critical implements; its own check-in gates showed
   `producer-review: 27, review-queue-hold: 14, audit-fresh: 10, effort-cap: 3,
   assignee-hold: 1`.
4. **Amplifier — 1-hour 3-strike pauses from `wl` CLI timeouts.** Two runaway
   `wl next --json` processes (PIDs 1103200 since Dec 16 15:43:57, 1260780 since
   16:23:08, ~99% CPU each) held the ContextHub worklog DB/WAL open; `wl update`
   calls hit the 10s `DOWNTIME_WL_TIMEOUT_MS`, tripping the three-strike rule
   (3,600,000 ms pauses; see excerpts at 02:44:10, 02:44:33, 05:37:24). The
   remote RCA also saw `cpu-saturated` (threshold 75%) later, coinciding with
   its own parsing plus the runaway processes, not the origin.
5. **Admission refusal is neutral (confirmed in code).** A refused dry-run probe
   returns `{dispatched:false, reason:'prefill-eta', capacityProbe:...}` with no
   strike, no cooldown and no offer blacklist; the offer stays valid. The
   proxy-side refusals at 02:35/03:39 therefore did not create a cooldown or
   blacklist. Why probes stopped after 03:39:28 is the pre-probe gate chain
   above — no candidate reached the admission probe/reserve step — plus the
   `wl`-timeout 3-strike pauses.

## Conclusion — confirmed and corrected

**Confirmed (proxy side):** the 00:53:16 restart wiped prefill-ETA calibration;
the four post-restart admission probes were refused
`prefill_eta_exceeds_deadline` with `budget_s=0.0` and `busy_slots=1`; no
dispatcher reserve ticket was granted from 00:53 until 11:39; dispatcher status
polling continued at ~10/min with `available_slots=2` / `capacity_hint=idle`.

**Corrected/extended (dispatcher side):** the proxy-only RCA's
restart/calibration story is real but **not sufficient** to explain the
03:39→11:00 probe silence. The dispatcher had already made its last leader
dispatch at **00:40:01** (`SA-0MXP880D20051J6J`). After that, every candidate was
refused **before the probe/reserve step**:

- the critical `WL-0MXPCY8XU005ELFX` offer by `dependency-lookup-failed`
  (cross-root `fetchCriticalBlockers` bug + ContextHub config clobber);
- both audit offers by `audit-slot-min` / permanent stale `Audit (D)` claims;
- the leader's own root by `review-queue-hold` (28 ≥ 20 in review);

with 1-hour three-strike pauses from `wl` CLI timeouts (runaway `wl next`
processes) as an amplifier. The refusal of a probe is neutral — it does not
strike, cool down or blacklist the candidate. The proxy-side
`prefill_eta_exceeds_deadline` refusals only mattered when a candidate actually
reached the probe/reserve step (four times); even a fixed calibration would not
have unblocked dispatch while these pre-probe gates refused every offer.

### Dispatcher-side fixes (implemented / filed)

The remote-host RCA session filed and implemented these in the **ContextHub**
worklog (epic `WL-0MXRJ5W81008PHXE`, completed/in_review 2026-12-18):

- `WL-0MXRJ6OOS00005ED` — restore ContextHub `.worklog/config.yaml` to
  `prefix: WL` + `syncAllowedAuthors` (restored to HEAD, no commit needed).
- `WL-0MXRJ6QYE0058SKL` — cross-root `fetchCriticalBlockers` uses
  `buildWlArgsForRoot(cwd, …)`; commit `a8df1b4fc`.
- `WL-0MXRJ6TI3007W4YV` — audit claim `Audit (D)` release on terminal outcome +
  self-heal; released the live claims on `SA-0MX3DNVAQ0094JCB` and
  `AH-0MXLSXA80002TXNI`; commit `a0954a9f8`.
- `WL-0MXRJ6VVT004BVS9` — `wl next` hang + runaway processes (PIDs 1103200,
  1260780 gone); commit `436a27c57`.
- `WL-0MXRJ6YBT003T2A6` — drain `tce-the-rising` review queue (28 → 1, 27
  audit-ready items closed); operational, no repo change.

Follow-up filed in this (llm) worklog for the remaining evidence gap:
**LP-0MXSWM67B001M9AY** — retained leader decision log rotates in ~3–4 h and stays
host-local, so an overnight window cannot be collected later; export/retain it
on a shared host or add a durable hourly summary.
