# Measurement windows — shared restart-free 24 h calendar

**Work item:** LP-0MVWC0FAT0018PMW — *Coordinate restart-free 24 h measurement
windows across concurrent verification items*
**Kind:** process / record (no code change, no scheduling knob)
**Last refreshed:** **2026-12-22T00:53Z — the local slot count 2 -> 4 change
(LP-0MXXWGOKK004NA6U, commit `0e09f2e57`) deployed by LP-0MXXWGOKK004NA6U in
one attributed restart (`2026-12-22T00:52:50.937Z`, pid `2702940`, loaded build
`0e09f2e57`, clean main checkout; llama-server restarted — `--parallel 4`,
pids `2703042`/`2703123`; live geometry `4 x 163,840`, clamp/warm 159,744) —
opens the post-change 24 h window `2026-12-22T00:53:00Z → 2026-12-23T00:53:00Z`
for **LP-0MXXWGOKK004NA6U** (`startOn` set to the window end) — see § 3.1m.**
The earlier **LP-0MXBEU254002A78F** window
`2026-12-22T04:50:00Z → 2026-12-23T04:50:00Z` (§ 3.1l) is unaffected: this
restart landed before it opened, so its restart-free span stays intact (note
the local geometry changed from 2 to 4 slots before that window starts).
**Do not restart the proxy before `2026-12-23T04:50:00Z`** — a restart inside
`2026-12-22T00:53:00Z → 2026-12-23T00:53:00Z` invalidates LP-0MXXWGOKK004NA6U's
window and a restart inside `2026-12-22T04:50:00Z → 2026-12-23T04:50:00Z`
invalidates LP-0MXBEU254002A78F's; never restart without
`--reason "<item id>: <what>"` (§ 4.5).
Before that: **2026-12-21T04:50Z — the free-slot bound fix
(LP-0MXBETZGJ004QT8G, `004defa43`) deployed by LP-0MXWSBUEK005W533 in one
attributed restart (`2026-12-21T04:49:00.823Z`, pid `2481995`, loaded build
`004defa43`, clean main checkout at `004defa43`; llama-server preserved pid
`2221189`) — opened the post-change 24 h window
`2026-12-22T04:50:00Z → 2026-12-23T04:50:00Z` for **LP-0MXBEU254002A78F** —
see § 3.1l.** The three unattributed 2026-12-20 restarts (`12:13:46Z`,
`17:00:24Z`, `19:21:19Z`, all `source=manual actor=unknown reason=manual (no
reason provided)`) had already **truncated** the `2026-12-19T22:06:00Z →
2026-12-20T22:06:00Z` window of **LP-0MXUAJSX2006C3ZT** (and its shared child
LP-0MXU9A2RY006CGQS), so no post-fix window was live when that deploy landed.
Before that: **2026-12-19T22:10Z — the warm-prompt admission-guard fix
(LP-0MXUAIZFZ004KO2E: `9166f487b` `3853361ad` `79e56c30d` `6caafbae1`
`58d861ec6`) deployed by LP-0MXUPU8CY001RBTH in a single attributed restart
(`2026-12-19T22:05:00Z`, pid `1803076`, loaded build `58d861ec6`, clean main
checkout; llama-server preserved pid `1287310`) — batched at the operator's
"restart at 22:05" direction with the conservative unmeasured-residency pricing
LP-0MWM0CT2J006H0RX (`5233dab02`, LP-0MXU99WT60079XBW) already on `dev`.** This
opened the fresh post-deploy 24 h window `2026-12-19T22:06:00Z → 2026-12-20T22:06:00Z`
for **LP-0MXUAJSX2006C3ZT** (`startOn` set to the window end) — see § 3.1k; the
same window served the batched LP-0MWM0CT2J006H0RX validation child
`LP-0MXU9A2RY006CGQS`. That window was **truncated by the unattributed
2026-12-20 restarts** and is dead. The previous anchor (pid `1803076`) itself
followed the anchor pid `1287165` (loaded build `e1498d5b7`,
2026-12-18T21:59:59Z), which ran 24 h 05 m 01 s restart-free
(2026-12-18T21:59:59Z → 2026-12-19T22:05:00Z) and whose windows closed before
that restart.
Before that: **2026-12-18T22:20Z — the fresh post-fix 24 h window
`2026-12-17T21:55:00Z → 2026-12-18T21:55:00Z` for LP-0MXBECQ8Z001UGBO closed
restart-free and was measured (§ 3.4): all three residency shares improved
(`measured_ratio_share_measurable` 8.58 % → 99.9 % (3,422 / 3,425),
`stale_view` 19.6 % → 0.06 % (3 / 5,035), `no_prior_measurement` 24.1 % → 0.02 %
(1 / 5,035); dominant cause `refresh_stalled` 83.1 % of `stale_view` → 0 %,
verdict improved / consistent with the refresh-path mechanism).** An attributed
operator restart at **2026-12-18T21:59:59Z** (pid `1287165`, loaded build
`e1498d5b7`, `reason=operator-requested restart after fresh post-fix 24 h window
LP-0MXBECQ8Z001UGBO closed … — deploys dev e1498d5b7 …`) landed **4 m 59 s
after** the window closed and therefore did **not** void it; it is the current
anchor (§ 2) and restarted `llama-server`. Record:
[`residency-retention-postfix-window-2026-12-17-to-12-18.md`](residency-retention-postfix-window-2026-12-17-to-12-18.md).
Before that: **2026-12-17T21:55Z — the residency refresh-path fix
(`1c213ffca`, LP-0MXBECO6U003HK6O) deployed by LP-0MXS3FKOP0067Z1W in a single
attributed restart (`2026-12-17T21:54:38Z`, pid `742459`, loaded build
`b34c4f407`, clean main checkout; llama-server preserved).** This opened the
fresh post-fix 24 h window `2026-12-17T21:55:00Z → 2026-12-18T21:55:00Z` for
**LP-0MXBECQ8Z001UGBO** (§ 3.1j). The prior anchor (pid `210335`, loaded build
`f5da2238a`, 2026-12-17T00:53:16Z) held the pre-fix build and ran ~21 h 01 m
restart-free.
Before that: **2026-12-08T22:15Z — producer decision: the local-`qwen3` disablement is
INTENDED and TEMPORARY; measurement deferred 9 days.** The 2026-12-07 arm was
swept away by two unattributed restarts 59 minutes before it closed, on a tree
with an uncommitted config change, so **no window is armed**. Rather than re-arm
into a regime under change, V3 `LP-0MWM0CRPQ000E2LJ`, `LP-0MXB3EPG5006BEKC` (AC5)
and `LP-0MXF3MD9I004QM3G` (AC1) carry `startOn 2026-12-17T22:00:00Z` and their
producer hold is cleared (§ 3.1h) — the measurement runs then, on whatever regime
is live, and must state it.
Before that: **2026-12-08T21:45Z — NO WINDOW IS ARMED.** Two **unattributed**
restarts (`2026-12-08T20:26:39Z` and `2026-12-08T20:27:29Z`, live pid
`3878400`) landed **59 minutes before** the `2026-12-07T21:25:00Z → 2026-12-08T21:25:00Z`
window closed, truncating it and **V3's** `2026-12-07T21:25:00Z → 2026-12-14T21:25:00Z`
arm at 23 h 01 m. They also carried a **behaviour-changing uncommitted config**
(`proxy/config.yaml` comments out `local-qwen3` for the `plan` and `author` models)
and the proxy has served **remote dispatches only** since: every measurement that
relies on local share, refusal counts or cold-local share is unmeasurable in this
regime, so **no re-arm is taken** and V3 plus the two open post-deploy window
items are held for a producer decision (§ 3.1h).
Before that: **2026-12-08T19:10Z — V3 `LP-0MWM0CRPQ000E2LJ` RE-ARMED** after an
**unattributed** restart (`2026-12-07T21:23:59Z`, pid `3076712`, loaded build
`1059511f2`) landed inside its armed 7-day window and truncated it at 3 d 4 h 59 m
(§ 3.1g). Window `2026-12-07T21:25:00Z → 2026-12-14T21:25:00Z`, **now truncated a
gain — see § 3.1h**. The anchor's build carries a **large multi-item runtime delta** over `babdafd08`, so
§ 3.1g declares the confound and states what the V3 report must attribute.
Before that: 2026-12-04T16:30Z — **the never-started release gate
`LP-0MX91FB4U003EV5J` DEPLOYED** in a single attributed restart
(`2026-12-04T16:25:02Z`, pid `151857`, loaded build `babdafd08`) by
`LP-0MX91FJF10023JRN`. § 2 is refreshed to that anchor, which **arms V3
`LP-0MWM0CRPQ000E2LJ` for real** — 7-day window `2026-12-04T16:26:00Z →
2026-12-11T16:26:00Z` (§ 3.1f) — and **no restart may happen before
2026-12-11T16:26:00Z** (superseded 2026-12-07 — see § 3.1g). The band V3
asserts is re-derived from the post-lever
measurements (`docs/dev/never-started-regression-band-2026-12-04.md`), with the
group-2 band shown as superseded where it moved. **llama-server was restarted**
(new pid `151937` at 16:25:08Z — cold KV: the merged-config hash changed with
the gate's new config key). Before that: 2026-12-04T10:15Z — **W4 `LP-0MWZDLRBH006XCPQ` MEASURED**
over its closed `2026-12-02T21:45:00Z → 2026-12-03T21:45:00Z` window (report
`docs/dev/prefill-deadline-residual-w4-runaway-eta-24h.md`): all-reasons user
stall **159.992 s/h** (gate ≤ 6.06 s/h; V1 88.567; pre-lever control 180.692),
watchdog class **84** events, never-started 10/94 = 10.64 %, class per 1 000
admits 32.25 (user 22.65). **§ 2 refreshed** to the live **2026-12-04T09:15:55Z**
anchor (pid 8234, loaded build `3ed9f5cc8`, `reason=manual (no reason provided)`
— **unattributed**; **llama-server restarted**, new pid 8314). That restart's
delta over `ee9039b99` is `3ed9f5cc8` only and carries **no** proxy runtime
change, so it opens no behavioural window; it re-anchors the restart-free clock
to **2026-12-04T09:16:00Z** (earliest 24 h close 2026-12-05T09:16:00Z). V3
`LP-0MWM0CRPQ000E2LJ` is a **placeholder** re-arm to **2026-12-11T09:16:00Z**;
W4 clears the never-started fix's blocker so that fix can now proceed. Before
that: 2026-12-03T22:45Z — **§ 2 refreshed** to the live
2026-12-03T22:44:38Z anchor (pid 1601849, loaded build `ee9039b99` — the
per-host lease gauge fix `LP-0MX6NKOX0009YKU8`). The deploy carries **exactly
one** runtime change (the observability-only lease close pairing);
**llama-server was restarted** (old pid 850802 gone; new pid 1601942), so the
warm KV / prompt cache did **not** survive this anchor. The previous anchor ran
**25 h 0 m 21 s** restart-free (2026-12-02T21:44:17Z → 2026-12-03T22:44:38Z), so
**W4 `LP-0MWZDLRBH006XCPQ`'s ≥ 24 h window closed restart-free** at
2026-12-03T21:45:00Z and is measurable from the live log/archive (see § 3.1d).
**A fresh ≥ 24 h window opens at 2026-12-03T22:45:00Z** (earliest restart-free
close 2026-12-04T22:45:00Z); V3 `LP-0MWM0CRPQ000E2LJ` is a **placeholder**
re-arm to 2026-12-10T22:45:00Z and stays **blocked** on its never-started fix.
Before that: 2026-12-02T21:45Z — § 2 refreshed to the
2026-12-02T21:44:17Z anchor (pid 1241475, loaded build `6b036f043` — the
runaway-ETA lever `LP-0MWNRBUUX0015S4A`). That deploy carried **exactly one**
runtime change (the lever), opened W4's ≥ 24 h window at 2026-12-02T21:45:00Z,
and preserved llama-server (warm KV kept). Before that: 2026-12-02T00:05Z — **§ 2 fully refreshed** to the live
2026-12-02T00:02:19Z anchor (pid 850718, loaded build `0121e6a26` — the per-host
lease observability epic `LP-0MX3LRGWF008CTK0`). **2026-12-02T15:00Z —
`LP-0MVVLQMG1000843Q` measured the 2026-11-30 anchor's restart-free 24 h window
and closed as FIXED** (§ 3.1 row). The prior 2026-11-30T14:46:24Z
anchor's 24 h window closed restart-free at 2026-12-01T14:47:00Z, but its 7-day
V3 window was **truncated at ~33 h** by this deploy; V3 is re-armed to the new
anchor (§ 3.1c). Before that: 2026-11-30T21:30Z — **§ 2 refreshed** to the
2026-11-30T14:46:24Z anchor (pid 230038, loaded build `2373b5181`) after the
2026-11-29T23:41:37Z anchor's windows were **truncated** by a rapid restart
burst at 10:24–10:31Z and the attributed deploy restart at 14:46:24Z. The
`llama-server` backend was **restarted** at 14:46:27Z (old pid 3779734 gone), so
the warm KV/prompt cache did **not** survive this anchor. The stale § 2/§ 3.1a
entries that named the 2026-11-29 anchor are moved into the restart history.
Before that: 2026-11-30T00:00Z — § 2 refreshed to the 2026-11-29T23:41:37Z anchor
(pid 4126901, loaded build `e37e3da30`) by LP-0MX2HK2IQ003NS57; 2026-11-28 —
§ 3.1's LP-0MWSD6D24002J0K7 row marked **Done**; 2026-11-26T17:00Z — § 2 refreshed
to the 2026-11-26T10:17:48Z anchor (pid 2364780) by LP-0MWXSPO0G001MSW4. The
2026-11-25 window was **truncated at 23 h 10 m** by that restart — 50 minutes
short of a PASS — so no item may measure it. Earlier refreshes:
2026-11-25T11:15Z (the 2026-11-25 anchor, LP-0MWW0VZUU002E4MN) and
2026-11-22T12:00Z (restart rows for 2026-11-15/16/18/19 plus the post-fix
`slots_stale` window row from LP-0MWLZ68SF0052E7Z). Rows below § 3.1 that still
quote 2026-11-02/11-06 anchors are historical records, not live windows.
**2026-12-02 — § 3.1b corrected by LP-0MVZ9U8E7007AXPL:** the 2026-11-30 re-arm
of that item to an anchor-form window was wrong. A restart **before** a window
opens does not void it (§ 1), so the item's original arm
`2026-11-30T23:42:00Z → 2026-12-01T23:42:00Z` stood and was the only arm
satisfying its "window starts ≥ 24 h after the deploy" precondition. It was
measured (§ 3.4): the window is **invalid on its own AC4(a)** coverage gate.

This file is the single coordination record for restart-free measurement
windows. It exists because every one of the open verification items below needs
a **restart-free ≥ 24 h** production window, and **every deploy restarts the
proxy**, which resets the in-process residency/lease state those windows
measure. Left uncoordinated, concurrent verification items invalidate each
other's windows, and each invalidation costs a re-arm plus a wasted dispatched
session.

> **One window serves every measurement whose fix is already loaded.** Deploy
> **before** a window opens, never inside one. A restart inside a window still
> invalidates that window — this calendar reduces how often that happens; it
> does not license measuring across a restart.

Companion records:

- [`prefill-recovery-verification.md`](prefill-recovery-verification.md) — the
  24 h prefill-recovery measurement conventions and the deployed-anchor rule
  (*a pushed commit is not a deployed fix*).
- [`proxy-usage-evidence-windows.md`](proxy-usage-evidence-windows.md) — how to
  archive and regenerate the raw log segments a window depends on before
  rotation ages them out.
- [`../restart-frequency-analysis-LP-0MV9UNKVK007TN7E.md`](../restart-frequency-analysis-LP-0MV9UNKVK007TN7E.md)
  — restart-cause taxonomy and the attribution method reused below.
- `.worklog/downtime-coordination.json` — optional machine-readable mirror
  (currently `entries: []`; mechanism A does not require it).

---

## 1. The one rule

A measurement window is **restart-free** by definition. The window anchor is the
**proxy restart that loaded the fix**, and the window start is the **first whole
minute after that restart**, so the restart line itself sits outside the window.
Any subsequent `Starting LLama Proxy Server` marker inside the window — a deploy,
a mode switch, a `--restart`, a crash recovery — re-anchors the window at the
new restart and the partial window never yields a PASS.

Two consequences drive everything else in this file:

1. **Deploys batch before a window opens.** A deploy that would restart the
   proxy must land in the gap *between* windows, not inside one. The interval
   between app-wide deploys is the shared restart-free window.
2. **A restart is attributable.** Every `start-proxy.sh --restart` must carry
   `--reason "<item id>: <what is being deployed>"` so the restart line names
   the deploy and the affected windows instead of
   `source=manual actor=unknown reason=manual`. (Attribution logging itself is
   LP-0MVAPNC2900145RH.)

> **Textbook mutual invalidation (2026-11-02).** Two sessions deployed 72 s
> apart: pid 3684928 at `10:38:10` (the `9f3b9c06` starvation-fix deploy, no
> `--reason`) and pid 3698721 at `10:39:25` (the unloaded-model `/slots` skip,
> `--reason` given). The first deploy's window died before it reached two
> minutes. One batched restart would have served both.

---

## 2. Current restart-free anchor (live)

| Fact | Value |
|---|---|
| Running proxy | pid **2702940**, `ps -o lstart` **2026-12-22T00:52:49Z** (startup logged 2026-12-22T00:52:50Z; listening on :8000) |
| Restart attribution | `source=manual actor=unknown reason=LP-0MXXWGOKK004NA6U: change local slot count 2 -> 4 at the 655,360-token window (4 x 163,840) - opens post-change 24 h window LP-0MXXWGOKK004NA6U` — **attributed** (attribution timestamp `2026-12-22T00:52:50.937Z`); startup log `/tmp/proxy-startup-20261222T005243Z.log` holds exactly one `Proxy restart attribution` / `Application startup complete` pair |
| Loaded build | checkout tip at launch = **`0e09f2e57`** (`0e09f2e57f9e4c952afc5f4736247b21a0e9ec2e`, committed 2026-12-22T00:52:00Z; main checkout clean); carries the LP-0MXXWGOKK004NA6U slot-count change (`server.session_slot_pool_size: 4`) |
| Behaviour changes in the delta | The loaded build moves from `004defa43` to `0e09f2e57` (`004defa43..HEAD`, 2 commits): LP-0MXWSBUEK005W533 `f4eef96eb` (docs/state completion only) and LP-0MXXWGOKK004NA6U `0e09f2e57` — **one runtime-visible config change: `session_slot_pool_size: 2 -> 4` at the unchanged 655,360-token window** (derived: 4 x 163,840; routing clamp / effective warm threshold 159,744; tenancy bound 4) |
| llama-server | **restarted** (the parallel count changed, so the merged-config signature changed; warm KV / prompt cache not preserved): old pid `2221189` gone; new parent pid `2703042` (started 2026-12-22T00:52:52Z) and Qwen child pid `2703123` (started 00:52:55Z), `--parallel 4 --ctx-size 655360` |
| Checkout tip at refresh | `0e09f2e57` |
| Window start | **`2026-12-22T00:53:00Z`** — post-change 24 h window for **LP-0MXXWGOKK004NA6U** (§ 3.1m), first whole minute after the attribution, end `2026-12-23T00:53:00Z`; the **LP-0MXBEU254002A78F** window `2026-12-22T04:50:00Z → 2026-12-23T04:50:00Z` (§ 3.1l) stays armed (this restart is before its start) |
| Earliest a fresh 24 h window can close | **`2026-12-23T00:53:00Z`** (LP-0MXXWGOKK004NA6U window end; window `2026-12-22T00:53:00Z → 2026-12-23T00:53:00Z`, then LP-0MXBEU254002A78F at `2026-12-23T04:50:00Z`) |
| Earliest the 7-day window (V3) can close | no open V3 arm on this anchor (`LP-0MWM0CRPQ000E2LJ` is completed/in_review) |
| Restart-free so far | 2026-12-22T00:52:50Z → now (window clock from 00:53:00Z). The previous anchor (pid `2481995`, loaded build `004defa43`) ran 2026-12-21T04:49:00Z → 2026-12-22T00:52:50Z (~19 h 04 m), so its LP-0MXBEU254002A78F window had not opened/closed |
| Windows opened / settled by this anchor | **Opened:** **LP-0MXXWGOKK004NA6U** post-change 24 h window `2026-12-22T00:53:00Z → 2026-12-23T00:53:00Z` (§ 3.1m), measurement child `startOn` at the window end. **Kept armed:** **LP-0MXBEU254002A78F** post-change 24 h window `2026-12-22T04:50:00Z → 2026-12-23T04:50:00Z` (§ 3.1l) — this restart is before its start and does not void it (regime note: local geometry is 4 slots from 2026-12-22T00:53Z onward) |
| Supplementary archive (not the LP-0MVZ9U8E7007AXPL measured arm) | `~/proxy-usage-reports/residency-24h-2026-11-30_to-2026-12-01/raw` — the closed 24 h window `2026-11-30 14:47:00 → 2026-12-01 14:47:00` (8 segments: 6 `proxy.log*` incl. `proxy.log.2026-11-30_{14,20}` and `proxy.log.2026-12-01_{02,08,14}` + `proxy.log-2026-12-01_00.gz`, and `llama-server.log-2026-11-30/12-01.gz`), `SHA256SUMS` written, coverage **24.0 h (100 %)**. This is **not** the arm LP-0MVZ9U8E7007AXPL measured (that was its original `23:42` arm, § 3.4); kept as supplementary raw evidence only |
| Evidence archive for the closed 2026-11-27 windows | `~/proxy-usage-reports/residency-retention-2026-11-29/raw` — 16 segments (`proxy.log*` including the pre-restart rotation `proxy.log.2026-11-29_234135`, plus `llama-server.log-2026-11-27/28/29`) with `SHA256SUMS` verified by `gzip -t` + byte compare. Coverage check for `2026-11-27 21:25:00 → 2026-11-29 23:41:35`: **50.26 h measured of 50.28 h (99.9 %)**, two sub-minute seams (4 s at 21:25:25→21:25:29 and 17 s at 2026-11-28 03:25:17→03:25:34) |

> **The 2026-11-25 window is dead — do not measure it.** It was armed at
> `2026-11-25T11:08:00Z` for `2026-11-26T11:08:00Z`, but the proxy was restarted
> at `2026-11-26T10:17:48Z`, **23 h 10 m** in and 50 minutes before it closed.
> A partial window never yields a PASS (§ 1), so the items that had armed it are
> re-armed to this anchor in § 3.1 and the evidence for that day is a truncated
> run, not a measurement.

> ⛔ **Do not restart inside `2026-12-22T04:50:00Z → 2026-12-23T04:50:00Z`** —
> the post-change 24 h window opened by the 2026-12-21T04:49:00.823Z anchor
> (§ 3.1l) for LP-0MXBEU254002A78F. A restart inside it invalidates the window;
> never restart without `--reason "<item id>: <what>"` (§ 4.5).
>
> ⛔ **The `2026-12-19T22:06:00Z → 2026-12-20T22:06:00Z` window is dead — do
> not measure it.** It was opened for LP-0MXUAJSX2006C3ZT (and the batched
> LP-0MXU9A2RY006CGQS) by the 2026-12-19T22:05:07Z anchor, but three
> **unattributed** restarts on 2026-12-20 (`12:13:46Z`, `17:00:24Z`,
> `19:21:19Z`, all `source=manual actor=unknown reason=manual (no reason
> provided)`) landed inside it, truncating it ~14 h in. No re-measurement is
> taken from it; LP-0MXUAJSX2006C3ZT needs a fresh attributed anchor.
>
> ✅ **The `2026-12-17T21:55:00Z → 2026-12-18T21:55:00Z` window is closed and
> measured.** It ran restart-free: no `Starting LLama Proxy Server` / `Proxy
> restart attribution` / `Logging initialised` / `Shutting down` marker inside
> it. The next restart (`2026-12-18T21:59:59Z`, pid `1287165`, attributed to the
> operator after the window closed) landed **4 m 59 s after** the window closed
> and did not void it; the window is measured in § 3.4 (all three shares
> improved; LP-0MXBECQ8Z001UGBO). Never restart without
> `--reason "<item id>: <what>"` (§ 4.5).
>
> The earlier 2026-12-07 arm was truncated 59 minutes before it closed by
> **two unattributed restarts** (2026-12-08T20:26:39Z, 2026-12-08T20:27:29Z)
> which also loaded a tree with an **uncommitted, behaviour-changing
> `proxy/config.yaml`** (local `qwen3` disabled for `plan`/`author`) — the proxy
> served **remote dispatches only** from then until the 2026-12-17 anchor.
> V3 `LP-0MWM0CRPQ000E2LJ`, `LP-0MXB3EPG5006BEKC` (AC5) and
> `LP-0MXF3MD9I004QM3G` (AC1) remain **deferred to 2026-12-17T22:00:00Z**
> (`startOn`, producer hold cleared) and are not armed on this anchor (§ 3.1h).
>
> **The V3 measurement asserts the re-derived band**
> (`docs/dev/never-started-regression-band-2026-12-04.md`): never-started share
> ≤ 15.64 %, user-class stall-weighted ≤ 180.692 s/h, user-class
> `prefill_deadline` ≤ 0.138/h (the group-2 0.037/h figure is **superseded**),
> local share 14.91–24.91 %, admission refusals ≤ 21.05 %, ≥ 10 user-class
> aborts, and `prefill_queue_wait_exceeded` counted as its own bucket so a
> relabelling cannot pass as a reduction.

> **The 2026-11-27T21:25:28Z anchor's run is a completed, archived resource.**
> It ran **50 h 15 m** restart-free and its 48 h (V2) window closed before the
> 2026-11-29 deploy, so a restart after a window has closed does **not** void it
> (precedent: the 2026-11-19T19:36Z restart landed 9 h after a window closed and
> did not void it). **V2 remains measurable** from
> `~/proxy-usage-reports/residency-retention-2026-11-29/raw` (and is measured,
> § 3.4); only the **7-day** window (V3) was truncated, at 50 h 15 m of 7 d, and
> is re-armed.
>
> **W4 is NOT measurable from that archive.** The 2026-11-27 archive window
> **predates the runaway-ETA lever** (`6b036f043` was committed 2026-12-02T21:04Z),
> so it cannot satisfy W4's AC1. W4 is re-armed to the 2026-12-02T21:44:17Z lever
> deploy (§ 3.1d) — the earlier "measure W4 from the closed archive" plan is
> retired.

> **Available for reuse — producer decision pending.** The gating fix for
> **LP-0MWBZVU04007OII2** (group-3 validation, `01d89a19e`
> slot-before-admission) is an ancestor of the loaded build, but no anchor's
> `reason=` line has ever named that item. This anchor is available for it only
> with an explicit producer decision recorded on that item plus a row added
> below (§ 4.2); otherwise it takes a later attributed restart.
>
> **Closed 2026-12-04:** the live anchor is **not** available — V3's 7-day
> window is armed on it (§ 3.1f). That item must take a later attributed
> restart, after 2026-12-11T16:26:00Z.

> **Why the loaded build ≠ the checkout tip matters.** The proxy runs from a
> shared checkout whose `HEAD` moves when agents commit; the running process
> keeps the code it imported at start. Always record both (loaded build at the
> anchor and the tip at run time) — see
> [`prefill-recovery-verification.md`](prefill-recovery-verification.md#deployment-anchor--a-pushed-commit-is-not-a-deployed-fix).

### Restart history that has invalidated recent windows

Restarts since 2026-10-30 (from `Logging initialised … pid=` markers). Where the
attribution says `source=manual actor=unknown reason=manual`, the `--restart` was
run **without** `--reason`; the rest name their deploy:

| Restart (UTC) | pid | Note |
|---|---|---|
| 2026-10-30T10:35:09 | 3224511 | re-arm #3 arming restart |
| 2026-10-30T23:10:49 | 3797968 | LP-0MVVJYJQ9001I8QK deploy (post-deadline re-dispatch), `--reason` given |
| 2026-10-31T00:37:53 | 3938219 | **restart #2 — attributed below (AC3)** |
| 2026-10-31T00:41:57 | 3944027 | `/health` probe fix deploy (LP-0MVVCXUDZ007XID0 / ac8dc504) |
| 2026-10-31T14:36:12 | 6173 | manual, no reason |
| 2026-10-31T17:05:40 | 208037 | manual, no reason |
| 2026-10-31T23:10:08 | 752082 | manual, no reason |
| 2026-10-31T23:56:09 | 942578 | manual, no reason |
| 2026-11-01T13:12:53 | 1311467 | manual, no reason |
| 2026-11-01T13:17:50 | 1315877 | release-lag fix deploy (LP-0MVUVHBZH007INL1) |
| 2026-11-01T21:26:41 | 1487007 | manual, no reason |
| 2026-11-02T10:38:10 | 3684928 | LP-0MVZ2EPI3006Y0WN deploy of `9f3b9c06` (starvation fix) — `--reason` omitted, so manual/unknown |
| **2026-11-02T10:39:25** | **3698721** | **anchor of the 2026-11-02 refresh** — LP-0MVWBXDZA00494HK live verification (slices 2-3, unloaded-model `/slots` skip) |
| 2026-11-15T01:06:51 | 3122239 | manual, no reason (recovered from the retained segment) |
| 2026-11-16T15:20:49 | 3720326 | `reason=LP-0MW7V14DN007F127: group-2 validation restart (cold-regime ETA + deadline token capacity)` — the re-arm #6 anchor in § 3.4 |
| **2026-11-18T10:24:29** | **1789326** | **anchor of the post-fix `slots_stale` window** (§ 3.4) — `reason=LP-0MVVCO1N7004TNGY: deploy F3 shared /slots snapshot (156f3cd3d) + F4 age-derived slots_stale schema 8 (1aeca7059) + F5 residual attribution (d8ce36dc9)` |
| 2026-11-19T19:36:07 | 2765810 | manual, no reason — 9 h 11 m **after** that window closed, so it did not void it |
| 2026-11-22T13:47:45 | 3779655 | manual, no reason — loaded build `8d494d878`. Its own 24 h window `2026-11-22T13:47Z → 2026-11-23T13:47Z` **closed before** the next restart and is owned by **LP-0MWRR3ZUV008ADVB**; that item must measure before log retention prunes the segments (≈ 2026-11-29) |
| **2026-11-25T11:07:33** | **545169** | **anchor of the 2026-11-25 refresh** — `reason=LP-0MWRXFO0I005UBVM / LP-0MWSD6CEE0068T19: … batched with LP-0MWRWBJPP001Q5JX …`; llama-server preserved; loaded build `5ef9b5ebb`. **Truncated at 23 h 10 m** by the 2026-11-26T10:17:48Z restart: its `2026-11-25T11:08:00Z → 2026-11-26T11:08:00Z` window never closed restart-free, so it is **not** measurable |
| 2026-11-26T10:17:17 | 2364484 | **unattributed restart** — `reason=manual (no reason provided)`; the process was gone 32 s later (superseded by the launch below), so it served no window of its own. Recorded so the truncation chain is complete; the § 5 triage verdict is "superseded by the attributed 10:17:48Z deploy" |
| **2026-11-26T10:17:48** | **2364780** | **anchor of the 2026-11-26 refresh (§ 2)** — `reason=LP-0MWKQJHSM000CI6W label split deploy — V1 window LP-0MWM0CP4B001088M, 24 h restart-free`; llama-server adopted (warm cache preserved); loaded build `989358278` |
| 2026-11-27T21:25:28 | 2883701 | `reason=LP-0MWM0CPQN009SHJR retry-outcome deploy — opens V2 window LP-0MWM0CQDM004M2BQ, >=48h restart-free` — no restart between the 2026-11-26 anchor and this one, so the 2026-11-26 window closed restart-free; this anchor serves the re-arm #7 24 h slice `2026-11-27T21:26:00Z → 2026-11-28T21:26:00Z` (§ 3.4) and the open V2 ≥ 48 h window LP-0MWM0CQDM004M2BQ; loaded build `c9c3a2f`. **Outcome: ran restart-free 50 h 15 m (→ 2026-11-29T23:41:35Z).** Its V2 (≥ 48 h) window closed restart-free at 2026-11-29T21:26:00Z and its W4 (≥ 24 h) window at 2026-11-28T21:26:00Z — both stay measurable (log archive: `~/proxy-usage-reports/residency-retention-2026-11-29/raw`); its 7-day V3 window (LP-0MWM0CRPQ000E2LJ) was **truncated at 50 h 15 m** and is re-armed to the 2026-11-29 anchor (§ 3.1a) |
| **2026-11-29T23:41:37** | **4126901** | **anchor of the 2026-11-30 refresh (§ 2)** — `reason=LP-0MVZ9TQX4000DPTS: residency retention deploy (tenancy idle 180 s, tenant bound derived from slot pool, slot save/restore instrumentation) — re-anchors restart-free windows V2 … / V3 … / W4 …`; **llama-server preserved** (pid 3779734, up since 2026-11-22T13:47:48Z — warm KV kept); loaded build `e37e3da30`; pre-restart log kept as `proxy.log.2026-11-29_234135`. Adoption was rejected on the merged-config hash (expected: `config.yaml` effective values changed), the watchdog adopted the reachable server ~46 s later, and the signature file now records the current hash so later proxy-only restarts adopt cleanly. **Outcome: ran restart-free ~10 h 42 m (→ 2026-11-30T10:24:24Z)**, so its 7-day window (V3) was truncated and its pending `LP-0MVZ9U8E7007AXPL` 24 h window never opened |
| 2026-11-30T10:24:24 | 1943 | **start of a rapid restart burst** (no reason) — five restarts ~17 s apart (10:24:41 pid 3679, 10:24:58 pid 4482, 10:25:14 pid 5279, 10:25:32 pid 6084), then a manual restart at 10:31:20 pid 8946 (`reason=manual (no reason provided)`). Each graceful stop/start is logged (`Shutting down LLama Proxy Server` then `Starting LLama Proxy Server`). This burst is what truncated the 2026-11-29 anchor's windows; no item names it as a deploy |
| **2026-11-30T14:46:24** | **230038** | **anchor of the 2026-11-30T21:30Z refresh (§ 2)** — `reason=LP-0MW3ED85H001AX7Z live-probe verification`; **llama-server restarted** (old pid 3779734 gone; new pid 230116 at 14:46:27Z — warm KV/prompt cache **not** preserved); loaded build `2373b5181`; pre-restart log kept as `proxy.log.2026-11-30_144621`. The later commit `331352f56` is docs/tests/probe-script only, so a further restart now would load no runtime change |
| **2026-12-02T00:02:19** | **850718** | **anchor of the 2026-12-02T00:05Z refresh (§ 2)** — `reason=LP-0MX3LRGWF008CTK0: per-host lease observability deploy (status_schema_version 10) — re-anchors V3 LP-0MWM0CRPQ000E2LJ`; **llama-server restarted** (old pid 230116 gone; new pid 850802 — warm KV/prompt cache **not** preserved); loaded build `0121e6a26`; previous anchor ran ~33 h 16 m restart-free, so its 24 h window closed and is archived |
| **2026-12-02T21:44:17** | **1241475** | **anchor of the 2026-12-02T21:45Z refresh (§ 2)** — `reason=LP-0MWZDLRBH006XCPQ: deploy runaway-ETA lever (6b036f043, LP-0MWNRBUUX0015S4A projected-completion prefill bound) — opens W4 window >=24h restart-free`; **llama-server preserved** (pid 850802 — warm KV/prompt cache kept); loaded build `6b036f043`; pre-restart log rotated aside. Previous anchor ran ~21 h 42 m (→ 2026-12-02T21:44:17Z), so its 24 h window never closed; no live item was armed on it. **W4 opens here; V3 is a placeholder re-arm**. **Outcome: ran restart-free 25 h 0 m 21 s (→ 2026-12-03T22:44:38Z)**, so **W4's window closed restart-free** and is measurable |
| **2026-12-03T22:44:38** | **1601849** | **anchor of the 2026-12-03T22:45Z refresh (§ 2)** — `reason=LP-0MX6NKOX0009YKU8: deploy per-host lease gauge fix (ee9039b99) — live_local_leases true gauge; after W4 window closed 2026-12-03T21:45Z`; **llama-server restarted** (old pid 850802 gone; new pid 1601942 at 22:44:41Z — warm KV/prompt cache **not** preserved); loaded build `ee9039b99`. The delta over `6b036f043` carries exactly one runtime change — the observability-only lease gauge close pairing — so no new measurement window opens; W4's window closed before this restart and stays measurable |
| **2026-12-04T09:15:55** | **8234** | **anchor of the 2026-12-04T10:15Z refresh (§ 2)** — `reason=manual (no reason provided)` (**unattributed**); **llama-server restarted** (new pid 8314 at 09:15:57Z — warm KV/prompt cache **not** preserved); loaded build `3ed9f5cc8` (the only commit over `ee9039b99`, touching no proxy runtime/config file), so it opens **no** behavioural window; previous anchor (pid 1601849) ran **10 h 31 m 17 s** restart-free, so its fresh 24 h window never closed (no item was armed on it). **W4 `LP-0MWZDLRBH006XCPQ` measured** over its earlier closed window (§ 3.4); V3 was a placeholder re-arm to 2026-12-11T09:16:00Z |
| **2026-12-08T20:26:39** | *(superseded)* | `reason=manual (no reason provided)` — **unattributed**; superseded 50 s later by the restart below, so it served no window |
| **2026-12-08T20:27:29** | **3878400** | **anchor of the 2026-12-08T21:45Z refresh (§ 2)** — `reason=manual (no reason provided)` (**unattributed**); loaded build `b0ecf599d` **with an uncommitted behaviour-changing `proxy/config.yaml`** (local `qwen3` disabled for `plan`/`author` — proxy log shows remote-only dispatch since). It landed **59 m before** the `2026-12-07T21:25:00Z → 2026-12-08T21:25:00Z` 24 h windows closed, truncating them **and** V3's 7-day arm at **23 h 01 m**. **No re-arm taken** — see § 3.1h; V3, AC5 and AC1 items are held for a producer decision |
| **2026-12-07T21:23:59** | **3076712** | **anchor of the 2026-12-08T19:10Z refresh (§ 2)** — `reason=manual (no reason provided)` (**unattributed**, no `--reason`; § 5 triage applies); **llama-server restarted** (new pid 3076794 at 21:24:03Z); loaded build `1059511f2`. It landed **inside** the armed V3 7-day window and **truncated it at 3 d 4 h 59 m** (§ 3.1f → § 3.1g re-arm), and it is the first restart that loads the cheap-refusal conversion (`e502b24f5` … `48774f332`), so its delta is declared in § 2 and § 3.1g. Previous anchor (pid 151857) ran 3 d 4 h 59 m restart-free |
| **2026-12-04T16:25:02** | **151857** | **anchor of the 2026-12-04T16:30Z refresh (§ 2)** — `reason=LP-0MX91FJF10023JRN: deploy never-started release gate (babdafd08, LP-0MX91FB4U003EV5J local_dispatch_queue_wait_budget_seconds=45 + prefill_queue_wait_exceeded) — opens V3 7-day window LP-0MWM0CRPQ000E2LJ`; **llama-server restarted** (new pid 151937 at 16:25:08Z — the merged-config hash changed with the gate's new config key, so the warm KV/prompt cache did **not** survive); loaded build `babdafd08`. The delta over `3ed9f5cc8` carries **exactly one abort-path behaviour change — the gate** — plus one bounded status-endpoint commit (`fb439a478`, merged into `dev` before this item started; `GET /llama/local/status` fail-open reports the configured pool instead of 3 and no decision reads it). **V3 is armed for real here** (§ 3.1f): window `2026-12-04T16:26:00Z → 2026-12-11T16:26:00Z`. Previous anchor (pid 8234) ran **7 h 09 m 07 s** restart-free with no live window armed |

| **2026-12-17T00:53:16** | **210335** | **previous anchor at the 2026-12-17 refresh** — `reason=deploy f5da2238a: LP-0MXPF1E2N0025YFP, LP-0MXP2NSSP004ELU0, LP-0MXBBYCR8005SCNH, LP-0MXBBYHQJ004P07H, LP-0MXKM6FHG003LJK1, LP-0MX5CN15F003KJUR, LP-0MWM8BQ5H008N3WF`; loaded build `f5da2238a`; ran **~21 h 01 m** restart-free (→ 2026-12-17T21:54:38Z) |
| **2026-12-18T21:59:59** | **1287165** | **anchor of the 2026-12-18T22:20Z refresh (§ 2)** — `reason=operator-requested restart after fresh post-fix 24 h window LP-0MXBECQ8Z001UGBO closed (2026-12-17T21:55Z -> 2026-12-18T21:55Z) — deploys dev e1498d5b7 (LP-0MXRHC70A0063RQW min-ratio 0.45 + LP-0MXRHC78N009URL9 warm-prefix credit coverage)`; **landed 4 m 59 s after the window closed**, so it did not void the measured window (LP-0MXBECQ8Z001UGBO, § 3.4); **llama-server restarted** with the proxy — warm KV / prompt cache not preserved; loaded build `e1498d5b7` |
| **2026-12-19T22:05:00** | **1803076** | **anchor of the 2026-12-19T22:10Z refresh (§ 2)** — `reason=LP-0MXUPU8CY001RBTH: deploy warm-prompt admission-guard fix (LP-0MXUAIZFZ004KO2E, 5 commits) — opens post-deploy 24 h window LP-0MXUAJSX2006C3ZT; batched with LP-0MXU99WT60079XBW (loads LP-0MWM0CT2J006H0RX)`; attribution timestamp 2026-12-19T22:05:07Z; main checkout clean at `58d861ec6`; **llama-server preserved** (pid `1287310`, up since 2026-12-18T22:00:01Z — warm KV/prompt cache kept); loaded build `58d861ec6`; startup log `/tmp/proxy-startup-20261219T220505Z-1802965.log`; opened the fresh post-deploy 24 h window `2026-12-19T22:06:00Z → 2026-12-20T22:06:00Z` for LP-0MXUAJSX2006C3ZT (§ 3.1k), later **truncated** after ~14 h 08 m by the unattributed 2026-12-20T12:13:46Z restart |
| **2026-12-20T12:13:46** | **1976097** | **unattributed** — `reason=manual (no reason provided)`; loaded build `0eaa053c4`; llama-server preserved; landed inside the `2026-12-19T22:06:00Z → 2026-12-20T22:06:00Z` window, truncating it ~14 h in; superseded by the two 2026-12-20 restarts below |
| **2026-12-20T17:00:24** | **2153833** | **unattributed** — `reason=manual (no reason provided)`; superseded ~2 h 21 m later by the 19:21 restart; no window closed |
| **2026-12-20T19:21:19** | **2221098** | **unattributed** — `reason=manual (no reason provided)`; loaded build `0eaa053c4` (pre-fix — did not carry `004defa43`); llama-server restarted (pid `2221189`, up since 2026-12-20T19:21:21Z); ran ~9 h 27 m until the 2026-12-21T04:49:00Z deploy restart |
| **2026-12-21T04:49:00** | **2481995** | **anchor of the 2026-12-21T04:50Z refresh (§ 2)** — `reason=LP-0MXBETZGJ004QT8G / LP-0MXBEU254002A78F: deploy free-slot bound fix 004defa43 - opens post-change 24 h window LP-0MXBEU254002A78F`; attribution timestamp 2026-12-21T04:49:00.823Z; main checkout clean at `004defa43`; **llama-server preserved** (pid `2221189`, up since 2026-12-20T19:21:21Z); loaded build `004defa43`; startup log `/tmp/proxy-startup-20261221T044859Z-2481893.log`; opens the post-change 24 h window `2026-12-22T04:50:00Z → 2026-12-23T04:50:00Z` for LP-0MXBEU254002A78F (§ 3.1l) |
| **2026-12-22T00:52:50** | **2702940** | **anchor of the 2026-12-22T00:53Z refresh (§ 2)** — `reason=LP-0MXXWGOKK004NA6U: change local slot count 2 -> 4 at the 655,360-token window (4 x 163,840) - opens post-change 24 h window LP-0MXXWGOKK004NA6U`; attribution timestamp 2026-12-22T00:52:50.937Z; main checkout clean at `0e09f2e57`; **llama-server restarted** (parallel 2 -> 4; old pid `2221189` gone, new parent `2703042`, Qwen child `2703123`); loaded build `0e09f2e57`; startup log `/tmp/proxy-startup-20261222T005243Z.log`; opens the post-change 24 h window `2026-12-22T00:53:00Z → 2026-12-23T00:53:00Z` for LP-0MXXWGOKK004NA6U (§ 3.1m) and keeps LP-0MXBEU254002A78F's `04:50Z -> 04:50Z` window armed |
| **2026-12-17T21:54:38** | **742459** | **anchor of the 2026-12-17T21:55Z refresh (§ 2)** — `reason=LP-0MXS3FKOP0067Z1W: deploy residency refresh-path fix 1c213ffca — opens post-fix measurement window LP-0MXBECQ8Z001UGBO`; main checkout clean at `b34c4f407`; **llama-server preserved** (pid 3744891, up since 2026-12-15T20:19:34Z — warm KV/prompt cache kept); loaded build `b34c4f407` (carries `1c213ffca`, `c4d1caa36`, `b34c4f407`); startup log `/tmp/proxy-startup-20261217T215436Z-742353.log`; opens the fresh post-fix 24 h window `2026-12-17T21:55:00Z → 2026-12-18T21:55:00Z` for LP-0MXBECQ8Z001UGBO (§ 3.1j) |

---

## 3. The calendar — open measurement items (live snapshot 2026-12-21T04:50Z)

### 3.1 Items that require a restart-free ≥ 24 h window

`Window it expects` is the window the item currently records; where later
restarts have invalidated it, the re-arm the item now needs is stated. Per the
producer's **future-only** decision, **this item does not re-arm expired
windows** — the owning item's own re-arm cycle does, and points here as the
coordination record.

| Item | What it measures | Required deploy commit(s) | Window it expects | State / next action |
|---|---|---|---|---|
| **LP-0MVN44XB0009M33K** | 24 h AC4 resident-prefix admission (scheduling-attributed `prefill_deadline` drop ≥ 90 %) | loaded build at the 2026-11-27T21:25:28Z anchor = `c9c3a2f` (`LP-0MWM0CPQN009SHJR`) — carries the resident-prefix ladder, the 25k/180 s budgets and the `LP-0MWKWGLRT003AUG4` orphaned-marker fix | **measured** — re-arm #7 `2026-11-27T21:26:00Z → 2026-11-28T21:26:00Z` (see § 3.4) | **Done**: PASS, both AC6 gates unqualified — 0 scheduling-attributed of 8 deadline events (22 → 0); longest stalled lease-refusal window 58 s (max window 124 s) vs the 180 s bound; 0 wedge lines. See `slot-thrashing-investigation/findings.md` § *2026-11-28 Addendum (re-arm #7)* |
| **LP-0MVP7HX2S008IU57** | router-responder `GET /slots … 500 == 0` after the child-port discovery fix | `f58e8964` + `189864fc` (LP-0MVP7525P008RXMF, deployed 2026-10-26T21:01:42Z) | `2026-10-27T12:00Z → 2026-10-28T12:00Z` — **expired** | Superseded in practice by the `/health`-fix measurement (LP-0MVVLKPBM007F6U6, RED); needs an explicit disposition, not a fresh 24 h window |
| **LP-0MVVLQMG1000843Q** | writer-side sidecar pairing, ≥ 24 h post-deploy | `5c0f80f9` (LP-0MVVI8TEU006KTOZ, 2026-10-31T06:18:04Z) — in **every** build since 2026-11-02 | `2026-11-26T10:18:00Z → 2026-11-27T10:18:00Z` **closed restart-free** (the 2026-11-27T21:25:28Z restart landed 11 h after it closed), and the 2026-11-27 anchor's `2026-11-27T21:26:00Z → 2026-11-28T21:26:00Z` window is also closed and archived | **Measured 2026-12-02 — verdict FIXED** on the restart-free `2026-11-30T14:47:00Z → 2026-12-01T14:47:00Z` window (1912 `found` seeds, 553 `cache_state=restored` decisions, 0 snapshots in an endpoint subdirectory); see [`slot-ratio-restore-postfix-2026-12-01.md`](slot-ratio-restore-postfix-2026-12-01.md). No further re-arm needed |
| **LP-0MWSD6D24002J0K7** | re-measure the undatable share of `slots_stale` (target < 0.5 %) after the joiner-age fix | `aa6115bcc` (LP-0MWSD6CEE0068T19) **and** `5ef9b5ebb` (LP-0MWRWBJPP001Q5JX) — both ancestors of the loaded build `989358278` | **`2026-11-26T10:18:00Z → 2026-11-27T10:18:00Z`** — **measured 2026-11-28** (see § 3.4) | **Done**: MET — undatable share **4.47 % → 0.0368 %** (557/12,450 → 6/16,296), contract `slots_stale` 4.88 % → 0.0368 %, 0 over-age polls, agreement check 6 == 0 + 6. Record: `docs/dev/slots-stale-postfix-window-2026-11-26-to-27.md` |
| **LP-0MWRWBJPP001Q5JX** | post-deploy measurement of the measured-basis prefill calibration | `5ef9b5ebb` — an ancestor of the loaded build `989358278` | shares the `2026-11-26T10:18:00Z → 2026-11-27T10:18:00Z` window | **No separate window** (one window, many measurements). Its `2026-11-25` window was truncated with the others, so this anchor is the one that serves it |
| **LP-0MWRR3ZUV008ADVB** | 24 h before/after + regression band after the measured-basis ETA fix | `af0e39273` — in the **older** anchor build `8d494d878` (pid 3779655) | `2026-11-22T13:47Z → 2026-11-23T13:47Z` — **closed**, restart-free, and bounded by the later 2026-11-25 **and** 2026-11-26 restarts | Open: analyse the closed window before log retention (≈ 2026-11-29); no new window needed |
| **LP-0MWBZVU04007OII2** | group-3 validation: one attributed restart + ≥ 24 h restart-free window | `01d89a19e` — an ancestor of the 2026-11-26 loaded build `989358278` | **no reusable window** — `2026-11-25T11:08:00Z → 2026-11-26T11:08:00Z` was truncated at 23 h 10 m, and the 2026-11-26 anchor's `reason=` names LP-0MWKQJHSM000CI6W only | **Producer decision pending**: adopt the current anchor explicitly here, or take a later attributed restart that names this item |
| **LP-0MVU8003X0018WT8** | router-responder `GET /slots … 400 == 0` after the `?model=` fixes | LP-0MVU7ZZTH005FSFL slices (merged; record loaded build at anchor) | `earliest 2026-11-01T23:56Z` (based on the 2026-10-31T23:56 restart) — **superseded** | **Re-arm** to the current anchor (`→ 2026-11-03T10:39:25Z`) |
| **LP-0MVVCO1N7004TNGY** | `slots_stale` over 24 h (target < 5 %; measured 29.59 %) | F3 `156f3cd3d` + F4 `1aeca7059` + F5 `d8ce36dc9`, deployed by the 2026-11-18T10:24:29Z restart | `2026-11-18T10:25:00Z → 2026-11-19T10:25:00Z` — **measured** (see § 3.4) | **Done**: `slots_stale` **4.88 %** (608/12,450) at the 300 s ceiling; tightened 2 s reading 31.60 %. Outcome recorded by LP-0MWLZ68SF0052E7Z |
| **LP-0MVVXGMRN007NCJP** | re-measure the 24 h `slots_stale` window; record AC2 disposition | fix under LP-0MVVCO1N7004TNGY | `≥ 24 h` after that fix is deployed | **Blocked** on the parent fix |
| **LP-0MVZ2EPI3006Y0WN** | restart the proxy onto the starvation fix, then let ≥ 24 h elapse | `9f3b9c06` (LP-0MVW8S8DH008E4W4, 2026-11-02T09:12:09Z) — **deployed** by the 2026-11-02T10:38:10 restart | window anchored at the current restart: `2026-11-02T10:39:25Z → 2026-11-03T10:39:25Z` | **Deploy done**; verification carried by **LP-0MVZ4R2B20027XK3** (run-not-before 2026-11-03T10:39:24Z) |
| **LP-0MVZ4R2B20027XK3** | verify the ≥ 24 h restart-free window for the starvation fix | the build loaded at the 2026-11-02T10:39:24Z anchor (`9f3b9c06` present) | `2026-11-02T10:39:25Z → 2026-11-03T10:39:25Z` (run instant = window end) | Open; do **not** restart the proxy before 2026-11-03T10:39:24Z |
| **LP-0MVW8S8OZ00449YR** | post-change ≥ 24 h measurement (AC3/AC4) | fix from LP-0MVW8S8DH008E4W4 (`9f3b9c06`) | after the LP-0MVZ2EPI3006Y0WN anchor window closes | **Unblocked** once LP-0MVZ4R2B20027XK3's window closes; shares that window |
| **LP-0MVNBJWRH006V9Y6** | baseline prefill measurement capture (≥ 24 h + a matching complete night window) | record `git log -1` at the anchor (child of LP-0MVMHNUAR006SRZT) | ≥ 24 h plus a matching night | **Blocked** on the parent prefill work |
| **LP-0MVNBJYPM004UV56** | post-change latency/stability verification (≥ 24 h + a matching complete night window) | fix from the parent prefill work; record `git log -1` at the anchor | ≥ 24 h plus a night after the change | **Blocked** on the parent prefill work |
| **LP-0MVV1V213002QAIR** | contended-pricing abandoned-queue-wait share on a 24 h window | record `git log -1` at the anchor | 24 h baseline/after window | Open; arm against the current (or next) anchor |
| **LP-0MVV29XDW006VTWK** | restate the abandoned-wait baseline on a diurnally matched 24 h window | fix under LP-0MVV1V213002QAIR | 24 h | **Blocked** on the diagnosis/fix chain |
| **LP-0MVV29YP6006PLNP** | re-measure the 24 h post-fix abandoned-wait share | fix under LP-0MVV1V213002QAIR | 24 h after fix | **Blocked** on the diagnosis/fix chain |
| **LP-0MVVXGI490089OX5** | profile a 24 h window; name the dominant `/slots` refresh contributor | record `git log -1` at the anchor | 24 h window | Open (child of LP-0MVVCO1N7004TNGY); arm against the current/next anchor |

### 3.1a The 2026-11-27T21:25:28Z anchor's windows (settled by the 2026-11-29 deploy)

The 2026-11-29T23:41:37Z deploy (LP-0MVZ9TQX4000DPTS) landed **after** the
2026-11-27 anchor's short windows had closed, so only the long one lost its run.
This is the § 1 rule applied in its lenient direction: a restart *after* a window
closes does not void it, a restart *inside* it does. V3 and LP-0MVZ9U8E7007AXPL
were re-armed to the 2026-11-29 anchor here, then were **truncated again** by the
2026-11-30 restarts — see § 3.1b for their current re-arm.

| Item | Window it needs | State after the 2026-11-29T23:41:37Z deploy | Action |
|---|---|---|---|
| **LP-0MWM0CQDM004M2BQ** (V2, retry outcomes) | ≥ 48 h restart-free | **Closed restart-free**: `2026-11-27T21:26:00Z → 2026-11-29T21:26:00Z`, and the restart-free run extended to **50 h 15 m** (→ 2026-11-29T23:41:35Z), so a ≥ 48 h window up to 50 h 15 m is measurable | **Measured 2026-12-01** over `2026-11-27T21:26:00Z → 2026-11-29T23:41:30Z` (**50.258 h**, 12 archived segments, 0 in-window restarts/deaths/self-heals): 196 aborts, 98.5 % retried, 96.4 % reached a first byte, abort→first-byte p50 21.3 s / p95 4 564.9 s, retry route local 57.7 % / remote 42.3 %, user stall **187.133 s/h**. Record: `docs/dev/prefill-deadline-residual-v2-retry-outcomes-48h.md`. **Not re-armed**; `startOn` stays `2026-11-29T21:26:00Z` (already elapsed). Unaffected by the later 2026-11-30 restarts (already closed) |
| **LP-0MWZDLRBH006XCPQ** (W4, runaway-ETA lever) | ≥ 24 h restart-free | The `2026-11-27T21:26:00Z → 2026-11-28T21:26:00Z` archive window **predates the lever** (`6b036f043` was committed 2026-12-02T21:04Z), so it **cannot** satisfy W4's AC1 (`lever commit is an ancestor of the running tree`). The 2026-11-29 "measure the closed window" plan is **retired** | **Measured 2026-12-04** over `2026-12-02T21:45:00Z → 2026-12-03T21:45:00Z` (24.0 h, 0 in-window restarts): user stall **159.992 s/h** (gate ≤ 6.06; V1 88.567; pre-lever control 180.692), class **84** events (user 59), never-started 10/94 = 10.64 %, class per 1 000 admits 32.25 (user 22.65). Record: `docs/dev/prefill-deadline-residual-w4-runaway-eta-24h.md`. Not re-armed; `startOn` stays `2026-12-03T21:45:00Z` (already elapsed) |
| **LP-0MWM0CRPQ000E2LJ** (V3, never-started aborts) | **7-day** restart-free | **Truncated at 50 h 15 m of 7 d** (window would have closed 2026-12-06T21:26:00Z) | Re-armed to the 2026-11-29 anchor here, then **truncated again** at ~10 h 42 m by the 2026-11-30 restarts — see **§ 3.1b** for the current re-arm |
| **LP-0MVZ9U8E7007AXPL** (residency-retention 24 h post-deploy) | 24 h after deploy, window starting ≥ 24 h after it | Deploy satisfied by this restart (loaded build `e37e3da30`, effective values read back from the startup log and the live `/metrics` counters) | Armed to `2026-11-30T23:42:00Z` here. § 3.1b re-armed it to the 14:46:24Z anchor on the assumption that the 2026-11-30 restarts voided this arm, but they landed *before* it opened, which § 1 does not treat as a truncation — **this is the arm that was measured** (2026-12-02; AC4(a) failed). See **§ 3.1b** and § 3.4 |

### 3.1b The 2026-11-29T23:41:37Z anchor's windows (settled by the 2026-11-30 restarts)

The 2026-11-30 proxy restarts (a rapid burst at 10:24–10:31Z and the attributed
deploy restart at 14:46:24Z) landed **inside** the 2026-11-29 anchor's windows,
voiding them. Per § 1, the affected items are re-anchored to the live
2026-11-30T14:46:24Z anchor (§ 2):

| Item | Window it needs | State after the 2026-11-30 restarts | Action |
|---|---|---|---|
| **LP-0MWM0CRPQ000E2LJ** (V3, never-started aborts) | **7-day** restart-free | **Truncated at ~10 h 42 m of 7 d** (2026-11-29T23:42:00Z → 2026-11-30T10:24:24Z, then the 14:46:24Z restart) | **Re-armed** to the live anchor: window start `2026-11-30T14:47:00Z`, earliest close **`2026-12-07T14:47:00Z`**; `startOn` updated, AC6 re-anchoring comment recorded |
| **LP-0MVZ9U8E7007AXPL** (residency-retention 24 h post-deploy) | 24 h after deploy, window starting ≥ 24 h after it | **Measured 2026-12-02** on its original arm `2026-11-30T23:42:00Z → 2026-12-01T23:42:00Z` (deploy + 24 h, restart-free). The 14:46:24Z anchor-form window re-arm here was **wrong**: that replacement starts 15 h 05 m after the deploy and inside the anchor's cold-KV warm-up, so it cannot satisfy precondition 3, and a restart *before* a window opens does not void the original arm (§ 1) | **Done — window VALID, primary metric MET**: local tokens +51.8 %, AC4(a) **met at 8.58 %** on the producer-confirmed *measurable* denominator (1.84 % over all decisions published as context); secondary GPU busy 45.7 % (−20.7 pp) not met. No re-run required. Record: [`residency-retention-postdeploy-window-2026-11-30-to-12-01.md`](residency-retention-postdeploy-window-2026-11-30-to-12-01.md) |

### 3.1c The 2026-11-30T14:46:24Z anchor's windows (settled by the 2026-12-02 deploy)

The 2026-12-02T00:02:19Z deploy restart (attributed to `LP-0MX3LRGWF008CTK0`)
landed **after** the 2026-11-30 anchor's 24 h window had closed restart-free, but
**inside** its 7-day V3 window, voiding V3. Per § 1, the affected items are
re-anchored to the live 2026-12-02T00:02:19Z anchor (§ 2):

| Item | Window it needs | State after the 2026-12-02 restart | Action |
|---|---|---|---|
| **LP-0MWM0CRPQ000E2LJ** (V3, never-started aborts) | **7-day** restart-free | **Truncated at ~33 h 16 m of 7 d** (2026-11-30T14:47:00Z → 2026-12-02T00:02:19Z) | **Re-armed** to the live anchor: window start `2026-12-02T00:03:00Z`, earliest close **`2026-12-09T00:03:00Z`**; `startOn` updated, re-anchoring comment recorded |
| **LP-0MVZ9U8E7007AXPL** (residency-retention 24 h post-deploy) | 24 h post-deploy, ≥ 24 h after deploy | **Already measured 2026-12-02 on its original `2026-11-30T23:42:00Z → 2026-12-01T23:42:00Z` arm** (deploy + 24 h, restart-free) and **credited** — window VALID, primary metric met, AC4(a) met at 8.58 % of *measurable* decisions (§ 3.1b/§ 3.4). The `2026-11-30T14:47:00Z → 2026-12-01T14:47:00Z` segments are supplementary evidence only (archived 100 %), not this item's measured arm | No action from this restart; no re-run required |

### 3.1d The 2026-12-02T21:44:17Z anchor's windows (the runaway-ETA lever deploy; W4 closed restart-free)

The 2026-12-02T21:44:17Z restart (pid `1241475`, loaded build `6b036f043`)
deployed the **runaway-ETA lever** `LP-0MWNRBUUX0015S4A` — the only runtime
change in the delta over `0121e6a26`. It truncated the 2026-12-02T00:02:19Z
anchor's placeholder V3 7-day arm at ~21 h 42 m (that arm never had its own fix
deployed), and it opens W4's window:

| Item | Window it needs | State after the 2026-12-02T21:44:17Z deploy | Action |
|---|---|---|---|
| **LP-0MWZDLRBH006XCPQ** (W4, runaway-ETA lever) | **≥ 24 h** restart-free | **Closed restart-free** — the anchor ran 25 h 0 m 21 s (2026-12-02T21:44:17Z → 2026-12-03T22:44:38Z), so the window `2026-12-02T21:45:00Z → 2026-12-03T21:45:00Z` is measurable from the live log/archive; the 2026-12-03T22:44:38Z restart landed **after** it closed | **Measured 2026-12-04** from the live log/archive (restart-free evidence: no `Starting LLama Proxy Server` line between 2026-12-02T21:45:00Z and 2026-12-03T21:45:00Z). User stall **159.992 s/h**; record: `docs/dev/prefill-deadline-residual-w4-runaway-eta-24h.md` (§ 3.4) |
| **LP-0MWM0CRPQ000E2LJ** (V3, never-started aborts) | **7-day** restart-free | Truncated at ~21 h 42 m of 7 d (2026-12-02T00:03:00Z → 2026-12-02T21:44:17Z), **before its fix was deployed** (the never-started fix LP-0MWM0CR18001SB1U is blocked on W4) | **Placeholder re-arm** to this anchor: window start `2026-12-02T21:45:00Z`, earliest close **`2026-12-09T21:45:00Z`**. Will be re-armed again when its fix deploys |
| **LP-0MVZ9U8E7007AXPL** (residency-retention 24 h post-deploy) | 24 h post-deploy | Already measured/credited on its own arm (§ 3.4) | No action |

### 3.1e The 2026-12-03T22:44:38Z anchor's windows (the lease gauge fix deploy)

The 2026-12-03T22:44:38Z restart (pid `1601849`, loaded build `ee9039b99`)
deployed the **per-host lease gauge fix** `LP-0MX6NKOX0009YKU8` — the only
runtime change in the delta over `6b036f043` (`c465d5ac0`/`41009711d`/`ee9039b99`
are tests/docs). It is **observability-only**: `proxy.lease_hosts` is read only
by `handlers.local_lease_hosts_stats()` for `/llama/local/status`; no
admission, queue or routing decision reads it. It therefore opens **no new
measurement window**, and it landed **after** W4's window closed (so W4 stays
measurable, § 3.1d). The verify-live check after one completed local dispatch
showed `192.168.0.191 live=0 opened=1 closed=1` and `unknown live=0 opened=1
closed=1` — `opened == live + closed` per host, `live` back to 0.

| Item | Window it needs | State after the 2026-12-03T22:44:38Z deploy | Action |
|---|---|---|---|
| **LP-0MX6NKOX0009YKU8** (per-host lease gauge fix) | none — observability-only | **Deployed and verified live**; opens no window | None (no behavioural window; the leak's own red-green test is the contract) |
| **LP-0MWM0CRPQ000E2LJ** (V3, never-started aborts) | **7-day** restart-free | Placeholder re-arm — unchanged state (its own fix LP-0MWM0CR18001SB1U is still blocked on W4) | **Placeholder re-arm** to this anchor: window start `2026-12-03T22:45:00Z`, earliest close **`2026-12-10T22:45:00Z`**. **Settled 2026-12-04** — V3 is now armed for real on the never-started gate deploy (§ 3.1f) |
| **LP-0MWZDLRBH006XCPQ** (W4, runaway-ETA lever) | ≥ 24 h restart-free | **Window closed restart-free** before this restart (25 h 0 m 21 s run) | **Measured 2026-12-04** (§ 3.1d / § 3.4) — unaffected by this restart |
| **LP-0MVZ9U8E7007AXPL** (residency-retention 24 h post-deploy) | 24 h post-deploy | Already measured/credited on its own arm (§ 3.4) | No action |

### 3.1f The 2026-12-04T16:25:02Z anchor — the never-started release gate deploy (V3 armed)

The 2026-12-04T16:25:02Z restart (pid `151857`, loaded build `babdafd08`)
deployed the **pre-start release gate** `LP-0MX91FB4U003EV5J` — the abort-path
change that stops releasing a local dispatch **before the backend has started
its task**: the prefill attrition cuts are suppressed while the task is not
started, and a dispatch is released only when the explicit
`local_dispatch_queue_wait_budget_seconds` (45 s) expires, under the distinct
reason `prefill_queue_wait_exceeded`. The deploy is recorded in
[`never-started-gate-deploy-2026-12-04.md`](never-started-gate-deploy-2026-12-04.md)
and its band in
[`never-started-regression-band-2026-12-04.md`](never-started-regression-band-2026-12-04.md).

The delta over the previous loaded build `3ed9f5cc8` carries **exactly one
abort-path behaviour change** (the gate). One further runtime-visible commit
arrived on `dev` before this item through the merge `bc2a7dfc1`: `fb439a478`,
which changes two cold/idle **fail-open branches** of `GET /llama/local/status`
so they report the configured pool (2) instead of a hardcoded 3. No admission,
queue, routing or abort decision reads that endpoint, so no measured figure
moves; it is recorded as a deviation because AC2's wording asks for a delta
with nothing else runtime-visible.

| Item | Window it needs | State after the 2026-12-04T16:25:02Z deploy | Action |
|---|---|---|---|
| **LP-0MWM0CRPQ000E2LJ** (V3, never-started aborts) | **7-day** restart-free | **TRUNCATED at 23 h 01 m** by the two unattributed 2026-12-08T20:26/20:27 restarts, which also disabled local `qwen3` for the served models in an uncommitted config | **NO RE-ARM — held for a producer decision** (§ 3.1h): a re-arm would certify a remote-first regime in which P1–P7 do not describe the system |
| **LP-0MWZDLRBH006XCPQ** (W4, runaway-ETA lever) | ≥ 24 h restart-free | Already measured over its own closed window (§ 3.1d / § 3.4) | No action — unaffected by this restart |
| **LP-0MVZ9U8E7007AXPL** (residency-retention 24 h post-deploy) | 24 h post-deploy | Already measured/credited on its own arm (§ 3.4) | No action |
| **LP-0MWBZVU04007OII2** (group-3 validation) | one attributed restart + ≥ 24 h | This anchor is **not** available — V3 owns it | Needs a later attributed restart, after 2026-12-11T16:26:00Z |

### 3.1g The 2026-12-07T21:23:59Z anchor — V3 re-armed after an unattributed restart (co-loaded delta declared)

**Why this section exists.** The 2026-12-04T16:25:02Z arm of V3
(`2026-12-04T16:26:00Z → 2026-12-11T16:26:00Z`, § 3.1f) ran restart-free for
**3 d 4 h 59 m** and was truncated by a restart at
**2026-12-07T21:23:59Z** (pid `3076712`) whose attribution reads
`source=manual actor=unknown reason=manual (no reason provided)` — **no
`--reason`**, so § 5 triage applies and the deploy that it actually carried is
identified from the checkout instead: HEAD `1059511f2` (2026-12-07T21:23:22Z).
Per § 1 a partial window never yields a PASS, and per § 4.6 the affected item is
re-armed to `last restart + 7 d`.

| Fact | Value |
|---|---|
| Anchor restart | **2026-12-07T21:23:59Z**, pid **3076712**; `Starting LLama Proxy Server` 21:24:01,987; **llama-server** restarted with it (pid 3076794, 21:24:03Z) |
| Loaded build | **`1059511f2`** — carries the never-started gate `babdafd08` as an ancestor, so V3's own fix is still loaded |
| Window | start **`2026-12-07T21:25:00Z`**, earliest close **`2026-12-14T21:25:00Z`** (7 d), restart-free; `startOn` = `2026-12-14T21:25:00Z` |
| Prior arm | truncated at **3 d 4 h 59 m** (2026-12-04T16:26:00Z → 2026-12-07T21:23:59Z); the never-started fix's own 24 h and the earlier W4/V2 windows are unaffected — they closed earlier |
| Band | unchanged: the 2026-12-04 re-derivation (`docs/dev/never-started-regression-band-2026-12-04.md`) — P1 never-started share ≤ 15.64 %, P2 user stall ≤ 180.692 s/h, P3 user `prefill_deadline` ≤ 0.138/h, P4 local share 14.91–24.91 %, P5 refusals ≤ 21.05 %, P6 ≥ 10 user-class aborts, P7 `prefill_queue_wait_exceeded` as its own bucket |

**Declared confound — the anchor is not a single-change anchor.** The delta from
`babdafd08` to `1059511f2` carries **14 runtime commits**, not one:

- **cheap-refusal conversion** `LP-0MX4UR1ET006Q4XF` (`e502b24f5` … `48774f332`,
  `c92867516`): sidecar writer coverage, residency-refusal attribution, and
  **verified-idle foreign-lease reuse at the concurrency gate** — the last one
  changes exactly what P4 (local share) and P5 (admission refusals) measure;
- admission reserve / occupant lease ceiling, prefill-ETA pricing, the Prometheus
  guard and dispatch pacing (`392ab221e`, `df1fd5063`, `acfcee113`, `3d95ff4b0`,
  `ebfef9e74`, `2abcd406b`, `a1379d45b`, `0eb707db9`).

Consequences the V3 report **must** carry:

1. **P4/P5 are confounded by design.** The co-loaded conversion is *intended* to
   raise local share and lower refusals. A P4 reading above `24.91 %` must be
   attributed to the cheap-refusal conversion, not silently reported as a V3
   failure — and P5 is one-sided, so fewer refusals is favourable. If P4/P5
   move, the band should be **re-derived** against the co-loaded regime before
   V3's verdict is asserted, and the re-derivation recorded on the item.
2. **P1/P2/P3/P6/P7 remain the never-started assertions**, but the admission
   mix they sit on changed (more local admissions ⇒ more abort opportunities),
   so the report states the local-admission volume alongside them.
3. **The anchor is unattributed**, so the report names the loaded build
   (`1059511f2`), the pid and `ps -o lstart` as the provenance, and cites this
   section for why the restart happened rather than inventing a `--reason`.
4. Re-arming this anchor **does not** reopen V3's fix: `babdafd08` is an
   ancestor of the loaded build, which the arming checklist requires.

### 3.1h The 2026-12-08T20:27:29Z restarts — **no arm taken** (regime change under an uncommitted config)

**What happened.** Two unattributed restarts, `2026-12-08T20:26:39Z` and
`2026-12-08T20:27:29Z` (live pid `3878400`), landed **59 minutes before** both
24 h windows opened on the 2026-12-07 anchor closed, and 6 d 59 m before V3's
arm would have closed. Loaded build `b0ecf599d` (docs/tests only over
`1059511f2`), but the working tree carried an **uncommitted `proxy/config.yaml`**
that comments out the `local-qwen3` provider for the `plan` and `author` models.
The proxy log shows **remote dispatches only** since (≈ 250 requests, zero
`[local]`).

**Producer decision (2026-12-08T22:15Z) — the disablement is intended and
temporary; measure in 9 days.** The operator confirmed that disabling
`local-qwen3` for `plan`/`author` is deliberate and temporary. Consequence for
this file: nothing is armed now, and the three affected items carry
`startOn 2026-12-17T22:00:00Z` with their producer hold **cleared** — so `wl` /
`implement.py drive` will pick them up on that date, not before. Whoever runs
them then:

- measures **whatever regime is live at that moment** and states it explicitly
  (loaded build, anchor pid, and whether local dispatch is enabled for
  `plan`/`author`);
- if local dispatch is **still** disabled, the local-share / refusal /
  cold-local-share figures are not comparable to the 2026-12-04 band and must be
  reported as a remote-first reading, with the band re-derivation raised on the
  item rather than silently applied;
- does not re-arm or re-open V3's 7-day span unless a restart-free span of at
  least the asserted length actually exists at run time.

**Why no re-arm was taken at 21:45Z (§ 3.1h is the deliberate departure from
§ 4.6).** § 4.6 exists
to preserve a *measurable* claim after an unavoidable restart. Re-arming here
would preserve nothing: the items affected assert **local-share, refusal-count
and cold-local-share** figures, and those quantities no longer describe the
system while local dispatch is off for the served models. V3 has also now been
truncated five times in three days (2026-11-29, 11-30 ×2, 12-02, 12-04→12-07,
12-07→12-08), so a sixth mechanical arm would produce another dead window rather
than evidence.

**Held for a producer decision** (`needsProducerReview = true`):

| Item | Why held | What unblocks it |
|---|---|---|
| **`LP-0MWM0CRPQ000E2LJ`** (V3 7-day never-started) | P4/P5 + event base depend on local dispatch; 7-day restart-free is unachievable while unattributed restarts keep resetting the clock | Either a committed config + explicit 7-day **deploy freeze** with an attributed restart, or a **method change** (restart-aware segmentation of the log rather than one contiguous span) |
| **`LP-0MXB3EPG5006BEKC`** (AC5 union-busy ≥ 24 h) | local share / idle headroom / cold-local share are the AC's core numbers | The deploy that restores the intended routing, then a restart-free 24 h window on a **committed** config |
| **`LP-0MXF3MD9I004QM3G`** (AC1 seed-hit ≥ 90 %) | `slot_ratio_seed` population collapses with local dispatch off | Same deploy; the convertible denominator from `slot-sidecar-convertibility-2026-12-05.md` applies unchanged afterwards |

**Rule for the next session.** Do not arm, and do not measure, until the config
in the working tree is either committed or reverted **and** the restart that
loads it carries `--reason "<item id>: <what>"` (§ 4.5). A restart-free window on
an uncommitted config certifies nothing.

**Outcome (2026-12-18) — finding, no arm.** The config was committed (local
`qwen` dispatch enabled for `plan`/`author`) and the `2026-12-17T21:54:38Z`
restart was attributed (`LP-0MXS3FKOP0067Z1W`). V3's declared 7-day arm stayed
void, and no ≥ 7-day restart-free span existed at run time (longest retained
gap 24.35 h), so the live regime was recorded as a 24 h finding on
`2026-12-17T21:55:00Z → 2026-12-18T21:55:00Z` (loaded build `b34c4f407`): P1
never-started share 35.06 % (not met), P2/P3/P5/P6/P7 met, P4 26.75 % outside
the band and attributed to the co-loaded cheap-refusal conversion. Record:
[`prefill-deadline-residual-v3-never-started-7d.md`](prefill-deadline-residual-v3-never-started-7d.md).
No re-arm taken.

### 3.1i The 2026-12-10T20:59:40Z anchor — the residency slot-ownership deploy

The `2026-12-10T20:59:40Z` restart (pid `853824`, loaded build
`25d036ccb75fa414189c031c84c695ddfdb8c228`) deployed the three slot-ownership
fixes — LP-0MXHNBSR0001E88G (`7e4a863de`), LP-0MXHNB0N2002WBOT (`209360296`) and
LP-0MXHNBJYD008YTRO (`25d036ccb`) — that had all merged on `dev` while the
pre-fix process (pid `387897`, started `2026-12-10T08:08:47Z`) kept serving. It
is the restart that makes the post-fix metric observable at all:
`id_slot_pinned` had never appeared in the corpus before it.

Provenance, attribution line, `id_slot_pinned` evidence and the deploy probe are
recorded in
[`residency-slot-ownership-deploy-2026-12-10.md`](residency-slot-ownership-deploy-2026-12-10.md).
The `--reason` names LP-0MXI1CNZ7009SYNX, and the startup log
(`/tmp/proxy-startup-20261210T205940Z-853649.log`) holds exactly one
`Proxy restart attribution` / `Application startup complete` pair.

| Item | Window it needs | State after the 2026-12-10T20:59:40Z deploy | Action |
|---|---|---|---|
| **LP-0MXHNC12Y0028IQ7** (re-measure residency, make the report honest) | **≥ 24 h** restart-free | **Opened** — window `2026-12-10T21:00:00Z → 2026-12-11T21:00:00Z`, `startOn` set to the end | Measure from the recorded anchor; do not restart inside the window |
| **LP-0MWBZVU04007OII2** (group-3 validation) | one attributed restart + ≥ 24 h | **Anchor available** — the attributed restart it asks for exists | Stays held on its producer review (`needsProducerReview`), not on an anchor |
| **LP-0MWM0CRPQ000E2LJ** (V3, 7-day restart-free) | 7-day restart-free | No arm open (§ 3.1h took none); the restart settles nothing | No re-arm — `startOn` remains `2026-12-17T22:00:00Z` |
| **LP-0MXB3EPG5006BEKC**, **LP-0MXF3MD9I004QM3G** (24 h post-deploy) | ≥ 24 h post-deploy | Unaffected — both still armed for `2026-12-17T22:00:00Z`, 7 days after this anchor | No action |

The window start is the **first whole minute after** the attribution
(`20:59:41`), per the lesson in § 3.4: pinning the raw instant would put the
anchor's own `Logging initialised … pid=853824` line inside the window.

### 3.1j The 2026-12-17T21:54:38Z anchor — the residency refresh-path fix deploy

The `2026-12-17T21:54:38Z` restart (pid `742459`, loaded build `b34c4f407`)
deployed the residency refresh-path hardening fix `1c213ffca`
(LP-0MXBECO6U003HK6O, Option 2: `_periodic_broadcast_loop()` polls `/slots` with
a budget-aware timeout — half the remaining 5.0 s residency freshness budget,
clamped to [0.5 s, 5.0 s]) that had merged on `dev` at 2026-12-17T20:07:06Z
while the pre-fix process (pid `210335`, started `2026-12-17T00:53:16Z`, loaded
build `f5da2238a`) kept serving. The deploy was made by **LP-0MXS3FKOP0067Z1W**
from the clean main checkout at `b34c4f407` (which also contains the report
attribution `c4d1caa36` and docs `b34c4f407`).

Provenance: `Proxy restart attribution: source=manual actor=unknown
reason=LP-0MXS3FKOP0067Z1W: deploy residency refresh-path fix 1c213ffca — opens
post-fix measurement window LP-0MXBECQ8Z001UGBO` in startup log
`/tmp/proxy-startup-20261217T215436Z-742353.log` (one attribution /
`Application startup complete` pair); `llama-server` preserved (pid `3744891`,
up since 2026-12-15T20:19:34Z); health probe at deploy showed `status=healthy`,
`llama_server_running=true`, `tts_server_running=true`,
`tts_server_healthy=true`, `slots_stale=false`.

| Item | Window it needs | State after the 2026-12-17T21:54:38Z deploy | Action |
|---|---|---|---|
| **LP-0MXBECQ8Z001UGBO** (fresh 24 h re-measurement of the three residency shares) | **≥ 24 h** restart-free post-fix | **Measured** — window `2026-12-17T21:55:00Z → 2026-12-18T21:55:00Z` closed restart-free (0 in-window restart markers, 24.0 h coverage complete, 6 proxy segments); `measured_ratio_share_measurable` **8.58 % → 99.9 %** (3,422 / 3,425), `stale_view` **19.6 % → 0.06 %** (3 / 5,035), `no_prior_measurement` **24.1 % → 0.02 %** (1 / 5,035); dominant cause `refresh_stalled` **83.1 % of `stale_view` → 0 %**, verdict **improved** / consistent with the refresh-path mechanism. `startOn` cleared | **No action** — record: [`residency-retention-postfix-window-2026-12-17-to-12-18.md`](residency-retention-postfix-window-2026-12-17-to-12-18.md) (see § 3.4) |
| **LP-0MWM0CRPQ000E2LJ** (V3, 7-day restart-free) | 7-day restart-free | No arm open (§ 3.1h took none); the restart settles nothing | No re-arm — `startOn` remains `2026-12-17T22:00:00Z` |
| **LP-0MXB3EPG5006BEKC**, **LP-0MXF3MD9I004QM3G** (24 h post-deploy AC5/AC1) | ≥ 24 h post-deploy | Unaffected — still armed for `2026-12-17T22:00:00Z` | No action |

### 3.1k The 2026-12-19T22:05:00Z anchor — the warm-prompt admission-guard deploy (batched with LP-0MWM0CT2J006H0RX)

The `2026-12-19T22:05:00Z` restart (attribution `2026-12-19T22:05:07Z`, pid
`1803076`, loaded build `58d861ec6`, clean main checkout) deployed the
warm-prompt admission-guard fixes of epic **LP-0MXUAIZFZ004KO2E** (`9166f487b`
LP-0MXUB6XBL009R0HK, `3853361ad` LP-0MXUAJQ0I0089QB8, `79e56c30d`
LP-0MXUAJQS60060IO4, `6caafbae1` LP-0MXUAJS6G005RHW3, `58d861ec6`
LP-0MXUAJRHO005ROMN) and, batched in the same restart at the operator's
"restart at 22:05" direction, the conservative unmeasured-residency pricing
**LP-0MWM0CT2J006H0RX** (`5233dab02`, deploy item LP-0MXU99WT60079XBW). The
deploy was carried out by **LP-0MXUPU8CY001RBTH** after the 2026-12-19T22:00:00Z
gate (the previous anchor's 24 h window had closed).

Provenance: `Proxy restart attribution: source=manual actor=unknown
reason=LP-0MXUPU8CY001RBTH: …` in startup log
`/tmp/proxy-startup-20261219T220505Z-1802965.log` (one attribution /
`Application startup complete` pair); `llama-server` preserved (pid `1287310`,
up since 2026-12-18T22:00:01Z); health probe at deploy showed `status=healthy`,
`llama_server_running=true`, `tts_server_running=true`,
`tts_server_healthy=true`, `slots_stale=false`.

| Item | Window it needs | State after the 2026-12-19T22:05:00Z deploy | Action |
|---|---|---|---|
| **LP-0MXUAJSX2006C3ZT** (post-deploy 24 h verification for warm-prompt remote fallbacks) | **≥ 24 h** restart-free post-deploy | **Truncated — window dead.** Opened `2026-12-19T22:06:00Z → 2026-12-20T22:06:00Z` (start = first whole minute after the attribution, per § 3.4), but three unattributed restarts on 2026-12-20 (`12:13:46Z`, `17:00:24Z`, `19:21:19Z`) landed inside it ~14 h in; do **not** measure it | Needs a fresh attributed anchor / producer re-arm; the 2026-12-21 anchor opened only the deferred LP-0MXBEU254002A78F window (§ 3.1l) |
| **LP-0MXU9A2RY006CGQS** (batched LP-0MWM0CT2J006H0RX ≥ 24 h validation) | **≥ 24 h** restart-free post-deploy | Shared the same `2026-12-19T22:06:00Z → 2026-12-20T22:06:00Z` window, likewise **truncated** by the 2026-12-20 restarts; its deploy item LP-0MXU99WT60079XBW is superseded by that batched restart and must be closed/amended by the producer | No live window; needs a fresh attributed anchor / producer re-arm |
| **LP-0MWM0CRPQ000E2LJ** (V3, 7-day restart-free) | 7-day restart-free | No arm open (§ 3.1h took none); the restart settles nothing | No re-arm — `startOn` remains `2026-12-17T22:00:00Z` |
| **LP-0MXB3EPG5006BEKC**, **LP-0MXF3MD9I004QM3G** (24 h post-deploy AC5/AC1) | ≥ 24 h post-deploy | Unaffected — still armed for `2026-12-17T22:00:00Z` | No action |

### 3.1l The 2026-12-21T04:49:00.823Z anchor — the free-slot bound fix deploy (LP-0MXWSBUEK005W533)

The `2026-12-21T04:49:00.823Z` attribution (pid `2481995`, started
`2026-12-21T04:48:59Z`, loaded build `004defa43`, clean main checkout at
`004defa43`) deployed the free-slot bound disposition fix **`004defa43`**
(LP-0MXBETZGJ004QT8G) in one attributed restart by **LP-0MXWSBUEK005W533**; it
was the blocker for **LP-0MXBEU254002A78F**.

Provenance: `Proxy restart attribution: source=manual actor=unknown
reason=LP-0MXBETZGJ004QT8G / LP-0MXBEU254002A78F: deploy free-slot bound fix
004defa43 - opens post-change 24 h window LP-0MXBEU254002A78F` in startup log
`/tmp/proxy-startup-20261221T044859Z-2481893.log` (one attribution /
`Application startup complete` pair); `llama-server` preserved (pid `2221189`,
up since 2026-12-20T19:21:21Z); health probe at deploy showed `status=healthy`,
`llama_server_running=true`, `tts_server_running=true`,
`tts_server_healthy=true`.

| Item | Window it needs | State after the 2026-12-21T04:49:00.823Z deploy | Action |
|---|---|---|---|
| **LP-0MXBEU254002A78F** (re-measure fresh 24 h window vs baseline after the free-slot bound fix) | **≥ 24 h** restart-free, starting ≥ 24 h after the change | **Opened** — window `2026-12-22T04:50:00Z → 2026-12-23T04:50:00Z` (start = first whole minute at or after attribution + 24 h); `startOn` set to the window end `2026-12-23T04:50:00Z` with a `startOn clearing condition:` comment | Measure from the recorded anchor after the window closes; **do not restart the proxy inside the window** |
| **LP-0MXWSBUEK005W533** (this deploy) | — | Complete — one attributed deploy restart (`004defa43` loaded) | None |
| **LP-0MXUAJSX2006C3ZT** (post-deploy 24 h verification for warm-prompt remote fallbacks) | ≥ 24 h restart-free post-deploy | Its `2026-12-19T22:06:00Z → 2026-12-20T22:06:00Z` window was already truncated by the unattributed 2026-12-20 restarts (§ 3.1k); this anchor did not open a replacement window for it | Needs a fresh attributed anchor / producer re-arm |
| **LP-0MXU9A2RY006CGQS** (batched LP-0MWM0CT2J006H0RX ≥ 24 h validation) | ≥ 24 h restart-free post-deploy | Shared LP-0MXUAJSX2006C3ZT's truncated window; no live window | Same as above |
| **LP-0MWM0CRPQ000E2LJ** (V3, 7-day restart-free) | 7-day restart-free | No open arm on this anchor (completed/in_review) | No action |
| **LP-0MXB3EPG5006BEKC**, **LP-0MXF3MD9I004QM3G** (24 h post-deploy AC5/AC1) | ≥ 24 h post-deploy | No arm was live after the 2026-12-20 restarts; the 2026-12-21 restart settles nothing and invalidates any window spanning it | Re-arm against a later attributed anchor |

### 3.1m The 2026-12-22T00:52:50.937Z anchor — local slot count 2 -> 4 (LP-0MXXWGOKK004NA6U)

The `2026-12-22T00:52:50.937Z` attribution (pid `2702940`, started
`2026-12-22T00:52:49Z`, loaded build `0e09f2e57`, clean main checkout at
`0e09f2e57`) deployed **LP-0MXXWGOKK004NA6U**: `server.session_slot_pool_size`
2 -> 4 at the unchanged 655,360-token window (`4 x 163,840`; routing clamp /
effective warm threshold 159,744; derived tenancy bound 4). The local
`llama-server` **restarted** with the proxy (the parallel count changed): old
pid `2221189` gone, new parent pid `2703042` (`--parallel 4 --ctx-size 655360`)
and Qwen child pid `2703123`.

Provenance: `Proxy restart attribution: source=manual actor=unknown
reason=LP-0MXXWGOKK004NA6U: change local slot count 2 -> 4 at the
655,360-token window (4 x 163,840) - opens post-change 24 h window
LP-0MXXWGOKK004NA6U` in startup log
`/tmp/proxy-startup-20261222T005243Z.log` (one attribution /
`Application startup complete` pair); the startup log confirms
`Large-context routing thresholds: cold=38000 warm=159744 (ctx=655360 slots=4
per_slot_cap=159744 economic_ceiling=300000)`; health probe showed
`status=healthy`, `llama_server_running=true`, `tts_server_running=true`,
`tts_server_healthy=true`; `/llama/local/status total_slots=4` and the Qwen
child `/slots` reports four slots at `n_ctx=163840`.

| Item | Window it needs | State after the 2026-12-22T00:52:50.937Z deploy | Action |
|---|---|---|---|
| **LP-0MXXWGOKK004NA6U** (change local slot count 2 -> 4 at the 655,360-token window) | **>= 24 h** restart-free post-change, equal to a pre-change baseline | **Opened** — window `2026-12-22T00:53:00Z → 2026-12-23T00:53:00Z` (start = first whole minute after attribution); pre-change baseline `2026-12-21T00:52:00Z → 2026-12-22T00:52:00Z` (2 slots; contains the 2026-12-21T04:49:00Z restart — confounder declared); the measurement child's `startOn` is set to the window end with a `startOn clearing condition:` comment | Measure the closed restart-free window, record the before/after comparison and retain/rollback verdict on LP-0MXXWGOKK004NA6U; **do not restart the proxy inside the window** |
| **LP-0MXBEU254002A78F** (re-measure fresh 24 h window vs baseline after the free-slot bound fix) | **>= 24 h** restart-free, starting >= 24 h after the change | **Kept armed** — window `2026-12-22T04:50:00Z → 2026-12-23T04:50:00Z`; this restart landed before it opens so it does not void it. Regime note: local geometry is 4 slots from 2026-12-22T00:53Z onward, before the window starts | Measure after the window closes; **do not restart inside it** |
| **LP-0MXBDSTUG0075B2Z** (single-slot 24 h window) | pre-registered `2026-12-21T06:00Z → 2026-12-22T06:00Z` | **Lapsed / never opened** — confirmed before this restart: live geometry stayed 2 slots, no deploy or restart in the span; recorded on the item | None (informational) |
| **LP-0MXB3EPG5006BEKC**, **LP-0MXF3MD9I004QM3G** (24 h post-deploy AC5/AC1) | >= 24 h post-deploy | No arm was live; this restart settles nothing and invalidates any window spanning it | Re-arm against a later attributed anchor |

### 3.4 Measured windows (completed — precedent, not actionable)

| Item | Window (UTC) | Anchor / loaded build | Outcome |
|---|---|---|---|
| **LP-0MXBECQ8Z001UGBO** (fresh 24 h post-fix re-measurement of the three residency shares) | `2026-12-17T21:55:00Z → 2026-12-18T21:55:00Z` — 24.0 h, **coverage complete, no gaps** (`covered_fraction` 0.9999), six proxy segments + `llama-server` logs archived with verified `SHA256SUMS`, **0** in-window `Starting LLama Proxy Server` / `Proxy restart attribution` / `Logging initialised` / `Shutting down` markers; next restart `2026-12-18T21:59:59Z` pid 1287165 landed 4 m 59 s **after** the window closed | anchor restart `2026-12-17T21:54:38Z` pid 742459, loaded build `b34c4f407` (carries refresh-path fix `1c213ffca`, LP-0MXBECO6U003HK6O), `llama-server` preserved (pid 3744891, since 2026-12-15T20:19:34Z); config `cold=38000 warm=300000 ctx=655360 slots=2` | **Measured — all three shares improved.** `measured_ratio_share_measurable` **8.58 % (118 / 1,375) → 99.9 % (3,422 / 3,425)** (+91.3 pp); `stale_view` share of decisions **19.6 % (1,257 / 6,425) → 0.06 % (3 / 5,035)** (−19.54 pp); `no_prior_measurement` **24.1 % (1,546 / 6,425) → 0.02 % (1 / 5,035)** (−24.08 pp). Dominant cause `refresh_stalled` (of `stale_view`) **83.1 % (1,045 / 1,257) → 0 % (0 / 3)** — verdict **improved**, consistent with the refresh-path mechanism; no contradiction, no new open finding. Residual `stale_view` 3 = `child_port_fallback` / `poll_timeout` (5–10 s band) with 287 child-port fallback warnings active; `no_slot` / `pool_exhausted` 1,609 (31.96 % of decisions, 99.8 % of unmeasured) is the report's dominant residual category, linked to LP-0MXHML0OJ0045WL6. Report: `~/proxy-usage-reports/residency-retention-postfix-2026-12-18/report.md`; raw archive: `~/proxy-usage-reports/residency-retention-postfix-2026-12-18/raw`. Record: [`residency-retention-postfix-window-2026-12-17-to-12-18.md`](residency-retention-postfix-window-2026-12-17-to-12-18.md) |
| **LP-0MVZ9U8E7007AXPL** (residency-retention 24 h post-deploy) | `2026-11-30T23:42:00Z → 2026-12-01T23:42:00Z` — 24.0 h, **100 % covered, no gaps**, six log segments, **0** in-window restart markers | deploy `2026-11-29T23:41:37Z` pid 4126901, loaded build `e37e3da30`; measurement anchor restart `2026-11-30T14:46:24Z` pid 230038, loaded build `2373b5181` | **Window VALID, primary metric MET.** Local tokens **37,954,924 → 57,620,812 (+51.8 %**, input +52.5 % / output −7.9 %); **GPU busy 66.4 % → 45.7 % (−20.7 pp, not met)**; local busy 41.7 % → 44.4 %. Validity: AC4(a) **met at 8.58 %** (118 / 1,375) on the producer-confirmed *measurable* denominator — 1.84 % over all 6,425 decisions is published as context; (b)/(c)/(d) pass (no effective config change, local streams without usage 11 → 4, no outage). Supporting: evictions 254 → 115, skips 7,764 → 3,528, wasted prefill 796,993 → 104,109, resident admits 49 → 1,627; **within-budget refusals rose 429 → 766** and local unanswered turns 3 → 329 (ReadError) — both follow-ups. Record: [`residency-retention-postdeploy-window-2026-11-30-to-12-01.md`](residency-retention-postdeploy-window-2026-11-30-to-12-01.md) |
| **LP-0MVN44XB0009M33K** (re-arm #6, AC4 resident-prefix) | `2026-11-16T15:21:00Z → 2026-11-17T15:21:00Z` — 24.0 h, 100 % covered, five log segments | restart `2026-11-16T15:20:47Z` pid 3720326 (`reason=LP-0MW7V14DN007F127: group-2 validation restart`); loaded build `79f53ac1` | **PASS** (both AC6 gates): scheduling-attributed cancellations 22 → **0**, `residency_measured_decisions` 0 → **252**. Qualifier: 14:24:42Z–15:21Z had the local route closed by an orphaned prefill marker (`LP-0MWKWGLRT003AUG4`). Record: `slot-thrashing-investigation/findings.md` § *2026-11-17 Addendum (re-arm #6)* |
| **LP-0MVN44XB0009M33K** (re-arm #7, AC4 resident-prefix + AC6 gates) | `2026-11-27T21:26:00Z → 2026-11-28T21:26:00Z` — 24.0 h, **100 % covered, no gaps**, six log segments, **0** in-window restart markers | restart `2026-11-27T21:25:28Z` pid 2883701 (`reason=LP-0MWM0CPQN009SHJR retry-outcome deploy — opens V2 window LP-0MWM0CQDM004M2BQ, >=48h restart-free`); loaded build `c9c3a2f` | **PASS**, both gates unqualified: scheduling-attributed cancellations 22 → **0** (0 of 8 events); longest **stalled** lease-refusal window **58 s**, longest window of any class 124 s, 0 over the 180 s bound, 0 unattributed; **0** orphaned-marker denial lines (`records_total=0` + `prefill_in_flight>0`), so the re-arm #6 wedge qualifier is closed. `residency_measured_decisions` 145 of 6,927. Gate (ii) measured by `proxy/scripts/analyse_local_lease_refusal_windows.py`. Record: `slot-thrashing-investigation/findings.md` § *2026-11-28 Addendum (re-arm #7)* |
| **LP-0MWLZ68SF0052E7Z** (F6 AC2, `slots_stale`) | `2026-11-18T10:25:00Z → 2026-11-19T10:25:00Z` — 24.0 h, **100 % covered**, no gaps, six log segments | restart `2026-11-18T10:24:26Z` pid 1789326 (`reason=LP-0MVVCO1N7004TNGY: deploy F3+F4+F5`); loaded build `d8ce36dc9` (schema 8); 0 in-window startup markers | **MET** on the delivered definition: `slots_stale` **4.88 %** (608/12,450) < 5 % — 51 over-age (300 s ceiling) + 557 undatable. Tightened reading recorded alongside: age > 2 s on **31.60 %** of datable polls (p90 35.14 s, max 424.20 s; 81.3 % of those prefill-bound). `saturated`-without-live-work 11, all attributed. Record: `docs/dev/slots-stale-postfix-window-2026-11-18-to-19.md` |
| **LP-0MWM0CP4B001088M** (V1, label-split classification) | `2026-11-26T10:18:00Z → 2026-11-27T10:18:00Z` — 24.0 h, 0 in-window restart markers, 44 log files | restart `2026-11-26T10:17:48Z` pid 2364780, loaded build `989358278`; `llama-server` up since 2026-11-22 | **Measured.** Umbrella `no_progress_watchdog` **0** (184 in group-2); class **88** (83 `prefill_eta_exceeded`, 5 `prefill_stalled`), user stall **88.567 s/h** (230.556 in group-2), never-started **9/98 = 9.18 %** (10.87 %). Record: `docs/dev/prefill-deadline-residual-v1-label-split-24h.md` |
| **LP-0MWM0CQDM004M2BQ** (V2, retry outcomes) | `2026-11-27T21:26:00Z → 2026-11-29T23:41:30Z` — **50.258 h**, 12 archived segments (`~/proxy-usage-reports/residency-retention-2026-11-29/raw`), **0** in-window restart/death/self-heal/config-reload markers, ≥ 99.98 % coverage | restart `2026-11-27T21:25:28Z` pid 2883701 (`reason=LP-0MWM0CPQN009SHJR retry-outcome deploy`); loaded build `c9c3a2f`; `llama-server` preserved (pid 3779734) | **Measured.** 196 aborts (`prefill_eta_exceeded` 166, `prefill_stalled` 11, `prefill_deadline` 10, `measured_cache_deficit` 9); user stall **187.133 s/h** (V1 88.567, group-2 230.556); (b2) rate **0.259/h met** but occupancy guard **100 %** ⇒ not certified; retry join: 98.5 % retried, 96.4 % first byte, p50 21.3 s / p95 4 564.9 s, route local 57.7 %. Record: `docs/dev/prefill-deadline-residual-v2-retry-outcomes-48h.md` |
| **LP-0MWSD6D24002J0K7** (undatable `slots_stale` share, joiner-age fix) | `2026-11-26T10:18:00Z → 2026-11-27T10:18:00Z` — 24.0 h, **0** in-window startup markers (6 segments, 100 % coverage, no gaps) | same anchor — restart `2026-11-26T10:17:48Z` pid 2364780, loaded build `989358278` (carries `aa6115bcc` + `5ef9b5ebb`) | **Measured 2026-11-28.** Undatable share **4.47 % → 0.0368 %** (557/12,450 → 6/16,296); contract `slots_stale` **4.88 % → 0.0368 %** on 16,296 polls; over-age **0**; agreement check **6 == 0 + 6**; tightened 2 s reading 34.49 % of datable polls (p90 38.51 s). Record: `docs/dev/slots-stale-postfix-window-2026-11-26-to-27.md` |
| **LP-0MWZDLRBH006XCPQ** (W4, runaway-ETA lever) | `2026-12-02T21:45:00Z → 2026-12-03T21:45:00Z` — 24.0 h, 6 log segments, seams 7+7+11+1+3 = 29 s ≈ 99.97 % coverage, **0** in-window restart/death/self-heal/config-reload markers | restart `2026-12-02T21:44:17Z` pid 1241475, loaded build `6b036f043` (the lever `LP-0MWNRBUUX0015S4A`); llama-server preserved (pid 850802). Pre-lever control = `2026-12-02T00:03:00Z → 21:44:00Z` on build `0121e6a26` | **Measured.** 94 aborts (`prefill_eta_exceeded` 80, `prefill_stalled` 4, `prefill_deadline` 4, `measured_cache_deficit` 4, `lease_evicted` 2); user stall **159.992 s/h** (V1 88.567; pre-lever 180.692); gate ≤ 6.06 **not met (26.4×)**; never-started 10/94 = 10.64 %; class 32.25 per 1 000 admits (user 22.65); retry join live: 97.9 % retried, 96.8 % first byte, abort→first-byte p50 25.96 s. Lever vs pre-lever: abort rate flat, user stall **−11.5 %**, dead-air p50 **−49.2 %** — reach limited to `progress_observed=yes` 7/94 (7.45 %). Rollback **not** indicated. Record: `docs/dev/prefill-deadline-residual-w4-runaway-eta-24h.md` |

**Lesson recorded by that run:** anchor the window at the **first whole minute
after** the restart. Pinning the raw restart instant (`15:20:47`) leaves the
anchor's own `Logging initialised … pid=` line (two seconds later) inside the
window, which fails the restart-free evidence rule in § 1 even though no
subsequent restart occurred.

### 3.2 Items with a shorter post-deploy window (same batching rule)

| Item | What it measures | Required deploy commit(s) | Window it expects | Note |
|---|---|---|---|---|
| **LP-0MVUVHBZH007INL1** | release-lag fix: residual `saturated`-without-live-work polls over a night | deploy recorded in `deployment.txt` at the 2026-11-01T13:17:48Z restart | `2026-11-01 20:00 → 2026-11-02 07:00` | The 2026-11-01T21:26 and 2026-11-02T10:38/10:39 restarts fall **inside** this window, making it mixed-build — **re-measure the next night** (`2026-11-02 20:00 → 2026-11-03 07:00`) against the current anchor |
| **LP-0MVWBXDZA00494HK** | live verification: skip signal replaces unloaded-model fallback noise (slices 2-3) | `579e2cc3` + `19d3c927` — **in the loaded anchor build** | a live post-deploy window against the current anchor | Open; runs against the current anchor without a further restart |
| **LP-0MVXY8RY8009OG7I** | post-deploy local stream share and refusal decomposition (≥ 30 min) | `f602491a` (LP-0MVXWQQ20002HAX4) — **in the loaded anchor build** | ≥ 30 min, ≥ 3 concurrent prefer-local sessions | Available now against the current anchor (shorter than 24 h, so it need not wait for a 24 h window) |
| **LP-0MVZ3V9T800872B8** | re-measure a restart-free night window and record the attribution verdict | fix from LP-0MVYZEYZY003IQAH (child); record `git log -1` at the anchor | one closed night window, proxy started **before** it, provably restart-free | **Blocked** on the sibling fixes |

> **Fix owners are not separate window rows.** LP-0MVVI8TEU006KTOZ and
> LP-0MVJXV0MY000O77E each require a ≥ 24 h post-fix window in their ACs, but the
> measurement is carried by **LP-0MVVLQMG1000843Q** (row above), which anchors on
> the deploy of those fixes. Do not arm a second window for the same deploy.

### 3.3 Recently closed (for context, not actionable)

- **LP-0MVVLKPBM007F6U6** — `/health`-fix router-500 window
  `2026-11-01T00:41:55Z → 2026-11-02T00:41:55Z`; measured **RED** (non-zero),
  completed/in\_review. Its window also contained the 2026-11-01 restarts, so
  its verdict is "not 0", not a restart-free pass.
- **LP-0MVVJYJQ9001I8QK** — post-deadline re-dispatch 24 h window, completed.

---

## 4. Batching convention — deploys land before a window opens

1. **Read this calendar before any deploy that restarts the proxy.** The
   dispatcher / operator checks which windows are open and which fixes are
   already loaded.
2. **Batch.** Collect every pending fix that needs a restart, deploy them in
   **one** restart, and then open **one** shared window from that anchor. Do not
   restart once per item. As of 2026-11-30T21:30Z the checkout tip `331352f56`
   differs from the loaded build `2373b5181` (§ 2) only by docs/tests/probe
   script — **no runtime change** — so a restart now would load no runtime code;
   it would only forfeit V3's 7-day clock.
3. **Never deploy inside an open window.** A deploy that must land mid-window is
   either deferred to the window's end, or it explicitly re-anchors and
   invalidates the named windows below — recorded as such, never silently.
4. **One window, many measurements.** A single restart-free window serves every
   item whose fix was loaded at the anchor. Two items with the same loaded build
   must not each arm a separate window.
5. **Attribute the restart.** Always
   `proxy/scripts/start-proxy.sh --restart --reason "<item id>: <what>"`. A
   restart without `--reason` is recorded as `source=manual actor=unknown` and
   must be triaged (§5).
6. **Re-arm, don't pretend.** If a restart lands inside a window, re-arm the
   affected items to `last restart + 24 h` and record both windows; a partial
   window never yields a PASS.

### Arming checklist

- [ ] Confirm the fix is in the **loaded** build (`git log -1` at the anchor;
      a pushed commit is not a deployed fix).
- [ ] Record `ps -o pid,lstart -p $(pgrep -f 'uvicorn proxy.server:app')` and the
      `Proxy restart attribution:` line.
- [ ] Pin start = first whole minute after the restart; end = start + 24 h.
- [ ] Record the window here (item, anchor, end, loaded build).
- [ ] Re-arm on any restart inside the window, naming the restart.

---

## 5. Manual-restart investigation convention

An unattributed restart — `Proxy restart attribution: source=manual
actor=unknown reason=manual (no reason provided)` — is **investigated, not
ignored**. The outcome is either an attribution or the explicit verdict
*cannot be attributed with available evidence* (both are acceptable; silence is
not).

Procedure, in order, stopping as soon as a confident attribution is reached:

1. **Pin the facts.** Restart timestamp, new pid, `ps -o lstart= -p <pid>` (if
   still alive), and the pre-restart log file (`Rotated previous proxy log
   aside: …`).
2. **Distinguish kill vs graceful stop.** A missing graceful-shutdown line plus
   a `start-proxy.sh --restart` signature (`pkill` of the proxy/TTS) means an
   external restart; a systemd unit restart would leave a journal entry.
3. **Check the journal and schedulers.** `journalctl --since/--until` around the
   timestamp; absence of a unit restart rules out systemd. Check cron/timers for
   anything that restarts the proxy.
4. **Check the agents.** Session logs under
   `~/.pi/agent/sessions/` whose mtime brackets the restart; the worklog
   comments around the timestamp; and the per-child locks under
   `.worklog/locks/child-<id>.lock`, which record the holder's `session_id` and
   `started_at` (a lock written before the restart and released after it
   identifies the active implement session even when the transcript has been
   pruned).
5. **Correlate the code.** Identify what the restart **deployed**: a log field or
   behaviour that appears only after the restart pins the commit that was
   loaded (e.g. new `status_request` fields). This is the strongest
   code-level fingerprint.
6. **Record it.** Write the attribution (or the cannot-be-attributed verdict)
   into the owning work item and into §6 below, with the evidence chain and any
   caveat (e.g. pruned transcript).

---

## 6. Restart #2 attribution (AC3) — 2026-10-31T00:37:53Z, pid 3938219

**Verdict: attributed (reconstructive, strong).** Restart #2 was the **deploy
restart for the LP-0MVSD5RJW008F1IB implementation** (commits `1a7bffdb` and
`fad873c7`), issued without `--reason` by that item's implement session
`herdr-1793401807-3797165-32424` (author `Map`). It is *not* an unexplained
incident.

Evidence chain:

1. **Timeline.** `fad873c7` ("LP-0MVSD5RJW008F1IB: Implementation complete") was
   committed `2026-10-31 00:36:31Z`; the push was commented at
   `2026-10-31T00:37:16Z`; restart #2 landed at `00:37:53Z`, 37 s later.
2. **The item's own note.** Its completion comment states that the shipped
   `status_request` enrichment (`prefill_eta_kind`, `prefill_eta_calibrated`,
   `prefill_eta_samples`, …) *"only appear once the proxy is restarted with this
   code"* — i.e. a restart was the expected next step to observe the new fields.
3. **The code fingerprint.** Those enriched fields are **absent** in
   `proxy.log.2026-10-31_003749` (the pre-restart window, 0 occurrences) and
   **present from the first `status_request` after the restart**
   (`2026-10-31 00:37:56`, 138 occurrences in the next few minutes). The restart
   therefore loaded `fad873c7`'s code — it was that item's deploy.
4. **The active holder.** `.worklog/locks/child-LP-0MVSD5RJW008F1IB.lock` names
   session `herdr-1793401807-3797165-32424` (started `00:10:03Z`), the implement
   session live at the restart.
5. **Restart shape.** The pre-restart proxy has **no** graceful-shutdown line and
   the TTS watchdog logged `TTS server exited with code=0` + self-heal at
   `00:37:49` — the `pkill` signature of `start-proxy.sh --restart`, consistent
   with an external manual restart rather than a crash or a systemd action (no
   journal entry exists).

**Caveat.** The session transcript for `herdr-1793401807-3797165-32424` has since
been pruned (oldest retained session in that directory is 2026-10-31T20:20Z), so
the exact command line is not retained. The attribution rests on the
log/timeline/code-fingerprint/lock correlation above, which is strong but
reconstructive.

**Contrast with the neighbouring restarts.**

- **Restart #1** `2026-10-30T23:10:49Z` (pid 3797968) — LP-0MVVJYJQ9001I8QK
  deploy, `--reason` given.
- **Restart #3** `2026-10-31T00:41:57Z` (pid 3944027) — the `/health` probe fix
  deploy (LP-0MVVCXUDZ007XID0, `ac8dc504`), the deploy anchor recorded by
  LP-0MVVLKPBM007F6U6.

So all three restarts that invalidated re-arm #3 are attributable: two were
deliberate measurement deploys and one (restart #2) was a third deploy (the
LP-0MVSD5RJW enrichment) whose `--reason` was omitted. The lesson is the
convention in §4.5: **always pass `--reason`**, so the next such restart is
attributed automatically rather than reconstructed.

---

## 7. Relationship to the 24 h measurement rules

- This calendar is **read-only** with respect to the proxy's scheduling
  behaviour: no knob re-tuning, no code change.
- It **reduces the frequency** of in-window restarts; it does **not** weaken the
  rule that a restart inside a window invalidates that window.
- Expired / stale windows are re-armed by their **owning items'** re-arm cycles,
  which should cite this file as the coordination record (producer decision:
  future-only scope).
- Machine-readable tooling (a gate in `start-proxy.sh`, a JSON store, linting)
  is deliberately **out of scope** for mechanism A. If the calendar proves
  insufficient, file that as a linked follow-up rather than growing this item.

### 7.1 Measurement safety — the llama log may live in a rotated sibling

A restart that **preserves** llama-server (the `--keep-llama-server` default)
rotates `llama-server.log` while the adopted backend still holds the
**pre-rotation inode**. Its output then continues in the renamed sibling
(`llama-server.1.log`), and the watched `llama-server.log` stays frozen —
`/health` shows `llama_log_source_healthy: false` and `llama_log_age_seconds`
keeps growing. Rotation is now deferred while a live writer holds the file
(LP-0MVZ4UDF10029NDS), so this should not occur after that fix is deployed, but
a window measured on an older build can still have its llama-side data in a
rotated sibling.

Before trusting a window's llama log, resolve the file the running backend is
actually writing to:

```bash
readlink /proc/$(pgrep -f 'llama-server.*--models-preset' | head -1)/fd/1
```

If that path is not `…/llama-server.log`, read the window's llama data from the
reported sibling (and record the substitution with the window's evidence).
Never restart llama-server merely to "fix" the log: preserving the warm prompt
cache is deliberate; restart only via `/skill:start-proxy`.


## 8. Maintenance

- Refresh §2 and the calendar table whenever a restart lands or an item is
  re-armed.
- Keep the anchor honest: record the **loaded** build, not the moving checkout
  tip.
- When a window closes, record the verdict on the owning item and remove it from
  §3 (or move it to §3.3).


## Window result — LP-0MXBEU254002A78F / LP-0MX5CN1ST00631Q7 (2026-12-23 00:53 → 2026-12-24 00:53 UTC)

Measured on a fresh restart-free 24 h window (starting ≥ 24 h after the 2→4 slot change): within-budget ETA/deadline refusals
**766 → 136** (bar: ≤ 429 baseline — **MET**, −82.2 %). Full record:
`docs/dev/within-budget-refusals-window-2026-12-23-to-24.md`.

| **LP-0MWM0CT2J006H0RX** (conservative unmeasured-residency pricing validation restart) | `2026-12-26T14:22:12Z` restart, build `0bd1cb460` (includes conservative pricing commit `5233dab02` batched at the 2026-12-19T22:05:00Z restart with the five warm-prompt admission-guard commits) | **Recorded** — deploy child `LP-0MXU99WT60079XBW` and validation child `LP-0MXU9A2RY006CGQS` closed; fresh window local share 39.1 % (4,172/10,679) vs 16.88 % floor; `resident_prefix_insufficient` 1,174, `local_concurrency_limit` 4,638 | → `LP-0MXU9A2RY006CGQS` closed |


## Window result — LP-0MX92P9SU004RBO7 (2026-12-31 14:54 → 2027-01-01 14:54 UTC)

Measured on a restart-free 24 h window: the never-started `slot_id=unknown`
share fell from the committed W4 baseline **68 of 78 (87.2 %)** to **1 of 14
(7.1 %)**, with 13 resolved, 1 countably unattributable
(`ambiguous_processing_slots`) and **0 blind** (was 68). Full record:
`docs/dev/never-started-mechanism-postdeploy-24h.json` and
`docs/dev/never-started-mechanism-w4-24h.md` § 9.

- Window: `2026-12-31 14:54:00` → `2027-01-01 14:54:00` UTC (24.0 h), zero
  `Starting LLama Proxy Server` markers inside it (restart-free).
- Anchor restart: `2026-12-31 14:53:36.645`, pid `3298611`, loaded build
  `20102d822` (`LP-0MW3EECKY0083S7L`), which includes the slot-attribution
  commits (`7e4739827`, `6816f4fcb`, `77a878e01`, `32b10d07d`, `2acae3b54`).
- **Attribution: `source=manual actor=unknown reason=manual (no reason
  provided)` — an unattributed, batched restart**, not a dedicated
  one-change-per-restart arm; recorded as a caveat in the measurement doc § 9.4.
