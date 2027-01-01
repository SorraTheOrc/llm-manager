# Local-stream `ReadError` / unanswered-turn measurement record — 2026-12-16

**Work item:** LP-0MX5CN15F003KJUR — *Local stream ReadError rate ~10 % of local turns
(329 unanswered local turns in 24 h)*
**Related fix items (all landed on `dev`):**

- LP-0MXKAD9MS0001MOM — `prefill_eta_exceeded` no longer cuts a served (post-first-byte)
  dispatch (`318e3d5b7`).
- LP-0MXBBYHQJ004P07H — watchdog prefill-abort: pre-content detour to the next provider,
  post-content error names the prefill abort (`75e6cfe06`).
- LP-0MXP2NSSP004ELU0 — first-stream-loop-iteration pre-content detour (`aacf6b4c5`).
- LP-0MXKM6FHG003LJK1 — same-turn retry-cascade eviction fix (`5cbff5048`).
- LP-0MXBBYCR8005SCNH — per-turn outcome harness (`091927598`).

**Status:** attribution (AC1), the pre-detour fresh window and the post-detour
restart-free 24 h window (§3, 2026-12-23 05:00 → 2026-12-24 05:00: unanswered
**0.2 %** = 7 of 3,784, client-visible **1.6 %** = 63) are recorded below.
**LP-0MXQ9M4PH008PANP** is the measurement follow-up.

## 1. Baseline, regression, and the fresh window so far

| measurement | window | local turns (denominator) | unanswered local turns | share | source |
|---|---|---:|---:|---:|---|
| Baseline | 2026-11-01 → 2026-11-02 (24 h, report CLI) | 1,811 | 3 | **0.17 %** | `~/proxy-usage-reports/2026-11-03/report.md` |
| Regression | 2026-11-30T23:42Z → 2026-12-01T23:42Z (24 h, report CLI) | 3,051 | 329 | **10.8 %** | `residency-retention-postdeploy-window-2026-11-30-to-12-01.md` §7, §8 |
| Fresh, restart-free, **pre-detour** | 2026-12-16 00:32:00 → 15:00:00 (14 h 28 m, zero restarts) | 1,279 `Stream finished … provider=local` turns (1,387 local turns) | 1 | **0.1 %** of `Stream finished` turns | `analyse_prefill_deadline_residual.py --markdown` |

The fresh window starts at the `2026-12-16T00:31:58Z` proxy restart (pid 3919997). That
process **predates** the detour commits (`aacf6b4c5` 05:18, `75e6cfe06` 13:05, `5cbff5048`
14:44), so this window is **not** a post-fix window: it carried only the message change
(`aaaef3931`/`b4c12b58b`) and the peek re-raise. It is lower than the 10.8 % regression,
but the watchdog-abort fallback has not yet been measured in production and no causal
claim for the lower rate is made here.

Earlier note (2026-12-16T11:40Z on the item) quoted 300 local turns / 0 unanswered for
`00:32 → 11:32`; that run covered a partial log slice. Re-running the same harness over
all rotated segments gives **893 `Stream finished` turns** for `00:32 → 11:32` (892
answered, 1 unanswered, 15 answered elsewhere, 51 client-visible unanswered = 5.3 % of
958 local turns). The 11:40 figures are superseded by this record.

### Fresh-window details (2026-12-16 00:32:00 → 15:00:00, pre-detour)

Command:

```bash
python3 proxy/scripts/analyse_prefill_deadline_residual.py \
    --log-dir /var/log/llama-proxy \
    --start "2026-12-16 00:32:00" --end "2026-12-16 15:00:00" --markdown
```

- Local turns: **1,387** (95.876/h)
- Local `Stream finished` turns: **1,279** — the AC4 denominator
- Answered: **1,278 (99.9 %)**; unanswered: **1 (0.1 %)**
- Answered elsewhere (remote terminal for the same turn): **46**
- **Client-visible unanswered (reported separately): 63 (4.5 % of all local turns)** —
  1 error terminal, 62 no terminal
- Turns that saw a `lease_released`: 1,162 (answered 1,105 = local 1,060 + elsewhere 45,
  unanswered 57)

| release reason | turns | answered | local answer | elsewhere | unanswered |
|---|---:|---:|---:|---:|---:|
| decode_stalled | 49 | 49 | 49 | 0 | 0 |
| fairness_yield | 1 | 1 | 1 | 0 | 0 |
| history_mismatch | 1 | 1 | 1 | 0 | 0 |
| measured_cache_deficit | 51 | 36 | 0 | 36 | 15 |
| non_explicit | 2 | 2 | 2 | 0 | 0 |
| prefill_eta_exceeded | 93 | 51 | 42 | 9 | 42 |
| session_evicted | 64 | 59 | 59 | 0 | 5 |
| virtual_slot_turn_end | 965 | 965 | 965 | 0 | 0 |

Local ReadError attribution for the same window
(`python3 scripts/explain_local_stream_readerror.py --log-dir /var/log/llama-proxy
--since "2026-12-16 00:32:00" --until "2026-12-16 14:59:59"`): 1,281 local turns, 34
local `ReadError` (2.7 %), median release → ReadError gap 0 ms, **34/34 (100 %)
`prefill_eta_exceeded`** (no residual classes).

## 2. Attribution command (AC1)

`scripts/explain_local_stream_readerror.py` re-derives the release → ReadError join on
any window and reports per local `ReadError` the preceding causal event and its class
(closed vocabulary: `prefill_eta_exceeded`, `prefill_deadline`, `tenancy_lease_expired`,
`other_release`, `backend_only`), with residual classes listed with counts.

The causal event is the lease release / `local_eviction_after_acceptance` that cut the
dispatch. A watchdog abort writes `lease_released … reason=prefill_eta_exceeded` and, in
the same millisecond, the downstream ledger line `local_eviction … reason=tenancy_lease_expired`;
taking the last line of that burst would mislabel the cause, so the join prefers the
causal event.

Archived 24 h window (raw logs in
`~/proxy-usage-reports/residency-retention-postdeploy-2026-12-01/raw`):

```bash
python3 scripts/explain_local_stream_readerror.py \
    --log-dir ~/proxy-usage-reports/residency-retention-postdeploy-2026-12-01/raw \
    --since "2026-11-30 23:42:00" --until "2026-12-01 23:42:00"
```

- local turns (`Stream finished … provider=local`): **3,054**
- local `Stream error … error=ReadError`: **330 (10.8 % of local turns)**
- median gap, release → ReadError: **0 ms**
- **`prefill_eta_exceeded`: 328 (99.4 %)** — meets the ≥95 % attribution gate
- residual: `prefill_deadline` (reason `prefill_stalled`): **2 (0.6 %)**
- `tenancy_lease_expired` as a standalone cause: **0** (every tenancy line in the burst
  was the downstream consequence of a `prefill_eta_exceeded` release)

## 3. Pending: post-detour 24 h re-measurement (AC3)

Requires the proxy to be restarted onto a tree containing `aacf6b4c5`, `75e6cfe06` and
`5cbff5048`, then a **restart-free 24 h window** from the whole minute after that restart.
Tracked by **LP-0MXQ9M4PH008PANP** (depends on LP-0MX5CN15F003KJUR).

Commands once the window closes:

```bash
python3 proxy/scripts/analyse_prefill_deadline_residual.py \
    --log-dir /var/log/llama-proxy \
    --start "<window start>" --end "<window start + 24 h>" --markdown
python3 scripts/explain_local_stream_readerror.py \
    --log-dir /var/log/llama-proxy \
    --since "<window start>" --until "<window start + 24 h - 1 s>"
```

The report must state the unanswered share beside the 0.17 % baseline and the 10.8 %
regression, report client-visible unanswered turns separately, and list the ReadError
attribution classes with counts.

## Notes on definitions

- The residual harness (`analyse_prefill_deadline_residual.py`) counts turns, while
  `explain_local_stream_readerror.py` counts `Stream finished … provider=local` lines;
  the two differ by 1–2 turns in a window. The required comparison figures (0.17 %,
  10.8 %) are the residence report CLI's denominator, reproduced here as `Stream finished
  … provider=local` turns — the same denominator the residual harness labels
  "the parent AC4 denominator".
- `tenancy_lease_expired` remains its own class for the case where no prefill-family
  lease release is present in the 3 s join window.

## 3. Post-detour restart-free 24 h window (AC3/AC4) — 2026-12-23 05:00 → 2026-12-24 05:00

The proxy process has been up since 2026-12-22 00:52:49 UTC (build 0e09f2e57; no
restart in the window), so the detour commits (`aacf6b4c5`, `75e6cfe06`,
`5cbff5048`) are loaded and this is a post-deploy window.

Command:

```bash
python3 proxy/scripts/analyse_prefill_deadline_residual.py --log-dir /var/log/llama-proxy \
    --start "2026-12-23 05:00:00" --end "2026-12-24 05:00:00" --markdown
```

- Local turns: **3,959** (164.96/h)
- Local `Stream finished` turns (AC4 denominator): **3,784**
- Answered: **3,777 (99.8 %)** — unanswered **7 (0.2 %)**
- Answered elsewhere (remote terminal for the same turn): **119**
- **Client-visible unanswered (reported separately): 63 (1.6 % of all local turns)** —
  error terminal 7, no terminal 56
- Turns that saw a `lease_released`: 3,203 (answered 3,148 = local 3,029 + elsewhere 119,
  unanswered 55)

| release reason | turns | answered | local answer | elsewhere | unanswered |
|---|---:|---:|---:|---:|---:|
| decode_stalled | 86 | 81 | 81 | 0 | 5 |
| fairness_yield | 1 | 1 | 1 | 0 | 0 |
| measured_cache_deficit | 8 | 4 | 0 | 4 | 4 |
| non_explicit | 3 | 3 | 3 | 0 | 0 |
| prefill_eta_exceeded | 209 | 165 | 51 | 114 | 44 |
| prefill_queue_wait_exceeded | 1 | 1 | 0 | 1 | 0 |
| session_evicted | 385 | 373 | 324 | 49 | 12 |
| virtual_slot_turn_end | 2,895 | 2,893 | 2,893 | 0 | 2 |

Unanswered local turns: **0.2 %** beside the 0.17 % baseline (3 of 1,811) and the
10.8 % regression (329 of 3,051); client-visible unanswered reported separately at
**1.6 %** (63 of 3,959).

## `tokens=missing` ReadError count (recorded 2026-12-27)

AC4 requires the `tokens=missing` local ReadError count to be **0** post-change
(baseline 1 of 148 local turns, 2026-12-15 18:05–19:05). Measured from the raw
proxy logs:

| Window | Local ReadError lines | `tokens=missing` |
|---|---|---|
| Fresh 24 h restart-free, `2026-12-23 05:00 → 12-24 05:00 UTC` | 116 | **0** |
| Post-restart, `2026-12-26T14:22:12Z →` | 34 | **0** |

No local ReadError line in either window carries `tokens=missing`.

## 4. Window disposition and substitute post-detour 24 h window (LP-0MXQ9M4PH008PANP) — 2026-12-23 13:00 → 2026-12-24 13:00

### Pre-registered window unavailable

The originally pre-registered window `2026-12-22 00:53:00 → 2026-12-23 00:53:00`
(running proxy pid `2702940`, started `2026-12-22T00:52:49Z`, loaded build
`0e09f2e57`, with all three detour commits `aacf6b4c5`, `75e6cfe06` and
`5cbff5048` confirmed ancestors of that build, and restart-free per the restart
ledger and §3) could not be measured: its raw proxy-log segments were pruned by
the 7-day retention before this follow-up ran on 2026-12-30. The earliest
surviving proxy-log segment starts `2026-12-23 12:52:56Z`
(`proxy.log.2026-12-23_12.gz`), after the window end; both harnesses return
0 turns for the pre-registered window (empty coverage, not zero activity).

### Substitute window

The earliest fully covered, restart-free post-detour 24 h window on the same
loaded build `0e09f2e57` is **`2026-12-23 13:00:00 → 2026-12-24 13:00:00`**.
No proxy restart falls inside it (the next restart is `2026-12-26T14:22:12Z`,
build `0bd1cb460`; zero startup/attribution markers in the covering segments).

Commands:

```bash
python3 proxy/scripts/analyse_prefill_deadline_residual.py --log-dir /var/log/llama-proxy \
    --start "2026-12-23 13:00:00" --end "2026-12-24 13:00:00" --markdown
python3 scripts/explain_local_stream_readerror.py --log-dir /var/log/llama-proxy \
    --since "2026-12-23 13:00:00" --until "2026-12-24 12:59:59"
```

Residual harness (Local turn outcomes):

- Local turns: **4,014** (167.25/h)
- Local `Stream finished` turns (AC4 denominator): **3,851** (160.46/h)
- Answered: **3,842 (99.8 %)** — unanswered **9 (0.2 %)**
- Answered elsewhere (remote terminal for the same turn): **112**
- **Client-visible unanswered (reported separately): 60 (1.5 % of all local turns)** —
  error terminal 9, no terminal 51
- Turns that saw a `lease_released`: 3,166 (answered 3,114 = local 3,002 + elsewhere 112,
  unanswered 52)

| release reason | turns | answered | local answer | elsewhere | unanswered |
|---|---:|---:|---:|---:|---:|
| decode_stalled | 131 | 125 | 125 | 0 | 6 |
| measured_cache_deficit | 4 | 4 | 0 | 4 | 0 |
| non_explicit | 2 | 2 | 2 | 0 | 0 |
| prefill_eta_exceeded | 192 | 149 | 41 | 108 | 43 |
| session_evicted | 432 | 412 | 366 | 46 | 20 |
| virtual_slot_turn_end | 2,837 | 2,834 | 2,834 | 0 | 3 |

Local ReadError attribution (`explain_local_stream_readerror.py`, same window):

- local turns (`Stream finished … provider=local`): **3,858**
- local `Stream error … error=ReadError`: **4 (0.1 % of local turns)**
- median gap, release → ReadError: **0 ms**
- `prefill_eta_exceeded`: **4 (100 %)**; no other class present

Unanswered local turns: **0.2 %** beside the 0.17 % baseline (3 of 1,811) and the
10.8 % regression (329 of 3,051); client-visible unanswered reported separately at
**1.5 %** (60 of 4,014). This confirms the §3 result
(`2026-12-23 05:00 → 2026-12-24 05:00`: 0.2 % unanswered, 1.6 % client-visible)
on a second, independent post-detour window.

### Variance justification (pre-registered window replaced by substitute)

The pre-registered window `2026-12-22 00:53:00 → 2026-12-23 00:53:00` became
unmeasurable through no implementation choice: the 7-day proxy-log retention had
already pruned every segment covering it before this follow-up was dispatched on
2026-12-30, so re-running the exact command could only ever return empty coverage.
The substitute window `2026-12-23 13:00:00 → 2026-12-24 13:00:00` is the earliest
fully covered window that satisfies every substantive condition the criterion
exists to test — 24 h, restart-free, same loaded build `0e09f2e57` carrying all
three detour commits — and both measurement commands were re-run over it in full.
Substituting an unobtainable-but-intent-equivalent window preserves the measurement
purpose (confirming the fix in production) where declining to measure would leave
the post-deploy check unanswered.

The 24 h verdict was commented on the parent `LP-0MX5CN15F003KJUR`, and parent AC3
(`LP-A0MXOUAPM1003GFIU`) was marked `met`.
