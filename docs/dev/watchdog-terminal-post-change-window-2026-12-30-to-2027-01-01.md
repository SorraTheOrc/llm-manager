# Watchdog-terminal post-change window — 2026-12-30 → 2027-01-01

**Work items:** LP-0MXQ2WU5H003BFA2 (parent AC5) / LP-0MXQ2WV9U0064JR1 (child
AC5).
**Measurement script:** `proxy/scripts/measure_watchdog_terminal_window.py`
(tests: `proxy/tests/test_measure_watchdog_terminal_window.py`).

**Answer, in one line:** across 387 `prefill_eta_exceeded` watchdog releases in
the 48 h post-change window (2026-12-30 12:23:00 → 2027-01-01 12:23:00 UTC),
**zero** were followed within 10 s by a same-session local re-POST of the
released request (same `prompt_fp`); every release carried the
`local_dispatch_watchdog_terminal` terminal marker. The last old-code process
window (2026-12-29 13:38:00 → 2026-12-30 12:22:00 UTC) shows the defect the fix
removed: 7 of 205 releases (3.4 %) were re-POSTed locally within 10 s.

This record is the committed post-change-window measurement AC5 asks for.

## 1. Post-change window and provenance

The fix (commits `05d2106d2`, `56a7e37e0`, `b3a4055cd`, `7e13e914e`) landed on
`dev` on 2026-12-29/30. The proxy process was restarted onto the new tree at
**2026-12-30 12:22:28 UTC** (`proxy.log.2026-12-30_122228.gz` is the rotation
at that restart; `/tmp/proxy-startup-20261230T122233Z-2747769.log`), and again
at 2026-12-31 14:53:34 UTC. Both processes run the new code: every
`prefill_eta_exceeded` release in the window is accompanied by
`local_dispatch_watchdog_terminal` / `prefill_thrash_cooldown_started` lines
(387 of 387 releases in the post-change window, 0 of 205 in the immediately
preceding old-code window).

Window (UTC, exact):

| Window | Span | Proxy code |
|---|---|---|
| **Post-change** | `2026-12-30 12:23:00` → `2027-01-01 12:23:00` (48 h) | new (terminal marker + cooldown arm + provider retry stop) |
| Pre-change baseline | `2026-12-29 13:38:00` → `2026-12-30 12:22:00` (22 h 44 m) | old (process started 2026-12-29 13:37:54, before the fix) |

Corpus: the rotated proxy logs in `/var/log/llama-proxy` (`proxy.log*`,
48 files read for the post-change window, plain and `.gz`).

## 2. Reproducible command

```bash
python3 proxy/scripts/measure_watchdog_terminal_window.py \
  --log-dir /var/log/llama-proxy \
  --start "2026-12-30 12:23:00" --end "2027-01-01 12:23:00" --json
```

The pre-change baseline is the same command with
`--start "2026-12-29 13:38:00" --end "2026-12-30 12:22:00"`.

## 3. Metric definitions

- **Release** — a `lease_released … reason=prefill_eta_exceeded` line (the
  no-progress watchdog abort of an accepted local dispatch).
- **Released request** — the prompt fingerprint (`prompt_fp`) the released
  dispatch was serving, read from the paired
  `local_eviction_after_acceptance … reason=prefill_eta_exceeded … prompt_fp=`
  line for the same session within 1 s of the release (the release line itself
  carries no fingerprint). A release with no paired fingerprint is counted
  `releases_unattributed` — neither a silent pass nor a fabricated violation.
- **Same-request local re-POST (the AC5 violation)** — a
  `local_dispatch_outcome … outcome=local_accepted` line for the *same session*
  carrying the *same `prompt_fp`*, strictly after the release and at most 10 s
  later. That is the watchdog-released request being dispatched locally again.
- **New-request local accept (context, not a violation)** — a same-session
  `local_accepted` within 10 s whose `prompt_fp` differs from the released one:
  a newer turn issued after the aborted turn was served by the remote fallback,
  which the prompt-scoped thrash cooldown deliberately permits (AC3: a new
  request from the same session is governed by the existing cooldown, not a
  permanent session lock).
- **Terminal marker** — the paired
  `local_dispatch_watchdog_terminal … reason=prefill_eta_exceeded` line emitted
  by the sweep for the release.

## 4. Results

| Metric | Pre-change (old code) | Post-change (new code) |
|---|---:|---:|
| `releases_total` | 205 | 387 |
| `releases_with_terminal_marker` | 0 | **387 (100 %)** |
| `releases_unattributed` | 0 | 0 |
| **`same_request_repost_count` (≤ 10 s)** | **7 (3.4 %)** | **0** |
| `new_request_local_accepts` (≤ 10 s, different `prompt_fp`) | 10 | 22 |
| `zero_same_request_reposts` | no | **yes** |

Pre-change violations (all re-POSTed the same released prompt locally within
2–8 s):

| Release (UTC) | Session | gap (s) |
|---|---|---:|
| 2026-12-29 22:59:43.280 | `herdr-1798584975-1211933-3900` | 5.601 |
| 2026-12-29 16:35:23.373 | `herdr-1798562030-3942057-26085` | 2.242 |
| 2026-12-29 19:26:11.609 | `herdr-1798572228-544078-10240` | 1.970 |
| 2026-12-30 00:14:59.106 | `herdr-1798587362-1654076-17616` | 7.937 |
| 2026-12-30 00:19:59.179 | `herdr-1798587414-2197607-6025` | 2.288 |

## 5. What the post-change window shows

- Every `prefill_eta_exceeded` release in the 48 h window (387/387) recorded a
  `local_dispatch_watchdog_terminal` marker, and the subsequent same-session
  retry of the aborted turn is refused with
  `routing_skip_local … reason=watchdog_terminal` or
  `reason=prefill_thrash_cooldown` (e.g. 2026-12-31 15:07:31.671Z release →
  same-session retry refused `prefill_thrash_cooldown` at 15:07:36.942Z).
- No release was followed within 10 s by a same-session local dispatch of the
  released request (`same_request_repost_count = 0`).
- The 22 same-session local accepts inside the re-POST window all carry a
  different `prompt_fp` (a new turn) and are the permitted AC3 behaviour, not
  re-POSTs of the aborted request.

## 6. Limitations

- The measurement is log-only: `prompt_fp` is the request identity the proxy
  logs on both the eviction and the accepted-dispatch lines; a request retried
  with a modified prompt would carry a new fingerprint and is by definition a
  new request (AC3).
- Release lines carry no `prompt_fp`; the fingerprint is paired from the
  `local_eviction_after_acceptance` line within 1 s (0 unattributed in both
  windows).
- The post-change window ends at the exact pair of process runs measured here;
  a later window is re-measurable with the same command.
