# Is `starved` reachable? (and why AC4's zero needs an argument)

LP-0MXKO4MTJ000PXXC. The drain fix (`452dce169`) skips **starved** abandonments and
caps **genuine** ones at the measured 6.6 s bound. The cap is visibly working
(`cooldown_remaining=4s` where the pre-change figure was ~898 s). The skip has
never fired.

That is not the same as "the skip works". AC4 asks for an explicit zero on starved
refusals, and a zero is only evidence if the class can be reached.

## What `starved` requires

From `_abandonment_is_starved`, all three at once:

1. a dispatch **record** from the guarded routing path (an unguarded/legacy caller
   passes none and is conservatively `genuine`);
2. **no** resolved llama-server task id;
3. **no** measured progress.

A reason that passes no record can therefore never produce `starved`, and a zero
observed only over such reasons proves nothing.

## Measured (since the 16:44 deploy)

| class | reason | abandonments | sessions | reachable? |
|---|---|---|---|---|
| `genuine` | `no_progress_watchdog` | 8 | 5 | **yes** (record-bearing) |
| `genuine` | `orphan_cleanup` | 0 | 0 | no (no record passed by construction) |

Drain refusals: `genuine=3`, starved: 0.

Every abandonment resolved a backend task id, so the classifier chose `genuine`
correctly — a watchdog release is a task that *was* running, which by definition
has a task id.

## Conclusion

`starved: 0` is **unproven but reachable**, not vacuous: the reason observed *can*
classify starved (an eviction where `/slots` could not resolve the task id), it
simply has not happened in this window. Record it as **unexercised**, and do not
close AC4 as if the skip had been verified.

The honest summary of the deployed fix is: **the bound cap is delivering the value;
the starved skip is dormant.** If the goal is for the skip to matter, the
measurement that would show it is an eviction under `/slots` unavailability, which
the proxy already logs as `prefill_progress_unobservable`.

## Fresh 24 h window (2026-12-23 05:00 → 2026-12-25 04:23 UTC) — AC4

`python3 scripts/explain_abandonment_classes.py --log-dir /var/log/llama-proxy
--start "2026-12-23 05:00:00" --hours 24 --json`

- Abandonments: **457**; `starved`: **11** (10 `measured_cache_deficit`, 1
  `no_progress_watchdog`); genuine: 446 (443 `no_progress_watchdog`, 2
  `measured_cache_deficit`, 1 other).
- Drain refusals by class: **genuine 314, starved 0** — the refusal count
  attributable to starved sessions being retried immediately is **0**.
- Verdict: `starved` is **reachable and fired**; AC4's zero is a real
  measurement, not a vacuous one.
- Conclusion also recorded on LP-0MWNEUJOH000KMG9 (AC5).
