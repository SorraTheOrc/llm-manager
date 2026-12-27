# Why a dispatch carries no measured cache ratio

LP-0MXKFVX4G007H15F. Measured basis is the gate on every reuse question: the
predicted-0.9 vs delivered-0.13 gap, the value of the residency credited rungs,
whether ownership-only admission is sound, and whether an 8-slot design pays.

`./scripts/explain_measured_ratio_basis.py` attributes each dispatch to its basis
and names the dominant cause of the non-measured population.

## Measured (14 h, 2026-12-12)

| basis | dispatches | share |
|---|---|---|
| `predicted` | 55 | 49 % |
| `measured` | 29 | 26 % |
| `unavailable` | 28 | 25 % |

Per hour: **81 % measured in hour 12, 0 % in every other hour** — the capability
exists and fires, then stops.

**First dispatch per session:** `unavailable` 25, `measured` 3.
**Later dispatches:** `predicted` 55, `measured` 26, `unavailable` 3.

## The chain, and which link fails

1. `local_measured_cache_abort_enabled` on ⇒ `return_progress` injected (**on**);
2. llama-server emits `prompt_progress`;
3. `MeasuredPrefill.from_progress` accepts it;
4. `set_measured_prefill` stores per `(model, session)`;
5. `get_measured_prefill` still holds a record **at line time**.

**Link 5 is where the loss is.** 58 of 84 later-than-first dispatches had no
record to read. The window ratio is resolved *at line time* from a per-session
store, so a measurement only reaches a line if the same session's **previous**
dispatch captured one — and 29 `prefill_progress_measured` captures prove the
earlier links work.

Two legitimate cases are excluded from that count: a session's **first** dispatch
(no prior capture can exist) and the 9 dispatches logged
`prefill_progress_unobservable`.

## Correction recorded

The tool's first version searched for an event literally named `prompt_progress`,
found zero, and reported "llama-server emits no progress" — while 29 captures sat
in the same log under `prefill_progress_measured`. The vocabulary is now pinned by
tests, because blaming the wrong link is worse than reporting no cause.

## Resolution path and follow-ups (LP-0MXKFVX4G007H15F AC1/AC3/AC4, recorded 2026-12-24)

- The `cache_ratio_basis=unavailable` population resolves through
  `router_helpers._dispatch_cache_ratio_basis` from the per-session store
  (`get_measured_prefill` / `set_measured_prefill` at line time), so a
  later-than-first dispatch is `measured` only when that session's previous
  dispatch captured a measurement. Link 5 — the per-session store empty at line
  time — is the dominant cause (58 of 84 later dispatches).
- **Disposition (AC3/AC4):** no fix landed in this analysis-only item. The fix
  was re-filed as **LP-0MXKHXPQZ001846M**, which was **refuted before
  implementation** (the capture is 1:1 with the line, 1 ms before it — no
  read-order staleness). The real emission gap is tracked by
  **LP-0MXKIYBXN005VV1B**.
- Effect on the per-rung reuse comparison's sample size: the fresh 24 h window
  (2026-12-23 05:00 → 2026-12-24 05:00 UTC) shows **3,775 of 3,775 dispatches
  with `cache_ratio_basis=measured` (100 %)**, far above the 30-sample floor.
