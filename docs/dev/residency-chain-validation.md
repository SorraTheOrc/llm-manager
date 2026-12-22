# Residency chain validation (2026-12-14 deploy, re-measured 2026-12-22)

`LP-0MXNT19CK007KHUV`. Eight residency changes shipped on 2026-12-14. This is
the verdict for each, measured **from its own deploy time**, plus the fresh
`≥ 12 h` re-measurement taken after the free-pool deadline price (`LP-0MXMI4WQ7006KYS4`)
finally fired in production.

```
./scripts/validate_residency_chain.py \
    --since "2026-12-22 10:00:00" --until "2026-12-22 22:00:00"
./scripts/validate_residency_chain.py --json ...
```

## The AC1 proof line: the free-pool price was caught in the act

The first guard line meeting every AC1 condition is:

```
2026-12-22 12:35:31  session=01a29db7-9180-749a-afa5-7f533d77ef36
decision=reject reason=prefill_budget_exceeded priority=medium
new_tokens=129587 budget_tokens=108395
deadline_capacity_tokens=108395 deadline_capacity_calibrated=true
free_pool_deadline_price=true busy_slots=0 in_flight_prefills=0
```

`budget_tokens=108395` is **above the flat 25 000 cap** — that single field is
the proof the change is live. In the 12 h window **71 guard lines** met the
conditions (free gate, non-interactive priority, calibrated capacity > 25 000,
`new_tokens > 25 000`, `budget_tokens > 25 000`); the maximum proof budget was
108 953.

**Why it took until 2026-12-22.** The rule is enabled since 2026-12-14 21:15:43,
but it required a calibrated cold bucket and the cold calibration window had
never reached `min_samples` (5) in the whole log history. The 2026-12-14 pass
recorded 639 free-pool guard lines with `calibrated=0` and `above-cap=0` — a
deadlock, because the cold window calibrates from completed large cold prefills
and the flat cap was refusing those. `LP-0MXOF6MMF003ZGCB` broke it by relaxing
the cold window for the **capacity derivation only** (default 3.9 ms/token at
the 180 s deadline), and the first proof line appeared 7.7 days after deploy.
AC2 is therefore satisfied by the recorded reason for the delay rather than
left as an unexplained gap.

## AC3: chain metrics on a 12 h window

Window **2026-12-22 10:00:00 → 22:00:00 UTC** (12.0 h), restart-free (the
previous proxy restart was 00:52:50 for the 4-slot change), complete log
coverage (3 segments, 160 543 lines, no gaps, end gap 3 s).

| metric | value | baseline |
|---|---|---|
| seed coverage p50 (`slot_ratio_seed_capped`, n=374) | **0.587** | **0.335** (2026-12-14); 0.385 in the 2026-12-14 chain pass |
| achieved reuse p50 (`dispatch_first_byte_ms` `cache_ratio_basis=measured`, n=1 755) | **0.818** | no baseline recorded in this item |
| `prefill_budget_exceeded` refusals | **538** (44.8/h) | 1 472 in 3 h (~491/h, 61 % of local attempts) in the 2026-12-14 pre-fix measurement |
| `measured_cache_abort` per hour (real abort events) | **0.33/h** (4 in 12 h) | **4.9/h** |
| `too_large` promotions | **257** (21.4/h) | 216 in the 2026-12-14 chain pass (shorter window) |

Local share by prompt-size band (`routing_resident_prefix` admit / decisions):

| band | local / attempts | share | baseline (2026-12-15 12:00–21:50) |
|---|---|---|---|
| `<34k` | 0 / 0 | n/a | not recorded |
| `34–64k` | 467 / 948 | **49 %** | 40 % |
| `64–128k` | 305 / 717 | **43 %** | 32 % |
| `128–200k` | 62 / 247 | **25 %** | 10 % |
| `>200k` | 0 / 0 | n/a | 0 % |

**`measured_cache_abort` counting note.** The benefit gate logs the same event
key when it *continues* a dispatch (`detail=within_eta_budget`, "measured
deficit fits the prefill budget, continuing local dispatch"); those are
diagnostics, not aborts. The 12 h window has **4 real abort events** and
**102 within-eta-budget diagnostics** (106 raw lines = 8.8/h if counted raw).
The validator now counts only real aborts for the rate and the rung join, which
is the definition of the 4.9/h baseline.

## AC4: one verdict per deployed change

| item | change | verdict | deciding number (2026-12-22 12 h) |
|---|---|---|---|
| `LP-0MXMI4S79001IMJP` | large-append cap | **validated** | `routing_large_append_capped=1331` (`full_prefill=75`) |
| `LP-0MXN6C33G006WO59` | seed coverage bound | **validated** | corrected seeds n=374, coverage p50 **0.587** (baseline 0.335) |
| `LP-0MXHMXRI0009E2QK` | guard prices proven residency | **validated** (mechanism exercised) | size rejects with credit **30 of 538 (6 %)**; ≥128k zero-credit **101 of 102** |
| `LP-0MXNCZJF3004O8VE` | recorded_prefix bound | **refuted** | bound refuted before revert — **12 of 42 aborts** followed `recorded_prefix`; reverted by `LP-0MXNT9QQE009RLFE`; in this window **0 of 4** real aborts are attributed to `recorded_prefix` after the revert gate (`LP-0MXNT9QQE009RLFE`) |
| `LP-0MXMI4T8N006NR8B` | deferred snapshot save | **validated** | `deferred_recorded=2937`, `completed=53`, `abandoned=248` |
| `LP-0MXNI4MCY000Q1NL` | snapshot on turn completion | **validated** | `slot_save source=completion=54` |
| `LP-0MXMHWQ77004W6LY` | promotion names its reason | **validated** | promoted rows: `too_large=257`, `none=0` |
| `LP-0MXMI4WQ7006KYS4` | free-pool deadline price | **validated** | **71 proof lines**, first `budget_tokens=108395` (proof max 108 953), calibrated 154/154 free-pool reject lines |

The 2026-12-14 pass (before the free-pool line existed) had seven validated and
one unexercised (`LP-0MXMI4WQ7006KYS4`). The recorded_prefix bound was refuted
in the first pass and reverted on 2026-12-14 22:49 (`LP-0MXNT9QQE009RLFE`); it
stays **refuted** because its own bound did not hold before the revert.

## AC5: unexercised/regressed work filed separately

- **Unexercised:** none remain among the eight — the free-pool price is now
  exercised, and the first chain pass's unexercised verdict is superseded here.
- **Refuted:** `LP-0MXNCZJF3004O8VE` already has its own revert item
  `LP-0MXNT9QQE009RLFE` (in progress).
- **Regressed:** the guard's residency credit collapsed after the revert
  (`prefill_budget_exceeded` rejections with credit fell from **54 %** in the
  2026-12-14 pass to **6 %**; zero-credit rose from 46 % to **94 %**, with
  ≥128k zero-credit at 101 of 102). Filed as **`LP-0MXZAZKY00017PTK`** rather
  than folded into this validation.

## How to read a verdict

- **validated** — the change's own signal is present in its post-deploy window;
- **unexercised** — the inputs never aligned, so the change has not been tested by
  reality (recorded with the counts that explain why);
- **refuted** — the signal says it is not working.

Every verdict names the number that produced it, so a reader can re-derive it.
Each signal is gated by **its own deploy time** — judging a change on a window
that starts before it shipped is how a pre-deploy population gets read as a
refutation (2026-12-14: 1 713 pre-deploy `reason=none` promotions looked like a
refutation of the fix that removed them).
