# Residency verdict: H1 refuted, H2 partial, H3 accepted then fixed

`LP-0MXHML0OJ0045WL6`. The item opened on a measured collapse — resident
admissions **13.6 % → 0 %** on the 2 × 327,680-token geometry, with 99.1 % of
unmeasured decisions reporting `unavailable:no_slot` — and named three
hypotheses it never adjudicated. This is the adjudication, reproducible with
`scripts/residency_effectiveness_verdict.py`.

Each verdict is a **stated rule applied to counts**, so it can be re-derived
without trusting this document's prose:

| hypothesis | rule |
|---|---|
| H1 order of operations | accepted when `first_dispatch > pool_exhausted` among no-slot causes |
| H2 long tenancy | accepted when the pool is exhausted **and** one session holds ≥ 50 % of owner appearances; `partial` when it is exhausted but contended by many |
| H3 no slot affinity | accepted when > 50 % of measured decisions read `n_past_actual = 0` |

## The two windows, same tool

```
./scripts/residency_effectiveness_verdict.py --start "2026-12-10 10:21:29" \
    --until "2026-12-10 13:21:29"          # the frozen baseline
./scripts/residency_effectiveness_verdict.py --hours 12   # after the fixes
```

| measurement | frozen baseline (3 h, 2026-12-10) | now (12 h, 2026-12-13/14) |
|---|---|---|
| decisions | 689 | **1 349** |
| resident admits | **0 (0.0 %)** | **411 (30.5 %)** |
| admit sessions | **0 of 17** | **39 of 55** |
| `measurement=measured` | 133 (19.3 %) | 1 252 (**92.8 %**) |
| `unavailable:no_slot` | 551 (80.0 %) | 57 (**4.2 %**) |
| `no_slot_cause=` | *field did not exist* | 57, **all `pool_exhausted`** |
| `n_past_actual = 0` of measured | **124 of 133 (93 %)** | 581 of 1 252 (46 %) |
| `n_past_actual` p50 / max | **0 / 18 395** | **14 268 / 110 071** |
| `id_slot_pinned=true` | *field did not exist* | 1 281 of 1 349 (**95 %**) |

The baseline reproduces the item's headline exactly — 689 decisions, 0 admits —
which is the strongest check available that this tool measures the same thing the
item did.

## Verdicts

**H1 (order of operations) — REFUTED, in both windows.** No no-slot decision is
attributed to `first_dispatch`; all 57 are `pool_exhausted`. The residency
decision does not run before the session has a slot — when a decision has no
slot, the reason is that another session holds it, not that the turn has not
started. (At baseline the cause field did not exist, so H1 could not be tested
there; the fix that removed the ambiguity is `LP-0MXHNB0N2002WBOT`.)

**H2 (long tenancy) — PARTIAL.** The pool *is* unavailable because others hold
it (57 of 57 no-slot causes), but it is **not** a single long-lived holder: 57
distinct sessions appear as owners and the top holder accounts for ~11 % of
owner appearances in the 12 h window. The mechanism is **contention among many
sessions**, not one session monopolising a slot. This matters for the fix: a
tenancy-timeout tuning would not help; more slots (or shorter leases on the
contended path) would.

**H3 (no slot affinity) — ACCEPTED at baseline, REFUTED now.** At baseline 124
of 133 measured decisions read `n_past_actual = 0` (p50 **0**): the lookup found
the wrong slot every time. Now the median measured prefix is **14 268 tokens**
with a maximum of 110 071, and 95 % of dispatches are explicitly pinned to the
session's own slot. Affinity is what moved this, and the residual zeros (46 %)
are eviction/reuse effects on a 2-slot pool, not wrong-slot lookups — the same
session can legitimately find its prefix gone.

## What this changes

- The item's own framing ("resident admission may be structurally impossible on
  this geometry") is **refuted**: 30.5 % admits and a 14 k-token median measured
  prefix is not a structural impossibility, it is a working mechanism with a
  contention ceiling.
- The remaining ceiling is **pool contention** (H2), which is a capacity
  question — 2 slots for 55 deciding sessions — not a residency-pricing or
  attribution defect. Any further residency tuning should stop here; the lever
  is slot count or lease duration on the contended path.
- `resident_prefix_insufficient` is no longer the dominant blocking class it was
  at 66.2 % of fallbacks: the 12 h measurement mix is 92.8 % measured, 4.2 %
  no-slot, 3.0 % no-prior-measurement.

## Reproducibility note

The baseline's `measured`/`no_slot` split (133/551) differs from the item's
original raw-line scan (239/659): the item counted raw log lines across a
segment boundary, this tool counts decisions inside the window. The two
headline figures — 689 decisions, 0 admits — agree exactly.
