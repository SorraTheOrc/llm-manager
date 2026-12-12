# Event-weighted vs session-weighted rates

LP-0MXKQ4L3K008FM9I. Two units, one number, three withdrawn findings in a day.

## The distinction

| unit | answers | example |
|---|---|---|
| **event** | how much is happening (load) | 132 seed failures, 1 718 admit decisions |
| **session** | how many sessions are affected (quality) | 5 sessions, 8 sessions |

One session re-logs on every request, so an event count can be dominated by a
single retrying conversation. Measured on 2026-12-12: **132 `missing_sidecar`
failures came from 5 sessions**, and "44.7 % admitted" corresponded to 14 of 31
admitted sessions ever being served.

## The rule

**Every rate prints both.** `scripts/lib/rate_units.py` returns a `Rate` carrying
the event numerator/denominator, the session numerator/denominator, and the unit
the figure is primarily quoted in:

```
seed found: 44% of events (283/641) vs 67% of sessions (6/9); primary unit: event
```

A rate that names neither unit is the defect this module exists to prevent, so
`rate()` raises on an unknown unit rather than defaulting.

## Where it now applies

| surface | added |
|---|---|
| `scripts/attribute_admits_by_source.py` | `admit_sessions` beside `admits` |
| `scripts/explain_measured_ratio_basis.py` | `sessions_by_basis` beside dispatch counts |
| `scripts/explain_seed_quality.py` | `sessions_by_outcome` beside outcomes |
| `.worklog/monitor/residency_metrics.py` | decision/admit/seed session counts, and the paragraph names the unit |

## Comparable windows

The second half of the same mistake: a **24 h aggregate must never be compared
with a shorter slice**. The 2026-12-12 "seeding collapse" (73 % → 32 %) was that
error plus the unit error stacked; against the immediately preceding equal window
the credit had actually **improved** (0.02 → 0.46).
