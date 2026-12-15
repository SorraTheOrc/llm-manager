## Implemented: the deadline capacity is knowable on the free-gate path

Two changes in `proxy/proxy/prefill_eta.py`:

**1. The donor cold bucket** (`_cold_donor_bucket`, LP-0MXNUGADE008126B).
`deadline_capacity()` reads the cold window for the **prompt's own** context
bucket, but cold samples only accumulate for genuinely-cold LARGE prefills
(`processed_tokens >= 32 000`). A free-pool request is one that got through, so
its `new_tokens` is small and its bucket has no cold samples →
`deadline_capacity_tokens` came out uncalibrated on every free-pool line. Now, when
the prompt's own bucket has fewer than `min_samples` cold samples, the **largest
calibrated** bucket's window is borrowed: per-token cost grows with context length,
so a long-context rate over-estimates a short prompt's cost and under-states the
capacity it affords (conservative by construction). The own bucket still wins when
it is calibrated; with no calibrated bucket anywhere nothing is invented.

**2. The inert decision reports the effective budget.** The closures built before
the budget block (`_inert`) returned `budget_tokens=guard_cfg.cold_prefill_budget_tokens`
and no `free_pool_deadline_price`, so even when the free-pool rule raised the cap
the log line showed 25 000 and `false` — the rule was invisible. Both now report
the budget that was actually compared.

**Tests** (`proxy/tests/test_cold_bucket_donor.py`, 6): a small prompt borrows the
large bucket and sees the same rate; no calibrated bucket anywhere invents
nothing; an own calibrated bucket still wins; the donor is the largest calibrated
bucket; and the end-to-end case — a free pool with a calibrated large bucket
prices up to the deadline capacity and admits a 30 000-token prompt the flat cap
refused.

## The remaining gap, recorded not hidden

`min_samples` is 5 and the cold window has **never exceeded 3 samples** in the
whole log history (checked 2026-12-15: a distribution of 43 413 lines at 0, 255 at
1, 171 at 3, 6 at 2). So the donor has nothing to borrow until a cold bucket
calibrates, which it effectively never does in this workload. Filed as a
follow-up: decide whether the cold window's `min_samples`/predicate fits the
workload, because `LP-0MXMI4WQ7006KYS4` stays unexercised until it does.
