# Within-budget ETA/deadline refusals — fresh 24 h re-measurement (2026-12-22 23:30 → 2026-12-23 23:30 UTC)

**Work item:** LP-0MX5CN1ST00631Q7 (AC4) — parent LP-0MVZ9U8E7007AXPL.

## Window and command

- Window: `2026-12-22 23:30:00` → `2026-12-23 23:30:00` UTC (24 h), **restart-free**
  (proxy process up since `2026-12-22T00:52:49Z`, pid 2702940, build `0e09f2e57`;
  no restart inside the window), starting more than 24 h after the free-slot
  bound fix deployed (`2026-12-21T04:49:00Z`, commit `004defa43`,
  LP-0MXWSBUEK005W533).
- Command:

```bash
python3 .pi/skills/proxy-usage-analysis/scripts/analyze_proxy_usage.py \
    --start '2026-12-22 23:30:00' --end '2026-12-23 23:30:00' \
    --no-discord --no-metrics-update --output-dir /tmp/mxri-window --json
```

## Metric: within-budget ETA/deadline refusals

| Guard reason | Baseline (frozen) | Regression window (2026-12-01) | Fresh 24 h window |
|---|---:|---:|---:|
| `eta_exceeds_budget` | 142 | 19 | 96 |
| `eta_exceeds_budget_direct` | 106 | 419 | 9 |
| `prefill_eta_exceeds_deadline` | 139 | 325 | 16 |
| `prefill_eta_exceeds_safety_budget` | 42 | 3 | 0 |
| **Within-budget total** | **429** | **766** | **121** |

The metric fell from the 766 regression to **121**, below the 429 frozen
baseline: the free-slot bound widening (004defa43) moved it as intended.

## Correlation and guard fields in the window

- Driving term: `occupancy_hold` (`occupancy_dominant_share` 61.2 %,
  `own_prefill_dominant_share` 0 %, `zero_occupancy_share` 0 %; mean
  `eta_occupancy_s` 78.5 s, mean `occupant_hold_s` 71.2 s).
- Decision path: 20.7 % free-slot / 79.3 % queued.
- Governing bound: `bound_s` mean 58.0 s against `deadline_budget_s` mean
  171.0 s; `gate_occupancy_zero_share` 0.0 (the uplift condition never met);
  `queue_bound_governs_share` 80.2 %.
- Pricing-basis limitation: 80.68 % of residency decisions carried a measured
  reuse ratio (100 % of measurable ones).

## Constraint check (no conversion into doomed admitted prefills)

- Post-acceptance evictions by reason: `prefill_eta_exceeded` 241,
  `measured_cache_deficit` 13, `prefill_queue_wait_exceeded` 1.
- Local prefill: 4,011 prefills, p50 2.0 s, p90 10.7 s, 21,317.3 slot-seconds;
  `wasted_prefill_tokens` 0.
