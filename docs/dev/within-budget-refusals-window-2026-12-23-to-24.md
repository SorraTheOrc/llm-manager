# Within-budget ETA/deadline refusals — fresh 24 h re-measurement (2026-12-23 00:53 → 2026-12-24 00:53 UTC)

**Work item:** LP-0MX5CN1ST00631Q7 (AC4) — parent LP-0MVZ9U8E7007AXPL.

## Window and command

- Window: `2026-12-23 00:53:00` → `2026-12-24 00:53:00` UTC (24 h), **restart-free**
  (proxy process up since `2026-12-22T00:52:49Z`, pid 2702940, build `0e09f2e57`;
  no restart inside the window). The window starts ≥ 24 h after both changes:
  the free-slot bound fix (`2026-12-21T04:49:00Z`, commit `004defa43`,
  LP-0MXWSBUEK005W533) and the slot-count 2 → 4 change (`2026-12-22T00:52:49Z`,
  commit `0e09f2e57`, LP-0MXXWGOKK004NA6U).
- Command:

```bash
python3 .pi/skills/proxy-usage-analysis/scripts/analyze_proxy_usage.py \
    --start '2026-12-23 00:53:00' --end '2026-12-24 00:53:00' \
    --no-discord --no-metrics-update --output-dir /tmp/mx5cn-window --json
```

## Bar and verdict

**Bar:** the within-budget ETA/deadline refusal count falls from the 766
regression to at or below the 429 frozen baseline.

**Verdict: MET.** Refusals fell from **766 → 136**, a **−82.2 %** change, and
**−68.3 %** below the 429 baseline.

| Guard reason | Baseline (frozen) | Regression window (2026-12-01) | Fresh 24 h window |
|---|---:|---:|---:|
| `eta_exceeds_budget` | 142 | 19 | 104 |
| `eta_exceeds_budget_direct` | 106 | 419 | 13 |
| `prefill_eta_exceeds_deadline` | 139 | 325 | 19 |
| `prefill_eta_exceeds_safety_budget` | 42 | 3 | 0 |
| **Within-budget total** | **429** | **766** | **136** |

## Correlation and guard fields in the window

- Driving term: `occupancy_hold` (`occupancy_dominant_share` 58.8 %,
  `own_prefill_dominant_share` 0.7 %, `zero_occupancy_share` 0 %; mean
  `eta_occupancy_s` 75.2 s, mean `occupant_hold_s` 65.6 s).
- Decision path: 23.5 % free-slot / 76.5 % queued.
- Governing bound: `bound_s` mean 58.0 s against `deadline_budget_s` mean
  171.0 s; `gate_occupancy_zero_share` 1.5 %; `queue_bound_governs_share` 80.1 %.
- Pricing basis: 44.9 % measured / 55.1 % predicted / 0 % unknown; 80.86 % of
  residency decisions carried a measured reuse ratio (100 % of measurable ones).

## Constraint check (no conversion into doomed admitted prefills)

- Post-acceptance evictions by reason: `prefill_eta_exceeded` 222,
  `measured_cache_deficit` 10, `prefill_queue_wait_exceeded` 1.
- Local prefill: 4,017 prefills, p50 2.1 s, p90 11.2 s, 21,552.5 slot-seconds;
  `wasted_prefill_tokens` 0.
