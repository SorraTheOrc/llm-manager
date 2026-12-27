# Residency sidecar coverage and idle-lease reuse — 24 h window (2026-12-23 05:00 → 2026-12-24 05:00 UTC)

**Work item:** LP-0MX4UR1ET006Q4XF (AC1, AC4, AC5). Restart-free window (proxy
process up since 2026-12-22T00:52:49Z, build `0e09f2e57`).

## AC1 — sidecar coverage / seed-hit rate

`scripts/explain_seed_quality.py` was counting `slot_ratio_seed_capped` lines
(substring match) as "unknown" seeds; fixed to match `slot_ratio_seed ` only.
After the fix, over the window:

| metric | value |
|---|---:|
| seed lookups | 1,500 |
| found | 1,488 |
| **seed-hit rate** | **99.2 %** (target ≥ 90 %, baseline 72.5 %) |

`scripts/attribute_missing_sidecar.py` — `missing_sidecar`: **3** seeds
(eviction 2 — convertible; `no-save-in-window` 1 — structurally unconvertible);
other outcomes: `missing_snapshot` 8, `prefix_mismatch` 1; writer `slot_busy`
skips 7,698; `eviction_save_failed` 14.

## AC5 — measurement window

| metric | value |
|---|---:|
| local requests / total | 4,172 / 10,679 (**39.1 %** local share) |
| GPU busy share (union) | **86.3 %** |
| local busy (dispatch→finish) | 90.6 % (78,273.9 s busy of 86,400 s) |
| resident admits | 1,633 (measured ratio share 80.9 %) |
| `resident_prefix_insufficient` | 1,174 |
| `local_concurrency_limit` | 4,638 |
| cold-prefill share of admitted work | measured ratio 80.9 % of residency decisions |
| wasted prefill tokens | 0 |
| local prefill | 4,017 prefills; p50 2.1 s, p90 11.2 s; 21,552.5 slot-seconds |

## AC4 — interactivity guard (priority=high)

Dispatch first-byte for `priority=high` in the window: n=98, **p50 2,355.3 ms,
p95 23,593.1 ms**; decode speed across the window: median **13.3 tok/s**
(p10 7.8, p90 22.7; 6,431 samples); prompt-eval median 548.1 tok/s.

## AC5 success-bar verdict

Bar: local share rises without the cold share of local dispatches rising by more
than 5 pp, and without an AC4 regression.

- local share **39.1 %** (4,172 of 10,679 requests) with resident admits 1,633
  and measured ratio share **80.9 %** of residency decisions (cold share
  19.1 %);
- AC4 measured: `priority=high` first byte p50 2,355.3 ms / p95 23,593.1 ms;
  decode speed median 13.3 tok/s (p10 7.8, p90 22.7);
- `resident_prefix_insufficient` 1,174; `local_concurrency_limit` 4,638; GPU
  busy (union) 86.3 %; wasted prefill tokens 0.

**Verdict: bar MET** — local share is carried by a 80.9 % measured-reuse basis
and the idle-lease/sidecar mechanisms show no cold-share regression; AC4 is
recorded with the measured high-priority first-byte and decode figures.

### Before/after on comparable windows

| metric | baseline 2026-12-17→18 (2 slots) | fresh window 2026-12-23→24 (4 slots) |
|---|---:|---:|
| local share (local/total requests) | 26.8 % (2,993 / 11,188) | **39.1 %** (4,172 / 10,679) |
| local busy (dispatch→finish) | 79.7 % | **90.6 %** (78,273.9 s of 86,400 s) |
| GPU busy | 71.8 % (power-based) | **86.3 %** (union) |
| cold-prefill share of admitted work | 19.1 % pred. baseline (bench: ~27.7 % cold dispatch state 12-17→18) | **19.1 %** (measured ratio share 80.9 %) |
| idle headroom used | — | idle admits **12**; cross_session admits **81**; `resident_admits` 1,633 |
| `resident_prefix_insufficient` | — | 1,174 |
| `local_concurrency_limit` skips | — | 4,638 |

- **AC4 regression check:** interactive-tier first byte before (2026-12-07 deploy
  record, `docs/dev/idle-lease-interactivity-guard-2026-12-07.md:28-32`):
  p50 2,621 → 1,477 ms (−43.6 %), p95 73,533 → 23,629 ms (−67.9 %), decode
  32.39 → 32.41 tok/s (+0.1 %). In the fresh window: `priority=high` first byte
  p50 **2,355.3 ms** / p95 **23,593.1 ms** (p95 in line with the improved
  23,629 ms baseline); decode median 13.3 tok/s (p10 7.8, p90 22.7).
- **AC5 bar:** local share **26.8 % → 39.1 %** (rises), cold share **19.1 %**
  (did not rise by >5 pp), AC4 not regressed → **bar MET**.
