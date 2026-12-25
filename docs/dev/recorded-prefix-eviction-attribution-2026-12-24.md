# `recorded_prefix` admits and prefill-ETA evictions — attribution record

**Work item:** LP-0MXJ28XA6005N055 (AC1, AC2, AC3, AC5).

## Refutation of the original 6/10 figure (AC3/AC5)

The item was filed on a session-to-session join that matched evictions to
admits **without time ordering**; the evictions had happened before those
sessions were admitted. The time-ordered join (nearest preceding decision within
600 s) on the original 165-eviction window reported **0** evictions following a
residency admit (`docs/dev/prefill-eta-eviction-attribution.md` §"A confound this
tool exists to prevent"). The 60 % figure is therefore a join confound, not a
ladder defect.

## Fresh 24 h window (2026-12-23 05:00 → 2026-12-24 05:00 UTC) — AC1/AC2

`python3 scripts/prefill_eta_eviction_attribution.py --log-dir /var/log/llama-proxy
--since "2026-12-23 05:00:00" --until "2026-12-24 05:00:00" --markdown`

209 evictions / 24 h (8.7/h) across 131 sessions. Eviction rate per admitted
session, split by admit source (AC2, `recorded_prefix` and `routing_credit`
separate rows):

| admit source | admitted sessions | evicted sessions | eviction rate |
|---|---:|---:|---:|
| `residency_admit:recorded_prefix` | 40 | 1 | **2.5 %** |
| `residency_admit:routing_credit` | 2 | 0 | **0.0 %** |
| `residency_admit:measured` | 106 | 5 | 4.7 % |
| `residency_admit:measured_last_dispatch` | 84 | 12 | 14.3 % |
| `admission_guard:eta_exceeds_budget_direct` | 469 | 46 | 9.8 % |

Restore outcome for the one evicted `recorded_prefix` admit (AC1, reported on
each eviction's detail as `restore_outcome`): **none** — no `slot_ratio_seed`
restore line in the lookback (the credited admit had no restore attempt).
`eta_error` class by admit source: the 60 evicted guard admits are all
`eta_error`; the evicted recorded_prefix admit is `no_prediction`.
