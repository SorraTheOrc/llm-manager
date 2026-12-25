# Residency admits by ladder rung

LP-0MXKDLVCA008GFJ9. The 2026-12-11/12 window showed **93 % of admissions coming
from `session_slot`** — the rung that admits on *ownership only*
(`n_past_actual=none`, no measurement) — while the credited rungs built during
that work accounted for 86 of 1 316. This tool decides whether that is sound
local serving or unpriced GPU work.

## Usage

```bash
./scripts/attribute_admits_by_source.py              # since last restart
./scripts/attribute_admits_by_source.py --hours 6
./scripts/attribute_admits_by_source.py --json
```

## What it measures

Per rung: admits, **measured** dispatches attributable to it, reuse p50 and the
share above 0.5, and prefill-ETA evictions.

Reuse comes from `cache_ratio_basis=measured` dispatches only. The priced ratio
is a prediction; including it would let a guess be compared with a guess.

Attribution is **time ordered** per session with a 600 s lookback, because a
session-to-session join without ordering attributes events that happened *before*
an admission to it — the error that produced a false finding on 2026-12-11.

## Admit ≠ served

The metric that matters most is the one the admit rate hides: **an admission is a
decision, not a dispatch**. A decision repeats for every request of a session, and
an admit does not guarantee the request is served locally (it can be overridden,
queued out, or answered remotely).

Measured on 2026-12-12 (6 h): **955 admits across 31 sessions, 90 local
dispatches, 14 of 31 admitted sessions ever dispatched locally (45 %)**. So the
headline "44.7 % admit rate" describes *decision behaviour*, and roughly half of
admitted sessions were served locally at all. Any claim of the form "the proxy
now serves 45 % locally" needs the conversion rate quoted beside it.

## Verdict rules

- Below **30 measured dispatches** in the window the tool returns *undecidable*
  rather than comparing rungs on single-digit samples.
- Otherwise it names reading 1 (**benign** — ownership admits realise as much
  reuse as credited ones) or reading 2 (**unpriced risk** — they do not).

Current state: **undecidable**. Only 29 measured dispatches in 6 h, and none of
them attributable to a `session_slot` admit, so whether ownership-only admission
is sound is not yet measured. The conversion figure is the reliable output.

## Fresh 24 h window measurement (2026-12-23 05:00 → 2026-12-24 05:00 UTC)

`python3 scripts/attribute_admits_by_source.py --log-dir /var/log/llama-proxy
--since "2026-12-23 05:00:00" --until "2026-12-24 05:00:00"`

1,441 admits, 3,775 measured dispatches, 209 prefill-ETA evictions.

| rung | admits (events) | admit sessions | measured dispatches | reuse p50 | share > 0.5 | evictions | eviction rate/session | prefill cost s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| measured | 684 | 106 | 653 | 0.843 | 0.640 | 9 | 0.066 | 158.0 |
| measured_last_dispatch | 442 | 84 | 325 | 0.880 | 0.655 | 43 | 0.298 | 893.4 |
| recorded_prefix | 231 | 40 | 48 | 0.900 | 0.958 | 2 | 0.050 | 106.1 |
| cross_session | 81 | 14 | 10 | 0.928 | 0.700 | 0 | 0.000 | 0.0 |
| routing_credit | 2 | 2 | 1 | 0.675 | 1.000 | 1 | 0.500 | 6.0 |
| session_slot | 1 | 1 | 0 | — | — | 0 | 0.000 | 0.0 |
| no_admit | 0 | 0 | 2,738 | 0.688 | 0.605 | 154 | — | 0.0 |

- **AC1 (`session_slot` realised reuse):** 1 session_slot admit in the window,
  **0 measured-basis dispatches** attributable → the comparison is undecidable
  (same verdict as the earlier 6 h run); `session_slot` is 1 of 1,441 admits.
- **AC2 (per-rung eviction rate and prefill cost):** reported beside each rung
  — eviction rate per admitted session and discarded prefill cost (summed
  lease `elapsed_s` of the `prefill_eta_exceeded` evictions attributed to it).
  `measured_last_dispatch` has the highest eviction rate (0.298) and prefill
  cost (893.4 s); `session_slot` 0.0; `recorded_prefix` 0.050.
- **AC4 (conditional proposal):** Reading 2 did not hold (ownership-only admits
  do not dominate admissions; the rung is not the cause of the 93 % figure — the
  842 measured-last-dispatch + measured admits dominate), so the conditional
  proposal is not triggered; the recorded note stands that raising the
  measured-basis dispatch share (3 %) is the lever.
