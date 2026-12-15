# Pool bake-off re-run: per-turn virtual slots, busy gate fixed

`LP-0MXNUGC3H006THEC` AC5. Deterministic replay of the committed 2026-10-24 thrash-window fixture through the C2 §4 protocol (`proxy/tests/pool_snapshot_bakeoff.py`), re-run with the busy gate fixed (step 1: a busy skip keeps its snapshot instead of dropping it) and the per-turn virtual-slot scheduler's bounded LRU snapshot pool as the candidate.

## Arms

| Arm | Live slots | Retained pool | Busy gate | Cal. aggregate | Cal. median >20k | Restore success | Disk (MiB) | Serve share |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| control_busy_fixed | 2 | per-session | fixed | 38.9% | 34.47% | 1.0 | 18765.44 | 0.31 |
| virtual_slots | 2 | 8 | fixed | 38.52% | 34.29% | 1.0 | 5220.27 | 0.31 |

The measured baseline is 26.1 % aggregate / 15.6 % median >20k (28 of 227 fully cold); the prior busy-relaxed diagnostic reached 32.06 % / 24.33 %.

## Gates (C2 §4.3, candidate vs the measured baseline)

| Gate | Pass | Why |
|---|---|---|
| G1 | **yes** | median 34.29% >= 31.2%; aggregate 38.52% >= 36.1%; paired per-session median delta +0.002264 (requires > 0) |
| G2 | **yes** | restore success rate 1.0 (>= 0.9); skip_when_busy+cooldown exclusion share 0.0000 (<= 0.2) |
| G3 | **yes** | live slots 2, clamp 126976 (requires 2 / 126 976; 2 x 655 360 total geometry) |
| G4 | **yes** | per-band restore cost within the adaptive timeout: 10k 0.04s <= 18.0s; 25k 0.052s <= 40.5s; 40k 0.07s <= 60.0s; 60k+ 0.09s <= 60.0s |
| G5 | **yes** | modelled disk footprint 5220.27 MiB <= 20480 MiB cap; local-serve share 0.31 vs control 0.2982 (must not be lower); cold prompts 22/309 vs control 28/227 |
| G6 | **yes** | deterministic replay (same fixture/config => identical JSON); the baseline is calibrated to the measured 26.1 % / 15.6 % reference exactly as the C4 replay does |

## Verdict: **GO**

All six gates hold: the busy-gate fix lifts reuse past the G1 threshold (calibrated 38.52 % aggregate / 34.29 % median >20k) and the bounded LRU pool holds that reuse with the live 2-slot geometry, 100 % restore success, zero busy/cooldown exclusions and a modelled disk footprint of 5220.27 MiB — well inside the 20 GiB cap and far below the unbounded control's 18765.44 MiB.

## What the run does and does not measure

- It is a replay in the snapshot-pool dimension only: slot assignment, the busy gate, the circuit breaker and the context cap are the real production predicates, but routing and admission decisions are the already-recorded fixture's.
- The unbounded control shows that the *busy-gate fix* is the dominant reuse lever; the candidate's contribution is holding the same reuse inside a bounded pool while letting >= 4 sessions interleave over the 2 physical slots per turn.
- Re-generate with `python3 proxy/tests/virtual_slot_bakeoff.py --write`; the committed JSON and this note are compared byte-for-byte by `proxy/tests/test_virtual_slot_bakeoff.py`.
