# Why prompts over 128k are not served locally

`LP-0MXNAMPL8005GAJU`. The measured answer, and the decision it forces.

## The measurement (2026-12-15)

Local share by prompt size band, 12:00 → 21:50:

| band | local share |
|---|---|
| 34–64k | 322 / 815 = 40 % |
| 64–128k | 227 / 704 = 32 % |
| 128–200k | 18 / 186 = **10 %** |
| > 200k | 0 / 181 = **0 %** |

The ladder's verdict for ≥ 128k prompts is almost always `resident_prefix_insufficient`
on a **measured** source — not attribution, not missing session ids (both fixed and
validated separately). What is *measured* is small, by rung:

| rung (≥ 128k decisions, 00:00 → 22:00) | n | reuse p50 | p90 |
|---|---|---|---|
| `measured` (live slot contents) | 200 | **0.00** | 0.00 |
| `recorded_prefix` (snapshot, coverage-bounded) | 108 | 0.13 | 0.23 |
| `cross_session` | 65 | 0.06 | 0.13 |
| `routing_credit` (sidecar, coverage-bounded) | 60 | 0.20 | 0.32 |
| `measured_last_dispatch` | 3 | 0.08 | 0.08 |

Among ≥ 128k decisions overall: **43 % have no measured prefix at all**
(`n_past_actual = 0`), and **100 %** of the non-zero ones have reuse < 0.5
(median 0.09).

## The arithmetic that decides it

The free deadline capacity is `180 s / 3.9 ms per token ≈ 46 153` tokens — the
largest cold prefill the deadline affords. A 128k prompt with the **best** reuse
observed in the band (0.20) still needs

```
128 000 × (1 − 0.20) ≈ 102 400 new tokens  >  46 153
```

and with the *median* measured reuse (0.00) it needs the whole 128 000. So no
residency rung, no snapshot bound, and no guard pricing change can make this band
fit inside the deadline on this geometry: to admit a 128k prompt within 46 153 new
tokens the reuse would have to exceed **~64 %**, and no rung reaches 21 %.

## The decision

**Neither lever in the original scope can be taken within the constraints:**

- **(a) raise snapshot coverage for large sessions** — the coverage bound is
  already the *correct* rule; what limits a ≥ 128k prompt is that the two shared
  slots are churned by 30+ sessions, so even a full snapshot credits at most the
  recorded-prefix rung's 13 % once it is coverage-bounded;
- **(b) admit on a partial prefix** — arithmetically impossible inside the 46 153
  deadline capacity (above). Admitting would need a decision to raise the deadline
  (more user wait) or add slots (a geometry change), both explicitly out of scope.

So the ≥ 128k band is **structurally remote** on this geometry, not a defect. The
honest outcome is to record that and stop presenting the band as an achievable
local target; the routing report should quote this arithmetic beside the
`too_large` count.

## What would change the answer

1. More slots (more concurrent warm prefixes) — a geometry decision, out of scope.
2. A longer `local_prefill_deadline_seconds` — buys capacity linearly, at the cost
   of user-visible first-byte latency.
3. A substantially higher reuse for a large session (a dedicated slot per big
   session) — the virtual-slot scheduler direction (`LP-0MVKU49VY006FVBU`).

Any of those is a product decision with its own item; none is a tuning of the
bounds that already exist.

## Equal-window measurement and measurability limit (LP-0MXNAMPL8005GAJU AC1/AC4)

**Measurability limit (AC1):** the partial-coverage (< 1) and `no_slot`
(reassigned-slot) classes are **not separable** from the logged residency fields
used above — the log carries the per-rung attribution and the no-prefix
(n_past_actual=0) class (43 %), but a partial-coverage-vs-reassigned split
cannot be derived from these fields; recorded here as a limit rather than
guessed.

**Post-change equal 24 h window (2026-12-22 23:30 → 2026-12-23 23:30 UTC,
restart-free):**

| band (max context) | sessions | local requests | remote requests | local share | baseline |
|---|---:|---:|---:|---:|---:|
| 128–200k | 14 | 119 | 756 | **13.6 %** | 10 % |
| >200k | 10 | 46 | 1,466 | **3.0 %** | 0 % |

`too_large` promotion lines in the same window: **4,885**.
