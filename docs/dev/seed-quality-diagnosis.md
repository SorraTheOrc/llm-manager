# Seed-quality diagnosis: writer, prefix, or arithmetic

LP-0MXKOYZ6R0064VVF. After the 2026-12-12 restart the seed-found rate read ~32 %
against ~73 % for the preceding 24 h, and the credited ratio read 0.55 against
0.90. Run against the **immediately preceding equal window**, the same analyser
reports the opposite:

| window | seeds | found % | credit p50 | prompt p50 | sessions with an unpaired snapshot |
|---|---|---|---|---|---|
| 15:30–16:44 (pre-restart) | 54 | 76 % | 0.02 | 213 733 | 2 |
| 16:44–now (post-restart) | 206 | 36 % | **0.46** | 69 688 | 5 |

So the "collapse" was **my comparison, not the system**: a 24 h aggregate set
against a one-hour slice, in a population of **five sessions**.

## The three causes, and how each is named

1. **writer** — a snapshot exists with no sidecar. The event count massively
   overstates the blast radius: one unpaired session re-logs `missing_sidecar` on
   *every* request. 132 events reduced to **5 distinct sessions**.
2. **prefix** — the sidecar no longer matches the incoming conversation
   (`prefix_mismatch`, `expired`).
3. **arithmetic** — a credit is `cached_tokens / estimated_tokens`, so a larger
   incoming prompt lowers the ratio with nothing wrong. The pre-restart hour's
   p50 of 0.02 was a 213 k-token prompt against an ~18 k cached prefix.

The analyser reports all three side by side plus first-vs-later dispatch (a
session's first dispatch can never be seeded, so a restart inflates the
`missing` share by construction).

## The lesson this item records

**A seed-event rate is not a population statistic at these volumes.** With 54–206
events from 1–5 sessions, the "rate" is a property of session composition, and
any before/after comparison across a restart is dominated by which sessions
happened to be busy. `sessions_by_outcome` is therefore reported beside every
event count, and a regression claim that does not quote it should be distrusted —
including mine.
