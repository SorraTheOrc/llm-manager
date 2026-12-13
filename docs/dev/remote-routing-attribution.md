# Why did a request resolve remote?

LP-0MXMGBC3Q004XEGX. Raw counts of `outcome=remote` do not answer the question that
matters, because the **same reason** means opposite things depending on what the
caller wanted:

| observation | reading |
|---|---|
| `preference=remote-ok … remote reason=resident_prefix_insufficient` | policy working — the caller accepted remote |
| `preference=local-preferred … remote reason=resident_prefix_insufficient` | a **lost local serve** |
| `reason=local_concurrency_limit` / `local_admission_guard` | **capacity** refused it |
| `reason=context_too_large` | deliberate — the prompt cannot fit locally |
| `outcome=local` / `pinned` | **served** — not a remote resolution at all |

`./scripts/explain_remote_routing.py --hours 1 [--compare]` prints all four buckets
with **events and distinct sessions**, then names the largest lost-local cause.

## Measured 2026-12-13 (1 h)

| bucket | events | sessions |
|---|---|---|
| deliberate | 222 | 7 |
| capacity | 198 | 10 |
| **lost_local** | **117** | 7 |
| served | 106 | 11 |

**61 % of local-preferred requests did not get a local serve**, and the largest
single cause is `promoted` with **no reason recorded** (114 events, 6 sessions) —
i.e. the routing promoted the request to remote without saying why. That is the
first concrete answer to "why is everything going remote", and it is a gap in
attribution rather than a capacity limit.

## A classification bug this tool shipped with for ten minutes

The first version bucketed `local-preferred … local` as `lost_local`, which reads
exactly backwards, and counted `remote-ok … local` as a deliberate *remote*
resolution. Locally served requests now have their own bucket and are excluded from
the three remote buckets; the tests pin the inversion.
