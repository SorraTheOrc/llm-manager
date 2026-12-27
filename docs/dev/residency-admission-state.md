# Admission must see the state the request runs with

LP-0MXI6I52V0027124. Two ordering defects made the residency verdict
structurally pessimistic. Both are fixed in the ladder itself.

## D2 — a measured zero shadowed the recorded rungs

`resolve_resident_prefix` returned at **rung 1** for any non-`None` live
`context_tokens`, so a slot reporting exactly `0` ended the ladder. That zero
shadowed rung 2 (`_measured_last_dispatch_total`) entirely — measured
2026-12-10 as `residency_source=measured` **607** against
`measured_last_dispatch` **0**, i.e. rung 2 was dead code in production.

A live zero does not mean "this session has no prefix". The snapshot path saves
the session's context after every served turn and restores it during dispatch,
so at decision time an empty slot usually means *not restored yet*.

The ladder now continues past a zero, in this order:

| Rung | Basis | Condition |
|---|---|---|
| 1 | `measured` | Live `context_tokens > 0` (unchanged) |
| 2 | `measured_last_dispatch` | Zero (now reachable — was shadowed) |
| 2b | `recorded_prefix` | Zero + a recorded prompt prefix whose message fingerprints still prefix-match the incoming conversation |
| 2c | `routing_credit` | Zero + the router's own `expected_cached_ratio` > 0 — i.e. `seed_cached_ratio` already found the session's snapshot **on disk** and the routing decision priced the request at that reuse |
| — | `measured` (n_past 0) | Zero that **no** recorded rung could answer — the honest `measured_zero` refusal |

Rung 2c exists because rung 2b alone was not enough. `recorded_prefix` reads an
**in-process** dict (`_last_prompt_prefix`), so it is blind to a prefix restored
from the on-disk sidecar by `seed_cached_ratio()` — which is how the restores
actually happen. In the 2026-12-10 window `slot_ratio_seed` returned `found` on
**3 539** of 4 328 seeds at ratio **0.90** (90.4 % above 0.5), while the ladder
reported a zero on every one of them and admitted once in 3 021 decisions. Rung
2c prices the verdict from `expected_cached_ratio` — the very number the routing
decision already trusts and logs as `routing_check cached_ratio=` — so the
admission and the routing price can no longer disagree.

Rung 2b is the AC1 alternative: the decision now **reads the recorded / restored
prefix size the restore will apply**, rather than requiring the restore call in
`router.py` to move ahead of the admission decision. Two guards keep it honest:

- **ownership** — the record is trusted only while the session still owns a slot
  (registry binding *or* the snapshot's own `owner_session`, which is the same
  registry joined differently);
- **fingerprints** — `slot_cache_ratio.prefix_matches` must still cover the
  incoming conversation's head, so a changed system prompt or a truncated
  history earns nothing.

Every failure mode — a missing record, a mismatched fingerprint, an unreadable
store — degrades to the verbatim zero, never to a fabricated prefix (`AC4`
fail-open).

## D1 — the restore runs after the verdict

`_restore_slot_snapshot` lives in the dispatcher (`proxy/proxy/router.py`),
downstream of the admission decision, so a restore can never influence it.
This item addresses that through the AC1 alternative above: the verdict consumes
the recorded prefix the restore will apply, so it no longer matters *when* the
restore call happens — the decision prices the same state either way.

The evidence for the asymmetry stays recorded rather than fixed by reordering
the pipeline: 829 `slot save_slot_ch` vs 19 `load_slot_ch` in the window. Saves
are taken constantly, restores rarely, and every restore until now landed after
the decision that needed it.

## Tests

`proxy/tests/test_residency_admission_sees_dispatch_state.py`:

- a live zero **with** a matching record is priced from it
  (`source=recorded_prefix`, ratio from the record);
- a live zero whose record no longer matches **refuses** with the verbatim
  measured zero (no fabrication);
- a live zero with no record refuses;
- a non-zero measurement is unchanged (rung-1 regression pin);
- an unreadable record fails open to the honest zero;
- a zero without the conversation cannot be repriced blind;
- a restored sidecar credit (0.90) prices a zero at 45 000 tokens
  (`source=routing_credit`);
- a credit above 1.0 is clamped (no over-admission);
- a live measurement still beats the credit, and an in-memory record still beats
  it;
- no credit (`None` / `0.0`) leaves the honest zero;
- the credit clears the gate's own `min_ratio` comparison end to end.

## The whitelist trap

`ResidentPrefixFacts.resident` is a **closed whitelist**, and the ladder refuses
at `elif not facts.resident` *before* it ever compares `reuse_ratio` to
`min_ratio`. A rung whose source is absent from that tuple can therefore never
admit, no matter what ratio it reports.

Rungs 2b and 2c shipped without membership. In the first hour after deploy the
ladder refused **19 decisions carrying `reuse_ratio` up to 0.73** against
`min_ratio=0.50` and admitted nothing from a credited source — the single admit
was an ordinary `measured` one. Every unit test passed, because each asserted
the *facts* the rung produced rather than the *verdict* that consumed them.

The fix is membership for `recorded_prefix` and `routing_credit`; the guard is
`test_a_credited_source_is_resident`, parametrised over every prefix-bearing
source, plus `test_a_credited_source_clears_min_ratio_end_to_end`. Both the
membership and its test are load-bearing: comment them together or not at all.

## What this does not do

It does not, on its own, move `residency_resident_admits` — nothing here is
deployed yet, and the counter is only observable on a restart-free window *after*
a deploy. Per AC5 the counter move (or its recorded cause) is the next
measurement, and deploying these fixes restarts the clock for it.
