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
| — | `measured` (n_past 0) | Zero that **no** recorded rung could answer — the honest `measured_zero` refusal |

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
- a zero without the conversation cannot be repriced blind.

## What this does not do

It does not, on its own, move `residency_resident_admits` — nothing here is
deployed yet, and the counter is only observable on a restart-free window *after*
a deploy. Per AC5 the counter move (or its recorded cause) is the next
measurement, and deploying these fixes restarts the clock for it.
