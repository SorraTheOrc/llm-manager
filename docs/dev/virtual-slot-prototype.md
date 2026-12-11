# Virtual-slot prototype (harness-side)

LP-0MVKU49VY006FVBU, measurement 5 of the virtual-slot spike
(LP-0MVGD9ZKI004ETTE). Answers the end-to-end question: what does running **8
logical sessions over 2 physical slots** cost, against today's 2 sessions on 2
slots?

## Production is untouched, by construction

The prototype is a logical→physical table owned by the **benchmark harness**:

- it lives in `proxy/benchmarks/virtual_slot_prototype.py`;
- nothing in the proxy's request path imports it;
- swaps are issued through llama-server's own slot API, so the prototype
  exercises the real save/restore mechanism without adding a routing rule.

Parent AC5 forbids adding virtual slots to production. This module is the
answer to that constraint: a measurement harness, and only that.

## The state machine

`SlotTable` maps logical session → physical slot and plans one dispatch at a
time:

| plan | when |
|---|---|
| `admit_in_place` | the session already owns a slot |
| `admit_free_slot` | a physical slot is unoccupied |
| `swap_in` | the table is full; the victim must be **saved first** |
| `refuse_victim_save_failed` | the victim's save failed |

Two properties make its numbers mean anything:

1. **A swap-out never destroys an unsaved prefix.** `plan_turn` names the victim
   and requires the driver to report `saved`; `saved=False` yields a refusal, not
   a swap. Evicting an unsaved prefix would discard exactly the reuse the
   prototype exists to measure.
2. **A failed swap leaves the table unchanged.** `bind` clears a previous holder
   before assigning, so two sessions can never alias one slot and silently share
   a KV state.

## Metrics

Per configuration: TTFT p50/p90, abandoned turns (the harness analogue of
`fallback_after_queue`), completions, restored hits, save/restore counts and swap
failures — with an explicit **A/B delta column** computed by the summariser, not
read off by eye.

## Quiet-window honesty

Two prior live sweeps failed under concurrent load (600–760 s stalls,
llama-server health probes unanswered), so the risk is known and the response is
recorded rather than retried: a run outside a quiet window carries
`validity_caveat` saying its latencies are an **upper bound** and the A/B delta is
not load-controlled. If no quiet window can be obtained, the verdict child falls
back to the analytic model and says so — the prototype does not get retried until
it produces a favourable number.

## What is not done here

The measured A/B run. It loads both configurations back-to-back (so drift is
shared) with 8 concurrent synthetic sessions over the spike's four prompt sizes,
which needs a quiet window and 0.5–0.7 GiB of snapshots per session. The state
machine, metrics and artefact path are implemented and tested (14 tests); the run
belongs in the same quiet block as the four measurement sweeps
(LP-0MXJB0FI8004E9N8).
