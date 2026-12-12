# A timed-out save must not leave an unseedable snapshot

LP-0MX69A1OG008IOLF. When the proxy's `POST /slots/{id}?action=save` raises a
**client-side `ReadTimeout`**, llama-server has usually finished writing the file
— the proxy just never sees the 200. It therefore recorded `saved=False` and wrote
**no routing-ratio sidecar**, leaving a `.bin` that no later seed could use.

This is the residual the sidecar reconciliation kept reporting as "unpaired, with
no skip line": there was no skip, because the code path stopped at the timeout.

## Behaviour

| save outcome | before | after |
|---|---|---|
| 200 OK | sidecar from a trustworthy count | unchanged |
| **timeout, file present and size-stable** | **no sidecar, silent** | **sidecar written**, logged `slot_save reconciled … reason=read_timeout_but_snapshot_present size=<n>` |
| timeout, no stable file | no sidecar | unchanged, now logged `slot_save abandoned … reason=read_timeout_and_no_stable_snapshot` |
| any other failure (HTTP error, connect error, …) | no sidecar | **unchanged** — reconciliation is gated on the failure *class*, not the boolean |

## Why the gate matters

`_call_slot_endpoint` returns a bare boolean, so "failed" cannot distinguish a
timeout from a genuine failure. Reconciling on the boolean alone would pair a
snapshot for *any* failure — which breaks the established contract that a failed
save writes no sidecar (`TestSidecarWriterOnSave::test_failed_save_writes_no_sidecar`
caught exactly that during this change).

The failure class is therefore exposed per `(action, slot_id)` by
`session._set_last_slot_call_failure` / `slot_call_failed_with_timeout`, cleared
on every success. It is deliberately tiny and not a general-purpose registry.

## The completeness guard

A partially written file must never be paired. `_reconcile_timed_out_save`
requires the file to be **present**, **non-empty**, **absolute** (llama-server
resolves a bare basename itself, so the proxy must not guess a directory) and
**size-stable** across a bounded wait of `_RECONCILE_STABILITY_SECONDS` (0.25 s).
Anything else returns `None` and the caller keeps today's behaviour.

The wait is bounded on purpose: a save path must never block the request pipeline.

## What is not changed

- The token count still comes from `sidecar_cached_tokens`; `0` writes no sidecar
  and records `reason=no_trustworthy_count`. Nothing is ever invented.
- No second save path, no new gate, no timeout tuning (that is LP-0MVVX6RM3001P4EY).
- The reverse direction (a sidecar outliving its snapshot) stays in LP-0MX6995CP004YE7G.

## Tests

`proxy/tests/test_slot_save_timeout_reconciliation.py` — a stable file is
reconciled, absent/empty/growing files are not, a bare basename is not, the wait
is bounded, and a genuine failure is never reconciled.
