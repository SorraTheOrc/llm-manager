# The slot pin was dropping the progress flag

LP-0MXL3FSED004775W. Measured cache-ratio capture fell to **zero** at ~18:00 on
2026-12-12 and stayed there across two deployments, while every local dispatch
still logged `prompt_progress_injection … injected=true`.

## Cause

`proxy_to_local` injects `return_progress: true` into the **upstream** body so
llama-server streams prompt-progress events. Later, the slot-affinity pin builds
the outbound body again:

```python
pinned = pin_body(body_json, slot_id)      # slot_pin.plan_pin
```

`body_json` is the **client-visible** payload — deliberately, so the internal
`id_slot` key never reaches the recorded request (LP-0MXHNBJYD008YTRO). The
consequence was unplanned: rebuilding from `body_json` also discarded every
upstream-only rewrite in between, **including the injected `return_progress`**.

So on every pinned dispatch the proxy asked for progress, then sent a body
without the flag, and the engine — correctly — emitted none.

## Why it took until 18:00

Capture worked while pinned dispatches were a minority of local traffic and the
unpinned path still injected. As slot pinning covered more of the traffic, the
pinned path took over and capture went to zero without any code change at that
moment. A silent, gradual degradation with no failure to log.

## Fix

The pin's base body now carries the injected key:

```python
_pin_body_json = {**body_json, RETURN_PROGRESS_KEY: True}   # when injected
_dispatch_slot_pin = plan_pin(session_id, _pin_body_json, body, …)
```

The pin still rebuilds from a client-shaped dict, so `id_slot` still cannot leak
into `body_json`, and the client's own body is never mutated.

## Attribution line

One INFO per dispatch, so "we never asked" and "the engine emitted nothing" can
never again be confused (AC1):

```
prompt_progress_outbound session=<id> pinned=<true|false> return_progress=<true|false> stream=<true|false>
```

## Tests

`proxy/tests/test_pinned_body_keeps_return_progress.py` — pinning a plain body is
unchanged, a carried key survives the pin, the client body is not mutated, the
call site carries the key, and the outbound line names both facts.
