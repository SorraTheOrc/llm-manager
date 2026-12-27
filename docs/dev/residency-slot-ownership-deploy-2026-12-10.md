# Residency slot-ownership deploy (2026-12-10)

Deploy record for **LP-0MXI1CNZ7009SYNX**: the three slot-ownership fixes that
were merged on `dev` are now the code the running proxy actually serves, so the
post-fix measurement window owned by **LP-0MXHNC12Y0028IQ7** exists and can
accumulate. This document is the provenance the measurement must cite — the
window start, the loaded commits and the restart evidence — and it is
deliberately a record of one instant, not a description of current behaviour.

Adjudication context (which mechanism each fix addresses) is in
[`residency-slot-ownership.md`](residency-slot-ownership.md); the anchor's place
among earlier restarts is in
[`measurement-windows.md` § 3.1i](measurement-windows.md#31i-the-2026-12-10t205940z-anchor--the-residency-slot-ownership-deploy).

## What was deployed

| Fix | Commit | Behaviour it restores |
|---|---|---|
| LP-0MXHNBSR0001E88G | `7e4a863deb08cf8ddb8d5781df0eaa341f394a90` | Closes the slot-ownership leak and adds slot-holder liveness (H2/H4) |
| LP-0MXHNB0N2002WBOT | `209360296d653e4eb75e02afeb15f94512208de3` | Per-decision `no_slot` cause attribution (makes H1/H2 falsifiable per window) |
| LP-0MXHNBJYD008YTRO | `25d036ccb75fa414189c031c84c695ddfdb8c228` | Pins the served slot to the owned candidate (H3) |

Before this deploy the serving process (`pid 387897`, started
`2026-12-10 08:08:47` UTC) predated all three, so `id_slot_pinned` had never
been written to any log and no post-fix data existed.

## Anchor provenance

| Field | Value |
|---|---|
| Checkout | `/home/rgardler/projects/llm`, `git status --porcelain` **empty** (committed config) |
| `HEAD` | `25d036ccb75fa414189c031c84c695ddfdb8c228` — all three fixes are ancestors |
| Launch | `bash scripts/start-proxy.sh --restart --reason "LP-0MXI1CNZ7009SYNX: …"` (no ad-hoc `kill`/`pkill`) |
| Proxy pid / start | `853824`, `Thu Dec 10 20:59:40 2026` UTC |
| Restart attribution | `2026-12-10 20:59:41,638 - INFO - Proxy restart attribution: source=manual actor=unknown reason=LP-0MXI1CNZ7009SYNX: deploy slot-ownership fixes (7e4a863de ownership liveness + 209360296 no_slot attribution + 25d036ccb slot pin) — opens post-fix measurement window LP-0MXHNC12Y0028IQ7` |
| Startup log | `/tmp/proxy-startup-20261210T205940Z-853649.log` — exactly **one** `Proxy restart attribution` and **one** `Application startup complete` |
| Previous log | rotated aside to `/var/log/llama-proxy/proxy.log.2026-12-10_205937`; the live `proxy.log` starts at the anchor |
| `llama-server` | restarted with the proxy (`pid 853988`, `20:59:43` UTC) — the KV / prompt cache is **cold** at the anchor |
| Routing thresholds | `cold=38000 warm=300000 (ctx=655360 slots=2 per_slot_cap=323584 economic_ceiling=300000)` |
| Health after restart | `status=healthy`, `llama_server_running=true`, `tts_server_running=true`, `tts_server_healthy=true`, `slots_stale=false` |

## AC2 evidence: the pinning fix is live

`grep -c 'id_slot_pinned' /var/log/llama-proxy/proxy.log` → **9** in the first
six minutes after the anchor (0 before it, on the whole pre-fix corpus). Every
one of the 9 residency decisions carries the field; the population is
`id_slot_pinned=true` ×1 / `false` ×8 with `slot_candidate=0` ×1 / `none` ×8 —
i.e. the one decision whose session owned a candidate is exactly the one that
pinned it. That line, unpinned corpus-wide before the deploy:

```text
2026-12-10 21:00:37,134 - INFO - routing_resident_prefix provider=local model=Qwen decision=resident_prefix_insufficient n_past_actual=0 estimated_tokens=56038 reuse_ratio=0.000000 slot_owner_session=audit-AH-0MXG6O7RE0003O0V-phase2_deep-b60ce58c residency_source=measured measurement=measured min_ratio=0.50 tenants=none occupants=0 session=audit-AH-0MXG6O7RE0003O0V-phase2_deep-b60ce58c threshold_applied=warm threshold_value=300000 admission_overhead_ms=0.096 slot_candidate=0 new_tokens=56038 residency_cause=measured_zero id_slot_pinned=true
```

The `false` population is expected at an anchor: a restart empties
`proxy.session._slot_owners`, so a session can only pin after a dispatch has
bound a slot. Ownership rebuilds from real traffic, not from the deploy.

## Deploy probe (excluded from the window census)

To prove the field is emitted without waiting for organic traffic, two
`46 001`-token requests (above the `38 000`-token cold threshold, so the
residency ladder is reachable) were sent under the synthetic session
`LP-0MXI1CNZ7009SYNX-deploy-probe`: the first was served locally
(`46 035` prompt tokens), the second returned `503` with every remote provider
skipped. Both are **excluded** from the window census and named here so the
measurement can discount them: the probe session emitted **zero**
`routing_resident_prefix` lines (an explicitly named local model is dispatched
directly, not through the provider-chain selection that owns the residency
gate), so it contributes no decisions — it did hold a local slot for ~138 s of
prefill during the queue wait.

## The window this anchor opens

| Field | Value |
|---|---|
| Window start | `2026-12-10T21:00:00Z` |
| Window end (≥ 24 h) | `2026-12-11T21:00:00Z` |
| Owner | LP-0MXHNC12Y0028IQ7 (`startOn` set to the window end) |
| Restart-free rule | Exactly one `proxy-startup-*.log` must cover the window, holding exactly one `Proxy restart attribution` / `Application startup complete` pair; a new startup log inside the window invalidates it |
| Procedure | [`residency-slot-ownership.md` § Re-measurement procedure](residency-slot-ownership.md#re-measurement-procedure-restart-free--24-h) |

The start is the **first whole minute after** the attribution, not the raw
restart instant: pinning `20:59:41` would put the anchor's own
`Logging initialised … pid=853824` line (`20:59:41,633`) inside the window and
fail the restart-free evidence rule for a reason that is an artefact of the
pin. The same lesson is recorded in
[`measurement-windows.md` § 3.4](measurement-windows.md#34-measured-windows-completed--precedent-not-actionable).

**Do not restart again inside the window.** A second startup log invalidates
the comparison, and this item is the deploy — the measurement item owns the
window, the frozen-baseline comparison and the honesty revision.

## Other windows at this anchor

Nothing was armed when this restart landed (§ 3.1h of
[`measurement-windows.md`](measurement-windows.md) took no arm), so the restart
truncates no open window:

| Item | Effect |
|---|---|
| **LP-0MXHNC12Y0028IQ7** (re-measure residency) | **Opened** — window start `2026-12-10T21:00:00Z` |
| **LP-0MWBZVU04007OII2** (group-3 validation: one attributed restart + ≥ 24 h) | **Anchor available** — the attributed restart it asked for now exists; it stays held on its producer review (`needsProducerReview`) |
| **LP-0MWM0CRPQ000E2LJ** (V3 7-day restart-free) | Unaffected — no arm is open; its `startOn` remains `2026-12-17T22:00:00Z` |
| **LP-0MXB3EPG5006BEKC**, **LP-0MXF3MD9I004QM3G** (24 h post-deploy measurements) | Unaffected — both remain armed for `2026-12-17T22:00:00Z`; this anchor is 7 days earlier and settles nothing for them |
