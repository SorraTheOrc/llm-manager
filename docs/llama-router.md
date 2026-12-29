# Llama Router Mode

This note summarizes how to run llama-server in router mode for multi-model co-residency with the proxy.

## Overview

Router mode allows llama-server to host multiple models concurrently by launching child processes per model.
The proxy can keep embeddings and a primary model available without restarts.

## Configuration

- `models.ini` defines router presets (default location: repo root `models.ini`).
- `proxy/config.yaml` enables router mode and can preload models. It is the
  **authoritative base** config: the mode profiles `proxy/config-fast.yaml`
  and `proxy/config-cheap.yaml` are overlays deep-merged on top of it by
  `load_config()` (recursive dict merge; lists/scalars in the overlay replace
  the base value wholesale). See the README's
  [Config model](../proxy/README.md#config-model-base--mode-overlays).

Example `server` config:

```yaml
server:
  llama_router_mode: true
  llama_router_preload:
    - "embeddings"
    - "qwen"
  llama_models_max: 2
  max_concurrent_queries: 4
  backend_retry_attempts: 3
  backend_retry_base_delay_seconds: 0.25
  backend_retry_max_delay_seconds: 2.0
  backend_retry_jitter_ratio: 0.25
  llama_watchdog_interval_seconds: 5
  llama_backend_probe_timeout_seconds: 2
  llama_self_heal_max_attempts: 3
  llama_self_heal_window_seconds: 300
  llama_self_heal_backoff_base_seconds: 1
  llama_self_heal_retry_after_seconds: 30
```

## Running

Start the proxy normally. The proxy will start llama-server in router mode via `start-llama.sh` and preload models.

To run llama-server directly in router mode:

```bash
./start-llama.sh router
```

The router exposes:

- `GET /models` to list models.
- `POST /models/load` to load a model.

## Notes

- `models.ini` declares **exactly two** presets (LP-0MXFC29HM0015GO8): the
  embeddings model and the chat model. Nothing else is served, so no preset
  is advertised that this host does not budget memory for.
- `llama_models_max` limits concurrent models and controls LRU eviction.
- **Startup `current_model` (LP-0MVWBYAGL004BV8X).** After the router preload
  completes, `current_model` is set to the first **non-embed** preset in the
  resolved preload list, so model-scoped paths (slot polling, `/status`
  capacity reporting, SSE per-slot detail) target the chat child rather than
  an embed preset such as `mxbai-embed`. It falls back to the first preload
  entry only when every entry is an embed preset, and stays unset when the
  preload list is empty (the first dispatch then resolves it). The embed
  heuristic is a case-insensitive `embed` substring match, the same one used
  by `_non_embed_model_ids` in `proxy/router_helpers.py`.
- The proxy health endpoint (`/health`) is readiness-gated (`ready: true/false`) and includes active backend probing (`backend_reachable`). After router/worker crashes it reports `status: degraded` until watchdog recovery completes.
- Router worker zombie/defunct states are treated as backend failures and trigger self-healing.
- During active self-healing, requests return `503` with `Retry-After: 30` and a `backend_recovery_in_progress` error payload.
- Backend crash-path signals are exposed via `/health` and `/admin/metrics` in `backend_signals`, and current recovery progress is reported in `backend_recovery`.
- **Self-heal never orphans its own spawn** (LP-0MVZT9L3N001XABB). A host-first spawn whose readiness wait expires is *adopted* when the port answers — the live `Popen` when the handle survived, an adopted-port sentinel when only a descendant did — and *terminated* when it does not, so a failed attempt can never leave an unadopted `llama-server` holding `llama_server_port` and block the next attempt. The watchdog adopts a reachable backend it holds no handle for, and a bind conflict during startup logs the conflicting listener (`pid`, `comm`) resolved from the port, so an orphan is identifiable without `ss`.
- **Liveness follows reachability in router mode** (LP-0MVZT9L3N001XABB). `llama_server_running` (and therefore `/llama/local/status` slot reporting) is derived from the backend actually answering, not only from the process handle, and `/health` adds `llama_server_managed` (`false` for a reachable backend this proxy does not own). A working local route therefore no longer reports `degraded` / `total_slots: 0` while an unmanaged backend serves it.
- Repro fault injection script: `proxy/scripts/fault-injection-backend-crash.sh` captures health/metrics snapshots and log signatures during a forced backend crash.

## KV-cache quantization (LP-0MSDCLQ2W001LGWC)

KV-cache data type is a first-class llama-server preset option, so it is configured
per-model in `models.ini` (in the model's own section, like `ctx-size`):

```ini
[Qwen]
cache-type-k = q8_0
cache-type-v = q8_0
```

Allowed values (lowercase): `f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1`.
`f16` is the llama-server default; `q8_0` roughly halves KV read cost per decoded
token and is the recommended default for large-context sessions; `q4_0` saves more
VRAM at a small quality cost.

Rationale (LP-0MSDCLQ2W001LGWC): decode is memory-bandwidth-bound on the Strix Halo
iGPU (~256 GB/s shared). Each decoded token reads the model weights plus the session
KV, and the KV term grows linearly with context (at f16, ~20 KB/token → ~1.1 GB at a
57K-token session). Quantizing KV to q8_0 cuts that term roughly in half, improving
large-context decode throughput ~1.2–1.4x without changing ctx-size or slot count.

For single-model (non-router) startup, `start-llama.sh` reads `cache-type-k` /
`cache-type-v` from `models.ini` and passes `--cache-type-k` / `--cache-type-v` to
llama-server (defaulting to f16 when unset).

Single-model startup also takes its role and `-ngl` from the preset — see
[Single-model (non-router) branch](#single-model-non-router-branch).

## Single-model (non-router) branch

`start-llama.sh qwen` / `start-llama.sh mxbai-embed` launches a single
llama-server instead of the router. The model argument picks which preset is
served (`qwen` → the `[Qwen]` chat preset, `mxbai-embed` → the `[mxbai-embed]`
embeddings preset), but the launch **role** comes from the preset itself
(LP-0MY6IJ0JR006FGXR):

- **Role selection from `models.ini`.** `embeddings = true` in the model's
  section appends `--embeddings`, and a declared `pooling` key appends
  `--pooling <value>`. Both keys are read from the preset through the same
  `get_model_key` helper the router uses — not from which branch of the script
  ran — so a generation preset (`[Qwen]`, no `embeddings` key) launches with
  neither flag, and the embedder preset (`[mxbai-embed]`) launches with
  `--embeddings --pooling mean`.
- **`MODE=` startup line.** The launcher logs the resolved role in its startup
  banner as `MODE=generation` / `MODE=embeddings`, so the served role is
  visible before the first request.
- **`-ngl` resolution.** GPU layers resolve in a fixed order:
  1. the `LLAMA_NGL` environment variable (CPU-only rollback: `LLAMA_NGL=0`),
  2. else `ngl` in the `[global]` section of `models.ini`,
  3. else the launch **fails loudly** with an error naming both sources.

  There is no silent `-ngl 0` (CPU-only) default — an unresolvable `-ngl` is a
  configuration error, not a performance decision.

Like the router branch, single-model startup treats `models.ini` as the single
source of truth for `ctx-size`, quantization (the `hf-repo` suffix),
`cache-type-k` / `cache-type-v`, and the per-model launch keys above.

## Session context-pressure warning (LP-0MSDCLQ2W001LGWC)

Sessions with contexts near the per-slot limit decode far slower (KV reads scale
with context), and compaction is performed by the agents, not the proxy. The proxy
emits a `context_pressure` WARNING at routing time when a session's estimated
context exceeds the compaction trigger (strictly greater than
`compaction_trigger_ratio × effective per-slot context`, i.e. `ctx_size / slots -
4096` output headroom).

LP-0MTVXP7DG00613ZB AC3 unified session detection onto the single
`compaction_trigger_ratio` knob: the legacy `context_pressure_warn_ratio` and
`local_hard_routing_cap_ratio_*` keys are retired (ignored if present). The
advisory, the prompt-assembly compaction path, and the compaction gate all fire
from the same trigger, so what the log warns about is what the proxy acts on.

```yaml
server:
  compaction_trigger_ratio: 0.70   # single detection knob; 0 disables
```

The warning names the session and the ratio so operators/agents can compact before
decode degrades. See `proxy/tests/test_context_pressure_warning.py`.

### Oversized-session enforcement (LP-0MTVXP7DG00613ZB)

When a session exceeds the trigger but cannot be compacted (the summarizer is
unavailable or failed), the proxy refuses local near-full-slot dispatch and routes
the request to the model's remote providers instead, attaching an informational
`X-Session-Compaction-Guidance` response header (e.g.
`context_pressure;estimated_tokens=90000;per_slot_ctx=83285;ratio=1.08;action=compact_session_history`).
When the model has no remote provider, the explicit 429 compaction gate is
returned. No client cooperation is required.

After a live compaction the client still holds its pre-compaction history. The
proxy records the client/base anchors at compaction time and, on the next request,
recognises the still-stale history and accepts the genuinely new tail as a delta
against the compacted base instead of invalidating the session — the compacted
history (and its KV cache) survives across turns. See
`proxy/tests/test_oversized_session_enforcement.py`.

## Session compaction config (LP-0MTG6RW3L003X122)

Proxy-side proactive session compaction (parent LP-0MTCWE8NG003P0SD) needs a
summariser and a configurable compaction trigger ratio. Both are read from the
`server:` section of the config:

```yaml
server:
  # Fires when est_tokens > ratio × effective per-slot threshold
  # (fast: 0.70 × 258,048 = 180,634 → target ≤ 117K;
  #  cheap: 0.70 × 83,285 = 58,300 → target ≤ 38K).
  compaction_trigger_ratio: 0.70   # default 0.70; 0 disables
  # Summariser model — reuses the existing local Qwen model, no new download.
  summarizer_model:
    type: local
    llama_model: Qwen
  summarizer_ctx_size: 8192        # default 8192; summariser KV footprint
  summarizer_max_tokens: 512       # default 512; summary output budget
  # Reasoning suppression for the compaction summarizer (LP-0MU58PBRD004OV1I).
  # Reasoning models (Muse via opencode-go, DeepSeek) share the output budget
  # with their reasoning tokens; "minimal" leaves room for the summary. Set to
  # null to use the upstream default. Mapped to reasoning.effort for
  # openai-responses providers.
  summarizer_reasoning_effort: minimal
  # Disable Qwen thinking for the local summarizer (llama-server
  # chat_template_kwargs.enable_thinking).
  summarizer_disable_thinking: true
  # Warn-only dry-run mode (LP-0MTGBPICV003JMXI/LP-0MTGBQ01A000ZFT9):
  # advisory logging only, zero dispatch change. TRUE until the AC8
  # enforcement gate passes (experiment LP-0MSG9PUHU0059TTZ bar + client-side
  # compaction review); flip to false to enable live enforcement.
  compaction_dry_run: true
```

The proxy evaluates the session history at prompt-assembly time
(`_evaluate_session_compaction` in `proxy/proxy/router_helpers.py`, wired
into `_handle_session`). In dry-run it logs what WOULD happen
(would-summarize / would-drop) plus churn stats (< 1 compaction/session/hour)
without touching the request; in live mode (`compaction_dry_run: false`) an
over-trigger session is summarized (strategy: system + first prompt retained
verbatim, middle folded, newest whole turns kept ≤ target), the dispatch body
is replaced with the compacted full history, and `remote_with_guidance`
enforces non-compactable sessions never reach local near-full-slot.

**Summarizer fail-open contract (LP-0MTXGU8T00066WVH).** The local summariser
(`proxy/proxy/compaction_summarizer.py`) is fail-open: a transport timeout,
HTTP error, malformed payload, or empty completion never raises out of the
dispatch path. Instead it returns an `EmptySummary` — a falsy `str` subclass
that compares equal to `""` but carries the failure `.kind` (e.g. `timeout`,
`http_500`, `empty_completion`) and `.attempts`. The compaction planner
(`plan_session_compaction` in `proxy/proxy/compaction.py`) treats **any** blank
summary — sentinel or plain `""` — as a summariser failure: it leaves the
session history untouched and returns `remote_with_guidance`
(`reason=summarizer_failed`) rather than injecting an empty marker. An empty
marker would silently drop the folded middle turns and make
`extract_previous_summary` unable to detect them, so every subsequent pass
would re-run CREATION on the same base and never converge. The failure is
logged at WARNING on the `compaction_event` line with the session id, the
failure kind and the attempt count. Transient failures are retried
`server.compaction_summarizer_retries` times (default 2) with
`server.compaction_summarizer_retry_delay_seconds` between attempts.

The config is validated at startup (`validate_compaction_config` in
`proxy/proxy/provider.py`, invoked from `proxy/proxy/utils.py` and
`proxy/proxy/server.py`): an out-of-range trigger ratio, an explicitly empty
`llama_model`, or non-positive ctx/max-token values fail startup with a clear
error. See `proxy/tests/test_compaction_config.py`.

> **Current deployment (2026-09):** the shipped profiles use the remote-only
> `models.compact` chain (`opencode-go-compact` Muse → `deepseek-flash-compact`)
> and `compaction_trigger_ratio: 0` (disabled) — see
> [local-llm-responses-api-investigation-LP-0MTY7EKZC006T893.md](local-llm-responses-api-investigation-LP-0MTY7EKZC006T893.md).
> The local-summariser example above is retained for the backwards-compatible
> path used only when `models.compact` is absent.

### Boundary compaction (local → remote) (LP-0MVRBQBDF0037OZ5)

A session that starts on the local model and later moves to a remote provider
carries its full grown history upstream, paying for every locally-worked token
as new remote input. **Boundary compaction** re-arms the compaction machinery
at that handover: when a session that has been served locally is about to be
dispatched to a `type: remote` provider, its oldest turns are summarised on the
session's **own** local slot and the small compacted history is what goes
upstream.

> **This is not a re-enable of assembly-time compaction.** Prompt-assembly
> compaction stays disabled (`server.compaction_trigger_ratio: 0`) per the
> operator's 2026-09-17 decision (`LP-0MU61IRVC003RRN6`). Boundary compaction
> has its **own** knob, which is neither read nor written by
> `compaction_trigger_ratio` — enabling one never enables the other. The
> assembly-time design lives in
> [session-compaction-design.md](session-compaction-design.md); this section is
> the only change to it.

#### When it fires

The decision is taken immediately before the remote request is sent, and fires
only when **all four** gates hold:

1. **Knob on.** `server.remote_boundary_compaction: true`. It ships `false` and
   is independent of `compaction_trigger_ratio`.
2. **The provider is remote.** The entry about to be dispatched must be
   `type: remote`; a local dispatch is never compacted, because its KV cache is
   still useful.
3. **The session has local provenance.** The session store records at least one
   prior locally-served turn (`Session.locally_served_turns`, read through
   `SessionManager.has_local_provenance`). Provenance is a *recorded counter*,
   never a live slot assignment, so a released, evicted or save/restored slot
   does not disqualify a session.
4. **The history clears the size guard.** The estimate of the outgoing history
   must be **strictly greater** than
   `server.remote_boundary_compaction_min_tokens` (default 20 000). Trivial
   sessions are never summarised.

```yaml
server:
  # Independent, default-off knob. Does NOT re-enable assembly-time compaction
  # (`compaction_trigger_ratio`, which stays 0 — LP-0MU61IRVC003RRN6).
  remote_boundary_compaction: false
  # Minimum-size guard, in estimated tokens: sessions at or below this are
  # never compacted. 20000 is a reasoned starting point, not a measured
  # optimum. Must be a positive integer or startup fails.
  remote_boundary_compaction_min_tokens: 20000
```

**To enable:** set `remote_boundary_compaction: true` and restart the proxy.
**To tune:** raise or lower `remote_boundary_compaction_min_tokens` (raise it
first if the added latency is unwelcome — only sessions above it are
compacted). **To revert:** set the knob back to `false` and restart; request
handling returns to today's behaviour and `compaction_trigger_ratio` is
untouched either way. Both values are validated at startup
(`validate_compaction_config` in `proxy/proxy/provider.py`): a non-boolean knob
or a non-positive/non-integer guard fails startup with a clear error rather
than being silently defaulted.

> There is **no dry-run mode** for boundary compaction. `compaction_dry_run`
> gates only the assembly-time path, so enabling this knob compacts live from
> the first qualifying remote dispatch. Start with a high guard when trying it.

#### Where it runs

The hook is `evaluate_boundary_compaction` in
`proxy/proxy/router_helpers.py`, called through
`_evaluate_boundary_compaction_for_remote` in `proxy/proxy/provider.py` from
**both** remote dispatch points (`_proxy_with_remote_fallback_cycle` for
remote-only chains and `_proxy_with_fallback_cycle` for mixed local+remote
chains) and from the direct remote dispatches in `proxy/proxy/ui.py`. It is
idempotent per request cycle (`request._boundary_compaction_evaluated`), so a
provider retry never re-summarises: exactly one summarisation per request.

#### Slot reuse and the KV caveat

`summarise_on_session_slot` looks the session's slot up **read-only**
(`proxy.session._assigned_slot_for_session`) — it never assigns a slot, so it
can never borrow another session's warm slot. `build_slot_pinned_summarizer`
then posts to the local chat-completions endpoint with `id_slot` pinned to that
slot and the session's **own local model name**; it never uses
`server.summarizer_model.llama_model`, whose dedicated backend has an unrelated
slot space.

Prefilling the summarisation prompt **overwrites that slot's KV cache**. That
is acceptable only because the session is leaving the local model: the lease is
released immediately afterwards, so the overwritten KV is never consumed by
this session again. A session with no assigned slot is skipped, never given
another session's.

#### Immediate release

The session's local dispatch lease is released inside
`summarise_on_session_slot`'s `finally` block — on success, on failure, on
timeout, and on the no-assigned-slot path — so the release always precedes the
remote stream. No local slot stays pinned to a session that is now served
remotely.

#### Fail-open, never lossy

Every skip leaves the outgoing body **byte-identical** and lets the remote
dispatch proceed. Blank text, the fail-open `EmptySummary` sentinel, a raising
summariser and an exception in the hook itself are all handled the same way.
There is **no remote summariser fallback**: the `models.compact`
Muse → DeepSeek chain is *not* used by this path (parent Appendix Q3); a
`models.compact` fallback remains an explicitly out-of-scope follow-up.

A session that *should* have been compacted but was not is logged at
**WARNING** with one stable reason token — exactly one WARNING per skip:

| Token | Meaning operationally |
|---|---|
| `boundary_no_slot` | The session holds no local slot assignment. Nothing was summarised; the full history goes remote. Expected for sessions whose slot was already released or save/restored. |
| `boundary_slot_unavailable` | The pinned local slot could not be reached at all (connection-level transport error). The local server may be down or the port wrong. |
| `boundary_summarizer_failed` | The pinned call raised, returned blank text, or returned the `EmptySummary` sentinel (timeout / HTTP error / empty completion). Nothing is injected. |
| `boundary_below_guard` | The session was remote, provenance-bearing and the knob was on, but the estimate did not exceed `remote_boundary_compaction_min_tokens`. Lower the guard to include it. |

Two further tokens exist for degenerate cases: `boundary_evaluation_failed` (the
hook itself raised; the request proceeds unchanged) is an outcome token, while
`boundary_no_local_model` (config declares no local model, so there is no main
local server to pin against) is the `EmptySummary` failure kind carried on the
`boundary_summarizer_failed` skip.

Normal, expected skips never warn: `boundary_no_local_provenance` is logged at
INFO on the `boundary_compaction` line, while the shipped steady state —
`boundary_disabled` (knob off), `boundary_not_remote`, `boundary_no_session`,
`already_evaluated` and `boundary_no_history` (non-chat bodies such as
`v1/embeddings`, which carry no history to compact) — emits **no line at all**,
so the default configuration adds neither work nor log noise per request. When a
helper-level skip occurs, the WARNING comes from `boundary_compaction_skipped`
and the `boundary_compaction` summary line for the same evaluation is INFO, so
filtering for WARNING still yields exactly one line per skip.

#### Latency cost

Summarisation is charged to the request **before remote TTFT**, which is why the
minimum-size guard exists. The pinned call is bounded by the existing
`server.compaction_summarizer_timeout` (default 600 s — no new timeout knob) and
runs in a worker thread (`asyncio.to_thread`), so the event loop — including any
in-flight local stream the summariser may be waiting behind — keeps running.

#### Log lines

All three lines go through the server logger:

- `boundary_compaction` — one structured line per evaluation:
  `session=… provider=… slot=… est_before=… est_after=…
  turns_summarized=… recent_turns_kept=… duration_ms=… outcome=<token>`.
  INFO for normal outcomes (and for skips the helper already warned about),
  WARNING for `boundary_below_guard` and `boundary_evaluation_failed`.
- `boundary_compaction_summarised` — INFO when the pinned summariser returned
  usable text (`session`, `slot`, `reason=boundary_compact`).
- `boundary_compaction_skipped` — WARNING with `session`, `slot` (when known)
  and the reason token.

The outcome dict is also stored on `request._boundary_compaction_result`.
**Deviation from the parent plan:** unlike the local path, which emits
`X-Compaction-Occurred` / `-Marker` / `-Turns-Summarized` /
`-Recent-Turns-Kept`, the remote response path does not currently mirror
boundary outcomes into `X-Compaction-*` headers — the structured log line is the
observability surface for this feature today.

#### Effect on the session

On success the compacted list replaces `body_json["messages"]`, `cache_prompt`
is set (the compacted prefix no longer matches the client's history, so a full
prompt is sent), and the compacted history is stored on the session
(`update_messages` + `mark_compacted`) so the next request's routing estimate
and the post-compaction delta heal see exactly what the remote provider saw.
Retention follows the shared invariant: system prompts and the first user
prompt verbatim, whole recent turns kept within the mode target (38 000 tokens
for `fast`/`medium`/`high`, 30 000 for `low`/`cheap`), the middle folded into
the marked summary message.

See `proxy/tests/test_compaction_boundary_remote.py` for the decision, slot-pin,
release-ordering, fail-open and integration coverage.

## Routing-estimate tokenizer mismatch (LP-0MSAOQTJS000FFVM F2/F3 finding)

The smart-routing clamp (`_effective_large_context_thresholds` in
`proxy/proxy/provider.py`) estimates prompt tokens with tiktoken (cl100k) via
`count_text_tokens`. Benchmark measurements (2026-08-04) found tiktoken
**undercounts Qwen-native tokens by ~1.69x for dense prose**: a 90930-char
fixture estimates 22732 tokens but Qwen's tokenizer produces 38529.

Consequences:
- A prompt can pass the clamp check (est < per_slot − 4096) yet exceed the KV
  slot at decode time → llama-server HTTP 400 → remote fallback. Measured on
  4x65.5K (60K fixture: est 45357 < clamp 61440, actual 77060 > 65536 slot) and
  8x32.8K (30K fixture: est 22732 < clamp 28672, actual 38529 > 32768 slot).
- Effective local capacity for dense prose is ~39K tokens regardless of slot
  size until the estimator is corrected.

Mitigations (implemented in follow-up LP-0MSEGPO77005CYCQ F2/F3, replaced by
LP-0MSEQ71IF0003FRT):
- **Native tokenizer (current):** local Qwen models carry `tokenizer: qwen`
  in `proxy/config.yaml`, loading the vendored Qwen `tokenizer.json` via
  `proxy/proxy/tokenizers.py`. `_get_tokenizer_for_model` in
  `proxy/proxy/provider.py` resolves (tokenizer, multiplier) and is shared by
  the routing estimate (provider.py), the slot-persistence estimate
  (session.py) **and the prompt-assembly compaction trigger**
  (`router_helpers._handle_session`, LP-0MU5A84YU003YOTY), so the routing
  clamp, the persistence cap and the compaction trigger all compare the same
  exact Qwen-native token counts (multiplier forced to 1.0 when a native
  tokenizer is active). The server-level `token_estimate_multiplier`
  heuristic was removed — tiktoken+multiplier remains only as a fallback for
  models without a named tokenizer.

  Before LP-0MU5A84YU003YOTY the compaction trigger's estimate closure called
  `_estimate_prompt_tokens_for_routing({"messages": msgs})` with **no**
  tokenizer, so it silently fell back to tiktoken while routing used the
  native Qwen tokenizer. The ~1.7× estimator gap meant a session could log
  `context_pressure ... ratio=0.73 >= 0.70; consider compacting` (native
  estimate) and then decide `noop`/`below_trigger` because the compaction
  estimate (tiktoken) was under the trigger — the advisory fired but
  compaction never happened. The trigger now resolves the tokenizer through
  the same `_get_tokenizer_for_model` call the routing path uses, so the
  advisory and the trigger can never disagree about whether a session is over
  the ratio. See `proxy/tests/test_routing_compaction_estimate_parity.py` and
  `proxy/tests/test_context_pressure_compaction_agreement.py`.
- The slot-persistence cap `session_slot_max_prompt_tokens` is derived
  dynamically from the effective per-slot clamp
  (`local_model_ctx_size // active_slots - 4096` output headroom, the same
  source as the routing clamp) when the config key is absent/0, so it
  auto-adapts to slot-count/ctx-size changes.

## Warm-cache context-threshold routing (LP-0MSB2RASV009WFGI)

When routing requests to the local llama-server, the proxy applies a two-tier
context-size check before committing to local, in
`_should_bypass_local_for_large_context` (proxy/proxy/provider.py):

1. **Warm-cache threshold (economic + physical cap):** If the estimated total
   prompt context exceeds the **effective warm threshold**, local is bypassed
   regardless of cache state. This prevents routing excessively large total
   contexts to the local model slot even when the KV cache is warm.

   The effective warm threshold is resolved through a **3-term model**
   (LP-0MU466L1X003RTHN):

   ```
   effective_warm = min(physical per-slot clamp, economic ceiling)
     physical = local_model_ctx_size // slots - 4096   (output headroom)
     economic = round(local_large_context_economic_ceiling_ratio
                      x local_model_ctx_size)
                capped by local_large_context_warm_cache_threshold (when > 0)
   ```

   The **physical term** is a hard capacity limit (`ctx_size // slots - 4096`),
   unchanged by this model. The **economic term** is a latency/utilisation
   limit that scales with the **model** context size (not the slot count), so
   changing the model or the slot count needs no manual threshold arithmetic.
   The per-slot clamp dominates when `slots >= 3`; the economic ceiling
   dominates when `slots == 1`. The absolute
   `local_large_context_warm_cache_threshold` is retained as an upper bound;
   a ratio of `0` falls back to the absolute value, and both `0` disables the
   warm cap. The shipped ratio is `0.4578` (raised from `0.3815` by
   LP-0MVHSET0A008VU95, unchanged by the window raise), which now resolves to
   1 slot = 300000 and 2 slots = 300000 at the 655,360-token window
   (`round(0.4578 x 655360) = 300024`, bounded down by the absolute cap), and
   to 214357 at 3 slots and 159744 at 4 slots (the physical clamp binds at
   >= 3 slots; 4 slots is the shipped geometry since LP-0MXXWGOKK004NA6U). It
   resolved to 120000 at the previous 262,144 window.

   > **The absolute value and the ratio are a co-change.** Because the
   > absolute warm value only caps the economic ceiling, setting it *above*
   > `round(ratio × local_model_ctx_size)` leaves it unused: the effective
   > warm cap stops at the ceiling and raising the absolute alone is a silent
   > no-op (observed 2026-10-21: `abs=115000` with the old ratio resolved to
   > 100008). `validate_local_routing_config` reports a startup
   > config-consistency warning naming both knobs whenever the ceiling shadows
   > the configured absolute (LP-0MVHSET0A008VU95).

2. **Cold-cache new-token check:** The number of uncached tokens is computed
   as `new_tokens = estimated_tokens × (1 − cached_ratio)`. If
   `new_tokens > cold_cache_threshold`, the prefill is considered too
   expensive and local is bypassed; otherwise the request routes local.

The `cached_ratio` is tracked per-session (see `proxy/session.py` delta
routing classification). A ratio of `0.0` (unknown sessions) is conservative:
local is bypassed whenever new tokens exceed the threshold. A ratio of `1.0`
(full warm cache) yields `new_tokens = 0`, so local is always used unless the
warm-cache hard cap applies. A threshold of `0` disables the bypass entirely.

### Measured residency: unmeasured is cold (`LP-0MW81DFML006O5KL`)

For prompts above the cold threshold the cold/warm decision is taken from the
session's **measured** reusable prefix, not from the predicted `cached_ratio`
alone. The router reads the cached `/slots` snapshot
(`proxy.residency.get_residency_view()`) joined with the in-process slot
ownership registry, and picks the threshold from that basis:

| Measured basis | Threshold that governs |
|---|---|
| **measured-resident** — `residency_source` is `measured`, `measured_last_dispatch` or `session_slot` | the **warm** cap (`local_large_context_warm_cache_threshold`, 120 000): a measured-warm 55 000-token prompt is still served locally |
| **unmeasured** — `residency_source=unknown` (no fresh snapshot *and* no slot ownership, or a probe that raised) | the **cold** cap (`local_large_context_cold_cache_threshold`, 38 000): above it the prompt skips local with reason `unmeasured_residency_cold` and follows the normal remote chain |

Rationale: on 2026-11-07 20:48:51 a 55 492-token prompt was priced
`cached_ratio=1.00 new_tokens=172` — nothing had been measured — and the
dispatch was charged `eta_prefill_s=130.8` before being evicted at 180.1 s. Over
the certified 2026-11-06 window (33.7 h) 55 of 60 `prefill_deadline` events were
prompts above 38 000 tokens and **none** exceeded 120 000, i.e. the failures
lived entirely in the band only the predicted-warm path admitted.

The denial is deliberately **not** idle-overridable (it reports a missing
measurement, not a price an idle GPU can beat); `local_last_resort_*` remains
the final local override when no remote provider can serve the request. Each
decision records its basis and the threshold it applied, so a >38 000-token
local admission is explainable from the log line alone:

```
routing_resident_prefix provider=… model=… decision=… residency_source=… measurement=… threshold_applied=<cold|warm|none> threshold_value=<n|none>
```

**Rollback (single flag).** Set
`server.local_unmeasured_residency_cold_enabled: false` — `false` / `0` / `off`
are accepted, and a missing or malformed value keeps the `true` default — to
restore the pre-change behaviour byte-for-byte: an unmeasured basis degrades to
the predicted sidecar ratio and logs `decision=admit_predicted` /
`decision=skip_predicted` with `n_past_actual=none`. No code revert is needed,
and no restart-ordering constraint applies beyond the usual process restart.
`local_resident_prefix_min_ratio: 0` remains the broader switch that disables the
whole residency ladder, and the unmeasured-cold rule lives inside that ladder
(so `0` disables this rule with it).

Config keys (both nested under `server:` and flat forms are supported):

```yaml
server:
  local_large_context_cold_cache_threshold: 38000     # cold-cache new-token cap
  local_large_context_warm_cache_threshold: 300000    # absolute warm upper bound
  local_large_context_economic_ceiling_ratio: 0.4578  # warm scales with model ctx
```

> **Mode-aware cold threshold (LP-0MSOMVOPH004ATAK):** the cold threshold is
> raised per mode so each stays BELOW its own effective warm clamp (the
> (cold, warm] band must never collapse — dead-code guard
> LP-0MSI2M5BT004BCDP):
>
> - `proxy/config.yaml` (authoritative base, default/fallback) — `38000`.
> - `proxy/config-fast.yaml` — inherits `38000` from the base (fast mode runs
>   1 slot × 262144 total ctx, LP-0MU03AL730000B5W, so the warm clamp is
>   `min(300000, 655360//1 − 4096 = 651264) = 300000`; recaptures the old
>   (30000, 38000] cold-cache bypass band).
> - `proxy/config-cheap.yaml` — overrides to `42000` (3 slots → warm resolves
>   to `min(300000, 655360//3 − 4096 = 214357) = 214357`; the 60000 raise failed
>   guardrails and was reverted to 38000 before the cheap-only raise to 42000
>   — LP-0MSOMVOPH004ATAK / LP-0MSRM54YO007YG0K / LP-0MSY0V4ZO002ANPL /
>   LP-0MT50SMU1005ZAD6 / LP-0MT50WCCP000DU00).
>
> Prompts above the per-slot warm clamp are **never** routed local
> (`context_too_large` — physical capacity, unchanged).
>
> **Auto-derived warm threshold (LP-0MU466L1X003RTHN):** the effective warm
> threshold is `min(physical per-slot clamp, economic ceiling)` where the
> economic ceiling is `round(0.4578 × local_model_ctx_size)` (capped by the
> absolute warm value). Startup logs the computed physical clamp, economic
> ceiling and effective warm/cold thresholds so an operator can confirm the
> runtime value.

### Slot affinity: the served slot is the owned candidate (`LP-0MXHNBJYD008YTRO`)

A residency measurement is only worth the slot it is measured against.
Candidate-first admission assigns the session a slot (`proxy/session.py`
registry, `session._slot_owners`) and measures **that** slot's reusable prefix
— but until this change the main local dispatch forwarded the client body
unchanged, so llama.cpp picked the served slot per request (`kv_unified=false`,
`--parallel N`). The registry entry was fiction: the session owned slot N, a
different slot served the prompt, and N's KV cache was never reused.

Measured 2026-12-10 (`docs/dev/residency-slot-ownership.md`, H3): **321 of 330**
measured decisions read `n_past_actual=0` even though the deciding session
*was* the registry holder, and with contention fully cleared (258/258
measured) resident admission was still **0** because the measurement read
zero. `id_slot` previously appeared in one sender only
(`proxy/compaction_summarizer.py`, for the pinned summariser).

The dispatch now asks for the slot the session owns:

- `proxy/slot_pin.py::pinned_slot_id` reads the ownership registry
  **read-only** (it never assigns) with the request's endpoint scope first and
  the whole registry as fallback, so legacy single-server keys keep working.
- The value is injected as `id_slot` on a **copy** of the parsed body after
  every other body rewrite and immediately before the send. The recorded /
  client-visible payload (`body_json`) never gains the key; the persisted
  session history is unaffected.
- **No ownership ⇒ no `id_slot`, byte-for-byte.** A session without a registry
  binding (or a request that is not a JSON body) is forwarded exactly as
  before, which is also what a client that already set its own `id_slot` sees.

Each `routing_resident_prefix` decision line ends with the additive
`id_slot_pinned=` field, derived from the same read-only lookup the dispatch
uses, so the effect is countable per window:

```
routing_resident_prefix ... slot_candidate=0 new_tokens=… id_slot_pinned=true
```

**Fail-open (best effort).** llama-server may not support `id_slot` (older
build) or may reject the pinned slot under contention. On a client-error
status (`400`/`404`/`422`) whose message names the slot, the dispatch retries
**once** with the unpinned body — no generation had started, so the retry is
free of side effects — and logs:

```
slot_pin_fallback session=<id> slot=<n> status=<code> reason=upstream_rejected endpoint=<url|none>
```

The client sees the unpinned result; no user-visible error is introduced. Any
error, unreadable registry or malformed config resolves to the pre-change
unpinned dispatch.

**Queueing consequence (accepted trade-off).** A pinned slot serialises the
session's own concurrent requests behind that one slot — the per-slot lock
(`SlotLockCoordinator`) already serialised them for the owned slot — and
llama-server may queue a pinned request behind whatever else holds that slot.
The alternative is not reusing the prefix at all. The eviction and
prefill-ETA guards are unchanged; if a measured window shows the queueing cost
outweighs the recovered reuse, set `server.local_slot_pin_enabled: 0` to
restore the pre-change dispatch and record the trade-off on the work item
rather than keeping the pin silently.

**Rollback (single flag).** `server.local_slot_pin_enabled: 0` (`false` /
`off` / `no` accepted; absent or malformed keeps the shipped `true`) restores
the unpinned dispatch byte-for-byte. No code revert and no restart-ordering
constraint beyond the usual process restart.

**Head-byte stability is a precondition, not a consequence.** Pinning the
served slot only recovers a prefix that is still *byte-identical* to what the
slot holds; llama-server matches the prompt cache from the first token, so one
volatile byte near the head (a timestamp, a reordered tool list, per-turn
metadata in the system block) re-prefills everything after it regardless of
ownership. The audit of every head contributor — with the regression test that
asserts an unchanged conversation serialises to an identical head — is
[`docs/dev/prompt-head-stability.md`](dev/prompt-head-stability.md).

## Per-mode slot counts (operator-directed simplification LP-0MTZRM5HV0007S0V)

The single live profile defines its slot count **once** via
``session_slot_pool_size`` in ``proxy/config.yaml`` — **4 slots since
LP-0MXXWGOKK004NA6U** (was 2; the mode overlays are retired,
LP-0MVDT94F0003VHUA, and the time-based slot scheduler was removed,
LP-0MTZRM5HV0007S0V). There is no ``slot_schedule``; a slot-count change is
a config edit plus an attributed restart.

The co-located llama-server is preserved across a `start-proxy.sh --restart`
when the **merged** config signature (base `config.yaml` + the active mode
overlay, hashed via `merged_config_sha256`) matches the recorded
`proxy/.llama_server_signature.json` — keeping the warm KV/prompt cache. A
base-only change to a local-backend key the overlay omits (for example
`local_model_ctx_size` or `llama_server_port`) now changes that signature and
forces a restart (LP-0MUJRVYQH002IEHW). The same recorded `config_sha256` also
guards the adoption path: `_try_adopt_running_llama_server` refuses to adopt a
reachable llama-server whose recorded merged-config hash differs from the
current effective config, so a plain start (no `--restart`) or the router
self-heal path cannot silently adopt a stale-config server
(LP-0MUPIIDPW009RMLB).

Per-slot context is derived from the profile's static pair:
``local_model_ctx_size // session_slot_pool_size`` (655360 total since
LP-0MXGHV5TT0045D1W, split 4 ways since LP-0MXXWGOKK004NA6U => **163,840
per slot**), so the routing clamp (``_effective_large_context_thresholds``)
resolves to `655360 // 4 - 4096 = 159744` per-slot and caps the effective
warm threshold at 159744.

**Router-mode mechanism:** a global `--ctx-size` on the router command line
would override per-model INI `ctx-size` for EVERY model (CLI args take highest
precedence in llama.cpp's preset merge), ballooning the embed model's KV cache.
Instead `start-llama.sh` patches ONLY the local model's `ctx-size` into a temp
copy of the preset (`LLAMA_CTX_SIZE`/`LLAMA_CTX_MODEL` exported by the proxy
lifecycle) and points `--models-preset` at it.

**Consistency invariant (F3 lesson):** the routing clamp must never admit
prompts larger than the real per-slot context after llama.cpp rounds
`n_ctx_seq` UP to a multiple of 256 (`262144/2 → 131072/slot`,
`131072/3 → 43776/slot`). The clamp `(ctx_size // slots - 4096)` is always ≤
the rounded per-slot context — enforced by
`proxy/tests/test_ctx_slot_validation.py::TestCtxSlotConsistency`.

## Pool semantics: generating-only occupancy (LP-0MTH7JX82000YS5N)

Since LP-0MTH7JX82000YS5N the proxy's local pool counts only
**generating** requests (first data chunk onward) against
`session_slot_pool_size` / `--parallel`. Prefill time and post-stream
cooldown do NOT hold a pool slot — this eliminates the false-full
fallbacks captured in the 2026-08-28 window where 76% of
`local_concurrency_limit` fallbacks were during idle llama-server periods.

### Prefill-aware guard

A bounded concurrent-prefill guard caps in-flight prefills at
`local_max_concurrent_prefills` (default 1 — prefills are serialised by
default, since measured overlap halves per-request prefill throughput
without adding aggregate capacity); the effective cap never exceeds the
slot pool (`max_local` / `--parallel`), and `0` disables it. Additional
sessions fall back to the next provider with
`reason=local_concurrency_limit`.

The gate prices the cap with *verified live prefill work*, not a bare
marker or record count (LP-0MWL5KL0J006ZVDG, LP-0MXQ2SMT6007VI1X):

- a `local_prefill_in_flight` marker counts only when backed by an
  `active` dispatch record whose stream has not reached its terminal
  chunk (`streaming_dispatch_tokens` non-empty); an orphaned marker or a
  completed-but-unreleased record (terminal chunk seen, credit still
  held by teardown) does not deny a dispatch while a physical slot is
  free;
- the marker is released at the terminal chunk when it is the record's
  last streaming credit — not only when the record is eventually deleted
  — as well as on first-byte (the generating slot takes over) and on
  every dispatch-record deletion path;
- genuinely concurrent prefills still serialise to the configured cap.

### Observability

On the first stream data chunk the proxy logs a
`dispatch_to_first_byte_ms` line (in seconds, per-stream, correlation via
the session id) from `proxy/proxy/router.py`'s stream generator so
follow-up audits can derive TTFT distributions without request-ID
join. The leased-but-not-yet-generating wait is observable as the
`local_active_queries` (lifecycle/dispatch lease) vs.
`local_generating_queries` delta.

### Legacy semantics replaced

- The former *post-stream inactive hold* (30s lease keep-alive after stream
  end) no longer counts against the pool — the generating counter decrements
  immediately.
- `_get_local_concurrency_info` now returns the generating-only count; the
  legacy fallback to `local_max_concurrent_queries` has been removed in
  favour of `session_slot_pool_size` as the single-source limit
  (LP-0MTCZ35X7009IZKE).

## Prefill-deadline recovery (LP-0MVKN9IRP003XJH6)

A local dispatch that has produced no first byte by
`local_prefill_deadline_seconds` (default 90 s) is cancelled and the chain
detours to the next provider (`prefill_deadline_exceeded`). The same event now
also:

- releases the dispatch record **and** the session's `local_prefill_in_flight`
  marker inline (`lease_released ... reason=prefill_deadline`) — before the fix
  the record was retained with a future `expires_at` and the wedged session
  re-dispatching the identical prompt held the local pool ~4 h on 2026-10-23;
- arms a per-session cooldown (`local_prefill_thrash_cooldown_seconds`, default
  120 s since 2026-10-31, was 600 s), during which that session's local routing
  skips with `reason=prefill_thrash_cooldown` and other sessions are unaffected;
- once the admission guard is calibrated for a (model, context bucket), refuses
  local up front when the projected first-byte ETA is `>= local_prefill_
  deadline_seconds` (`reason=prefill_eta_exceeds_deadline`), pricing prompts
  >= 32k tokens at `local_admission_guard_eta_percentile` (default p75).

Non-streaming dispatches receive response headers before the prefill finishes,
so the deadline's first-byte wait does not bound them; the no-progress watchdog
(`local_dispatch_no_progress_timeout_seconds`, default 180 s) is the bound that
releases those, and `local_dispatch_max_prefill_seconds` (900 s) remains the
lifetime ceiling.

The watchdog reports the **distinct** reason it computed, not a single umbrella
label: `prefill_eta_exceeded` (runaway prefill — elapsed past
`eta_prefill_s * local_prefill_eta_factor`, but see the projected bound below),
`prefill_stalled` (no measured progress for the no-progress timeout — a
genuine wedge), or `prefill_max_exceeded` (the hard ceiling). When measured
progress makes the completion timeurable, `prefill_eta_exceeded` now fires
only on a **projected miss** of `local_prefill_deadline_seconds` (elapsed ×
estimated tokens / measured progress); a progress-blind record keeps the
conservative elapsed bound (LP-0MWNRBUUX0015S4A). `no_progress_watchdog` is now only a
fallback for a release no distinct reason attributes. The same value appears on
the `lease_released` line and on the post-acceptance eviction line, which also
appends `task_started`, `progress_observed` and `queue_wait_s` so a window can
classify every pre-first-byte abort. Vocabulary, line contract and rollback:
[docs/dev/prefill-watchdog-eviction-reasons.md](dev/prefill-watchdog-eviction-reasons.md).

Live verification (2026-10-23, post-deploy): deadline → lease release 0 s,
non-streaming stall → 189 s, zero `reason=local_lease_active` fallbacks in the
post-fix window, and cooldown-throttled retries instead of the incident's 41
local POSTs. Evidence, reproduction commands, and the outstanding 24 h sample:
[docs/dev/prefill-recovery-verification.md](dev/prefill-recovery-verification.md);
measurement tool: `scripts/prefill_recovery_verification.py`.

## Contended prefill pricing (LP-0MVS8T6F4006DGG3)

The prefill-ETA admission guard now prices a newcomer's own prefill from a
separate **contended** calibration window when the gate is occupied
(`busy_slots >= 1` or another session's dispatch record is live at first-byte
time), because an occupant that is *generating* halves prefill throughput
(measured 2-4x lower tok/s). When that window is uncalibrated the guard falls
back to the solitary window and reports `rate_bucket=solitary_fallback` rather
than guessing; each `local_admission_guard` line carries `rate_bucket` and
`contended_samples`.

The guard's occupant-remaining term is also re-priced from the occupant's
remaining **uncached new tokens** at the contended rate, instead of decaying
its optimistic admission ETA (`max(0, eta_prefill_s − elapsed)`), which used to
converge to ~0 exactly when the occupant was most expensive. Fail-open is
preserved: missing/malformed evidence or an uncalibrated window contributes
nothing, and measured evidence can only raise the symmetric
`eta * busy_slots` floor.

The guardrail ordering is unchanged: `contention_queue_max_wait_seconds (30)
< local_prefill_deadline_seconds (180) <
local_dispatch_first_byte_timeout_seconds (840) <
local_dispatch_max_prefill_seconds (900)`. Rollback is the existing
`local_admission_guard_policy: observe|off` (or
`local_prefill_deadline_seconds: 0` for the deadline bound only). Full detail,
evidence and the per-child cross-reference:
[docs/dev/contended-prefill-pricing.md](dev/contended-prefill-pricing.md).

The fit itself carries an explicit per-request fixed overhead
(`base_prefill_ms`) beside the two token rates (LP-0MWLZGHN50003SKC), so a
99 %-cached follow-up prices at the overhead plus a near-zero cached term
(~0.5 s for the pinned 7.9 k / 49-new-token shape) instead of the cold rate.
An all-cold or single-prompt-size window cannot identify the intercept and
keeps the through-origin fit (`base_prefill_ms: 0.0`), so cold pricing is
unchanged. The revised cached-rate ceiling, the log fields and the rollback
story: [proxy/docs/routing.md](../proxy/docs/routing.md#prefill-eta-admission-guard-lp-0mvguv5e005uwbq-lp-0mviq0f8t002fs42).

## Published prefill-ETA semantics (LP-0MVSD5RJW008F1IB)

**`prefill_eta_seconds` on `/llama/local/status` is a cache-cold
reference-prompt worst-case bound, not your request's cost.** It prices a
reference prompt (the median of the last
`local_admission_guard_reference_window_samples` observed dispatch sizes,
default 20, capped by `local_admission_guard_reference_max_tokens` when set;
falling back to `local_admission_guard_reference_tokens`, shipped 25 000) with
the prompt cache assumed empty (`cached_ratio = 0.0`), so it is the slowest
plausible case for traffic like the recently served traffic — useful for
pacing, wrong as an expected wait for a small or cache-warm prompt.

The payload states this itself and carries the context, so no consumer has to
infer it:

| Field | Value | Meaning |
|---|---|---|
| `prefill_eta_seconds` | seconds | the bound described above |
| `prefill_eta_kind` | `reference_cold_bound` | discriminator: this is a bound, not a per-request estimate |
| `prefill_eta_assumed_cached_ratio` | `0.0` | nothing is assumed served from the prompt cache |
| `prefill_eta_reference_tokens` | tokens | the prompt size that was costed |
| `prefill_eta_calibrated` | bool | whether the rolling calibration has enough samples |
| `prefill_eta_samples` | n | samples behind the coefficients |
| `queue_eta_seconds` | seconds | the same bound repeated for every occupied slot plus its own prefill |

Per-slot `prefill_eta_seconds` carries the same two labelling fields. A
dispatcher that knows its own prompt size and cache state should price *that*
request with the guard's per-request path (`estimate_prefill_seconds(model,
tokens, cached_ratio)`) instead of reading the published bound as its own cost.

The reference statistic is a rolling **median**, so one huge dispatch can no
longer pin the published bound for the rest of the window. The `status_request`
log line publishes `prefill_eta_reference_tokens`, `prefill_eta_calibrated`,
`prefill_eta_rate_bucket`, `prefill_eta_samples`, `prefill_eta_kind` and
`prefill_eta_assumed_cached_ratio` next to the values (appended, never
reordered), so the usage report can see which reference size and calibration
state produced each published number.

**Rollback:** `local_admission_guard_reference_window_samples: 0` restores the
pre-change behaviour byte-for-byte (the single most recent dispatch size) and
leaving `local_admission_guard_reference_max_tokens` absent or `0` leaves the
reference uncapped.

## Dispatch pacing vs admission: two published budgets (LP-0MXAH59SM005A8LL, LP-0MXAH5B3O001OW1W)

`/llama/local/status` publishes **two different numbers**, and they are not
interchangeable. One paces a caller; the other is where the proxy actually
refuses:

| Field | Meaning | Shipped |
|---|---|---|
| `prefill_budget_seconds` | the **queue-wait budget** — how long a default-priority caller should be prepared to queue before deferring (`contention_queue_max_wait_seconds`) | 30 s |
| `prefill_queue_wait_budget_seconds` | the same number under a name that says what it is (an explicit alias; always equal to `prefill_budget_seconds`) | 30 s |
| `prefill_admission_budget_seconds` | the **admission bound** — the projected wait at or above which `prefill_eta.evaluate_admission` itself refuses (`local_prefill_deadline_seconds`) | 180 s |
| `budget_priority` | which priority the published queue-wait budget applies to (`default`); a `high` priority session never queues, so its queue budget is `0` | `default` |

### Which number applies when

* A **queuing (default-priority) caller** is subject to both: the queue-wait
  comparison refuses above `prefill_budget_seconds`, and the deadline refuses
  at/above `prefill_admission_budget_seconds`. The tighter number is the
  effective bound.
* A **never-queuing caller** (`high` priority) has no queue-wait comparison
  (`budget_priority` tells you the published queue budget is not its number —
  its own queue budget is `0`), so `prefill_admission_budget_seconds` is the
  bound that governs it. Pacing such a caller against
  `prefill_budget_seconds` refuses work the proxy would have admitted.
* A consumer that wants the verdict for a *specific* request or dispatch class
  should ask the proxy (`POST /llama/local/reserve`, whose `admission_bound_s`
  reports the bound the guard actually compared for that decision) rather than
  re-deriving one from these advisory numbers.
* A **backlog dispatcher** deciding whether to spawn a pane should use the
  `dry_run` probe. Until it does, it defers on `prefill_budget_seconds` (the
  *queue-wait* budget) and must report that as pacing, never as an admission
  refusal the proxy made.

The guardrail ordering is enforced at startup
(`contention_queue_max_wait_seconds` < `local_dispatch_queue_wait_budget_seconds`
< `local_prefill_deadline_seconds` < `local_dispatch_first_byte_timeout_seconds`
< `local_dispatch_max_prefill_seconds` < the client's 900 s queue deadline):
pace against the queue budget, refuse at the prefill deadline, and never let
an admitted dispatch outlive the first-byte ceiling or the lifetime wedge. The
`proxy/config.yaml` ordering block labels the first of those `PACE here` and
the deadline `REFUSE here`, so the two roles are readable from the config
alone.

Both numbers are read from the **same resolver the admission guard uses** (the
queue config for the queue-wait budget, the guard's deadline helper for the
admission bound), so a config change moves the published value and the
enforced threshold together.

### Backlog dispatch pacing (LP-0MXAH5B3O001OW1W)

The published queue-wait budget is also a **dispatch pacing** threshold. The
herdr downtime dispatcher (`evaluatePrefillPacing` in ContextHub,
`packages/herdr/src/downtime-worker.idle.ts`) compares the projected occupancy
wait (`queue_eta_occupancy_seconds` — the wait behind *other* in-flight
prefills) against `prefill_budget_seconds` and, when the wait is larger, defers
the spawn with `deferReason=prefill-eta` instead of parking a pane behind a
doomed wait. Its poll/evidence record carries the same number as
`prefillBudgetSeconds`.

Two consequences follow, and neither is obvious from the request-side
reasoning:

* **Lowering `contention_queue_max_wait_seconds` makes backlog dispatch
  slower** — the dispatcher defers more often and launches fewer panes while a
  prefill is in flight. Raising it does the opposite. A sweep justified only
  by chat latency can therefore starve a work queue, so a sweep must measure
  the dispatch-side deferral volume as well as the request-side queue losses.
* The dispatcher is paced by a *queue-wait* number while the proxy *enforces*
  the wider admission bound. When the projected occupancy wait is 146 s and
  `prefill_budget_seconds` is 30 s, the dispatcher defers while the proxy would
  have admitted the dispatch inside its 180 s deadline (observed 2026-12-05: a
  free local slot stayed idle for exactly that reason). Publishing the
  admission bound is what makes that divergence visible instead of silent.

### Intended end state and the deprecation path

The intended end state is that **the proxy is the single authority on dispatch
admission**: a consumer asks `POST /llama/local/reserve` with
`{"dry_run": true, "kind": "<class>", "estimated_tokens": <T>}` and acts on
`admit` / `reason` / `admission_bound_s`, keeping only its own *eligibility*
questions (worklog holds, host pane budget, dependency frontier, tier policy).
Consumer-side re-derivation of a capacity verdict from `/llama/local/status` is
therefore **deprecated, not removed**:

1. **Now (additive).** The probe exists and the status payload names both
   budgets; existing consumers keep working unchanged, and a dispatcher may
   adopt the probe without any other change.
2. **Adoption.** A consumer that asks the probe stops comparing
   `queue_eta_occupancy_seconds` against `prefill_budget_seconds` for an
   admission decision, and records the probe's `admission_bound_s` instead of
   a re-derived bound.
3. **Steady state.** The advisory pacing fields stay published as pacing aids,
   never as verdicts. `prefill_budget_seconds` **keeps its current name and
   meaning** — the default-priority queue-wait budget — and is never promoted
   to the admission bound. An admission-bound field
   (`prefill_admission_budget_seconds`, and the probe's `admission_bound_s`)
   exists alongside it, so nothing is renamed or removed and an
   additive-payload consumer is unaffected for ever. A consumer that still
   paces on `prefill_budget_seconds` is pacing, and must not present that
   decision as an admission refusal.

### Fail-open rules

* An unresolvable number is published as `null` — never a fabricated `0`. A
  consumer falls back to its own documented, non-blocking default; `null`
  never means "refuse".
* An uncalibrated ETA never paces (the proxy's own guard is inert below
  `local_admission_guard_min_samples`), and a malformed advisory value degrades
  to absent rather than blocking dispatch.
* On the probe, an unknown or absent `kind` applies floor `0` and is never a
  `400`; an unknown pool size yields `free_slots: null` and cannot fabricate a
  floor refusal. A floor that cannot be met is a retryable `429`
  (`reason=min_free_slots_unmet`) — waiting can help, so it defers.
* A queue-wait or deadline refusal is retryable: follow the proxy's
  `Retry-After` / `retry_at` rather than treating it as a permanent failure.

## Dispatch-class admission probe (`POST /llama/local/reserve`)

A backlog dispatcher does not have a request body — it has a **pane to spawn**
— so it cannot use `/llama/local/status` advisory numbers without re-deriving a
capacity verdict the admission guard already owns. Instead it asks the proxy
directly, with `dry_run: true` (the pre-dispatch probe; no ticket is claimed):

```json
POST /llama/local/reserve
{
  "estimated_tokens": 25000,
  "kind": "audit",
  "dry_run": true
}
```

The response carries the verdict (`admit`, `reason`) plus the dispatch-class
echo fields, so the consumer can log *why* it was refused without polling
`/llama/local/status`:

| Field | Meaning |
|---|---|
| `admit` | the verdict for this dispatch class right now |
| `reason` | `within_budget` / `eta_exceeds_budget` / `min_free_slots_unmet` / … |
| `free_slots` | free local pool slots from the same occupancy probe the guard uses (`null` when the pool size is unknown, never a fabricated `0`) |
| `kind_applied` | the dispatch class the floor was resolved for (or `null`) |
| `min_free_slots_applied` | the floor applied (`0` when none) |
| `admission_bound_s` | the bound the guard actually compared the projected wait against for this decision |
| `queue_eta_s` | projected occupancy-aware wait (refusals) |

### Tier policy lives in the proxy

The per-kind minimum free-slot floor is `server.local_dispatch_kind_min_free_slots`
in `proxy/config.yaml` (shipped: `audit: 2`, `leaf-audit: 1`, `implement: 1`,
`plan: 1`). A consumer may override the map for one call with an explicit
integer `min_free_slots`. The ETA verdict is still produced by
`prefill_eta.evaluate_admission`; the floor is an additive pool-capacity gate,
compared against the free-slot count the caller's occupancy probe already
produced — the proxy holds no second ETA implementation.

### Fail-open semantics

- An **unknown or absent `kind`** (or a kind absent from the map) applies
  floor `0` and is never a `400` — a consumer can ship before the proxy learns
  its vocabulary.
- A **floor that cannot be met** is a retryable `429` with
  `reason=min_free_slots_unmet` and `Retry-After`: waiting can help, so it
  defers rather than falling back remote.
- An **unknown pool size** yields `free_slots: null` and can never fabricate a
  floor refusal.
- The dispatch-class fields are **additive**: a caller that sends neither
  `kind` nor `min_free_slots` gets the same verdict as before.
- A **high-priority temporal wait is waitable** (LP-0MXRHA5NO0051675): the
  downtime mapping sends a critical work item as `priority=high` (never
  queues), so its queue-wait budget is `0`. A `high` probe whose own prefill
  fits the prefill deadline is admitted when the free prefill gate and a slot
  are free (the free slot absorbs it); when an occupied prefill gate pushes
  the projected wait over the bound, the refusal is
  `reason=eta_exceeds_budget` with the enforced bound as `budget_s` (non-zero)
  and a bounded `retry_after_s` — never `prefill_eta_exceeds_deadline` with
  `budget_s=0.0`. Oversized prompts keep the existing reason vocabulary
  (`prefill_budget_exceeded`, `prefill_eta_exceeds_capacity`, …).

This is the proxy half of the seam *proxy owns “is there capacity?”, consumer
owns “is this work allowed?”*. Host-side and worklog-side facts (pane budget,
CPU/load gate, assignee holds, dependency frontier, tier classification) stay
with the consumer; the proxy answers only the capacity question, from the same
estimator the in-flight admission guard enforces.

## Client-dead mid-prefill recovery (LP-0MVLFVY6K003VYEL)

A client that disappears while its local dispatch is still prefilling (agent
killed, CLI CTRL-C, network drop) no longer holds the local pool. The prefill
phase emits no stream chunks, so the in-loop `request.is_disconnected()` check
(which runs every 10 chunks) and the stream generator's `GeneratorExit` /
`CancelledError` handlers never run; pre-fix the dispatch survived as an
inactive record with a fresh `expires_at` plus its `local_prefill_in_flight`
marker, and other sessions were refused with
`local_dispatch_denied ... reason=local_lease_active` until the cleanup loop's
`idle_timeout` sweep fired ~5.5-6 minutes after the dispatch
(observed 2026-10-23 20:58-21:04).

Two detections now feed one release path:

1. **Poll while awaiting the first byte.**
   `_await_first_byte_with_prefill_monitor` takes the request and probes
   `request.is_disconnected()` on the existing prefill poll cadence
   (`local_dispatch_lease_prefill_poll_seconds`, default 10 s — no new
   background task). A *confirmed* disconnect (an explicit `True`; never
   inferred from elapsed time, so a live but slow >180 s prefill is not
   touched) releases the dispatch and raises
   `ClientDisconnectedDuringPrefillError`; the router finishes its counter
   accounting and returns 499.
2. **Reaper cancellation verdict.** `DisconnectReaper` polls every 5 s and
   cancels the in-flight request task. It records its confirmed verdict on the
   request's ASGI scope (`llama_proxy.client_disconnected`) before cancelling,
   because a cancelled task cannot re-probe the connection. The router's
   `CancelledError` path on the first-byte wait reads the verdict and releases
   synchronously, then schedules the counter cleanup as a detached task.

`_release_client_disconnect_dispatch` performs the release in one step:

- deletes the dispatch record (legacy and per-endpoint key forms),
- pops this session's `local_prefill_in_flight` marker,
- frees the session's slot assignment,
- cancels the captured upstream stream (`stream_cm`) so llama-server is not
  left prefilling for a client that cannot consume the tokens,
- wakes the cross-session contention queue,
- logs `lease_released session=… reason=client_disconnect endpoint=…` —
  distinct from `disconnect` (stream-end path), `prefill_deadline`,
  `idle_timeout` and `no_progress_watchdog`, so the recovery reason is
  attributable.

The release deliberately contains **no `await`** (AC3): a second
`CancelledError` on the reaper-cancelled task can no longer interrupt it
half-way (the former `finally` cleanup awaited the records lock and
`stream_cm.__aexit__` and could be skipped entirely). The two awaiting steps —
closing the upstream stream and waking the contention queue — run as detached
tasks. Record/marker mutations are single dict operations, so skipping the
records lock here cannot interleave with a lock holder on the single-threaded
event loop. The release is idempotent: a missing record or marker is a no-op
that logs nothing, so racing the deadline release, the 180 s no-progress
watchdog or the orphan sweep logs at most once.

The existing safety nets are unchanged and still bound every dispatch: the
90 s prefill deadline, the 180 s no-progress watchdog and the
`local_dispatch_max_prefill_seconds` (900 s) ceiling. The client-dead path
only tightens the recovery bound (expected: seconds — one poll interval plus
the release — against the AC's 300 s limit). Per-request counters
(`active_queries`, `local_active_queries`, the per-model counter) are
decremented exactly once by `_cleanup_after_request`, the single owner of
those decrements.

Regression coverage: `proxy/tests/test_lease_truthfulness.py`
(client-dead release unit + end-to-end router tests: another session is
admitted immediately afterwards, and a reaper cancellation releases the
dispatch), `proxy/tests/test_disconnect_detection.py` (reaper verdict, poll
during prefill, 499 with no spurious backend cooldown / 5xx metric).

## Post-queue lease re-dispatch streaming success and internal-discard attribution (LP-0MXWBZU5A009KYLD)

After a `local_lease_active` contention-queue wait resolves with
`_lease_action == "dispatch"`, the re-dispatched response is a **fresh**
response that the loop's primary `_handle_streaming_success` call never saw.
It is now routed through the same streaming-success primitive
(`_route_redispatched_streaming_success`): a successful local
`StreamingResponse` is returned to the caller as a streaming success, and the
local-400 streak reset and resolved-model header match the main path.

Pre-fix that branch fell through to the non-streaming empty-response check,
where `_response_body_text` reads a `StreamingResponse` as `""` and
`_is_empty_response("", None)` returns `True`: the proxy retried local (three
local streams for one client request), logged a false
`Stream finished: reason=client_disconnect` when the abandoned generators
were garbage-collected, applied a `local_provider_cooldown` and fell back
remote for that request and the following turns (herdr-1797799452-310619,
turn 42f61cda).

The same "a `StreamingResponse` is never classified as empty" guard sits
before the empty-response check (catching responses replaced by a retry loop)
and inside the local empty-response retry loop; a genuinely empty
non-streaming local response keeps the existing retry → cooldown → fallback
behaviour unchanged.

**Internal-discard verdict.** A local `StreamingResponse` the proxy itself
abandons is marked on the request's ASGI scope
(`llama_proxy.stream_internal_discard`) and its body iterator closed
(`_abandon_local_stream_response`) before the close can happen by garbage
collection. The router's `GeneratorExit` handler attributes a marked close as
`Stream finished: reason=internally_discarded` and records the history skip as
`session_history_skipped session=… reason=internal_discard` — never the
misleading downstream `client_disconnect` / `aborted_turn` pair. Unmarked
closes (in-loop `is_disconnected()` detection, the disconnect reaper's
confirmed verdict, or an unconfirmed close) keep the existing
`client_disconnect` attribution, and a real downstream disconnect is still
never treated as a local backend fault.

Regression coverage: `proxy/tests/test_lease_redispatch_streaming_success.py`
(lease queue → re-dispatch → streaming success; empty-response retry loop
with a streaming retry; internal-discard scope verdict),
`proxy/tests/test_disconnect_detection.py` (internal-discard vs
client_disconnect close attribution and the history-skip reason).
