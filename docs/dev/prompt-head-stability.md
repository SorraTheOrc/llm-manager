# Prompt-head byte stability for local requests

Audit for LP-0MXI5Z16M00335GU. llama-server matches its prompt cache from the
**start** of the prompt: the longest common token prefix with whatever the slot
already holds is reused, and everything after the first differing token is
re-prefilled. A single volatile byte near the head — a timestamp, a request or
session id rendered into text, a reshuffled tool list, per-turn metadata in the
system block — therefore costs a full re-prefill of the remainder, every turn.

On this build that cost is material. `models.ini` runs a 2 × 327,680-token
geometry with `ctx-checkpoints = 32`, and a re-prefill at that size is minutes
of first-byte latency on a turn the client has effectively already sent.

## Measured motivation

From the deployed fix's verification window (2026-12-10 20:59:41 → 23:04,
restart-free):

- dispatch-level `cached_ratio` across **2,012 dispatches**: p50 **0.0000**,
  p90 **0.0000**, mean **0.054**, max 1.0;
- a reproducible **"predicted 0.90, delivered 0.000"** pair: for session
  `01a25f66` the sidecar reports `slot_ratio_seed outcome=found
  stored_messages=7 incoming_messages=7` predicting `cached_ratio=0.90`, while
  the actual dispatch reports `cached_ratio=0.000`.

A message-level prefix match that fails at the byte level points at bytes *not*
covered by message fingerprints — the system block, the tools block, or a
proxy-added preamble. This audit establishes where every head byte comes from
and asserts that none of them varies for an unchanged conversation.

## Head contributors

The head of a local chat-completions request is, in tokeniser order: the system
message(s), the serialised `tools` block, then the message list. Everything
below was checked against the local dispatch path (`_handle_session` →
`_upstream_body`), not the remote path.

| # | Contributor | Produced at | Classification | Evidence / notes |
|---|---|---|---|---|
| 1 | System message content | Client body, passed through | **Stable** — function of the conversation only | No proxy code injects or rewrites a system message on the chat-body path. The only system prompt the proxy constructs is the *compaction summariser's* (`proxy/proxy/compaction_summarizer.py:549`), which produces the summary text, not the request head. |
| 2 | `tools` array (names, descriptions, JSON schemas, **order**) | Client body, passed through | **Stable** — client JSON array order is preserved | Nothing sorts or rewrites tools on the local path: `proxy/proxy/router_helpers.py:10023` only *counts* tokens; `proxy/proxy/proxy_remote.py:199` (`_sanitize_remote_messages`) is remote-only. |
| 3 | Message order | Client body, passed through | **Stable** — client order preserved | `compute_delta` (`proxy/proxy/session_manager.py:374`) compares a prefix and returns a suffix; it never reorders. |
| 4 | Proxy preamble / prelude injection | — | **Absent** | No contributor: the local body gains only server-control fields (§9), none of which is tokenised. |
| 5 | Compaction summary (replaces the head when compaction applies) | `proxy/proxy/router_helpers.py:9459` (`evaluate_and_apply_compaction`), applied at `:6218`, `:9652` | **Event-scoped volatility, by design** | The summary replaces the head *when a compaction fires*, so the head deliberately changes at that event and is stable between events. The shipped config is warn-only (`dry_run` default), so this does not fire on ordinary traffic. Cost is bounded to one re-prefill per compaction event — the compaction already paid that rewrite by construction, so no fix is proposed. |
| 6 | Post-compaction heal | `proxy/proxy/router_helpers.py:9729` (`_apply_post_compaction_heal`) | **Stable w.r.t. the head** | Rewrites the *tail* (new turns) against the compacted base; the head is untouched. |
| 7 | Delta forwarding | `proxy/proxy/router_helpers.py:9823` | **Not a head contributor — a head *dependency*** | A returning session forwards only its delta, so the head is not sent at all and the slot must hold it already. If a restore does not land, llama-server answers from the delta alone; that ordering risk is LP-0MXI6I52V0027124, not a byte-stability defect. |
| 8 | JSON serialisation ordering | `json.dumps(...)` on the parsed body (no `sort_keys`) | **Stable** | Python preserves parsed insertion order, so identical client bytes serialise identically. No `set`-derived dict reaches the head path. |
| 9 | Server-control body fields: `cache_prompt`, `session_id`, `id_slot` | `proxy/proxy/router_helpers.py:6219`, `:9653`, `:9922`; `proxy/proxy/slot_pin.py:255` (`plan_pin`), applied at `proxy/proxy/router.py:1623` (`_upstream_body`) | **Not tokenised** | These are llama-server controls, never prompt tokens. `id_slot` is added to a **copy** of the body immediately before the send, so the recorded payload never carries it. `session_id` varies per request but is outside the prompt. |
| 10 | Token accounting / preview redaction | `proxy/proxy/router_helpers.py:10023` (counts), `:269` (`_strip_system_messages_from_preview`) | **Read-only, not dispatched** | Both are log/accounting side paths; neither mutates the dispatched body. |

## AC4 — ordering determinism

**Tool ordering is deterministic**: the `tools` array is forwarded in the
client's JSON order; no local-path code sorts, merges or deduplicates it.

**Message ordering is deterministic**: every rewrite on the local path is either
(a) a *suffix selection* (delta forwarding) or (b) a *deliberate* whole-list
replacement at a compaction event. Neither reorders messages, and neither
depends on a hash map, a set, or iteration order.

## What asserts this

`proxy/tests/test_prompt_head_byte_stability.py` exercises the **real**
preparation entry point (`router_helpers._handle_session`), with the wall clock
moved by an hour between runs and a fixed session id, and asserts the serialised
head (messages + tools) is byte-identical:

- `test_head_is_byte_identical_across_clocks` — the full-prompt path;
- `test_head_is_byte_identical_on_the_delta_path` — the production shape, with
  the test asserting the run really took the delta branch
  (`is_delta_request is True`) rather than silently re-testing the full prompt;
- `test_head_detects_an_injected_volatile_token` — the negative control: a
  timestamp injected at the head is **detected**, so the comparison has teeth.

A future contributor that reads the clock, the request id or process state into
the head fails these tests rather than silently costing minutes of re-prefill
per turn.

## Findings / follow-ups

- No volatile contributor reaches the head on the current local path; nothing
  to fix.
- The compaction rewrite (§5) is intentional and event-scoped, not per-turn
  volatility. Recorded here rather than filed, because "fixing" it would mean
  not compacting.
- The delta path (§7) makes the head a *dependency on slot restore* rather than
  a property of the request. That is the ordering risk owned by
  LP-0MXI6I52V0027124 and is cross-referenced there.
