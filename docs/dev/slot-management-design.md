# Slot Management Design Proposal

**Date:** 2026-06-23
**Work Item:** LP-0MQR7AYRA006IU0P (Slot management design proposal)
**Parent:** LP-0MQR0780Z006TLX6 (Improve slot management)
**Depends on:** LP-0MQR75QYM001HAUB (Slot thrashing reproduction & evidence)

> This document is a **design-only proposal**. No implementation code is included.
> Implementation is deferred to follow-up work items created from the roadmap
> in F3.

## References

- [Single-slot impact audit](single-slot-impact.md) — what the slot count drives
  automatically, what must be changed by hand, and the predicted throughput cost
  (LP-0MVTF26NP003KXKJ). Nothing in that report changes this design; it is the
  empirical footing for the cache-preservation arguments below.
- [Slot-geometry A/B protocol](slot-geometry-ab.md) — the measurement that
  decides between 1 x 262,144 and 2 x 131,072.
- [F1: Slot Thrashing Evidence](../slot-thrashing-investigation/findings.md) —
  empirical confirmation of 95–98% steal rate with `pool_size=1`
- Session Routing Regression Suite (LP-0MPU11WBN004MFQ8)
- Observability: slot-reject signal verification (LP-0MPYMVEYO0015J5L)
- Prompt-cache / session reuse tests & small fixes (LP-0MQMC4MKY006J08E)
- Cleanup: slot-cache retention & cleanup script (LP-0MQMC4MNU002QJK4)
- Web based logging per slot (LP-0MQ0PYH8P008DLPJ)

---

## 1. Problem Statement

### 1.1 Observed Behavior (F1 Findings)

With the current `session_slot_pool_size: 1` configuration, **95–98% of all
turn transitions** between ≥2 concurrent sessions result in a **different
session acquiring the slot** — the previous session's KV cache snapshot on
disk is immediately overwritten by the next session's save/restore cycle.

| Sessions | pool_size=1 | pool_size=2 | pool_size=4 |
|----------|-------------|-------------|-------------|
| 1        | 0%          | 0%          | 0%          |
| 2        | 95%         | —           | —           |
| 4        | 98%         | 90%         | 40%         |
| 8        | 98%         | —           | 43%         |

### 1.2 Root Cause

The `SlotLockCoordinator` (in `proxy/proxy/session.py:579`) provides
**mutual exclusion** but does **not** provide **session-level slot affinity**:

1. All sessions hash to `slot_id=0` (SHA-256 mod `pool_size=1`)
2. A single `asyncio.Lock` serializes concurrent requests through slot 0
3. When a response stream completes, the lock is released
4. Any waiting session can acquire the lock — there's no ordering guarantee
5. The gap between release and next acquire is typically **<0.1ms** due to
   asyncio's cooperative scheduling — there is **no safe window** for the
   original session to reclaim the slot

### 1.3 Cost

Every turn of every session incurs:
- **Save cost**: `POST /slots/{id}?action=save` — writes KV cache snapshot
  to disk (disk I/O + HTTP round-trip to llama-server)
- **Restore cost**: `POST /slots/{id}?action=restore` — reads KV cache
  snapshot from disk
- Configured timeout: `session_slot_timeout_seconds: 3.0`

**Every session pays this cost on every turn, even when no other session is
actively using the GPU.**

### 1.4 Design Goals

1. **Reduce cache invalidation**: Sessions should hold their slot between
   turns unless another session genuinely needs it
2. **Fairness**: All 1–8 agents should get reasonable throughput
3. **Minimal proxy changes**: No llama-server modifications
4. **Backward compatibility**: Existing 503/Retry-After clients must not break
5. **Single-GPU constraint**: Solutions must acknowledge that only one
   inference can run at a time

---

## 2. Approach A: Session-Level Slot Reservation

### 2.1 Concept

After processing a session's request, the proxy **reserves** the slot for that
session for a configurable **idle timeout** (e.g., 2–10s). During the
reservation window, if the same session's next request arrives, it reclaims
the slot with cache intact. If the timeout expires, the slot is released for
any waiting session.

The reservation is **preemptible**: if another session's request arrives and
no other slots are available, the proxy *may* preempt the reservation (with a
warning log), forcing the original session to re-restore its cache.

### 2.2 Implementation Sketch

```
SlotLockCoordinator enhancement:
  - Maintain a dict: slot_id -> {reserved_session_id, expiry_timestamp}
  - On lock acquire:
    - If slot is reserved for this session: grant immediately (cache valid)
    - If slot is reserved for another session AND timeout expired:
      release reservation, grant to new session
    - If slot is reserved for another session AND timeout NOT expired:
      block/wait until timeout or preemption
  - On lock release:
    - Set reservation for {session_id, now + idle_timeout}
    - Do not release the asyncio.Lock yet — hold it until timeout or
      preemption
  - Preemption logic:
    - If waiting_queue has items AND reservation timeout not expired:
      wait for either timeout or explicit preemption signal
    - Preemption: log warning, release reservation, grant to waiter
```

### 2.3 Pros

| Aspect | Assessment |
|--------|-----------|
| Cache preservation | **Excellent for active sessions** — cache survives between turns if next request arrives within timeout |
| Fairness | **Moderate** — depends on timeout tuning; long timeouts starve other sessions |
| Implementation complexity | **Medium** — adds reservation state machine to SlotLockCoordinator (~100–150 lines) |
| Backward compatibility | **Good** — no API change; existing clients work as-is |
| Compatibility with existing machinery | **Good** — single-flight, delta ingestion, session header resolution untouched |

### 2.4 Cons

| Aspect | Assessment |
|--------|-----------|
| Timeout tuning | **Tricky** — too short = thrashing returns, too long = wasted capacity with 1–8 agents sharing 1 GPU |
| Session-end detection | All sessions look "active" to the proxy; heuristic is needed |
| Preemption complexity | Edge cases: what if 3 sessions all arrive within timeout window? |
| GPU serialization | Reservation doesn't help if GPU is busy — queued requests still wait |

### 2.5 Effort Estimate

| Component | Effort |
|-----------|--------|
| Reservation state machine in SlotLockCoordinator | **M** (4–8h) |
| Preemption & waiting queue logic | **M** (4–8h) |
| Config: idle_timeout, preemption toggle | **S** (1–2h) |
| Unit tests | **M** (4–6h) |
| Integration tests | **S** (2–4h) |
| **Total** | **~15–28h** |

---

## 3. Approach B: Queue-Based Slot Allocation

### 3.1 Concept

Requests wait in a **FIFO (fair) queue** managed by the proxy, rather than
all retrying independently. When a slot becomes free, the next waiting request
gets it in order. Combined with the existing `_check_slot_availability` /
503/Retry-After mechanism, this provides deterministic ordering.

### 3.2 Implementation Sketch

```
SlotAllocationQueue (new module or addition to SlotLockCoordinator):
  - asyncio.Queue per slot_id (or global FIFO)
  - On slot unavailable:
    - Instead of returning 503 immediately, enqueue the request
    - Return a promise/future that resolves when a slot is free
    - If queue exceeds max_depth, return 503 immediately
  - On slot release:
    - Dequeue next waiter, grant the slot
    - Waiter proceeds with restore (or no restore if first request)
  - Queue timeout:
    - If a waiter's timeout expires, remove from queue, return 503
```

### 3.3 Pros

| Aspect | Assessment |
|--------|-----------|
| Fairness | **Excellent** — strict FIFO guarantees no starvation |
| Implementation complexity | **Low-Medium** — asyncio.Queue is standard; ~80–120 lines |
| Backward compatibility | **Good** — 503 still returned when queue is full |
| Session-end detection | **Not needed** — queue resolves automatically |

### 3.4 Cons

| Aspect | Assessment |
|--------|-----------|
| Cache preservation | **Poor** — queue doesn't prevent inter-session cache invalidation between turns (still subject to the gap) |
| Queue depth management | With 8 concurrent agents, queue may grow deep; max depth is a tuning parameter |
| Latency in queue | Requests wait in queue while another session holds the slot doing inference — adds latency |
| Memory pressure | Queue entries hold request state (body, headers, session_id) |

### 3.5 Effort Estimate

| Component | Effort |
|-----------|--------|
| FIFO queue integration with SlotLockCoordinator | **S** (2–4h) |
| Queue timeout & max-depth config | **S** (1–2h) |
| 503 fallback when queue full | **S** (1–2h) |
| Unit tests | **S** (2–4h) |
| Integration tests | **S** (2–3h) |
| **Total** | **~8–15h** |

---

## 4. Approach C: Client-Side Backoff with Jitter & Coordinated Retry

### 4.1 Concept

Agents use randomized exponential backoff (with jitter) when retrying after a
503, reducing the probability of synchronized retries. Combined with a small
Retry-After window that varies per agent (via response header), this makes
concurrent retry storms less likely.

### 4.2 Implementation Sketch

```
Proxy changes:
  - Enhance _build_slot_exhaustion_response to include:
    - Per-session retry-after: base + random(0, jitter_window)
    - Backoff hint header: X-Backoff-Base: 1.0, X-Backoff-Jitter: 0.5

Client changes (each agent):
  - On 503: sleep(RETRY_AFTER + random(0, JITTER)) before retry
  - Exponential backoff on repeated 503s
  - Cap max backoff at configurable limit
```

### 4.3 Pros

| Aspect | Assessment |
|--------|-----------|
| Implementation complexity | **Very Low** on proxy side — only header changes |
| Backward compatibility | **Excellent** — existing clients work unchanged (they already retry on 503) |
| No new state | No proxy-side queue or reservation state to manage |
| Works with existing 503 mechanism | Naturally extends the existing `Retry-After` header |

### 4.4 Cons

| Aspect | Assessment |
|--------|-----------|
| Cache preservation | **None** — purely statistical, doesn't prevent inter-session cache invalidation |
| Starvation guarantee | **None** — purely statistical; worst-case, agents can still collide |
| Client-side changes needed | Each agent must implement the backoff strategy; inconsistent across agents |
| No deterministic ordering | Retry timing is random; no fairness guarantee across sessions |

### 4.5 Effort Estimate

| Component | Effort |
|-----------|--------|
| Proxy: Retry-After with per-session jitter | **XS** (1–2h) |
| Proxy: backoff hint headers | **XS** (0.5–1h) |
| Client implementation (per agent) | **S** (2–4h each) |
| Unit tests (proxy side) | **XS** (0.5–1h) |
| **Total (proxy only)** | **~2–5h** |

---

## 5. Approach D: Hybrid — Reservation + Limited Queue

### 5.1 Concept

**Recommended approach.** Combines the best of Approaches A and B:

1. **Reservation window** (2–5s): After a session's response, the proxy
   reserves the slot for that session. If the session's next request arrives
   within the window, it reclaims the slot with cache intact.
2. **Fair queue** (fallback): When the reservation window expires, the slot
   goes to the next waiting request (FIFO queue). If the queue is empty, the
   slot becomes available for any session.
3. **Preemption** (exception): If the queue exceeds `max_waiting` depth and
   a reservation is still active, the oldest waiting request can preempt the
   reservation (with a log warning).

### 5.2 Why Hybrid Over Pure Approaches

| Concern | Pure Reservation (A) | Pure Queue (B) | Hybrid (D) |
|---------|---------------------|----------------|------------|
| Cache preservation for fast follow-ups | ✅ Excellent | ❌ Poor | ✅ Excellent |
| Fairness under load | ❌ Starvation risk | ✅ Excellent | ✅ Good |
| Backward compatibility | ✅ Good | ✅ Good | ✅ Good |
| Implementation complexity | ⚠️ Medium | ✅ Low-Medium | ⚠️ Medium-High |
| No session-end detection needed | ❌ Needs heuristic | ✅ Not needed | ✅ Not needed (reservation timeout + queue) |

### 5.3 Implementation Sketch

```
SlotReservationQueue (new module or integration into SlotLockCoordinator):
  State per slot:
    - reserved_session_id: Optional[str]
    - reservation_expiry: Optional[float]  (monotonic time)
    - waiting_queue: asyncio.Queue[tuple[str, asyncio.Future]]

  acquire(slot_id, session_id):
    1. If slot reserved for this session AND within expiry:
       → Grant immediately (cache preserved)
    2. If slot reserved for another session AND within expiry:
       → Check waiting_queue depth
         - If depth >= MAX_WAITING: preempt reservation, grant to caller
         - Else: enqueue caller with a timeout; wait for signal
    3. If slot free (no reservation or expired):
       → Grant immediately
       → Start reservation timer for current session

  release(slot_id, session_id):
    1. Set reservation: {session_id, now + RESERVATION_TIMEOUT}
    2. If waiting_queue not empty:
       → If reservation active: don't release the asyncio.Lock yet
         (held until expiry or preemption)
       → Start a background task that releases at expiry
    3. If queue has depth > 0 AND reservation active:
       → Wake the oldest waiter, grant slot
```

### 5.4 Pros

| Aspect | Assessment |
|--------|-----------|
| Cache preservation | **Excellent for fast follow-ups** — the common case for multi-turn agents |
| Fairness under load | **Good** — reservation gives way to FIFO queue on idle |
| Backward compatibility | **Good** — no API changes; existing clients work |
| Session-end detection | **Not needed** — reservation timeout + queue handles all cases |
| Works with 1–8 agents / 1 GPU | ✅ — reservation window matches typical agent "thinking time" (0.5–5s) |

### 5.5 Cons

| Aspect | Assessment |
|--------|-----------|
| Implementation complexity | **Medium-High** — combines reservation state machine + queue + preemption (~200–300 lines) |
| Timeout tuning | Reservation window is workload-dependent; may need auto-tuning or operator adjustment |
| Edge cases | Reservation + preemption + queue interactions need careful state machine design |
| Preemption cost | When preempting a reservation, the evicted session pays save+restore cost |

### 5.6 Effort Estimate

| Component | Effort |
|-----------|--------|
| SlotReservationQueue state machine | **L** (8–12h) |
| Reservation + preemption logic | **M** (4–6h) |
| FIFO queue integration | **M** (4–6h) |
| Config: reservation_timeout, max_waiting, preemption toggle | **S** (1–2h) |
| Unit tests | **L** (6–10h) |
| Integration tests | **M** (4–6h) |
| **Total** | **~27–42h** |

---

## 6. Recommendation

**Approach D: Hybrid (Reservation + Limited Queue)** is the recommended
approach.

### 6.1 Rationale

1. **Solves the primary problem**: The 95–98% cache invalidation rate drops to
   near-zero for sessions that make rapid follow-up requests (within the
   reservation window). This is the common case for multi-turn agent
   conversations where "thinking time" between turns is 0.5–5s.

2. **Degrades gracefully**: When the reservation window expires, fair-queue
   behavior takes over — no starvation, no session-end detection needed. This
   is the fallback for sessions that go idle (e.g., the agent is waiting for
   a user response).

3. **Works within constraints**: No llama-server changes, no GPU changes,
   existing session machinery intact, backward-compatible with existing
   503/Retry-After clients.

4. **Single GPU**: With 1 GPU and pool_size=1, only one session can process
   at any moment. The hybrid approach ensures the most recently active session
   retains the slot — minimizing total save/restore overhead for the active
   workload.

5. **No session-end detection needed**: The reservation timeout naturally
   handles the "when is an agent done?" question. If the agent sends another
   request within N seconds, cache is preserved. If not, the slot goes to the
   next waiter. This avoids complex heuristics or API changes.

### 6.2 Key Design Parameters

| Parameter | Suggested Default | Tuning Guidance |
|-----------|------------------|-----------------|
| `slot_reservation_timeout_seconds` | **3.0** | Should match typical agent "thinking time" between turns. With 1–8 agents, 3s balances cache preservation vs. fairness. Increase if agents have long inter-turn processing, decrease if more than 2–3 agents are actively contending. |
| `slot_queue_max_depth` | **4** | Per-slot max waiting queue depth. With 8 max sessions and 1 slot, 4 provides a reasonable buffer. Excess requests get immediate 503. |
| `slot_preemption_enabled` | **True** | When queue exceeds max_depth, preempt the reservation. Prevents head-of-line blocking. |
| `slot_preemption_warn_only` | **False** | If True, log warning but don't preempt — queue fills up and new requests get 503. Safer but less throughput under severe load. |

### 6.3 1–8 Agent Caseload Behavior

| Scenario | Expected Behavior |
|----------|-----------------|
| **1 agent, fast turns** (<3s gap) | Cache preserved on every turn; no save/restore overhead |
| **2 agents, staggered turns** | Each agent holds the slot for ~3s after its turn; if the other agent's next request arrives within the gap, cache is preserved |
| **4 agents, rapid-fire requests** | Queue starts filling; first-come-first-served with 3s reservation windows. Cache preserved for agents with <3s inter-turn gaps |
| **8 agents, all active** | Queue reaches max_depth=4; excess requests get 503 with Retry-After. Reservation windows may be preempted by queue pressure. Cache preservation rate drops but stays better than 0% |

### 6.4 Risk Mitigations

| Risk | Mitigation |
|------|-----------|
| Reservation timeout too short (thrashing returns) | Start with 3s default; operators can tune via config |
| Reservation timeout too long (agents starve) | Queue fallback ensures no starvation; preemption provides escape valve |
| Implementation bugs in state machine | Comprehensive unit tests (see roadmap); start with reservation-only, add queue in second pass |
| Interference with existing slot work items | Coordinate with LP-0MQMC4MKY006J08E and LP-0MQMC4MNU002QJK4 (see roadmap) |

---

## 7. Session-End Detection Analysis

### 7.1 The Problem

The proxy cannot directly know when an agent has "finished" its turn. An agent
may:
- Be processing (thinking) and will send the next request shortly
- Be waiting for a user response (could be seconds to hours)
- Have crashed or disconnected

### 7.2 Approaches Considered

| Approach | Assessment |
|----------|-----------|
| **Explicit API signal** (e.g., `POST /session/{id}/release-slot`) | Reliable but requires client changes; all agents must implement. Adding a new endpoint increases surface area. |
| **Heartbeat/heuristic** (e.g., session last_active timestamp) | Approximate; requires per-session activity tracking. Already partially available via session manager. |
| **Idle timeout** | Simple, configurable. The recommended approach for the hybrid model — reservation timeout naturally serves as the idle timeout. |
| **LLM stop token detection** | Fragile — depends on response content parsing; misses non-stop-token completions |

### 7.3 Recommended Strategy

**Idle timeout (reservation window)** — incorporated into the recommended
hybrid approach. No explicit API signal is needed because:

1. The reservation timeout (default 3s) covers the common case of agent
   thinking time between turns
2. When the timeout expires, the slot goes to the next waiter via FIFO queue
3. No agent changes required
4. If the agent is still active (just slow), it gets a 503 on its next request
   and retries — the existing Retry-After mechanism works as-is

### 7.4 Edge Cases

| Edge Case | Behavior |
|-----------|----------|
| Agent sends request 3.1s after previous (just past timeout) | Gets 503, retries with Retry-After=5s. Next time, request arrives faster → cache preserved |
| Agent crashes mid-conversation | Reservation times out after 3s; slot goes to next waiter. No cleanup needed |
| Agent sends request while waiting in queue (duplicate) | Single-flight prevents duplicate processing; second request gets 429 |
| All 8 agents sending requests simultaneously | Queue fills to max_depth=4; 4 get queued, 4 get 503 with backoff. Preemption kicks in if queue stays full |

---

## 8. Pool Size Analysis

### 8.1 `pool_size > 1` Viability Assessment

**Question:** Can increasing `session_slot_pool_size` beyond 1 help, given
that only one inference can run at a time on a single GPU?

**Answer: Yes, partially** — but the hybrid approach (D) is a better solution.

### 8.2 Why pool_size > 1 Helps

| pool_size | 4 sessions steal rate | Mechanism |
|-----------|----------------------|-----------|
| 1 | 98% | All sessions contend for 1 slot |
| 2 | 90% | Sessions distribute across 2 locks; collisions still high |
| 3 | 78% | 3 locks for 4 sessions → fewer collisions |
| 4 | 40% | 4 locks for 4 sessions → best case (one slot per session) |
| 8 | 43% | 8 locks for 4 sessions → hash collisions still occur |

With `pool_size=4` and 4 sessions:
- Each session gets (probabilistically) its own slot
- No lock contention between sessions on different slots
- Steal rate drops from 98% to 40%

### 8.3 Why pool_size > 1 Alone Is Insufficient

1. **40% steal rate is still high** — 4 out of 10 turns still lose cache
2. **Hash collisions are random** — you can't guarantee a session maps to a
   unique slot
3. **With 8 sessions**, even pool_size=8 gives 43% steal rate (birthday
   problem)
4. **No ordering guarantee** — pool_size doesn't add reservation/affinity

### 8.4 Relationship to Parallel Session Count (`session_slot_pool_size`)

`session_slot_pool_size` (the proxy's N parallel sessions) and
`slot_management.slot_pool_size` are separate, orthogonal layers:

| Layer | Purpose | Default |
|-------|---------|---------|
| `session_slot_pool_size` (N) | Dispatch-level concurrency — how many sessions can hold dispatch leases simultaneously. Controls `--parallel` in llama-server. | 1 |
| `slot_management.slot_pool_size` (M) | Admission-queuing — how many sessions can be tracked/admitted for multi-turn conversation slot ownership. | 4 |

With N=2 and M=4, up to 4 sessions can be admitted (tracked by the JobScheduler),
but only 2 can process simultaneously at the dispatch level. The remaining 2 are
queued at the dispatch level. This is correct behaviour: the slot management
system owns the conversation-tracking capacity, while `session_slot_pool_size`
controls the GPU-level parallelism.

### 8.5 Recommended Approach to pool_size

- **Keep `pool_size=1`** as the default
- **Do not increase pool_size** as a primary solution — it's a partial fix
- **The hybrid approach (D) is strictly better** because it provides
  session-level affinity regardless of `pool_size`
- If pool_size is increased in the future (e.g., multiple GPUs), the hybrid
  approach scales naturally

### 8.6 Generating-only Pool & Self-healing (LP-0MTYAWDCQ006RGYU)

The generating-only pool (`local_generating_queries` / `local_generating_sessions`)
controls how many sessions can be actively generating tokens against the local
LLM. Only generating (not prefill) sessions count against this pool.

#### Leak scenario

When a streaming session's `finally` block aborts during slot-save
(`router.py:1700-1722`), the call to ``_decrement_generating_only_slot``
(`router.py:1790`) never executes. The session key remains in
``local_generating_sessions`` and ``local_generating_queries`` stays at
capacity, permanently wedging the pool. Production observations showed this
causing 2-hour+ outages (2026-09-11, 39.7% of `local_concurrency_limit` fallbacks).

#### Recovery mechanism

The dispatch cleanup loop (``_dispatch_cleanup_loop``, runs every 10 s)
now calls ``_recover_stuck_generating_queries`` which:

1. Scans ``local_generating_sessions`` for entries without an active
   dispatch record in ``local_dispatch_records``.
2. Removes stale entries and resets ``local_generating_queries`` to
   the count of remaining legitimate sessions.
3. Emits a WARNING log and wakes contention-queue waiters.

Self-healing completes within a bounded interval (~2 ticks / ~20 s) without
a proxy restart. The recovery is O(n) in generating session count and
acquires no locks other than the generating-queries lock, preventing
deadlocks with the existing recovery chain.

#### Key invariants

- ``local_generating_queries == len(local_generating_sessions)`` (reconciled periodically)
- A session in ``local_generating_sessions`` should have an active dispatch record
  — if not, it is stale and reclaimed.
- The recovery function is idempotent and safe to call on empty state.

---

## 9. Compatibility with Existing Machinery

| Component | Impact of Hybrid Approach |
|-----------|-------------------------|
| **Single-flight coordination** | Unchanged — still serializes per-session requests |
| **Delta ingestion** | Unchanged — reservation window doesn't affect message merging |
| **Slot save/restore** | Unchanged — save/restore happens at same points; reservation only adds delay before release |
| **Session header resolution** | Unchanged |
| **503/Retry-After** | Unchanged — still returned when queue is full |
| **Slot availability check** | Unchanged — pre-route check still works |
| **Session-owned slot fallback exception** | **New** (LP-0MRNVULW4008DK19) — when a session owns a slot (``session_id in scheduler.active_jobs``), requests bypass the "no idle slots → skip local" guard and proceed to the local provider. This prevents incorrect fallback to remote during the slot-save window (~200–500ms POST). See ``proxy_with_fallback`` in ``provider.py`` for the guard logic and ``_scheduler_session_has_slot()`` in ``router.py``. |
| **Polling for slot state** | Unchanged |

### 9.1 Dispatch-lease session-id wire contract (WL-0MUKY4MAX0008I0L)

Dispatch leases in `local_dispatch_records` are keyed by the value returned
from `_dispatch_lease_key(endpoint, session_id)`: a bare session-id string in
legacy single-server mode, or an `(endpoint, session_id)` tuple in
per-endpoint (multi-backend) mode (LP-0MRPILSMW004T4H8).

Anything that exposes such a key as a **session id** in an HTTP/JSON or SSE
payload must normalise it first through `_dispatch_key_session_id()`
(`proxy/proxy/router_helpers.py`) so the wire value is always the bare
session-id **string**:

- `_update_processing_slot_assignments()` stores string values in
  `_processing_slot_assignments`, which flow into each
  `slots[].session_id` in the status/SSE payload.
- The status handler in `handlers.py` normalises the key before assigning
  the top-level `local_owner_session_id`.

Serialising the raw tuple key produced a JSON array
(`["http://localhost:8080", "<session-id>"]`), which consumers that expect a
string rejected. Older proxies may still emit the legacy array; the Web UI's
`normaliseSessionId()` accepts a string or a two-element array and treats any
other value as “no session”. The only known consumers (the Web UI and herdr's
`parseLlamaStatus`, WL-0MU88086A0089US4) accept both shapes, so normalising the
producer is behaviour-preserving.

The record map itself stays tuple-keyed — only the emitted value changes.

### 9.2 Idle admission vs the dispatch-lease gate: no preemption (LP-0MVK35UX20081BIB)

The idle-admission override (`server.local_idle_admit_enabled`,
LP-0MVGD9Z8Z0055Y5J) and the no-preemption dispatch-lease occupancy rule
(`_try_acquire_local_dispatch`, `local_lease_active`, LP-0MU5BOMJM008F17C) are
**left exactly as they are**. The recorded decision (window 2026-10-22 21:48:05
→ 2026-10-23 21:48:05; numbers in `idle-window-measurements.md`) is that an
idle-admitted request does **not** preempt a foreign local lease:

- **31 idle-admitted requests converted 0 times** (0/31 local first bytes), and
  **none** of them was refused by the lease gate — there is no
  `local_dispatch_denied session=<admitted session>` line in the window. The
  conversions were lost to prefill feasibility: 22 aborted at
  `local_prefill_deadline_seconds` with zero prefill progress and 9 were
  refused by the ETA admission guard's queue budget.
- **1,731 `local_lease_active` refusals** in the window were 100 % shape B
  (`active` record, `active>=1`): 96.7 % with no work behind it, 0 silent
  prefills, 0 genuinely working owners. Freeing them (verified-idle
  preemption, LP-0MVK368JZ000TDW7 — closed by this decision) buys **no**
  measured conversion while the admitted prompts cannot prefill to a first
  byte, and it charges the displaced owner a re-prefill. Shape A (inactive
  cooldown lease) never occurred, so a remaining-time gate would convert
  nothing either.
- Occupancy is therefore still reclaimed **only** by the existing machinery:
  the no-progress watchdog, orphan cleanup, session eviction and adaptive lease
  expiry. Their semantics are unchanged and not duplicated for admission.
- The override's own eligibility is the follow-up — it admits prompts whose
  projected prefill exceeds the deadline/budget (LP-0MVRCLPVI0057116, linked to
  LP-0MVNBJYE3003MF6J). Fixing that is what can make a gate change worth
  reconsidering; no preemption knob is added now.

---

## 10. Open Questions

1. **Reservation timeout default**: Is 3s appropriate for the actual agent
   workloads running against this proxy? Should be validated with production
   timing data.

2. **Preemption behavior**: Should preemption always be allowed, or should it
   require a config toggle? The design recommends a toggle with `True` as
   default.

3. **Logging granularity**: How much detail should be logged per
   reservation/preemption event? The design recommends `INFO` for
   preemption, `DEBUG` for reservation grant/release.

4. **Queue fairness**: Strict FIFO or weighted per-session fairness? FIFO is
   simpler and recommended for initial implementation.

---

## 11. Related Work Coordination

| Item | Relationship | Coordination Notes |
|------|-------------|-------------------|
| **LP-0MQMC4MKY006J08E** (Prompt-cache / session reuse tests) | Cache preservation tests should be updated to verify reservation behavior | Share reservation timeout config; update test fixtures to simulate within-timeout and after-timeout scenarios |
| **LP-0MQMC4MNU002QJK4** (Slot-cache retention & cleanup) | Slot persistence reliability affects save/restore cost | Ensure cleanup script doesn't delete active reservation snapshot files |
| **LP-0MQ0PYH8P008DLPJ** (Web based logging per slot) | Instrumentation touch points in F1 findings overlap | Reservation events (grant, release, preempt) are natural logging events for per-slot UI |
| **LP-0MQWXX17C005BX1E** (slot_save failed) | Improved error logging for `_call_slot_endpoint` — exception type names, non-200 response logging, and debug-level stack traces | Operators can now diagnose save/restore failures from proxy logs without requiring reproduction |
| **LP-0MPU11WBN004MFQ8** (Session Routing Regression Suite) | Regression coverage for slot coordination must be updated | Add tests for reservation timeout and queue behavior |

---

## 12. Implementation Roadmap

This section breaks the recommended **Approach D (Hybrid Reservation + Queue)**
into implementable sub-tasks with effort estimates. Implementation is **deferred**
to follow-up work items; these sub-tasks are **proposals**, not created items.

### Phase 1: Core Reservation (MVP)

Minimal viable implementation — only the reservation state machine without queue
fallback or preemption.

| # | Sub-task | Effort | Dependencies | Description |
|---|----------|--------|-------------|-------------|
| 1.1 | Add `SessionSlotReservation` data structure to `SlotLockCoordinator` | **S** (2–3h) | None | Simple dataclass with `session_id`, `expiry` fields; store in dict keyed by slot_id |
| 1.2 | Modify `acquire()` to check reservation before granting | **M** (3–5h) | 1.1 | If slot reserved for requesting session_id AND expiry not passed: grant immediately. If reserved for different session: block. If free: grant + set reservation. |
| 1.3 | Add reservation timeout config key `slot_reservation_timeout_seconds` | **XS** (0.5–1h) | 1.1 | New config in `proxy/config.yaml` and `server_config` dict. Default: 3.0. |
| 1.4 | Modify `release()` to set reservation instead of releasing immediately | **M** (4–6h) | 1.2, 1.3 | After lock-release body completes, set reservation timer. Hold asyncio.Lock until timeout or preemption. |
| 1.5 | Unit tests for reservation state machine | **M** (4–6h) | 1.2 | Test: within-timeout reclaim, after-timeout release, concurrent sessions, edge cases |
| 1.6 | Integration tests with mock slot save/restore | **M** (3–5h) | 1.5 | Verify save/restore is skipped for within-timeout reclaim; verify save+restore happens on cross-session switch |
| | **Phase 1 Total** | **~17–26h** | | |

### Phase 2: Fair Queue

Add FIFO waiting queue so that when reservation expires, the next waiting
session gets the slot deterministically.

| # | Sub-task | Effort | Dependencies | Description |
|---|----------|--------|-------------|-------------|
| 2.1 | Add `waiting_queue: asyncio.Queue` per slot | **S** (2–3h) | Phase 1 | Standard FIFO queue of `(session_id, asyncio.Future)` tuples |
| 2.2 | Enqueue callers when slot is reserved for another session | **M** (3–4h) | 2.1, 1.2 | On acquire: if slot reserved for other session AND within expiry, enqueue waiter. Return future that resolves when slot free. |
| 2.3 | Dequeue and grant on reservation expiry | **M** (3–4h) | 2.2 | Background task: when reservation timer fires, dequeue next waiter, resolve their future, grant slot |
| 2.4 | Config: `slot_queue_max_depth` with overflow → 503 | **S** (1–2h) | 2.2 | If queue exceeds max_depth, return 503 immediately (existing mechanism) |
| 2.5 | Unit tests for queue behavior | **M** (4–6h) | 2.3 | Test: FIFO ordering, max_depth overflow, concurrent enqueue/dequeue |
| 2.6 | Integration tests for queue + reservation interaction | **M** (3–5h) | 2.5 | Test: reservation expiry → next waiter gets slot, multiple waiters, timeout |
| | **Phase 2 Total** | **~16–24h** | | |

### Phase 3: Preemption (Optional)

Allow queue pressure to preempt an active reservation, preventing head-of-line
blocking under severe load.

| # | Sub-task | Effort | Dependencies | Description |
|---|----------|--------|-------------|-------------|
| 3.1 | Add preemption trigger when queue exceeds max_depth | **M** (3–5h) | 2.4 | When enqueuing and queue depth > max_depth, preempt the active reservation: release lock, log warning, grant to oldest waiter |
| 3.2 | Config: `slot_preemption_enabled` (bool) and `slot_preemption_warn_only` | **S** (1–2h) | 3.1 | Toggle preemption behavior; warn-only logs instead of preempting |
| 3.3 | Preemption metrics and logging | **S** (1–2h) | 3.1 | Counter for preemption events, gauge for queue depth, logging at INFO level |
| 3.4 | Unit tests for preemption logic | **M** (3–5h) | 3.1 | Test: preemption triggers correctly, warn-only mode, edge cases |
| 3.5 | Integration tests: preemption under load | **M** (3–5h) | 3.4 | Simulate 8 sessions hammering the proxy; verify preemption prevents queue overflow |
| | **Phase 3 Total** | **~11–19h** | | |

### Phase 4: Observability & Polish

Metrics, logging, and documentation for operators.

| # | Sub-task | Effort | Dependencies | Description |
|---|----------|--------|-------------|-------------|
| 4.1 | Add Prometheus metrics for reservation state | **S** (2–3h) | Phase 1 | Gauge: reserved slots count, queue depth. Counter: preemptions, reservation grants, timeouts |
| 4.2 | Add per-slot reservation logging (INFO/DEBUG) | **XS** (1–2h) | Phase 1 | Log grant/release/timeout/preemption events with session_id and slot_id |
| 4.3 | Update `proxy/config.yaml` with new config keys | **XS** (0.5h) | Phases 1–3 | Document all new slot config keys with defaults and descriptions |
| 4.4 | Update `proxy/README.md` with new slot management behavior | **S** (1–2h) | 4.3 | Document reservation timeout, queue behavior, and tuning guidance |
| 4.5 | Update `docs/dev/slot-management-design.md` with post-implementation lessons | **XS** (0.5–1h) | After testing | Reflect any design changes discovered during implementation |
| | **Phase 4 Total** | **~5–8.5h** | | |

### Total Implementation Effort

| Phase | Effort (hours) | Scope |
|-------|---------------|-------|
| Phase 1: Core Reservation | 17–26 | MVP — solves the primary thrashing problem |
| Phase 2: Fair Queue | 16–24 | Adds fairness under load |
| Phase 3: Preemption | 11–19 | Optional escape valve for severe load |
| Phase 4: Observability | 5–9 | Production readiness |
| **Total** | **49–78h** | Full recommended approach |

**Phase 1 alone** (17–26h) delivers the core value — reducing thrashing from
95–98% to near-zero for session with <3s inter-turn gaps — and can be shipped
independently. Phases 2–4 add robustness and production readiness.

---

## 13. Open Questions & Assumptions

### Open Questions

1. **What is the actual distribution of agent 'thinking time' between turns?**
   This directly affects the optimal `slot_reservation_timeout_seconds` value.
   Without production telemetry, the default of 3.0s is a reasonable starting
   point but should be validated.

2. **Should the reservation timeout be static or adaptive?**
   A static timeout (3s default) is simple but may not suit all workloads.
   An adaptive timeout that tracks per-session inter-request timing could
   auto-tune — but adds complexity that may not be justified.

3. **Is preemption always safe?**
   When preempting a reservation, the evicted session's slot save may not have
   completed. Should preemption wait for save to finish, or force-cancel?
   Recommendation: preemption should wait for the current save to complete
   (up to `session_slot_timeout_seconds`) before granting the slot.

4. **What happens to slot save/restore during reservation?**
   The current design assumes save happens *before* lock release (already the
   case). With reservation, the save still happens before the reservation is
   set. Restore happens on next acquire. No change to save/restore timing.

### Assumptions

1. The asyncio cooperative scheduling model is sufficient — no OS-level lock
   or semaphore is needed.
2. `pool_size=1` remains the default — the hybrid approach works correctly
   regardless of pool_size.
3. Existing 503/Retry-After clients will retry naturally — no client changes
   needed.
4. Save/restore latency is acceptable (~10ms each in the repro simulation).
5. Reservation state lives in-memory only (no persistence across proxy
   restarts).

### Risks

1. **Reservation state machine correctness**: The combination of reservation +
   queue + preemption has complex interleavings. Mitigation: Phase 1 (pure
   reservation) is simpler and can be validated before adding queue/preemption.
2. **Timeout sensitivity**: If the default 3s timeout is wrong, thrashing may
   not be meaningfully reduced. Mitigation: configurable timeout; operators can
   tune.
3. **Queue memory pressure**: With 8 concurrent agents, the queue holds at
   most `max_depth` (default 4) request objects in memory. Each object is
   ~1–10KB (headers + body). Mitigation: trivial memory cost (~40KB max).

---

## 14. Follow-Up Work Item Proposals

The following work items are **proposed** (NOT created) for implementating the
recommended approach. These are one-liners suitable for creating as child work
items of the parent epic.

| ID | Title | Phase | Estimated Effort |
|----|-------|-------|-----------------|
| P1 | Add SessionSlotReservation data structure to SlotLockCoordinator | 1 | S (2–3h) |
| P2 | Implement reservation-aware lock acquire/release in SlotLockCoordinator | 1 | M (7–11h) |
| P3 | Add slot_reservation_timeout_seconds config key | 1 | XS (0.5–1h) |
| P4 | Add FIFO waiting queue to SlotLockCoordinator | 2 | S (2–3h) |
| P5 | Implement enqueue/dequeue with reservation expiry handoff | 2 | M (6–8h) |
| P6 | Add slot_queue_max_depth config and 503 overflow | 2 | S (1–2h) |
| P7 | Implement preemption trigger when queue exceeds max_depth | 3 | M (3–5h) |
| P8 | Add preemption config toggles | 3 | S (1–2h) |
| P9 | Add Prometheus metrics for reservation/queue state | 4 | S (2–3h) |
| P10 | Update config.yaml and README with new slot config | 4 | S (1–2h) |

### Interleaving with Related Open Items

| Related Item | Recommended Sequence |
|-------------|--------------------|
| **LP-0MQMC4MKY006J08E** (Prompt-cache / session reuse tests) | Execute after Phase 1 (P1–P3) — tests should verify cache preservation under reservation |
| **LP-0MQMC4MNU002QJK4** (Slot-cache retention & cleanup) | Can be done in parallel with any phase — orthogonal to reservation |
| **LP-0MQ0PYH8P008DLPJ** (Web based logging per slot) | Coordinate with Phase 4 (P9) — both touch metrics/logging infrastructure |

## 6. Shipped: residency-aware admission and session tenancy (LP-0MVN1IQTF0037WTG)

This proposal evaluated three approaches (session reservation, queued
allocation, client backoff). What actually shipped is a narrower version of
Approach A plus the occupancy work that followed it:

- **Shared residency view** (`proxy/residency.py`): an immutable projection of
  `(slot_id, owner_session, context_tokens, is_processing)` built from the
  cached `/slots` snapshot (`observability._last_slot_details_cache` +
  `_last_slot_details_at`) and `session._slot_owners`. Read-only, no poller, no
  upstream call: `/slots` is unobservable for >15 s under prefill
  (`LP-0MUXTW4MD003TVIC`), so admission must never call it synchronously. A
  stale (> 5 s) or missing snapshot reports `known=False` and admission fails
  open one rung at a time rather than denying local on absent data.
- **Resident-prefix gate**: a large prompt is admitted locally only when the
  session's measured reusable prefix is at least
  `local_resident_prefix_min_ratio` (default 0.45, tuned from 0.50) of it. This is the
  per-session affinity objective of §2.1, enforced at admission instead of by
  reserving a slot for the session's whole lifetime.
- **Measurement source per decision** (`LP-0MVT2PY3J00077W6`): the resident
  prefix is priced from the best *available* measurement, one rung at a time,
  because the deployed llama.cpp b8782 build reports no per-slot
  `context_tokens` (so the live rung is unreachable in production). Rung order,
  labelled per decision in `residency_source`:
  `measured` (live `/slots` `context_tokens` from the cached snapshot) →
  `measured_last_dispatch` (llama-server's own `prompt_progress` `total` for the
  session's most recent local dispatch, kept per `(model, session)` in the
  in-process `proxy.measured_prefill` store) → `session_slot` (owns the slot,
  size unknown — the ownership-only sentinel) → `non_resident` / `unknown`.
  The `measured_last_dispatch` total is the *previous* prompt's size including
  that dispatch's decode, so the ratio derived from it is an upper bound on
  what the current request will reuse: a warmth estimate, never a promise that
  the whole prefix is still resident.
- **Captured measurements are invalidated when ownership ends**
  (`LP-0MVT2QFAP0082BKR`): a stored total is read only while the session still
  owns the slot it was captured against (the ownership gate is the backstop),
  and the `(model, session)` entry is cleared on eviction
  (`router_helpers._record_local_eviction`), when a **different** session takes
  the slot (`session._slot_id_for_session`), on a session invalidation
  (`session._invalidate_session_and_slot`) and on a model switch
  (`lifecycle.ensure_model_loaded`). After a clear the next decision reports
  `measurement=unavailable:no_prior_measurement` rather than a stale ratio.
  A plain slot release (`session._free_slot_assignment`) **keeps** it — see
  the candidate-first ordering below.
- **Session tenancy bound**: at most `local_session_tenants` (default: the slot
  count) distinct sessions hold a local reservation at once; a further session
  follows the normal chain instead of evicting a resident. Same-session
  re-entry is always allowed; a tenancy idle-lapses after
  `local_session_tenancy_idle_seconds` (default: the 180 s think-gap hold,
  LP-0MVZ9TQX4000DPTS AC1), so an abandoned resident cannot gate the pool.
- **Tenancy as a lease** (not a lock): reclaim reuses the existing dispatch
  machinery — the ~10 s `_dispatch_cleanup_loop` releases on an observed client
  disconnect, the 180 s no-progress watchdog bounds a silent half-open drop, and
  the 900 s lifetime ceiling is never the only release path. On reclaim the
  evicted session's KV snapshot is saved (`slot_<session>.bin`, subject to the
  existing pool-size / busy / circuit-breaker gates) so the returning client
  restores warm instead of prefilling cold. Every eviction emits the shared
  `local_eviction` ERROR event (`proxy/admission_events.py`).
- **Observability**: `routing_resident_prefix` decision lines carry
  `n_past_actual`, `estimated_tokens`, `reuse_ratio`, `slot_owner_session`,
  `residency_source` and the additive `measurement=` provenance value
  (`measured`, or a closed `unavailable:<reason>` — see
  `proxy/docs/routing.md`) plus the decision; `proxy-usage-analysis` reports the
  resident-vs-evicted reuse split, the measurement split and per-session
  slot-owner churn.

Not shipped here, deliberately: no slot-count change (evaluated separately in
`LP-0MVN3KPEC007WWL5` — at 3 slots the per-slot context falls from 262,144 to
87,381 tokens, excluding the long-context sessions that dominate this
workload), and no client-side cooperation (the proxy remains the sole owner of
abandonment reaping).

## 7. Candidate-first admission (LP-0MW959P9S005DJY7)

Section 6's residency gate measured *after* the fact: `_should_skip_local`
probed the session's residency **before** any slot assignment, so on a pool
whose slots are handed back at the end of every dispatch the session owned
nothing at decision time. The probe therefore reported
`measurement=unavailable:no_slot` on **3 363 of ~4 500** local admissions
(≈75 %) and the decision fell back to the predicted sidecar ratio — which
priced a 55 492-token prompt at `new_tokens=172`.

Candidate-first admission reverses the order:

1. **Assign, then measure.** `provider._should_skip_local` acquires a slot
   candidate (`session.acquire_slot_candidate`, the explicit seam instead of
   the assign-as-side-effect inside `session._build_slot_context`) before
   `resolve_resident_prefix` runs. Acquisition registers ownership in
   `session._slot_owners`, the registry every residency rung already reads, so
   the resolution needs no new input and the measurement is of the candidate
   slot. Positively, the existing `router.proxy_to_local` call to
   `_build_slot_context` then re-enters the same assignment idempotently for
   the dispatch (no double-assign).
2. **`unavailable:no_slot` means the pool is full.** It is emitted only when
   no candidate could be assigned (pool exhausted). A candidate with no prior
   dispatch reports `unavailable:no_prior_measurement` on the `session_slot`
   rung; a candidate with a measurement reports `measured` on
   `measured_last_dispatch`.
3. **The measurement survives the turn boundary.** Every dispatch ends with
   `_free_slot_assignment`, so the measurement is no longer cleared there: the
   session's next admission re-acquires a candidate and is priced from its
   last measured dispatch. What invalidates it is a **change of hands** —
   `_slot_id_for_session` remembers the slot's last tenant and forgets that
   tenant's measured prefill (all models) when a different session takes it,
   so a new tenant never inherits the previous tenant's prefix size — plus
   eviction, session invalidation and model switch.
4. **Stale view re-read once.** When the residency view is absent or older
   than `RESIDENCY_SNAPSHOT_MAX_AGE_SECONDS`, `resolve_resident_prefix`
   re-reads it **exactly once** before falling back, so a just-missed ~1 s
   snapshot refresh is not reported as an unmeasurable pool. The re-read is
   still in-memory only: `/slots` is never queried on the admission path
   (`LP-0MUXTW4MD003TVIC`).
5. **Fail-open.** No configured slot pool, no session id or an unreadable
   registry means no candidate, and the ladder keeps its pre-change verdict
   (`unavailable:no_slot` / `unavailable:stale_view`) instead of fabricating
   occupancy. An unavailable candidate degrades one rung; it never refuses
   local on absent data.

The measurement ladder itself (rungs and `measurement=` vocabulary) is
unchanged: `measured` → `measured_last_dispatch` → `session_slot` →
`non_resident` / `unknown`. On the deployed b8782 build, which reports no
per-slot `n_past` / `n_prompt_tokens_processed`, the live rung stays
unreachable and `measured_last_dispatch` carries the measurement.

## 8. Clean release of a refused candidate (LP-0MW959PWL001WYSM)

Section 7 moves capacity acquisition into the admission path, which makes an
acquired-but-refused candidate a **fabricated occupancy**: the registry says
the slot is taken while nothing will ever dispatch on it, so the next real
request reads a full pool, falls to `unavailable:no_slot` and is denied by the
cold threshold. The release contract closes that hole.

1. **One acquire point, one release seam.** `_should_skip_local` is now a thin
   lifecycle wrapper around the verdict (`_should_skip_local_verdict`). When
   the caller supplies no candidate the wrapper acquires one *before* the
   verdict — so even the outermost `context_too_large` rung has one — and
   releases it on **every** refusal rung and on **any exception** raised
   inside the decision. The release goes through the single seam
   `session.release_slot_candidate` → the same registry release the ordinary
   end-of-turn path (`_free_slot_assignment`) uses; no refusal path invents
   its own release.
2. **The call site owns the lifecycle.** `_proxy_with_fallback_cycle` wraps
   the candidate in `provider._AdmissionCandidateLease` and releases it from
   the attempt's `finally`, so the ladder refusal, the compaction bail-out,
   the prefill-ETA/capacity guard refusal, a `continue`/`return` and an
   exception all return the candidate. Only the point immediately before
   `_dispatch_local` calls `keep()`, after which the lease never releases.
   The reason recorded on the lease is the refusing rung's skip reason, so the
   ETA-guard refusal names `prefill_budget_exceeded` rather than a generic
   token.
3. **The contention-queue refusal is covered too.** The queue decision point
   runs the same ladder through `_queue_context_bypass`, and
   `_maybe_queue_for_local_slot` releases a held candidate when the guard
   refuses admission or the bounded wait expires (the request falls back).
   `session.release_session_candidate` is the session-scoped form for that
   case, where the candidate was acquired deeper than the caller's variable.
4. **Admission keeps the candidate.** A refused admission releases; an
   admitted one does not. Ownership passes to the existing slot bookkeeping
   unchanged — `_build_slot_context` re-enters the same assignment
   idempotently at dispatch — so there is no second assignment and no release
   at admission time. This holds when an override (idle admit, capacity
   admit, last-resort admit) re-admits a prompt the ladder refused: the
   candidate is still held, because the release happens only after every
   override has had its say.
5. **Nothing is left behind, and release is idempotent.** A refusal never
   dispatches, so it creates no dispatch-lease record, saves no
   `slot_<session>.bin` snapshot and emits no `abandoned_slot_recorded` (an
   abandoned slot means a *dispatched* request that never reported). The
   release emits exactly one line:

   ```
   candidate_released reason=<skip_reason> session=<id> slot=<n> endpoint=<url>
   ```

   which makes an acquired-and-returned candidate operationally visible. A
   second release of the same candidate is a **no-op** — the registry pop is
   conditional on the session still owning the slot — so the `finally` safety
   release can never double-free, and a run of refusals returns the registry
   to its baseline size.

Regression pins: `proxy/tests/test_local_resident_prefix_admission.py`
(rung sweep, idempotence, leak, exception and keep-through-dispatch cases) and
`proxy/tests/test_contention_queue_prefill.py` (the queue refusal release).

Replay evidence for the 2026-10-24 thrash window:
`proxy/tests/test_prefill_thrash_replay_2026_10_24.py` and
`docs/dev/slot-thrashing-investigation/findings.md`.

## 9. Exclusivity and deterministic busy-pool fallback (LP-0MW959QJ9002MKEI)

Sections 7–8 moved capacity acquisition *into* the admission path. Two
admissions can now race for the same pool at decision time — a race that did
not exist when a slot was assigned later, at dispatch. This section pins the
guarantees that make that safe; the code is the registry's own locking
discipline, not a new mechanism.

1. **Acquisition is atomic over the registry.** `session.acquire_slot_candidate`
   delegates to `_slot_id_for_session`, whose lookup-then-assign runs as one
   operation under `_slot_registry_lock` (`session._assign_slot_locked`). Two
   concurrent admissions therefore never receive the same slot candidate: the
   second sees the first's assignment and takes the next free slot. When the
   pool cannot serve both, the loser gets an explicit `None` (a refusal), never
   a shared slot. The lock is held only across pure dict work — never across an
   `await`, an upstream call or a config read — so it adds no wait primitive and
   cannot be held unboundedly.
2. **Release is atomic and conditional on ownership.** `release_slot_candidate`
   / `release_session_candidate` / `_free_slot_assignment` all funnel into
   `_release_slot_locked`, which pops only when the candidate's session still
   owns the slot. A double release is therefore a reported no-op rather than a
   double free, and a late release can never steal a slot another session has
   since been assigned.
3. **A busy pool falls back deterministically, on the existing ladder.** When
   the pool is full no candidate is assigned, the session is measured
   `non_resident` against a fresh view, and the admission is denied with
   `resident_prefix_insufficient` — the same reason and the same
   `residency_source` / `measurement=unavailable:no_slot` basis for identical
   inputs, run after run. The request then follows the pre-existing ladder:
   - capacity saturation while local was *admitted* waits in the contention
     queue, bounded by `prefill_eta.wait_budget_seconds`
     (`contention_queue_max_wait_seconds`), the one budget both the queue and
     the admission guard read;
   - a residency denial (the busy-pool case) never enqueues: it steps to the
     next provider, and for a pin-local client the same reason becomes the
     retryable local-only refusal — the queue stays empty, because waiting
     cannot make another session's resident prefix reusable.
4. **Idempotent same-session re-entry.** A session that already owns a
   candidate re-enters the same assignment (`_assign_slot_locked` returns the
   existing slot for its endpoint) and never consumes a second slot, including
   under concurrent re-entry. The dispatch path's `_build_slot_context` relies
   on exactly this to avoid a double assign.

Regression pins (`proxy/tests/test_local_resident_prefix_admission.py`, F4
section): the exclusive-assignment pin runs the race with a deliberately
widened critical section, so it fails if the registry lock is removed rather
than passing on a lucky interleaving; the concurrent-release pin widens the
registry pop for the same reason; the churn and pool-exhaustion pins assert the
aggregate invariants (one owner per slot, one slot per session, no leaked
occupancy) under a hard join timeout, and `test_scenario2_*` pins the
deterministic busy-pool reason.

## 10. The added admission latency is measured and bounded (LP-0MW959R5S009WDM8)

Sections 7–9 put two steps on the request hot path: the slot candidate
acquisition and the residency resolution priced against that candidate. Admission
runs for *every* local request, so an unmeasured addition is a regression risk
the whole chain pays for. This section makes the added cost measurable per
admission and bounds it.

1. **Measured per admission, on the line the operator already reads.** The
   ``routing_resident_prefix`` decision line gains one additive suffix,
   ``admission_overhead_ms=<ms|none>``, appended **last** (after
   ``threshold_value=``) so every pre-existing key keeps its position and the
   shipped ``proxy-usage-analysis`` parser reads the line unchanged. The clock
   is started in the router immediately **before** the candidate is acquired and
   stopped the moment ``resolve_resident_prefix`` returns, so the figure is the
   added work — not the ladder, not the upstream request. A disabled ladder
   measures nothing and reports ``none``; a fabricated ``0.000`` would be
   averaged in as an impossibly fast admission.
2. **Bounded at p95 ≤ 50 ms, enforced by a replay of real traffic.** The
   checked-in 2026-10-24 thrash fixture (1 978 captured admission attempts from
   38 sessions) is replayed through the **real** admission path, and the
   production field is read back and aggregated by
   ``proxy/tests/prefill_thrash_replay_harness.py``
   (``measure_admission_overhead`` → ``AdmissionOverheadReport``, nearest-rank
   p50/p95, ``over_budget``/``within_budget``). The harness owns the fixture,
   the sampling and the percentile maths; the ladder-specific fake pool state is
   injected by the caller, so no second residency ladder is stood up.
3. **The guard is itself tested.** A synthetic slow probe (60 ms in the
   residency resolution) must trip the budget, so the check cannot pass on a
   degraded or absent measurement: an unmeasured report is neither over budget
   nor within it.
4. **In-process only.** No new poller, task, thread or config knob: the measured
   work is one atomic registry lookup plus the residency resolution, both over
   already-cached state. A pin patches both ``/slots`` query helpers to raise
   while a measured admission runs, so a synchronous upstream query on the hot
   path — the >15 s hold this item must not regress
   (``LP-0MUXTW4MD003TVIC``) — fails the suite.

Measured on this host (fixture replay, 1 960 of 1 978 attempts priced by the
ladder; the rest are below the cold threshold and take the early return):
**p50 0.017 ms, p95 0.020 ms, max 1.65 ms** — three orders of magnitude inside
the 50 ms budget. The figures are *fixture-derived*: the parent item's open
question about whether a production-window measurement is additionally required
is recorded on the child item.

Regression pins: ``proxy/tests/test_local_resident_prefix_admission.py`` (F5
section: the field on the line, no fabricated figure, no upstream query, the
fixture replay's budget verdict and the slow-probe failure) and
``proxy/tests/test_threshold_decision_logging.py`` (the field is appended, never
interleaved).

## 11. The decision line is the audit trail (LP-0MW959SE30012HJJ)

Sections 7–10 made residency *measurable* (assign before measuring), *safely
releasable* (a refusal leaves no occupancy) and *bounded* (p95 ≤ 50 ms). All
three are worthless to an operator if the resulting verdict cannot be
reconstructed afterwards: the motivating failure — a 55 492-token prompt
admitted as ``new_tokens=172`` and evicted at 180.1 s — was visible only by
triangulating four different lines.

One INFO line, one seam. Every admission decision (admission **and** refusal)
is emitted by the single logger ``provider._log_residency_decision``; this
section's field is appended to it and there is no second decision log site.
Field order, deployed keys first and the additive suffix last:

| # | Field | Meaning |
|---|-------|---------|
| 1–3 | ``provider`` ``model`` ``decision`` | who decided what |
| 4 | ``n_past_actual`` | the measured reusable prefix (``none`` when unmeasured) |
| 5 | ``estimated_tokens`` | the request's priced size |
| 6 | ``reuse_ratio`` | measured reuse (``none`` when there is no measurement) |
| 7 | ``slot_owner_session`` | the other key of the residency comparison |
| 8 | ``residency_source`` | the measurement rung (Section 6's ladder) |
| 9 | ``measurement`` | ``measured`` or the closed ``unavailable:<reason>`` |
| 10–13 | ``min_ratio`` ``tenants`` ``occupants`` ``session`` | the gate's own inputs |
| 14–15 | ``threshold_applied`` ``threshold_value`` | which cold/warm cap governed |
| 16 | ``admission_overhead_ms`` | the added work's measured cost (§10) |
| 17 | ``slot_candidate`` | the slot the verdict was measured against (§7) |
| 18 | ``new_tokens`` | **the priced uncached count the verdict was held to** |

Fields 1–15 are the deployed contract and may never move or be renamed;
fields 16–18 were appended by this group in that order. Additive-only is what
keeps a positional consumer of the pre-change line (and the shipped
``proxy-usage-analysis`` parser) reading a new line unchanged.

``new_tokens=`` is the number the decision actually compared against the cold
cap, priced **once** on the rung that prices it — never re-derived in the
logger, so the logged figure cannot drift from the deciding one:

- **measured rungs** (``measured`` / ``measured_last_dispatch`` /
  ``session_slot``): ``estimated_tokens - min(n_past_actual,
  estimated_tokens)`` — the live-prefix price of §6 rung 4, which is also the
  price a ``resident_prefix_insufficient`` refusal reports (the price the
  prompt was refused *instead of*);
- **predicted-ratio rollout** (``local_unmeasured_residency_cold_enabled:
  false``, decisions ``admit_predicted`` / ``skip_predicted``):
  ``int(estimated_tokens × (1 − cached_ratio))`` — the sidecar price;
- **rungs that refuse before pricing** (``context_too_large``,
  ``unmeasured_residency_cold``, ``tenant_limit``): ``none``. A ``0`` would be
  a fabricated measurement the usage report could read as "nothing to
  prefill"; the same discipline as ``reuse_ratio=none`` and
  ``admission_overhead_ms=none``.

So a wrong price is traceable from the line alone:
``slot_candidate=0 n_past_actual=30000 estimated_tokens=49103
new_tokens=19103 residency_source=measured_last_dispatch measurement=measured
decision=admit`` reconstructs the arithmetic, and the same line with
``decision=resident_prefix_insufficient`` / ``new_tokens=48365`` shows a refusal
taken on the *basis*, not on the price.

Regression pins: ``proxy/tests/test_local_resident_prefix_admission.py`` (F7
section: the full key order pinned for an admission **and** a refusal, the
priced value on each pricing rung, ``none`` when no rung priced the prompt) and
``proxy/tests/test_resident_prefix_config_docs.py`` (the grammar line and this
section cannot drift from the code).

## 12. Group hand-off: restart and dated titles (LP-0MW959SE30012HJJ)

This section records what this group of items does **not** do, so an operator
does not look for it in the admission code.

- **No independent restart.** Nothing in this group restarts the proxy.
  The single restart is performed once, for the whole group, by the validation
  item **LP-0MW7V0S6A006DKZ4** via `/skill:start-proxy --restart`, which
  records the old/new PID, the start time, the deployed HEAD and `/health`.
  Deploying an admission-ordering change by restarting per item would put a
  different group under test in every measurement window, which is exactly what
  the group-serialised restart exists to prevent.
- **Dated-title re-anchoring belongs to the same restart.** Because the
  restart is the group's only one, it is also the only instant at which titles
  carrying a date are re-anchored: LP-0MW7V0S6A006DKZ4 enumerates every
  non-terminal item whose title contains a date (`\d{4}-\d{2}-\d{2}`) — **12**
  at creation — and either re-anchors the date to the new restart (recording
  old → new) or states why it is unchanged, one comment per item plus a
  summary comment. Per-item restarts would have to re-anchor repeatedly; a
  group restart re-anchors once.
- **No slot-count, context-size or residency-threshold change.** Those belong
  to LP-0MVN3KPEC007WWL5 and the sibling residency item LP-0MW7V292T0020G02
  (§6). This group only changes *when* residency is measured, how a refused
  candidate is released, how the added latency is bounded and what the decision
  line reports.

Read this section together with §11: the fields an operator audits after the
validation window are the ones in §11's table, and the window itself (and the
title re-anchoring that dates it) is LP-0MW7V0S6A006DKZ4's.

## 13. Verified-idle lease reuse and sidecar writer coverage (LP-0MXB3EO7T0073POF, LP-0MXB3EIRL00627QL)

Parent LP-0MX4UR1ET006Q4XF measured the two cheap refusal classes this section
closes, and the two one-value rollbacks an operator uses to deactivate them
(AC6/AC8), exercised in
`docs/dev/rollback-keys-exercise-2026-12-07.md`.

### 13.1 Idle-lease semantics at the routing concurrency gate

An **idle lease** is a per-endpoint local dispatch record that holds no
in-flight work: `streaming_dispatch_tokens` is empty — either the turn finished
and the record is `active: False` (the 30 s no-preemption retention), or it
finished but has not been released (`active: True` with an empty streaming set).
`_is_own_record_non_occupancy` already defines this liveness test for the
requester's *own* record (LP-0MW0VH2LB008JSKQ); §9.2's recorded decision kept a
**foreign** idle lease counted as occupancy at the dispatch-lease gate.

`LP-0MXB3EO7T0073POF` generalises the predicate to a foreign idle lease at the
**routing concurrency gate only** (`_get_local_concurrency_info(...,
idle_reuse_admitted=True)`):

- Counting is a pure read. Occupancy is recounted with the verified-idle
  foreign records removed; the difference is `candidates=<n>`.
- Reuse happens only after the shared `prefill_eta.evaluate_admission` guard
  admits the prompt. A budget or deadline refusal keeps today's fall-through.
- A **generating** slot (at least one streaming dispatch token) is
  non-preemptible: it keeps counting, is never a candidate, and its record —
  and so its in-flight KV — is never touched.
- The existing `local_concurrency_limit` fall-through is never renamed or
  suppressed; every verdict adds one
  `routing_idle_lease_reuse outcome=admitted|refused candidates=<n>` line.
- **ROLLBACK — one value:** with `local_idle_lease_reuse_enabled: false` a
  foreign idle lease counts as occupancy again, restoring the pre-change
  fall-through with `local_concurrency_limit` and no reuse line.

The dispatch-lease gate (`_try_acquire_local_dispatch`) and §9.2's idle-admission
decision are unchanged: this is the concurrency gate, not a preemption right.

### 13.2 Sidecar writer coverage

An eviction or router save pairs its snapshot with a routing-ratio sidecar only
from a **measurement**. `LP-0MXB3EIRL00627QL` keeps the uncapped measured prompt
of a divergence-corrected turn (and llama-server's measured `prompt_progress`
total when no usage block is extractable), so the sidecar describes what the
saved KV actually holds instead of the corrected routing-credit prefix. The
count is never invented: a session with no trustworthy measurement still saves
its snapshot, writes no sidecar and logs
`slot_sidecar_write_skipped reason=no_trustworthy_count`.

- **ROLLBACK — one value:** `local_residency_sidecar_full_coverage_enabled:
  false` disables the uncapped-measurement fallback and restores the pre-change
  writer coverage byte-for-byte.

Both keys ship `true` with a `ROLLBACK — one value` block in `proxy/config.yaml`
(the `local_unmeasured_residency_cold_enabled` convention). The exercise log
records each key toggled independently, in a fresh process per state, with the
observed pre-change and post-change behaviour.
