# Local-preferred rollout and bounded-deferral policy (LP-0MXNUGB970046L8P)

Server-side review of the `local-preferred` deferral policy for work sessions
(pi and herdr/opencode workers), with the baseline measurement, the policy
decision, the before/after comparison and the rollout/rollback knobs. The
client-side half (sending `X-Local-Preference: local-preferred` and honouring
the retryable `429`/`Retry-After`/`retry_at`) is delivered by the tracked
canonical fragment `config/pi-agent/local-preferred-client.json` and
`scripts/apply_local_preferred_client_config.py` (see
[Client-side rollout](#client-side-rollout)); this record covers what the proxy
does once the header arrives.

## The policy decision

**The deferral budget belongs to the retry loop, not to the session.** The
shipped bounded-deferral rule (LP-0MVUH9PL0005PW90) counted
`local_deferral_max_refusals` (default `3`) consecutive retryable refusals per
session and promoted the next request remote. The counter was never restored
when the promotion happened, so one transient burst of refusals locked the
whole session off the local route for the counter's 1 h TTL: every later
request from that session promoted remote even when a local slot was free.

The review found that most escalation promotions were exactly this lockout —
**331 of 393 (84 %)** in the 2026-12-14 00:00 → 2026-12-15 13:05 window had no
refusal or local serve between the previous promotion and themselves, with
runs of up to 19 consecutive promotions in one session. A 4-second burst
(`resident_prefix_insufficient` refusals 2 s apart) promoted a session for the
rest of the hour.

`_deferral_escalation_applies` in `proxy/proxy/provider.py` now restores the
session's refusal budget when an escalation promotion is taken (the decision is
idempotent per request via the stamped `_deferral_escalated` flag, so a cycle
re-entry can never turn the promotion back into a refusal). Consequences:

- **A transient burst can promote one request, never the session.** The request
  after an escalated one is pinned to local again with a fresh budget
  (`deferral_refusals=1` of `3`).
- **Sustained contention stays bounded.** Every budget of `3` refusals is
  followed by exactly one promoted request (`X-Local-Route: remote`,
  `X-Local-Fallback-Reason: deferral_refusals_exhausted`, no `Retry-After`, no
  queue wait).
- **The threshold stays at `3` for work sessions.** Each refusal can already
  spend up to the 30 s contention-queue wait, and the queue wait fails 92 % of
  the time (below): a higher count would multiply wasted waits before the
  promoted answer. The documented rollback is `local_deferral_max_refusals: 0`
  (escalation off, unbounded deferral).
- **`high` priority keeps its never-queue semantics** for `local-preferred` and
  non-warm requests (`priority_routing_profile` returns `queue: false` for
  `high`). The one exception is a warm-cache `remote-ok` request, which may
  wait up to the mode-selected warm budget — `remote_ok_warm_queue_max_wait_seconds`
  (standard mode, shipped 45 s) or `remote_ok_warm_queue_max_wait_seconds_low`
  (low mode inside `server.priority_window`, shipped 300 s, fixed at queue
  entry); LP-0MXW0AKJB000VA4E, LP-0MXZASTRD000SYOG.
  Pinned by `proxy/tests/test_local_deferral_escalation_policy.py`.

## Baseline measurement

Window: **2026-12-14 20:00 → 22:00** (the measurement window the item opened
with), via `scripts/local_preferred_rollout_report.py`:

| metric | baseline (20:00–22:00) | review window (24 h 00:00 → 13:05) |
|---|---|---|
| local-preferred requests | 520 | 7 451 |
| local-preferred served locally | 184 | 2 492 |
| local-preferred remote moves | 261 | 4 235 |
| local-preferred remote share | 50.2 % | 56.8 % |
| remote-ok requests | 1 036 | 9 584 |
| remote-ok remote moves | 911 | 8 074 |
| remote-ok remote share | 87.9 % | 84.2 % |
| queue waits | 67 | 607 |
| queue dispatches | 3 | 48 |
| queue fallbacks | 64 | 558 |
| queue dispatch rate | 4.5 % | 7.9 % |
| queue wait median (fallback) | 30.0 s | 30.0 s |
| escalation promotions | 21 | 393 |
| — first (budget genuinely spent) | 2 | 62 |
| — sticky repeats (lockout) | 19 | 331 |

Queue-wait duration distribution in the baseline window:

| outcome | n | min | p25 | median | p75 | p90 | max |
|---|---|---|---|---|---|---|---|
| dispatch | 3 | 4.06 s | 4.06 s | 12.75 s | 22.24 s | 22.24 s | 22.24 s |
| fallback | 64 | 30.0 s | 30.0 s | 30.0 s | 30.0 s | 30.0 s | 30.26 s |

Remote moves by preference and reason in the baseline window (top reasons):

| preference | reason | events |
|---|---|---|
| remote-ok | `local_concurrency_limit` | 698 |
| remote-ok | `resident_prefix_insufficient` | 80 |
| remote-ok | `local_admission_guard` | 54 |
| remote-ok | `local_provider_cooldown` | 43 |
| local-preferred | `too_large` | 216 |
| local-preferred | `deferral_refusals_exhausted` | 21 |
| local-preferred | `local_admission_guard` | 19 |

## Before/after comparison against the baseline window

**Enabling `local-preferred` (before = `remote-ok` cohort, after = pinned
cohort, same baseline window and traffic mix):**

| metric | before (`remote-ok`) | after (`local-preferred`) |
|---|---|---|
| requests | 1 036 | 520 |
| served locally | 125 | 184 |
| remote moves | 911 | 261 |
| remote share | 87.9 % | 50.2 % |
| queue waits per 100 requests | 0 | 12.9 |
| queue dispatch rate | n/a (never queues) | 4.5 % (3 of 67) |
| queue wait median | 0 s | 30.0 s |

Pinning the header cuts the remote share by **37.7 percentage points**
(87.9 % → 50.2 %) at the cost of a contention-queue wait: 12.9 waits per 100
requests, of which 95.5 % exhaust the 30 s budget (the 2026-12-14 review window
is 7.9 % dispatch, 92.1 % fallback, matching this).

**Escalation policy (before = un-restored counter, after = restored budget),
measured on the 2026-12-14 00:00 → 2026-12-15 13:05 review window:**

| metric | before (shipped) | after (restored-budget policy) |
|---|---|---|
| escalation promotions | 393 | at most one per retry loop |
| sticky repeat promotions (session lockout) | 331 (84 %) | 0 |
| first escalations (budget genuinely spent) | 62 | 62 |

The 331 lockout promotions disappear: after a promotion the next request is
refused with a fresh budget, so only a loop that spends its budget again can
promote again. `proxy/tests/test_local_deferral_escalation_policy.py` pins
this end to end, including the two-budget sustained-contention sequence.

**Post-rollout live after-window.** Once work clients send the header, record
the live comparison against the same baseline window with:

```bash
scripts/local_preferred_rollout_report.py \
  --since "2026-12-14 20:00:00" --until "2026-12-14 22:00:00" \
  --after-since "<after-window start>" --after-until "<after-window end>"
```

## Client-side rollout

The canonical work-client fragment is
`config/pi-agent/local-preferred-client.json` (same tracked-overrides pattern as
`config/pi-agent/qwen-thinking-overrides.json`):

| Client | Live file | Keys written |
|---|---|---|
| pi / herdr work sessions | `~/.pi/agent/models.json` | `providers["Local Proxy"].headers["X-Local-Preference"] = "local-preferred"` |
| pi / herdr work sessions | `~/.pi/agent/settings.json` | `retry.provider.maxRetries = 3`, `retry.provider.maxRetryDelayMs = 3600000` |
| opencode work sessions | `~/.config/opencode/opencode.json` | `provider["llama-local"].options.headers["X-Local-Preference"] = "local-preferred"` |

Apply, check or preview it with the idempotent merge helper (additive, preserves
every other key, writes a timestamped `.bak.<ts>` beside a changed file):

```bash
scripts/apply_local_preferred_client_config.py           # apply to the live configs
scripts/apply_local_preferred_client_config.py --check   # exit 1 on drift, no writes
scripts/apply_local_preferred_client_config.py --dry-run # preview only
```

**Why the retry settings.** pi's provider-level retry (`retry.provider.*`)
honours the proxy's `Retry-After` header (which carries the same instant as the
body's `retry_at`); the default `maxRetries: 0` never retries a deferral. The
shipped `maxRetries: 3` matches the server's `local_deferral_max_refusals: 3`,
so the provider retries the three retryable refusals and the fourth request is
the server's bounded-escalation request — the turn completes without surfacing
a failure to the user. `maxRetryDelayMs: 3600000` accepts every `Retry-After`
the proxy can advertise (`server.max_retry_after_seconds: 3600`); without it
pi's 60 s default would reject a longer deferral timer as an error.

**Verification.** `tests/test_local_preferred_client_config.py` pins the
canonical fragment against the server knobs and the merge helper;
`proxy/tests/test_local_preferred_client_header.py` drives the fragment's header
value through the proxy fixture and asserts the single
`local_preference_resolved preference=local-preferred` log line; and after
applying, a pi work session's requests are attributable in `proxy.log` by that
line.

Live verification (2026-12-23, after applying the fragment to the host configs):
a pi subprocess work session logged `priority_routing …
preference=local-preferred`, three retryable refusals with
`local_only_refused … preference=local-preferred verdict=deferrable`, then
`local_deferral_escalated refusals=3 threshold=3` and
`local_preference_resolved preference=local-preferred outcome=promoted
reason=deferral_refusals_exhausted` on the fourth request, and the turn
completed normally (no failure surfaced).

## Rollout and rollback knobs

| Knob | Where | Shipped | Rollout / rollback |
|---|---|---|---|
| `X-Local-Preference` request header | `config/pi-agent/local-preferred-client.json` → live client config | absent ⇒ `remote-ok` | **Rollout:** apply `scripts/apply_local_preferred_client_config.py`; watch `local_preference_resolved preference=local-preferred`. **Rollback:** remove the header via a client config edit (or send `remote-ok`) — immediate, no proxy restart. |
| `retry.provider.maxRetries` / `retry.provider.maxRetryDelayMs` | pi `~/.pi/agent/settings.json` | `3` / `3600000` | **Rollout:** apply with the helper. **Rollback:** set `maxRetries: 0` (restores no provider retry) — next pi session. |
| `server.local_deferral_max_refusals` | `proxy/config.yaml` | `3` | **Rollout:** keep `3` (see the policy decision). **Rollback:** `0` disables the escalation (unbounded deferral). Server restart required. |
| `server.contention_queue_policy` | `proxy/config.yaml` | `queue` | Medium-priority queue entry only; `fallback` restores immediate remote fall-through for medium. Server restart required. |
| `server.contention_queue_max_wait_seconds` | `proxy/config.yaml` | `30` | Bounds the per-refusal wait; lower to cap latency, raise only with the dispatch rate measured. Server restart required. |
| `server.contention_queue_max_depth` | `proxy/config.yaml` | `2` | Queue depth cap; `1` disables queueing behind one waiter. Server restart required. |
| `server.remote_ok_warm_queue_max_wait_seconds` | `proxy/config.yaml` | `45` | Warm-cache `remote-ok` wait budget — standard mode (outside `server.priority_window`); applies at every priority, including `high`; independent of `contention_queue_max_wait_seconds`; `0` disables and restores immediate remote fall-through. Server restart required. |
| `server.remote_ok_warm_queue_max_wait_seconds_low` | `proxy/config.yaml` | `300` | Warm-cache `remote-ok` wait budget — low mode (inside `server.priority_window`, default local 01:00–10:00 half-open; fixed at queue entry); `0` disables the warm queue in low mode only. Server restart required. |

Observability for the rollout (all from `proxy.log`):
`local_preference_resolved preference=… outcome=… reason=…` (one line per
request — the AC1 evidence that work sessions resolve
`preference=local-preferred`), `local_only_refused reason=… preference=…
verdict=…` (each refusal), `local_deferral_escalated` (each promotion), and the
contention-queue trio `contention_queue_wait` / `contention_queue_dispatch` /
`contention_queue_fallback_after_queue`.
