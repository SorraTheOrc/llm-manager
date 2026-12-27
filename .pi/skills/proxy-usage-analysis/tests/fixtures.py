"""Fixtures copied from real lines in /var/log/llama-proxy/proxy.log.

These lines preserve the exact structured INFO format the proxy emits
(``%Y-%m-%d %H:%M:%S,%f - LEVEL - message``). Request payloads are truncated
in the same way the log truncates them (the proxy cuts payloads off; the
analysis must tolerate this).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

# --- Stream started ---------------------------------------------------------

STREAM_STARTED_LOCAL = (
    "2026-08-02 13:58:32,260 - INFO - Stream started: provider=local model=Qwen3 "
    "session=019fc284-dcb8-74ca-9a64-9306b6f9d286 "
    "request=[{'type': 'text', 'text': '/plan SA-0MSAS108O009DYKT'}]"
)

STREAM_STARTED_REMOTE = (
    "2026-08-02 13:57:06,975 - INFO - Stream started: provider=opencode-go "
    "model=deepseek-v4-flash session=019fbfea-40b0-74a5-8cc9-bf3723f2b458 "
    "request=[{'type': 'text', 'text': 'The conversation history before this point was compac..."
)

STREAM_STARTED_DEEPSEEK = (
    "2026-08-02 14:52:41,214 - INFO - Stream started: provider=deepseek "
    "model=deepseek-v4-flash session=019fc2be-eb73-7830-a55e-c8bd5d21c927 "
    "request=[{{'type': 'text', 'text': 'Summarize the current state of the proxy...'}}]"
)

STREAM_STARTED_SESSION_UNKNOWN = (
    "2026-08-02 14:00:05,000 - INFO - Stream started: provider=opencode-go "
    "model=deepseek-v4-flash session=unknown request=[{'type': 'text', 'text': '...'}]"
)

# --- Stream finished --------------------------------------------------------

# tokens before session
STREAM_FINISHED_TOKENS_SESSION = (
    "2026-08-02 14:02:19,920 - INFO - Stream finished: reason=tool_calls "
    "tokens=43550/460/44010 session=019fc27d-3a46-7e5c-871e-57ab32f875f3 "
    "provider=opencode-go model=deepseek-v4-flash "
    "request=[{'type': 'text', 'text': '<skill name=\"implement\" location=\"/home/rgardler/.pi/..."
)

# session before tokens (different field order)
STREAM_FINISHED_SESSION_TOKENS = (
    "2026-08-02 14:03:08,814 - INFO - Stream finished: reason=tool_calls "
    "session=019fc27d-3a46-7e5c-871e-57ab32f875f3 "
    "tokens=52031/56/52087 provider=opencode-go model=deepseek-v4-flash "
    "request=[{'type': 'text', 'text': '<skill name=\"implement\" location=\"/home/rgardler/.pi/..."
)

# tokens, no session (remote-only responses are logged without a session UUID)
STREAM_FINISHED_TOKENS_NO_SESSION = (
    "2026-08-02 14:00:33,338 - INFO - Stream finished: reason=stop "
    "tokens=49364/6444/55808 provider=opencode-go model=deepseek-v4-flash "
    "request=[{'type': 'text', 'text': '<conversation>\\n[Assistant thinking]: The child OSL-0..."
)

# no tokens, with session (token counts are not always logged)
STREAM_FINISHED_NO_TOKENS = (
    "2026-08-02 13:59:04,893 - INFO - Stream finished: reason=tool_calls "
    "session=019fc27d-3a46-7e5c-871e-57ab32f875f3 provider=local model=Qwen3 "
    "request=[{'type': 'text', 'text': '<skill name=\"implement\" location=\"/home/rgardler/.pi/..."
)

STREAM_FINISHED_LOCAL = (
    "2026-08-02 13:59:07,344 - INFO - Stream finished: reason=tool_calls "
    "tokens=2430/120/2550 session=019fc284-dcb8-74ca-9a64-9306b6f9d286 "
    "provider=local model=Qwen3 request=[{'type': 'text', 'text': '/plan SA-0MSAS108O009DYKT'}]"
)

# --- Measured local usage (LP-0MVMHNVKT003PRIK) -----------------------------
#
# Local streams now report llama-server's usage block, so ``Stream finished``
# lines carry real ``tokens=prompt/completion/total``. Buffered (non-streaming)
# local replies carry the same payload plus ``stream=false`` so consumers can
# keep them out of stream/busy pairing while still using the measured counts.

STREAM_FINISHED_LOCAL_MEASURED = (
    "2026-08-02 14:00:12,000 - INFO - Stream finished: reason=stop "
    "tokens=30000/200/30200 session=019fc284-dcb8-74ca-9a64-9306b6f9d286 "
    "provider=local model=Qwen3 request=[{'type': 'text', 'text': 'explain the router'}]"
)

STREAM_FINISHED_LOCAL_NON_STREAM = (
    "2026-08-02 14:05:00,000 - INFO - Stream finished: reason=stop "
    "tokens=31000/150/31150 stream=false "
    "session=019fc284-dcb8-74ca-9a64-9306b6f9d286 provider=local model=Qwen3"
)

# --- Explicit no-usage marker (LP-0MVMBM6N400541EH) -------------------------
#
# When an upstream reports no usage (aborted/errored stream, or a provider that
# omits the block), the proxy now writes ``tokens=missing`` instead of omitting
# ``tokens=`` entirely, so "no data" is distinguishable from "zero tokens".

STREAM_FINISHED_TOKENS_MISSING = (
    "2026-08-02 14:06:00,000 - INFO - Stream finished: reason=stop "
    "tokens=missing session=019fc284-dcb8-74ca-9a64-9306b6f9d286 "
    "provider=local model=Qwen3 request=[{'type': 'text', 'text': 'explain the router'}]"
)

STREAM_FINISHED_TOKENS_MISSING_REMOTE = (
    "2026-08-02 14:07:00,000 - INFO - Stream finished: reason=length "
    "tokens=missing session=019fbfea-40b0-74a5-8cc9-bf3723f2b458 "
    "provider=opencode-go model=deepseek-v4-flash"
)


# --- Prefill TTFT lines (real /var/log/llama-proxy/proxy.log lines) --------
#
# Local requests log ``dispatch_first_byte_ms`` (dispatch → first byte, the
# total including any single-slot queue wait), its service-time split
# ``dispatch_to_first_byte_ms`` (= total − ``queue_wait_ms``) and the
# prompt-cache outcome (``cache_state``/``cached_ratio``). The line's
# timestamp is the **first-byte** time, so dispatch time is back-calculated as
# ``ts - dispatch_first_byte_ms``. The three dispatch lines plus their three
# ``Stream started`` lines below all belong to one real multi-request session,
# so they double as the FIFO pairing fixture.

PREFILL_SESSION = "audit-TTS-0MVJN64VK0095ZOP-false-positive-screen-b53084c3"

STREAM_STARTED_PREFILL_COLD = (
    "2026-10-22 21:15:02,477 - INFO - Stream started: provider=local model=Qwen3 "
    f"session={PREFILL_SESSION} request=[{{'type': 'text', 'text': "
    "'[READ-ONLY AUDIT] You are performing a read-only audi..."
)

STREAM_STARTED_PREFILL_COLD_FAST = (
    "2026-10-22 21:15:09,614 - INFO - Stream started: provider=local model=Qwen3 "
    f"session={PREFILL_SESSION} request=[{{'type': 'text', 'text': "
    "'[READ-ONLY AUDIT] You are performing a read-only audi..."
)

STREAM_STARTED_PREFILL_WARM = (
    "2026-10-22 21:15:42,006 - INFO - Stream started: provider=local model=Qwen3 "
    f"session={PREFILL_SESSION} request=[{{'type': 'text', 'text': "
    "'[READ-ONLY AUDIT] You are performing a read-only audi..."
)

# Cold prompt cache: 55.7 s dispatch → first byte (the bulk of it prefill).
DISPATCH_FIRST_BYTE_COLD = (
    "2026-10-22 21:15:02,477 - INFO - dispatch_first_byte_ms=55656.5 "
    "dispatch_to_first_byte_ms=55655.9 cache_state=cold cached_ratio=0.000 "
    f"queue_wait_ms=0.6 session={PREFILL_SESSION} model=Qwen3"
)

# Second request in the same session, cold but fast (short prompt).
DISPATCH_FIRST_BYTE_COLD_FAST = (
    "2026-10-22 21:15:09,615 - INFO - dispatch_first_byte_ms=1100.5 "
    "dispatch_to_first_byte_ms=1100.1 cache_state=cold cached_ratio=0.000 "
    f"queue_wait_ms=0.4 session={PREFILL_SESSION} model=Qwen3"
)

# Warm prompt cache: 29.5 s dispatch → first byte at a 0.992 cached ratio.
DISPATCH_FIRST_BYTE_WARM = (
    "2026-10-22 21:15:42,007 - INFO - dispatch_first_byte_ms=29546.0 "
    "dispatch_to_first_byte_ms=29545.3 cache_state=warm cached_ratio=0.992 "
    f"queue_wait_ms=0.6 session={PREFILL_SESSION} model=Qwen3"
)

# Queue contention: 16.2 s of the 26.6 s dispatch → first byte was spent
# waiting for the single slot, so service time is only 10.4 s (real line).
DISPATCH_FIRST_BYTE_QUEUE_WAIT = (
    "2026-10-22 15:04:48,715 - INFO - dispatch_first_byte_ms=26573.0 "
    "dispatch_to_first_byte_ms=10403.1 cache_state=warm cached_ratio=0.994 "
    "queue_wait_ms=16169.9 session=herdr-1792667491-1086302-15476 model=Qwen3"
)

# Aborted local stream: a stream that dies before first byte emits **no**
# ``dispatch_first_byte_ms=`` line (the 2 aborted streams in the intake
# window have rotated out of retention). The start/error line formats are
# copied verbatim from real /var/log/llama-proxy lines; the shared session
# matches a real abort chronology.
STREAM_STARTED_ABORTED_LOCAL = (
    "2026-10-21 23:28:35,414 - INFO - Stream started: provider=local model=Qwen3 "
    "session=audit-WL-0MVFRRMX3003UPP3-phase2_child_6-11d812e7 "
    "request=[{'type': 'text', 'text': '[READ-ONLY AUDIT] [PHASE 2 — DEEP CODE ANALYSIS — CHI..."
)

STREAM_ERROR_ABORTED_LOCAL = (
    "2026-10-21 23:28:36,512 - WARNING - Stream error: "
    "session=audit-WL-0MVFRRMX3003UPP3-phase2_child_6-11d812e7 "
    "provider=local model=Qwen3 error=ReadTimeout"
)

# --- Fallback triggered ----------------------------------------------------
#
# Lines from before LP-0MVMBMSWR0036RES carry no session UUID; lines emitted
# since carry ``session=<uuid|unknown> attempt=<n>`` after ``reason=`` (plus
# ``limit=``/``remaining=``/``waited=`` for budget-driven
# ``provider_budget_exhausted*`` reasons). Both shapes must parse: the
# session-less ones keep the legacy nearest-line attribution, the
# session-bearing ones are attributed directly.

FALLBACK_CONCURRENCY = (
    "2026-08-02 13:58:04,301 - INFO - Fallback triggered for model=v1/chat/completions, "
    "from=local-qwen3, to=opencode-go-deepseek, reason=local_concurrency_limit"
)

# Legacy reason value (pre-LP-0MSF8XDG7000PERM): rotated logs may still carry
# ``warm_cache_bypass``; the parser normalizes it to ``context_too_large``.
FALLBACK_WARM_CACHE = (
    "2026-08-02 13:57:06,974 - INFO - Fallback triggered for model=v1/chat/completions, "
    "from=local-qwen3, to=opencode-go-deepseek, reason=warm_cache_bypass"
)

# Current reason value emitted by the proxy.
FALLBACK_CONTEXT_TOO_LARGE = (
    "2026-08-02 13:57:06,974 - INFO - Fallback triggered for model=v1/chat/completions, "
    "from=local-qwen3, to=opencode-go-deepseek, reason=context_too_large"
)

FALLBACK_HTTP_400 = (
    "2026-08-02 14:02:13,126 - INFO - Fallback triggered for model=v1/chat/completions, "
    "from=local-qwen3, to=opencode-go-deepseek, reason=HTTP 400"
)

# --- Fallback triggered with session + attempt evidence (LP-0MVMBMSWR0036RES)

FALLBACK_SESSION = (
    "2026-10-23 09:12:44,517 - INFO - Fallback triggered for model=v1/chat/completions, "
    "from=local-qwen3, to=opencode-go-deepseek, reason=local_lease_active "
    "session=herdr-1792767061-1282111-17770 attempt=3"
)

# Budget-driven fallback: carries the budget snapshot the gate computed.
FALLBACK_PROVIDER_BUDGET_EXHAUSTED = (
    "2026-10-23 09:14:02,884 - INFO - Fallback triggered for model=v1/chat/completions, "
    "from=munitoai-free, to=opencode-go, reason=provider_budget_exhausted "
    "session=herdr-1792767061-1282111-17770 attempt=4 limit=60 remaining=0 waited=12.500"
)

# Legacy reason value (pre-LP-0MVMBM8YS003Y2JG): rotated logs still carry the
# pre-rename ``rate_limited`` spelling; the parser normalizes it to
# ``provider_budget_exhausted`` (same pattern as ``warm_cache_bypass``).
FALLBACK_LEGACY_BUDGET_EXHAUSTED = (
    "2026-10-23 09:14:02,884 - INFO - Fallback triggered for model=v1/chat/completions, "
    "from=munitoai-free, to=opencode-go, reason=rate_limited "
    "session=herdr-1792767061-1282111-17770 attempt=4 limit=60 remaining=0 waited=12.500"
)

# A *different* session's fallback, used to prove no session inherits another
# session's reason (LP-0MVMBMSWR0036RES): session B moves to remote right after
# session A spilled, but B has no fallback line of its own.
FALLBACK_OTHER_SESSION = (
    "2026-10-23 09:16:00,000 - INFO - Fallback triggered for model=v1/chat/completions, "
    "from=munitoai-free, to=opencode-go, reason=provider_budget_exhausted "
    "session=other-session-0001 attempt=1 limit=60 remaining=0 waited=0.000"
)

# --- routing_skip_local (session + reason, arrow before the explanation) ----

# Legacy routing_skip line (pre-LP-0MSF8XDG7000PERM): ``warm_cache_bypass``
# is normalized to ``context_too_large`` by the parser.
ROUTING_SKIP_WARM = (
    "2026-08-02 14:02:20,157 - INFO - routing_skip_local provider=local-qwen3 model=Qwen3 "
    "estimated_tokens=40000 cold_threshold=39594 warm_threshold=39594 new_tokens=323 "
    "cached_ratio=0.99 reason=warm_cache_bypass → skipping local, routing to next remote "
    "provider session=019fc27d-3a46-7e5c-871e-57ab32f875f3"
)

# Current reason value emitted by the proxy.
ROUTING_SKIP_CONTEXT_TOO_LARGE = (
    "2026-08-02 14:02:20,157 - INFO - routing_skip_local provider=local-qwen3 model=Qwen3 "
    "estimated_tokens=40000 cold_threshold=39594 warm_threshold=39594 new_tokens=323 "
    "cached_ratio=0.99 reason=context_too_large → skipping local, routing to next remote "
    "provider session=019fc27d-3a46-7e5c-871e-57ab32f875f3"
)

ROUTING_SKIP_LARGE_CONTEXT = (
    "2026-08-02 14:30:00,000 - INFO - routing_skip_local provider=local-qwen3 model=Qwen3 "
    "estimated_tokens=150000 cold_threshold=39594 warm_threshold=39594 new_tokens=500 "
    "cached_ratio=0.00 reason=large_context_bypass → skipping local, routing to next remote "
    "provider session=aaaaaaaa-1111-2222-3333-444444444444"
)

# Chain-hold cycle variants (LP-0MU5AIAAY003KVM0 / LP-0MUIEO6IP0030CT3): the
# proxy stamps ``chain_hold_cycle=<N>`` on ``routing_skip_local`` lines; cycle
# 0 is the first (pre-hold) cycle and every hold-restart increments it. A held
# request therefore re-emits its skip once per cycle (up to
# ``chain_hold_max_cycles``) and must be distinguishable from genuine new
# client demand downstream.
ROUTING_SKIP_CHAIN_HOLD_CYCLE_0 = (
    "2026-08-02 14:02:20,157 - INFO - routing_skip_local provider=local-qwen3 model=Qwen3 "
    "estimated_tokens=40000 cold_threshold=39594 warm_threshold=39594 new_tokens=323 "
    "cached_ratio=0.99 reason=context_too_large → skipping local, routing to next remote "
    "provider session=019fc27d-3a46-7e5c-871e-57ab32f875f3 chain_hold_cycle=0"
)

ROUTING_SKIP_CHAIN_HOLD_CYCLE_2 = (
    "2026-08-02 14:02:20,157 - INFO - routing_skip_local provider=local-qwen3 model=Qwen3 "
    "estimated_tokens=40000 cold_threshold=39594 warm_threshold=39594 new_tokens=323 "
    "cached_ratio=0.99 reason=context_too_large → skipping local, routing to next remote "
    "provider session=019fc27d-3a46-7e5c-871e-57ab32f875f3 chain_hold_cycle=2"
)

# --- routing_skip_provider_context (per-provider context ceiling) -----------
# (LP-0MVMBM1Y3001TPRT) Verbatim from /var/log/llama-proxy (2026-10-21 window):
# the estimated prompt exceeds the entry's ``max_context_tokens``, so that
# provider is skipped for this request only (no cooldown, no failure-domain
# exclusion). Shared verbatim with LP-0MVK1Q99B0035OOE's parser pin.
ROUTING_SKIP_PROVIDER_CONTEXT = (
    "2026-10-21 04:11:29,318 - INFO - routing_skip_provider_context provider=munitoai-free "
    "type=remote status=provider_context_exceeded estimated_tokens=153917 limit=150000 "
    "reason=provider_context_exceeded session=herdr-1792524101-1636143-211"
)

# A second provider/limit pair, so provider and ceiling breakdowns have more
# than one row.
ROUTING_SKIP_PROVIDER_CONTEXT_SECOND = (
    "2026-10-21 04:12:05,004 - INFO - routing_skip_provider_context provider=opencode-go "
    "type=remote status=provider_context_exceeded estimated_tokens=195787 limit=196608 "
    "reason=provider_context_exceeded session=herdr-1792524101-1636143-211"
)

# Older rotated logs may predate the ``limit`` field: the event must still
# parse (limit None) so historical windows stay analysable (AC8).
ROUTING_SKIP_PROVIDER_CONTEXT_NO_LIMIT = (
    "2026-10-21 04:13:11,900 - INFO - routing_skip_provider_context provider=munitoai-free "
    "type=remote status=provider_context_exceeded estimated_tokens=160001 "
    "reason=provider_context_exceeded session=herdr-1792524101-1636143-212"
)

# --- Per-turn correlation id (``turn=``, LP-0MVMBM467005BT4A) --------------
#
# Since LP-0MVMBM467005BT4A the proxy stamps an 8-hex ``turn=`` id on every
# structured line one client request emits. Two turns of ONE session are shown
# interleaved below: with ids the joins are exact, without them the analysis
# has to fall back to per-session FIFO / nearest-line heuristics.
TURN_SESSION = "019fc284-dcb8-74ca-9a64-9306b6f9d286"
TURN_A = "a1b2c3d4"
TURN_B = "9f8e7d6c"

# Turn A: skipped local (context too large), fell back, streamed remotely.
TURN_A_STARTED = (
    "2026-10-25 10:00:00,100 - INFO - Stream started: provider=opencode-go "
    "model=deepseek-v4-flash "
    f"session={TURN_SESSION} request=[{{'type': 'text', 'text': 'turn A'}}] "
    f"turn={TURN_A}"
)

TURN_A_FINISHED = (
    "2026-10-25 10:00:20,000 - INFO - Stream finished: reason=stop "
    "tokens=1000/200/1200 "
    f"session={TURN_SESSION} provider=opencode-go model=deepseek-v4-flash turn={TURN_A}"
)

TURN_A_SKIP = (
    "2026-10-25 10:00:00,000 - INFO - routing_skip_local provider=local-qwen3 model=Qwen3 "
    "estimated_tokens=40000 cold_threshold=39594 warm_threshold=39594 new_tokens=323 "
    "cached_ratio=0.99 reason=context_too_large → skipping local, routing to next remote "
    f"provider session={TURN_SESSION} chain_hold_cycle=0 turn={TURN_A}"
)

TURN_A_FALLBACK = (
    "2026-10-25 10:00:00,050 - INFO - Fallback triggered for model=v1/chat/completions, "
    "from=local-qwen3, to=opencode-go, reason=context_too_large "
    f"session={TURN_SESSION} attempt=1 turn={TURN_A}"
)

# Turn B of the SAME session, interleaved: it is a local dispatch that was
# refused by another session's lease, then fell back with a *different* reason.
TURN_B_STARTED = (
    "2026-10-25 10:00:05,000 - INFO - Stream started: provider=opencode-go "
    "model=deepseek-v4-flash "
    f"session={TURN_SESSION} request=[{{'type': 'text', 'text': 'turn B'}}] "
    f"turn={TURN_B}"
)

TURN_B_FINISHED = (
    "2026-10-25 10:00:35,000 - INFO - Stream finished: reason=stop "
    "tokens=800/100/900 "
    f"session={TURN_SESSION} provider=opencode-go model=deepseek-v4-flash turn={TURN_B}"
)

TURN_B_FALLBACK = (
    "2026-10-25 10:00:04,900 - INFO - Fallback triggered for model=v1/chat/completions, "
    "from=local-qwen3, to=opencode-go, reason=local_lease_active "
    f"session={TURN_SESSION} attempt=2 turn={TURN_B}"
)

# Local TTFT lines for the two turns: A is cold (55.6 s), B is warm (1.1 s).
# FIFO pairing alone would mis-assign them when the turns interleave; the ids
# make the join exact.
TURN_A_DISPATCH = (
    "2026-10-25 10:00:00,090 - INFO - dispatch_first_byte_ms=55656.5 "
    "dispatch_to_first_byte_ms=55655.9 cache_state=cold cached_ratio=0.000 "
    f"queue_wait_ms=0.6 session={TURN_SESSION} model=Qwen3 turn={TURN_A}"
)

TURN_B_DISPATCH = (
    "2026-10-25 10:00:04,990 - INFO - dispatch_first_byte_ms=1100.5 "
    "dispatch_to_first_byte_ms=1100.1 cache_state=warm cached_ratio=0.980 "
    f"queue_wait_ms=0.4 session={TURN_SESSION} model=Qwen3 turn={TURN_B}"
)

# --- Late own fallback line (pre-flight stream buffering) ------------------
#
# (LP-0MW8U39FH005GWHY) Observed proxy order, verbatim from
# ``/var/log/llama-proxy`` (2026-11-05 window, session
# ``herdr-1793807190-901488-29506``, turn ``f954ca2a``): the remote entry has a
# next provider in the chain, so ``_preflight_streaming_response()`` consumes the
# remote stream (``Stream started`` -> ``Stream finished``) **before**
# ``_handle_streaming_success()`` logs the ``Fallback triggered`` line. The
# fallback line therefore carries the same ``turn=`` as the remote stream but is
# timestamped ~2 ms **after** its finish, which the old ``e.ts <=
# first_remote_ts`` filter discarded (session read as ``unattributed``).
LATE_FALLBACK_SESSION = "herdr-1793807190-901488-29506"
LATE_FALLBACK_TURN = "f954ca2a"

LATE_FALLBACK_REMOTE_POST = (
    "2026-11-05 15:50:09,873 - INFO - [remote] POST "
    "http://192.168.0.199:8000/v1/chat/completions -> https://opencode.ai/zen/go "
    'body={"model": "plan", "messages": []} '
    f"session={{'x-client-request-id': '{LATE_FALLBACK_SESSION}'}} slot=none "
    f"turn={LATE_FALLBACK_TURN}"
)

LATE_FALLBACK_STARTED = (
    "2026-11-05 15:50:10,341 - INFO - Stream started: provider=opencode-go "
    "model=deepseek-v4-flash "
    f"session={LATE_FALLBACK_SESSION} "
    "request=[{'type': 'text', 'text': 'late fallback'}] "
    f"turn={LATE_FALLBACK_TURN}"
)

LATE_FALLBACK_FINISHED = (
    "2026-11-05 15:50:11,241 - INFO - Stream finished: reason=stop "
    "tokens=1000/200/1200 "
    f"session={LATE_FALLBACK_SESSION} provider=opencode-go "
    f"model=deepseek-v4-flash turn={LATE_FALLBACK_TURN}"
)

LATE_FALLBACK_TRIGGERED = (
    "2026-11-05 15:50:11,243 - INFO - Fallback triggered for "
    "model=v1/chat/completions, from=local-qwen3, to=opencode-go, "
    "reason=local_concurrency_limit "
    f"session={LATE_FALLBACK_SESSION} attempt=1 turn={LATE_FALLBACK_TURN}"
)

# Same-session ``local_dispatch_denied`` belonging to turn B only: the denial
# must never be attributed to turn A.
TURN_B_DENIED = (
    "2026-10-25 10:00:04,800 - INFO - local_dispatch_denied "
    f"session={TURN_SESSION} owner=019fc27d active=4 cold_start=False turn={TURN_B}"
)

# --- local_dispatch_denied --------------------------------------------------

DISPATCH_DENIED = (
    "2026-08-02 14:03:06,616 - INFO - local_dispatch_denied session=019fc245 "
    "owner=019fc27d active=4"
)

# --- Contention-queue events (LP-0MSORQVK50012Q4D F4 AC3) -------------------

CONTENTION_DISPATCH = (
    "2026-08-02 14:10:00,000 - INFO - contention_queue_dispatch provider=local-qwen3 "
    "session=019fc245-aaaa-7e5c-871e-57ab32f875f3 queued_duration=1.25s policy=queue depth=0"
)

CONTENTION_FALLBACK_AFTER_QUEUE = (
    "2026-08-02 14:11:00,000 - INFO - contention_queue_fallback_after_queue "
    "provider=local-qwen3 session=019fc245-bbbb-7e5c-871e-57ab32f875f3 "
    "queued_duration=60.00s"
)

# --- Prefill-ETA admission guard (LP-0MVGDUV5E005UWBQ) ---------------------

LOCAL_ADMISSION_GUARD_REJECT = (
    "2026-08-02 14:12:00,000 - INFO - local_admission_guard decision=reject "
    "reason=eta_exceeds_budget enforced=true eta_prefill_s=468.0 budget_s=120.0 "
    "priority=low policy=reject model=Qwen3 samples=12 provider=local-qwen3 "
    "session=019fc245-cccc-7e5c-871e-57ab32f875f3"
)

LOCAL_ADMISSION_GUARD_ADMIT = (
    "2026-08-02 14:13:00,000 - INFO - local_admission_guard decision=admit "
    "reason=within_budget enforced=true eta_prefill_s=91.8 budget_s=120.0 "
    "priority=low policy=reject model=Qwen3 samples=12 provider=local-qwen3 "
    "session=019fc245-dddd-7e5c-871e-57ab32f875f3"
)

# --- Idle-aware local admission (LP-0MVGD9Z8Z0055Y5J) ---------------------

ROUTING_IDLE_ADMIT = (
    "2026-08-02 14:15:00,000 - INFO - routing_idle_admit provider=local-qwen3 "
    "model=Qwen3 reason=economic_bypass_idle idle_seconds=412.3 "
    "threshold_seconds=60.0 estimated_tokens=64000 new_tokens=61000 "
    "cached_ratio=0.05 cache_state=cold "
    "session=019fc245-ffff-7e5c-871e-57ab32f875f3"
)

LOCAL_ADMISSION_GUARD_OBSERVE = (
    "2026-08-02 14:14:00,000 - INFO - local_admission_guard decision=reject "
    "reason=eta_exceeds_budget enforced=false eta_prefill_s=468.0 budget_s=120.0 "
    "priority=low policy=observe model=Qwen3 samples=12 provider=local-qwen3 "
    "session=019fc245-eeee-7e5c-871e-57ab32f875f3"
)

# --- Residency-aware admission measurement provenance ----------------------
#
# LP-0MVRZXPH70025ZNR (parent) / LP-0MVT2PF1C008LAPB (these fixtures). The
# deployed llama.cpp b8782 build reports no per-slot ``context_tokens``, so the
# pre-change ``routing_resident_prefix`` line only ever carried
# ``reuse_ratio=none`` (3607 decisions, 0 measured, in the 2026-10-27 window).
# The fix adds an additive ``measurement=`` field next to ``reuse_ratio``: a
# closed vocabulary of ``measured`` / ``unavailable:<reason>`` values, so an
# unmeasurable decision is self-describing instead of a bare ``none``.
#
# Both grammars are pinned here: the new-format lines below carry
# ``measurement=``, the ``_LEGACY`` lines reproduce the pre-change shape (no
# ``measurement=`` field) so backward compatibility is testable.

# New grammar, measured: a ``measured_last_dispatch`` rung reading the last
# measured dispatch's ``total`` (30,000) against a 49,103-token request.
ROUTING_RESIDENT_PREFIX_MEASURED = (
    "2026-08-02 14:00:30,000 - INFO - routing_resident_prefix "
    "provider=local model=Qwen3 decision=admit n_past_actual=30000 "
    "estimated_tokens=49103 reuse_ratio=0.6110 measurement=measured "
    "slot_owner_session=019fc245-aaaa-7e5c-871e-57ab32f875f3 "
    "residency_source=measured_last_dispatch min_ratio=0.50 tenants=2 "
    "occupants=1 session=019fc245-aaaa-7e5c-871e-57ab32f875f3"
)

# New grammar, unmeasured: the session owns a slot but nothing was ever
# measured for the ``(model, session)`` pair.
ROUTING_RESIDENT_PREFIX_UNMEASURED_NO_PRIOR = (
    "2026-08-02 14:01:00,000 - INFO - routing_resident_prefix "
    "provider=local model=Qwen3 decision=admit n_past_actual=none "
    "estimated_tokens=49103 reuse_ratio=none "
    "measurement=unavailable:no_prior_measurement "
    "slot_owner_session=019fc245-bbbb-7e5c-871e-57ab32f875f3 "
    "residency_source=session_slot min_ratio=0.50 tenants=2 occupants=1 "
    "session=019fc245-bbbb-7e5c-871e-57ab32f875f3"
)

# New grammar, unmeasured: the session holds no slot, so there is nothing to
# measure (never a fabricated 0).
ROUTING_RESIDENT_PREFIX_UNMEASURED_NO_SLOT = (
    "2026-08-02 14:02:00,000 - INFO - routing_resident_prefix "
    "provider=local model=Qwen3 decision=resident_prefix_insufficient "
    "n_past_actual=none estimated_tokens=49103 reuse_ratio=none "
    "measurement=unavailable:no_slot "
    "slot_owner_session=019fc245-cccc-7e5c-871e-57ab32f875f3 "
    "residency_source=non_resident min_ratio=0.50 tenants=2 occupants=2 "
    "session=019fc245-cccc-7e5c-871e-57ab32f875f3"
)

# New grammar, unmeasured: no fresh ``/slots`` snapshot informed the
# decision (the residency view is absent or stale), so the pool state is
# genuinely unknown — never a fabricated ratio (LP-0MVT2Q1SD009JLKD).
ROUTING_RESIDENT_PREFIX_UNMEASURED_STALE_VIEW = (
    "2026-08-02 14:02:30,000 - INFO - routing_resident_prefix "
    "provider=local model=Qwen3 decision=resident_prefix_insufficient "
    "n_past_actual=none estimated_tokens=49103 reuse_ratio=none "
    "measurement=unavailable:stale_view "
    "slot_owner_session=019fc245-cccc-7e5c-871e-57ab32f875f3 "
    "residency_source=unknown min_ratio=0.50 tenants=2 occupants=2 "
    "session=019fc245-cccc-7e5c-871e-57ab32f875f3"
)

# New grammar, unmeasured: measurement capture is switched off
# (``local_measured_cache_abort_enabled: false``), the documented rollback.
ROUTING_RESIDENT_PREFIX_UNMEASURED_CAPTURE_DISABLED = (
    "2026-08-02 14:03:00,000 - INFO - routing_resident_prefix "
    "provider=local model=Qwen3 decision=resident_prefix_insufficient "
    "n_past_actual=none estimated_tokens=49103 reuse_ratio=none "
    "measurement=unavailable:capture_disabled "
    "slot_owner_session=019fc245-dddd-7e5c-871e-57ab32f875f3 "
    "residency_source=unknown min_ratio=0.50 tenants=2 occupants=2 "
    "session=019fc245-dddd-7e5c-871e-57ab32f875f3"
)

# Pre-change grammar (no ``measurement=`` field), measured from the live
# ``/slots`` snapshot — the shape old log files contain.
ROUTING_RESIDENT_PREFIX_LEGACY = (
    "2026-08-02 14:04:00,000 - INFO - routing_resident_prefix "
    "provider=local model=Qwen3 decision=admit n_past_actual=49103 "
    "estimated_tokens=49103 reuse_ratio=1.0000 "
    "slot_owner_session=019fc245-eeee-7e5c-871e-57ab32f875f3 "
    "residency_source=measured min_ratio=0.50 tenants=2 occupants=1 "
    "session=019fc245-eeee-7e5c-871e-57ab32f875f3"
)

# Pre-change grammar (no ``measurement=`` field), unmeasured — the 3607/0
# production shape this parent item exists to fix.
ROUTING_RESIDENT_PREFIX_LEGACY_UNMEASURED = (
    "2026-08-02 14:05:00,000 - INFO - routing_resident_prefix "
    "provider=local model=Qwen3 decision=resident_prefix_insufficient "
    "n_past_actual=none estimated_tokens=49103 reuse_ratio=none "
    "slot_owner_session=019fc245-ffff-7e5c-871e-57ab32f875f3 "
    "residency_source=non_resident min_ratio=0.50 tenants=2 occupants=2 "
    "session=019fc245-ffff-7e5c-871e-57ab32f875f3"
)

# Pre-change grammar, tenancy refusal (its own decision value).
ROUTING_RESIDENT_PREFIX_LEGACY_TENANT = (
    "2026-08-02 14:06:00,000 - INFO - routing_resident_prefix "
    "provider=local model=Qwen3 decision=tenant_limit n_past_actual=none "
    "estimated_tokens=49103 reuse_ratio=none "
    "slot_owner_session=019fc245-ffff-7e5c-871e-57ab32f875f3 "
    "residency_source=non_resident min_ratio=0.50 tenants=2 occupants=2 "
    "session=019fc245-1111-7e5c-871e-57ab32f875f3"
)

# --- Error events (real lines from /var/log/llama-proxy, Aug 3 window) ------

# Stream finished with reason=error (client-visible synthetic error; carries
# session, provider, model, and the config entry name).
STREAM_FINISHED_ERROR = (
    "2026-08-03 10:13:14,159 - INFO - Stream finished: reason=error "
    "session=019fc52e-05a0-78d5-b59d-bcb91055b787 provider=opencode "
    "model=deepseek-v4-flash-free entry=opencode-deepseek-free "
    "request=[{'type': 'text', 'text': 'The conversation history before this point was compac..."
)

# Stream error (proxy-side stream exception; WARNING level).
STREAM_ERROR_LINE = (
    "2026-08-03 12:47:13,378 - WARNING - Stream error: "
    "session=019fc754-d847-75af-86ea-991480e799d0 provider=local model=Qwen3 error=NameError"
)

# slot_save failure (local llama-server slot persistence ReadTimeout).
SLOT_SAVE_FAILED = (
    "2026-08-03 13:39:43,255 - WARNING - slot_save failed slot=2 error=ReadTimeout/ReadTimeout"
)

# backend_retry (upstream connect/read timeout during retry backoff).
BACKEND_RETRY_TIMEOUT = (
    "2026-08-03 12:37:15,723 - WARNING - backend_retry path=v1/chat/completions stream=True "
    "attempt=1/8 delay=0.216s signal=connect_failures error=ConnectTimeout"
)

# Upstream HTTP 429 (FreeUsageLimitError).
UPSTREAM_429 = (
    "2026-08-03 13:58:04,053 - WARNING - [remote] upstream error status=429 "
    "url=https://opencode.ai/zen/v1/chat/completions "
    "body={\"type\":\"error\",\"error\":{\"type\":\"FreeUsageLimitError\","
    "\"message\":\"Rate limit exceeded. Please try again later.\"},\"metadata\":{}}"
)

# Upstream HTTP 429 (GoUsageLimitError, account-level quota). The proxy takes
# the usage-limit reset quarantine path (_usage_limit_reset_seconds ->
# _usage_reset_at, LP-0MSLJPOCC0001ROJ) rather than the 3-hour per-model
# cooldown (LP-0MRGU0I91006ODFD). The parser extracts only error.type; the
# message reset duration / metadata.limitName are not parsed today.
UPSTREAM_429_GO_USAGE_LIMIT = (
    "2026-09-26 12:00:00,000 - WARNING - [remote] upstream error status=429 "
    "url=https://opencode.ai/zen/v1/chat/completions "
    "body={\"type\":\"error\",\"error\":{\"type\":\"GoUsageLimitError\","
    "\"message\":\"Monthly usage limit reached. Resets in 29 days.\"},"
    "\"metadata\":{\"limitName\":\"monthly\"}}"
)

# --- Lines the parser must ignore -------------------------------------------

# Operating-mode scheduler lines (LP-0MSM5K4TX004MICX): the applied-mode
# lines are parsed into a mode timeline (LP-0MSPZUD4G007IYGH); the
# ``enabled with N entries`` announcement carries no applied mode and is
# ignored.
MODE_SWITCH_CHEAP = (
    "2026-08-15 01:00:08,679 - INFO - Mode scheduler: applied scheduled mode cheap"
)
MODE_SWITCH_FAST = (
    "2026-08-15 10:00:18,041 - INFO - Mode scheduler: applied scheduled mode fast"
)
MODE_SCHEDULER_ENABLED_IGNORED = (
    "2026-08-15 10:00:26,165 - INFO - Mode scheduler: enabled with 2 entries: "
    "[('01:00', 'cheap'), ('10:00', 'fast')]"
)

# Manual mode switch (LP-0MT1EE315007AKXG): ``POST /admin/set-mode`` persists
# the new mode and restarts the proxy; grandfathering init then reports the
# ACTUALLY active mode as ``Grandfathering: enabled; other-mode config
# <file> (current=<mode>)`` (real lines from /var/log/llama-proxy at a
# 18:20 manual switch to cheap). The ``enabled with 2 entries`` announcement
# fires on BOTH scheduled and manual transitions, so it is NOT the signal;
# the ``(current=<mode>)`` field on the grandfathering line is. The
# ``restart_services: router-mode restart complete (N slots)`` line is
# corroborating evidence (never parsed on its own).
MANUAL_MODE_SWITCH_CHEAP = (
    "2026-08-19 18:20:16,661 - INFO - Mode scheduler: enabled with 2 entries: "
    "[('01:00', 'cheap'), ('10:00', 'fast')]"
)
MANUAL_MODE_SWITCH_GRANDFATHERING_CHEAP = (
    "2026-08-19 18:20:16,684 - INFO - Grandfathering: enabled; other-mode config "
    "config-fast.yaml (current=cheap)"
)
MANUAL_MODE_SWITCH_RESTART = (
    "2026-08-19 18:20:23,374 - INFO - restart_services: router-mode restart complete (2 slots)"
)

# status_request lines expose the running mode's total_slots and contention
# policy (real lines from /var/log/llama-proxy): used as corroborating
# evidence in the mode-bucketing regression fixture (never parsed).
STATUS_REQUEST_CHEAP = (
    "2026-08-15 07:00:19,968 - INFO - status_request active_query=true available_slots=0 "
    "client_ip=192.168.0.199 client_ip_source=direct client_port=57414 "
    "contention_queue_depth=1 contention_queue_policy=queue "
    "current_model=Qwen3 latency_ms=3024 "
    "llama_server_running=true local_active_query=true "
    "local_owner_lease_remaining_seconds=304.8219530270435 "
    "local_owner_session_id=01a003ed-2bce-7dc2-bf15-21fcba2411c9 "
    "model_switch_in_progress=false total_slots=2"
)
STATUS_REQUEST_FAST = (
    "2026-08-15 10:05:00,000 - INFO - status_request active_query=true available_slots=2 "
    "client_ip=192.168.0.191 client_ip_source=direct client_port=54852 "
    "contention_queue_depth=0 contention_queue_policy=fallback "
    "current_model=Qwen3 latency_ms=3025 "
    "llama_server_running=true local_active_query=true "
    "local_owner_lease_remaining_seconds=298.6892733310815 "
    "local_owner_session_id=01a003ed-2bce-7dc2-bf15-21fcba2411c9 "
    "model_switch_in_progress=false total_slots=3"
)

ROUTING_CHECK_IGNORED = (
    "2026-08-02 13:57:33,529 - INFO - routing_check provider=local-qwen3 model=Qwen3 "
    "estimated_tokens=12217 cold_threshold=39594 warm_threshold=39594 new_tokens=12217 "
    "cached_ratio=0.00 messages=2 session=019fc28d-051b-75fd-9f88-1c336f6779e0"
)

SESSION_HEADER_IGNORED = (
    "2026-08-02 13:57:33,529 - INFO - Session header resolved: source=session_id "
    "session=019fc28d..."
)

LEASE_RENEWED_IGNORED = "2026-08-02 13:59:04,901 - INFO - lease_renewed session=019fc27d timeout=60s"

REQUEST_ROUTING_IGNORED = "2026-08-02 13:57:06,974 - INFO - Request routing: model=plan → local-qwen3"

WARNING_LINE_IGNORED = (
    "2026-08-02 14:02:11,371 - WARNING - Response truncated: finish_reason=length "
    "session=019fc27d-3a46-7e5c-871e-57ab32f875f3 model=Qwen3"
)

MALFORMED_LINE = "garbage without a timestamp prefix"

# Error-like lines that are NOT errors and must be ignored.
SLOT_SAVE_SUCCESS = (
    "2026-08-03 11:14:46,530 - INFO - slot_save success session=ad21516e slot=0"
)
STREAM_FINISHED_STOP = (
    "2026-08-03 11:14:46,531 - INFO - Stream finished: reason=stop "
    "session=019fc52e-05a0-78d5-b59d-bcb91055b787 provider=opencode "
    "model=deepseek-v4-flash-free entry=opencode-deepseek-free request=[]"
)

# --- llama-server eval-timing lines (real lines from /var/log/llama-proxy) ---
#
# Router-mode parent/child log: child lines carry a ``[<port>]`` prefix and
# the Qwen child port changes on every restart (discovered from the
# ``name=Qwen on port <port>`` spawn line). Eval timing lines carry no
# timestamp.
#
# The live name is ``Qwen``; ``QWEN3_SPAWN_LINE`` is kept as the historical
# fixture proving old ``name=Qwen3`` logs are still attributed after the rename
# (LP-0MXFC2AGX003PAQV).

QWEN_PORT = 32999
QWEN3_PORT = 32999

QWEN_SPAWN_LINE = (
    "srv          load: spawning server instance with name=Qwen on port 32999"
)

QWEN3_SPAWN_LINE = (
    "srv          load: spawning server instance with name=Qwen3 on port 32999"
)

PROMPT_EVAL_REAL = (
    "[32999] prompt eval time =   29504.01 ms / 11449 tokens "
    "(    2.58 ms per token,   388.05 tokens per second)"
)

DECODE_EVAL_REAL = (
    "[32999]        eval time =    3776.71 ms /   153 tokens "
    "(   24.68 ms per token,    40.51 tokens per second)"
)

PROMPT_EVAL_REAL2 = (
    "[32999] prompt eval time =     190.91 ms /    19 tokens "
    "(   10.05 ms per token,    99.53 tokens per second)"
)

DECODE_EVAL_REAL2 = (
    "[32999]        eval time =    1868.57 ms /    77 tokens "
    "(   24.27 ms per token,    41.21 tokens per second)"
)

# No port prefix (non-router / standalone llama-server output).
PROMPT_EVAL_NO_PORT = (
    "prompt eval time =     190.91 ms /    19 tokens "
    "(   10.05 ms per token,    99.53 tokens per second)"
)

# ``total time`` lines carry no tok/s and must be ignored.
TOTAL_TIME_LINE = (
    "[32999]       total time =   33280.72 ms / 11602 tokens"
)

# Non-eval llama-server lines the parser must ignore.
SLOT_PRINT_TIMING_IGNORED = "[32999] slot print_timing: id  3 | task 2 | "
SLOT_RELEASE_IGNORED = (
    "[32999] slot      release: id  3 | task 2 | stop processing: "
    "n_tokens = 11601, truncated = 0"
)
SRV_LOAD_IGNORED = "srv          load: spawning server instance with name=mxbai-embed on port 51973"
MALFORMED_EVAL_LINE = "[32999] eval time = not-a-number ms / many tokens"

# --- New ``slot print_timing`` timing shape ---------------------------------
#
# The current llama-server build interposes
# ``<sec>.<msec>.<usec> I slot print_timing: id N | task N |`` between the
# ``[<port>]`` prefix and the eval-timing body (real lines from
# /var/log/llama-proxy/llama-server.log). The interposed prefix contains no
# ``=``; the timing body still ends the line. Reproduced **verbatim** — do not
# "tidy" the column alignment, it is the evidence that EVAL_LINE_RE anchors
# the body at line start and therefore parses nothing (LP-0MXHNBRC2005GBOV,
# parent LP-0MXHMJTE0007GZS7).

SLOT_PRINT_TIMING_PORT = 44367

SLOT_PRINT_TIMING_PROMPT_EVAL = (
    "[44367] 0.09.488.341 I slot print_timing: id  0 | task 0 | prompt eval time = "
    "    445.67 ms /    29 tokens (   15.37 ms per token,    65.07 tokens per second)"
)

SLOT_PRINT_TIMING_DECODE = (
    "[44367] 0.09.488.344 I slot print_timing: id  0 | task 0 |        eval time = "
    "    266.53 ms /      8 tokens (   38.08 ms per token,    26.26 tokens per second)"
)

# Both lines of one llama-server task, in the order llama-server writes them.
SLOT_PRINT_TIMING_LINES = (
    SLOT_PRINT_TIMING_PROMPT_EVAL,
    SLOT_PRINT_TIMING_DECODE,
)


def slot_print_timing_lines(port: int = SLOT_PRINT_TIMING_PORT) -> list[str]:
    """Return the new-shape lines with their ``[<port>]`` prefix rewritten.

    Only the attribution prefix changes; every other byte — including the
    interposed ``slot print_timing`` text and the column alignment — stays
    verbatim, so port filtering is exercised on the real production shape.
    """
    prefix = f"[{SLOT_PRINT_TIMING_PORT}]"
    return [f"[{port}]" + line[len(prefix) :] for line in SLOT_PRINT_TIMING_LINES]


def write_llama_log(
    directory: Path, lines: Sequence[str], name: str = "llama-server.log"
) -> Path:
    """Write ``lines`` (one log line each) to ``directory/<name>``; return it."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text("\n".join(lines) + "\n")
    return path

# --- Empty eval-timing diagnostic fixtures ---------------------------------
#
# The two ways an analysis window can contain no eval-timing samples: the log
# carries no eval lines at all (llama-server verbosity/build), or the chat-model
# child port cannot be discovered so its eval lines cannot be attributed
# (real observable case: only a non-Qwen child spawn line is present).

# Spawn line present, but the file holds no ``eval time`` lines whatsoever.
LLAMA_LOG_NO_EVAL_LINES = "\n".join(
    [
        QWEN3_SPAWN_LINE,
        SLOT_PRINT_TIMING_IGNORED,
        SLOT_RELEASE_IGNORED,
        "srv  log_server_r: done request: GET /slots 127.0.0.1 200",
    ]
)

# Eval lines present, but the Qwen3 port cannot be discovered (the only
# spawn line announces a different child instance), so nothing is attributed.
LLAMA_LOG_UNDISCOVERABLE_QWEN3_PORT = "\n".join(
    [
        SRV_LOAD_IGNORED,
        "[51973] prompt eval time =   29504.01 ms / 11449 tokens "
        "(    2.58 ms per token,   388.05 tokens per second)",
        "[51973]        eval time =    3776.71 ms /   153 tokens "
        "(   24.68 ms per token,    40.51 tokens per second)",
    ]
)

# A synthetic third log shape: timing-like text is present, so llama-server IS
# emitting eval timing, but no supported line shape parses it (square brackets
# and a ``ms/token`` suffix instead of the ``(... ms per token, ... tokens per
# second)`` body). This is the format-drift case of LP-0MXHNBUPY009OZBO: the
# no-samples diagnostic must name the drift and the offending line, never
# claim llama-server is running without eval-timing output.
LLAMA_LOG_DRIFTED_TIMING_SHAPE = "\n".join(
    [
        QWEN_SPAWN_LINE,
        "[32999] 0.09.488.341 I slot print_timing: id  0 | task 0 | prompt eval time = "
        "445.67 ms / 29 tokens [15.37 ms/token, 65.07 tok/s]",
        "[32999] 0.09.488.344 I slot print_timing: id  0 | task 0 |        eval time = "
        "266.53 ms / 8 tokens [38.08 ms/token, 26.26 tok/s]",
    ]
)


# --- Config fixture (proxy/config.yaml fragment, real values) ---------------

CONFIG_FRAGMENT = """\
# ---------------------------------------------------------------------------
# Model Configuration
# ---------------------------------------------------------------------------
default_model: code

server:
  # --- Routing thresholds -----------------------------------------------------
  llama_router_mode: true
  max_concurrent_queries: 16
  local_large_context_cold_cache_threshold: 60000
  local_large_context_warm_cache_threshold: 100000
  local_model_ctx_size: 262144
  local_dispatch_lease_timeout_seconds: 60
  session_single_flight_mode: queue
  session_slot_save_path: /home/rgardler/projects/llm/slot-cache
  # Server restart required to change this value (no hot reload).
  session_slot_pool_size: 6

  # -----------------------------------------------------------------------
  # Slot schedule (LP-0MRXZU90M007WNWT)
  # -----------------------------------------------------------------------
  slot_schedule:
    enabled: true
    drain_minutes: 3
    entries:
      - time: "23:59"
        slots: 8
      - time: "10:00"
        slots: 6

  session_slot_timeout_seconds: 3.0
  session_slot_max_prompt_tokens: 12288
  session_slot_timeout_per_token_seconds: 0.001
  session_slot_max_timeout_seconds: 60
"""

# ---------------------------------------------------------------------------
# Per-mode config profiles (mirror the real deployment, LP-0MSMZOAJW002UR2A):
# fast = 3 slots @ 131072 ctx; cheap = 2 slots @ 262144 ctx (per-period ctx
# pinned via slot_schedule ctx_size).
# ---------------------------------------------------------------------------

MODE_FAST_CONFIG = {
    "local_model_ctx_size": 131072,
    "session_slot_pool_size": 3,
    "slot_schedule": {
        "enabled": True,
        "entries": [("23:59", 3), ("10:00", 3)],
        "ctx_by_time": {"23:59": 131072, "10:00": 131072},
    },
}

MODE_CHEAP_CONFIG = {
    "local_model_ctx_size": 131072,
    "session_slot_pool_size": 2,
    "slot_schedule": {
        "enabled": True,
        "entries": [("23:59", 2), ("10:00", 2)],
        "ctx_by_time": {"23:59": 262144, "10:00": 262144},
    },
}


def mode_map_fixture() -> object:
    """Mode schedule map over the fixture profiles (imported lazily to avoid
    a hard dependency at module load)."""
    import bucketing

    return bucketing.ModeScheduleMap.from_profiles(
        {"fast": MODE_FAST_CONFIG, "cheap": MODE_CHEAP_CONFIG},
        analysis_mode="fast",
        default_slots=None,
    )


# --- Synthetic end-to-end fixture: two sessions across one rotated file boundary
# ---------------------------------------------------------------------------

# Session S1: local-only, starts 13:30 (before window start at 14:00), active in window.
S1 = "11111111-1111-1111-1111-111111111111"
# Session S2: local -> remote fallback, fully inside the window.
S2 = "22222222-2222-2222-2222-222222222222"

# --- Compaction events (LP-0MTHCTLAF00147IT) ------------------------------

COMPACTION_EVENT_FAST = (
    "2026-08-02 14:12:00,000 - INFO - compaction_event "
    "session=019fc2be-eb73-7830-a55e-c8bd5d21c927 "
    "priority=standard action=compact reason=context_window "
    "pre_tokens=55000 post_tokens=42000 turns_summarized=3 turns_dropped=1 "
    "summary_tokens=800 dry_run=false"
)

COMPACTION_EVENT_CHEAP = (
    "2026-08-02 14:12:30,000 - INFO - compaction_event "
    "session=019fc2be-eb73-7830-a55e-c8bd5d21c928 "
    "priority=low action=remote_with_guidance reason=context_window "
    "pre_tokens=60000 post_tokens=35000 turns_summarized=2 turns_dropped=0 "
    "summary_tokens=1200 dry_run=true"
)

COMPACTION_BACKSTOP = (
    "2026-08-02 14:13:00,000 - INFO - compaction_backstop "
    "action=dropped dropped_turns=1 dropped_messages=2 estimated_before=65000 estimated_after=48000"
)

COMPACTION_CHURN = (
    "2026-08-02 14:13:30,000 - INFO - compaction_churn "
    "session=019fc2be-eb73-7830-a55e-c8bd5d21c927 count=5 rate_per_hour=2.3 exceeds_target=true"
)

E2E_LINES = [
    # Rotated file content (13:29:00 - 14:00:00): S1 starts before the window.
    f"2026-08-02 13:30:00,000 - INFO - Stream started: provider=local model=Qwen3 session={S1} request=[{{'type': 'text', 'text': 'first'}}]",
    f"2026-08-02 13:30:05,000 - INFO - Stream finished: reason=stop tokens=1200/50/1250 session={S1} provider=local model=Qwen3 request=[{{'type': 'text', 'text': 'first'}}]",
    # Live file content (14:00:00+): S1 continues, S2 starts local then falls back.
    f"2026-08-02 14:00:10,000 - INFO - Stream started: provider=local model=Qwen3 session={S1} request=[{{'type': 'text', 'text': 'second'}}]",
    f"2026-08-02 14:00:12,000 - INFO - Stream finished: reason=stop tokens=1300/60/1360 session={S1} provider=local model=Qwen3 request=[{{'type': 'text', 'text': 'second'}}]",
    f"2026-08-02 14:01:00,000 - INFO - Stream started: provider=local model=Qwen3 session={S2} request=[{{'type': 'text', 'text': 'hello'}}]",
    f"2026-08-02 14:01:05,000 - INFO - Stream finished: reason=stop tokens=900/40/940 session={S2} provider=local model=Qwen3 request=[{{'type': 'text', 'text': 'hello'}}]",
    FALLBACK_CONCURRENCY.replace("13:58:04,301", "14:01:06,000"),
    f"2026-08-02 14:01:06,100 - INFO - routing_skip_local provider=local-qwen3 model=Qwen3 "
    f"estimated_tokens=5000 cold_threshold=39594 warm_threshold=39594 new_tokens=50 cached_ratio=0.50 "
    f"reason=local_concurrency_limit → skipping local, routing to next remote provider session={S2}",
    f"2026-08-02 14:01:06,200 - INFO - Stream started: provider=opencode-go model=deepseek-v4-flash session={S2} request=[{{'type': 'text', 'text': 'hello'}}]",
    f"2026-08-02 14:01:09,000 - INFO - Stream finished: reason=stop tokens=950/200/1150 session={S2} provider=opencode-go model=deepseek-v4-flash request=[{{'type': 'text', 'text': 'hello'}}]",
    f"2026-08-02 14:02:00,000 - INFO - local_dispatch_denied session=33333333-3333-3333-3333-333333333333 owner={S2} active=6",
]


# --- Restart markers and root-cause window (LP-0MUQO82LJ008F1FS) -------------
#
# A mode switch is a full proxy restart that kills in-flight local streams.
# These two markers bracket a restart (real log formats from /var/log/llama-proxy):
#   - ``Mode-switch restart spawned:`` (mode.py, immediately before the kill)
#   - ``restart_services: router-mode restart complete (N slots)`` (lifecycle.py)
from datetime import datetime, timedelta  # noqa: E402  (kept beside its fixtures below)

RESTART_SCRIPT = "/home/rgardler/projects/llm/proxy/scripts/start-proxy.sh --restart"


def _restart_spawned(ts: str) -> str:
    return f"{ts} - INFO - Mode-switch restart spawned: {RESTART_SCRIPT}"


def _restart_complete(ts: str, slots: int = 2) -> str:
    return f"{ts} - INFO - restart_services: router-mode restart complete ({slots} slots)"


RESTART_SPAWNED_LINE = _restart_spawned("2026-09-25 17:27:58,000")
RESTART_COMPLETE_LINE = _restart_complete("2026-09-25 17:28:05,000")
RESTART_SERVICES_OTHER_LINE = (
    "2026-09-25 17:27:58,100 - INFO - restart_services: restarting llama-server "
    "with 2 slots (reason=mode-switch)"
)

# --- Restart / mode-switch attribution markers (LP-0MVC0S6U5003SEDJ) --------
#
# LP-0MVAPNC2900145RH appended attribution markers to the restart and
# mode-switch log paths (exact formats from proxy/proxy/mode.py and
# proxy/proxy/server.py):
#   - spawned: "Mode-switch restart spawned: <script> --restart source=.. actor=.. mode=.. reason=.."
#     (markers present only when set_mode() captured attribution)
#   - scheduler: "Mode scheduler: applied scheduled mode <mode> source=scheduler actor=mode-scheduler"
#   - startup: "Proxy restart attribution: source=.. actor=.. reason=.."
#     (echoed by the restarted process just before the ``Starting LLama Proxy
#     Server`` marker; the CLI/env/default reason resolution happens in
#     start-proxy.sh --restart)
RESTART_SPAWNED_ATTRIBUTED = (
    "2026-10-18 05:00:00,000 - INFO - Mode-switch restart spawned: "
    f"{RESTART_SCRIPT} source=scheduler actor=mode-scheduler mode=cheap "
    "reason=scheduled mode change"
)
MODE_SWITCH_ATTRIBUTED = (
    "2026-10-18 05:00:00,010 - INFO - Mode scheduler: applied scheduled mode "
    "cheap source=scheduler actor=mode-scheduler"
)
RESTART_COMPLETE_ATTRIBUTED = (
    "2026-10-18 05:00:10,000 - INFO - restart_services: router-mode restart "
    "complete (2 slots) source=api actor=herdr reason=maintenance window"
)
STARTUP_ATTRIBUTION_LINE = (
    "2026-10-18 05:00:01,500 - INFO - Proxy restart attribution: source=api "
    "actor=herdr reason=manual (no reason provided)"
)

# Real window: 2026-09-25 05:00 -> 2026-09-26 05:00 (archive
# ~/proxy-usage-reports/2026-09-27/). ``stream_finish_error`` split =
# opencode-go stall_after_content 24, local/Qwen3 stream_exception 6,
# deepseek/deepseek-flash stream_exception 1. The error events below are the
# real ones from that archive's errors.csv; the restart markers are synthetic
# (the source logs have rotated out) but mirror the documented correlation:
# the 10:00 scheduled switch killed 3, a 14:10:19 restart killed 1, and a
# 17:27:58 restart killed 2 at 17:28:00.
WINDOW_2026_09_25_START = datetime(2026, 9, 25, 5, 0, 0)
WINDOW_2026_09_25_END = datetime(2026, 9, 26, 5, 0, 0)

_STALL_MESSAGE = "Upstream idle timeout after content delivered (120s no data)"
_STALL_ACTION = "Retry the request with full context, or route to a healthier provider"
_LOCAL_MESSAGE = "Local stream error (RemoteProtocolError); llama-server may be unhealthy"
_LOCAL_ACTION = "Check llama-server logs; the request may be retried"
_REMOTE_MESSAGE = "Proxy stream error (ReadError); upstream may be unhealthy"
_REMOTE_ACTION = "Check proxy/upstream logs; the next provider in the chain may be used"


def _stream_finish_error_line(
    ts: str,
    session: str,
    provider: str,
    model: str,
    error_type: str,
    message: str,
    action: str,
    entry: str | None = None,
) -> str:
    parts = [
        f"{ts} - INFO - Stream finished: reason=error",
        f"error_type={error_type}",
        f"error_message={message}",
        f"suggested_action={action}",
        f"session={session}",
        f"provider={provider}",
        f"model={model}",
    ]
    if entry:
        parts.append(f"entry={entry}")
    parts.append("request=[{'type': 'text', 'text': 'Run /skill:implement ...'}]")
    return " ".join(parts)


# The 24 opencode-go stall_after_content errors: (timestamp, session).
STALL_AFTER_CONTENT_EVENTS_2026_09_25 = [
    ("2026-09-25 05:05:10,376", "herdr-1790290312-625941-2722"),
    ("2026-09-25 10:21:03,000", "herdr-1790326920-2116641-18897"),
    ("2026-09-25 10:22:04,000", "herdr-1790296145-891526-21621"),
    ("2026-09-25 12:10:01,000", "herdr-1790288091-387518-21192"),
    ("2026-09-25 13:42:27,000", "herdr-1790335197-2669902-22136"),
    ("2026-09-25 14:47:23,000", "herdr-1790341558-2918819-31343"),
    ("2026-09-25 14:50:25,000", "herdr-1790340629-2874806-25757"),
    ("2026-09-25 15:45:54,000", "herdr-1790341789-2937318-13409"),
    ("2026-09-25 16:29:17,000", "herdr-1790341789-2937318-13409"),
    ("2026-09-25 17:23:45,000", "herdr-1790342944-2985357-510"),
    ("2026-09-25 17:31:50,000", "herdr-1790345194-3185084-30107"),
    ("2026-09-25 17:33:51,000", "herdr-1790351245-3373146-17771"),
    ("2026-09-25 17:39:54,000", "herdr-1790350921-3365705-20893"),
    ("2026-09-25 18:13:13,000", "herdr-1790342944-2985357-510"),
    ("2026-09-25 18:39:26,000", "herdr-1790357073-3901802-23458"),
    ("2026-09-25 19:13:44,000", "herdr-1790357814-3908773-29464"),
    ("2026-09-25 19:22:48,000", "herdr-1790357881-3948427-30122"),
    ("2026-09-25 20:01:05,000", "herdr-1790357881-3948427-30122"),
    ("2026-09-25 20:20:17,000", "herdr-1790357881-3948427-30122"),
    ("2026-09-26 00:58:41,000", "herdr-1790358777-3972773-3112"),
    ("2026-09-26 01:13:49,000", "herdr-1790358777-3972773-3112"),
    ("2026-09-26 01:15:50,000", "herdr-1790381248-340648-20627"),
    ("2026-09-26 01:43:04,000", "herdr-1790382998-3974226-9682"),
    ("2026-09-26 02:01:14,000", "herdr-1790380029-315542-29623"),
]

# The 6 local/Qwen3 stream_exception errors, each within seconds of a restart.
LOCAL_RESTART_KILL_EVENTS_2026_09_25 = [
    ("2026-09-25 10:00:36,989", "herdr-1790326461-2110867-20865"),
    ("2026-09-25 10:00:36,997", "herdr-1790324216-2083810-13994"),
    ("2026-09-25 10:00:37,001", "herdr-1790325268-2096257-939"),
    ("2026-09-25 14:10:19,141", "herdr-1790340629-2874806-25757"),
    ("2026-09-25 17:28:00,333", "herdr-1790353495-3459907-22589"),
    ("2026-09-25 17:28:00,333", "herdr-1790350921-3365705-20893"),
]

# The single remote (deepseek/deepseek-flash) stream_exception, no restart near.
REMOTE_STREAM_EXCEPTION_EVENT_2026_09_25 = (
    "2026-09-26 00:53:09,679",
    "herdr-1790358777-3972773-3112",
)

RESTART_MARKERS_2026_09_25 = [
    _restart_spawned("2026-09-25 10:00:35,500"),
    _restart_spawned("2026-09-25 14:10:18,500"),
    _restart_spawned("2026-09-25 17:27:58,000"),
    _restart_complete("2026-09-25 17:28:05,000"),
]


def window_2026_09_25_lines() -> list[str]:
    """Raw log lines reproducing the 2026-09-25 -> 2026-09-26 window's
    ``stream_finish_error`` population (31 events: 24 / 6 / 1) plus the
    restart markers they correlate with."""
    lines = list(RESTART_MARKERS_2026_09_25)
    for ts, session in STALL_AFTER_CONTENT_EVENTS_2026_09_25:
        lines.append(
            _stream_finish_error_line(
                ts, session, "opencode-go", "deepseek-v4.1-flash",
                "stall_after_content", _STALL_MESSAGE, _STALL_ACTION,
                entry="opencode-go-3",
            )
        )
    for ts, session in LOCAL_RESTART_KILL_EVENTS_2026_09_25:
        lines.append(
            _stream_finish_error_line(
                ts, session, "local", "Qwen3",
                "stream_exception", _LOCAL_MESSAGE, _LOCAL_ACTION,
            )
        )
    ts, session = REMOTE_STREAM_EXCEPTION_EVENT_2026_09_25
    lines.append(
        _stream_finish_error_line(
            ts, session, "deepseek", "deepseek-flash",
            "stream_exception", _REMOTE_MESSAGE, _REMOTE_ACTION,
            entry="deepseek-flash",
        )
    )
    return lines


# A lone local stream error with no restart / mode-switch marker anywhere near
# it: classification must degrade to ``other`` rather than fabricate a cause.
LOCAL_ERROR_NO_MARKER_2026_09_25 = _stream_finish_error_line(
    "2026-09-25 08:30:00,000", "herdr-1790300000-000000-00000",
    "local", "Qwen3", "stream_exception", _LOCAL_MESSAGE, _LOCAL_ACTION,
)


# --- Archived daily reports (backfill fixtures) -----------------------------
#
# ``performance_metrics.parse_archived_report()`` reads the values already
# rendered in archived ``report.md`` files (LP-0MW1BUB1Z004AK21). Two report
# eras exist under ``~/proxy-usage-reports/``:
#
# * **era A** — per-bucket columns named ``Day`` / ``Night``, and neither the
#   ``## Time to first token`` nor the ``## Local contention prediction vs
#   reality`` section (shape of ``2026-08-07/report.md``);
# * **era B** — the same columns renamed ``Standard`` / ``Low``, with both extra
#   sections present (shape of ``2026-10-31/report.md``); the
#   ``## Time to first token`` percentiles carry a per-cell unit (``358ms``,
#   ``4.4s``, ``43.7s``) rather than one unit declared by the section.
#
# Each fixture below is a trimmed but format-faithful excerpt of the real file:
# the header bullet block, then only the tables the backfill parser reads. The
# numbers are the values from those two archived reports, so the expected
# extraction for every asserted metric is unambiguous.

ARCHIVED_REPORT_ERA_A = """\
# Proxy Usage Analysis Report

- Generated: 2026-08-07 02:10:21
- Window: 2026-08-06 02:10:19 → 2026-08-07 02:10:19 (24.0h)
- Sessions in window: **569** | Requests: **20339** (local 3956 / remote 16383)
- Fallback events: **16216** (79.7% of requests) | dispatch denied: 637
- Unattributed stream events (no session UUID): 106
- Lines parsed: 56960 | lines skipped: 0

## Session summary

| Metric | Total | Day | Night |
|---|---|---|---|
| Sessions | 569 | 569 (100.0%) | 0 (0.0%) |
| Requests | 20339 | 20339 (100.0%) | 0 (0.0%) |
| Local requests | 3956 (19.5%) | 3956 (19.5%) | 0 (0.0%) |
| Remote requests | 16383 (80.5%) | 16383 (80.5%) | 0 (0.0%) |
| Fallback events | 16216 (79.7%) | 16216 (100.0%) | 0 (0.0%) |
| Dispatch denied | 637 | 637 (100.0%) | 0 (0.0%) |

## Fallback reasons

| Reason | Total | % of fallbacks | Day | Night |
|---|---|---|---|---|
| warm_cache_bypass | 12273 | 75.7% | 12273 (100.0%) | 0 (0.0%) |
| local_concurrency_limit | 3177 | 19.6% | 3177 (100.0%) | 0 (0.0%) |
| local_lease_active | 617 | 3.8% | 617 (100.0%) | 0 (0.0%) |
| stall_after_reasoning | 78 | 0.5% | 78 (100.0%) | 0 (0.0%) |

## Error analysis

| Error type | Count | Affected providers/models | Evidence excerpt |
|---|---|---|---|
| upstream HTTP error | 90 | - | `2026-08-06 16:55:06,297 - WARNING - [remote] upstream error status=429` |
| Stream finished: reason=error | 51 | opencode-go/deepseek-v4-flash, local/Qwen3 | `2026-08-06 22:23:59,908 - INFO - Stream finished: reason=error` |
| Stream error | 1 | local/Qwen3 | `2026-08-06 22:23:59,908 - WARNING - Stream error` |

- 142 error event(s) in window — see `errors.csv` / `errors.json`.

## Decode speed

| Model | Bucket | Samples | Median (tok/s) | p90 (tok/s) | p10 (tok/s) |
|---|---|---|---|---|---|
| Qwen3 | Total | 5484 | 25.8 | 39.6 | 8.6 |
| Qwen3 | Day | 5484 | 25.8 | 39.6 | 8.6 |

## Prompt eval speed

| Model | Bucket | Samples | Median (tok/s) | p90 (tok/s) | p10 (tok/s) |
|---|---|---|---|---|---|
| Qwen3 | Total | 5484 | 137.2 | 223.3 | 66.5 |
| Qwen3 | Day | 5484 | 137.2 | 223.3 | 66.5 |

## Local model utilization

Busy = at least one local slot actively generating (local streams paired per session, clipped to the window, overlapping streams merged).

| Metric | Total | Day | Night |
|---|---|---|---|
| Busy time | 7h 59m (33.3%) | 7h 59m (33.3%) | 0s |
| Idle time | 16h 00m (66.7%) | 16h 00m (66.7%) | 0s |
| Streams served | 3938 | - | - |
| Avg stream duration | 10.2s | - | - |
| Total compute (slot-time) | 11h 06m | - | - |
| Avg concurrency (while busy) | 1.39 | - | - |
| Peak concurrency | 4 | - | - |
"""

ARCHIVED_REPORT_ERA_B = """\
# Proxy Usage Analysis Report

- Generated: 2026-10-31 23:33:36
- Window: 2026-10-30 23:10:47 → 2026-10-31 23:10:47 (24.0h)
- Sessions in window: **492** | Requests: **30606** (local 533 / remote 30073)
- Fallback events: **14717** (48.1% of requests) | dispatch denied: 362
- Local-skip events: **14714** | hold-cycle re-emissions (excluded from demand): **1**
- Provider context-ceiling skips: **23** (per-provider skip counted, not a provider failure)
- Unattributed stream events (no session UUID): 0
- Lines parsed: 174614 | lines skipped: 0

## Summary by hour

| Hour | State | Busy | % | Requests started | Local attempts | Local served | Local dispatch | Lease denials | Fallbacks | Local-skip |
|---|---|---|---|---|---|---|---|---|---|---|
| 23:10-00:00 | serving+lease-blocked | 13m 53s | 28.2% | 1791 | 31 | 30 | 80 | 16 | 1013 | 692 |
| 00:00-01:00 | serving+lease-blocked | 14m 51s | 24.7% | 2248 | 46 | 45 | 71 | 4 | 1449 | 1109 |

## Session summary

| Metric | Total | Standard | Low |
|---|---|---|---|
| Sessions | 492 | 312 (63.4%) | 180 (36.6%) |
| Requests | 30606 | 22162 (72.4%) | 8444 (27.6%) |
| Local requests | 533 (1.7%) | 397 (1.8%) | 136 (1.6%) |
| Remote requests | 30073 (98.3%) | 21765 (98.2%) | 8308 (98.4%) |
| Fallback events | 14717 (48.1%) | 10532 (47.5%) | 4185 (49.6%) |
| Dispatch denied | 362 | 274 (75.7%) | 88 (24.3%) |

## Fallback reasons

| Reason | Total | % of fallbacks | Standard | Low |
|---|---|---|---|---|
| warm_cache_bypass | 9062 | 61.6% | 6421 (70.8%) | 2641 (29.2%) |
| local_concurrency_limit | 3311 | 22.5% | 2405 (72.6%) | 906 (27.4%) |
| local_lease_active | 1904 | 12.9% | 1341 (70.4%) | 563 (29.6%) |

## Error analysis

| Error type | Status | Count | Evidence excerpt |
|---|---|---|---|
| slot_save failed | - | 58 | `2026-10-30 23:34:16,846 - WARNING - slot_save failed slot=0 error=ReadTimeout/ReadTimeout` |
| Stream finished: reason=error | - | 25 | `2026-10-30 23:40:36,220 - INFO - Stream finished: reason=error tokens=missing` |
| upstream HTTP error | 429 | 8 | `2026-10-30 00:11:06,468 - WARNING - [remote] upstream error status=429` |

## Time to first token

Percentiles of time from dispatch to first token (ms), from local
``dispatch_first_byte_ms=`` and remote ``ttft_seconds=`` log lines.

| Bucket | Samples | p10 | Median | p90 |
|---|---|---|---|---|
| Total | 22636 | 1ms | 14ms | 670ms |
| Fast | 19885 | 1ms | 14ms | 629ms |
| Cheap | 2751 | 1ms | 15ms | 942ms |

## Decode speed

| Model | Bucket | Samples | Median (tok/s) | p90 (tok/s) | p10 (tok/s) |
|---|---|---|---|---|---|
| Qwen3 | Total | 1933 | 37.8 | 43.7 | 13.1 |
| Qwen3 | Fast | 1933 | 37.8 | 43.7 | 13.1 |

## Prompt eval speed

| Model | Bucket | Samples | Median (tok/s) | p90 (tok/s) | p10 (tok/s) |
|---|---|---|---|---|---|
| Qwen3 | Total | 1933 | 193.3 | 641.9 | 67.1 |
| Qwen3 | Fast | 1933 | 193.3 | 641.9 | 67.1 |

## Local model utilization

Busy = at least one local slot active **from dispatch to finish** (prefill + decode).

| Metric | Total | Standard | Low |
|---|---|---|---|
| Busy time — upper bound (dispatch → finish) | 4h 02m (16.8%) | 3h 10m (21.2%) | 51m 18s (9.5%) |
| Decode-only busy — lower bound (`Stream started` → finish) | 2h 21m (9.8%) | 1h 58m (13.1%) | 23m 05s (4.3%) |
| Idle time | 19h 57m (83.2%) | 11h 49m (78.8%) | 8h 08m (90.5%) |
| Streams served | 790 | - | - |
| Avg stream duration | 18.8s | - | - |
| Total compute (slot-time) | 4h 07m | - | - |
| Avg concurrency (while busy) | 1.02 | - | - |
| Peak concurrency | 2 | - | - |
| GPU busy — power-based (hardware) | 6h 45m (28.1%) | - | - |

## Local contention prediction vs reality

Measures whether the payload's `lease_state` / `prefill_eta_seconds` signals predict **real** local contention (LP-0MVGR2OXT0096OGK).

### M2 — local busy fraction vs denials

| Metric | This window | Baseline (pre-change) |
|---|---|---|
| Window | 2026-10-29 23:43:30 → 2026-10-30 23:43:30 (24.0h) | 2026-10-19 07:23 → 2026-10-20 07:23 (24h) |
| Dispatch denials | 307 | **2641** |
| Denials per hour | 12.8 | 110.0 |
| Local busy (dispatch → finish) | 16.8% | 29.3% |
| Worst hour | 2026-10-30 19:00:00 (55 denials at 29.5% busy) | 2026-10-20 04:00–05:00 (187 denials at 2.5% busy) |
"""


# The middle-era reports render the ``## Time to first token`` percentiles in
# mixed units — ``358ms``, ``4.4s``, ``43.7s`` — despite the section intro
# naming milliseconds. A unit-blind extractor turns the ``43.7s`` p90 into
# ``43.7`` ms, which then becomes an unreachable best-3 target for the
# lower-is-better metric (LP-0MW20RKLE006TG4M). This is a trimmed,
# format-faithful excerpt of ``~/proxy-usage-reports/2026-09-17_2/report.md``.
ARCHIVED_REPORT_ERA_SECONDS = """\
# Proxy Usage Analysis Report

- Generated: 2026-09-17 05:00:03
- Window: 2026-09-16 05:00:01 → 2026-09-17 05:00:01 (24.0h)
- Sessions in window: **118** | Requests: **5552** (local 2831 / remote 2721)
- Fallback events: **2527** (45.5% of requests) | dispatch denied: 516
- Unattributed stream events (no session UUID): 0
- Lines parsed: 19285 | lines skipped: 0

## Decode speed

| Model | Bucket | Samples | Median (tok/s) | p90 (tok/s) | p10 (tok/s) |
|---|---|---|---|---|---|
| Qwen3 | Total | 2667 | 29.4 | 38.3 | 18.4 |
| Qwen3 | Fast | 2667 | 29.4 | 38.3 | 18.4 |

## Prompt eval speed

| Model | Bucket | Samples | Median (tok/s) | p90 (tok/s) | p10 (tok/s) |
|---|---|---|---|---|---|
| Qwen3 | Total | 2667 | 69.8 | 172.8 | 36.5 |
| Qwen3 | Fast | 2667 | 69.8 | 172.8 | 36.5 |

## Time to first token

Percentiles of time from dispatch to first token (ms), from local
``dispatch_first_byte_ms=`` and remote ``ttft_seconds=`` log lines.

| Bucket | Samples | p10 | Median | p90 |
|---|---|---|---|---|
| Total | 3294 | 358ms | 4.4s | 43.7s |
"""


# The recent-era reports additionally render ``## Prefill vs decode``
# (LP-0MVJNDOUU0059MMO), and that makes the archive carry **two** first-token
# p90s over different populations:
#
# * ``## Time to first token`` ``| Total |`` is the **combined local + remote**
#   p90 — remote ``ttft_seconds=`` samples dominate its sample count and drag
#   the p90 down to sub-10 s;
# * ``## Prefill vs decode``'s ``Prefill (dispatch → first byte)`` ``p90 (s)``
#   column is the **local-only** p90, the same population as the scorecard
#   metric ``aggregation.ttft_p90_ms(..., include_remote=False)``
#   (LP-0MWBLZ8HP005F6KO).
#
# Seeding the combined figure would install an unreachable lower-is-better
# best-3 target (558-646 ms) for a metric whose actual is 30-60 s. This is a
# trimmed, format-faithful excerpt of ``~/proxy-usage-reports/2026-11-10/
# report.md`` (window 2026-11-09): the combined p90 renders ``9.0s`` while the
# local-only p90 renders ``33.5`` s in a column declared in seconds.
ARCHIVED_REPORT_ERA_PREFILL = """\
# Proxy Usage Analysis Report

- Generated: 2026-11-09 05:01:22
- Window: 2026-11-08 05:00:01 → 2026-11-09 05:00:01 (24.0h)
- Sessions in window: **266** | Requests: **9871** (local 3086 / remote 6785)
- Fallback events: **6700** (67.9% of requests) | dispatch denied: 59
- Lines parsed: 76065 | lines skipped: 0

## Time to first token

Percentiles of time from dispatch to first token (ms), from local
``dispatch_first_byte_ms=`` and remote ``ttft_seconds=`` log lines.

| Bucket | Samples | p10 | Median | p90 |
|---|---|---|---|---|
| Total | 9866 | 1ms | 122ms | 9.0s |
| Fast | 7640 | 1ms | 53ms | 6.8s |
| Cheap | 2226 | 2ms | 729ms | 15.4s |

## Decode speed

| Model | Bucket | Samples | Median (tok/s) | p90 (tok/s) | p10 (tok/s) |
|---|---|---|---|---|---|
| Qwen3 | Total | 3765 | 33.9 | 40.5 | 22.8 |
| Qwen3 | Fast | 2941 | 33.6 | 40.1 | 23.6 |

## Prompt eval speed

| Model | Bucket | Samples | Median (tok/s) | p90 (tok/s) | p10 (tok/s) |
|---|---|---|---|---|---|
| Qwen3 | Total | 3765 | 110.1 | 275.4 | 56.7 |
| Qwen3 | Fast | 2941 | 104.7 | 246.3 | 55.1 |

## Prefill vs decode

Where local slot time goes, by phase. Every figure here is
**slot-seconds** — the integral of concurrency (the sum of the
per-stream phase durations), **not wall-clock**: two concurrent 10 s
prefills are 20 slot-seconds but only 10 s of wall clock.

| Phase | Slot-seconds | % of phase slot-time | p10 (s) | Median (s) | p90 (s) | Max (s) | Samples |
|---|---|---|---|---|---|---|---|
| Prefill (dispatch → first byte) | 11h 07m | 60.4% | 0.6 | 3.9 | 33.5 | 198.0 | 3081 |
| Decode (first byte → finish) | 7h 17m | 39.6% | 1.9 | 3.3 | 17.5 | 292.0 | 3079 |
| Total | 18h 25m | 100.0% | - | - | - | - | 6160 |

Percentages are of the combined measured phase slot-time (prefill +
decode) and always sum to 100.0%.
"""


# --- Context-pressure windows (LP-0MWJOUUG6003WO79) -------------------------
#
# A *real* pressured session peaks at or above 80 % of its effective per-slot
# context — the ratio the report's own "Context sizes approaching per-slot
# limits" recommendation already uses (``recommendations.CONTEXT_PRESSURE_RATIO
# = 0.80``). These builders model a 1 000-token profile across 2 slots, so
# every session's per-slot context is 500 tokens and the pressure threshold is
# 400 tokens. The peak context is never lowered to fake pressure: the fixtures
# describe sessions that genuinely reach it.

CONTEXT_PRESSURE_LOCAL_MODEL_CTX = 1000
CONTEXT_PRESSURE_SLOTS = 2
CONTEXT_PRESSURE_PER_SLOT_TOKENS = (
    CONTEXT_PRESSURE_LOCAL_MODEL_CTX // CONTEXT_PRESSURE_SLOTS
)
CONTEXT_PRESSURE_THRESHOLD_TOKENS = 400  # 80 % of the 500-token per-slot limit

_CONTEXT_PRESSURE_WINDOW_START = datetime(2026, 8, 2, 14, 0, 0)


def context_pressure_config() -> dict:
    """The analysis config that fixes the pressure window's per-slot context."""
    return {"local_model_ctx_size": CONTEXT_PRESSURE_LOCAL_MODEL_CTX}


def context_pressure_session(
    session_id: str,
    peak_tokens: int,
    *,
    slots: int | None = CONTEXT_PRESSURE_SLOTS,
    ctx_size: int | None = None,
) -> dict:
    """One session whose peak context reached *peak_tokens* tokens.

    ``ctx_size`` overrides the profile context the per-slot limit is derived
    from; ``slots=None`` makes that limit unresolvable, so the session can be
    neither counted as pressured nor used as a measured sample.
    """
    return {
        "session_id": session_id,
        "start": _CONTEXT_PRESSURE_WINDOW_START,
        "end": _CONTEXT_PRESSURE_WINDOW_START + timedelta(minutes=5),
        "duration_seconds": 300.0,
        "messages": 1,
        "local_requests": 1,
        "remote_requests": 0,
        "start_context_size": peak_tokens,
        "avg_context_size": float(peak_tokens),
        "max_context_size": peak_tokens,
        "avg_response_size": 50.0,
        "max_response_size": 60,
        "initial_provider": "local",
        "initial_model": "Qwen3",
        "remote_provider": None,
        "remote_model": None,
        "remote_move_time": None,
        "fallback_reason": None,
        "bucket": "fast",
        "slots": slots,
        "dispatch_denied": 0,
        "routing_skips": 0,
        "ctx_size": ctx_size,
    }


def context_pressure_window(
    sessions: list[dict],
    *,
    local_prompt_samples: list[tuple[str | None, int]] | None = None,
) -> object:
    """An ``aggregation.AnalysisResult`` window holding *sessions*.

    By default each session contributes one *request-level* prompt sample at
    half its peak — deliberately below the 80 % threshold — so a non-zero
    share can only come from the per-session peak population the metric's
    ``source`` / ``calculation`` copy names. Pass ``local_prompt_samples=[]``
    for a window with no request-level samples at all.
    """
    import aggregation

    summary = aggregation.AnalysisResult(
        window_start=_CONTEXT_PRESSURE_WINDOW_START,
        window_end=_CONTEXT_PRESSURE_WINDOW_START + timedelta(hours=1),
        sessions={},
        fallback_events=[],
        routing_skip_events=[],
        dispatch_denied_count=0,
        unattributed_events=0,
        lines_skipped=0,
        total_lines=0,
    )
    for spec in sessions:
        session = aggregation.SessionStats(**spec)
        summary.sessions[session.session_id] = session
    if local_prompt_samples is None:
        local_prompt_samples = [
            (spec["session_id"], spec["max_context_size"] // 2)
            for spec in sessions
            if spec["max_context_size"]
        ]
    summary.local_prompt_samples = list(local_prompt_samples)
    return summary


# --- Residency residual attribution fixtures (LP-0MXBECLGL001KDJH) ----------
#
# Synthetic lines for the residency-residual attribution classifier
# (``scripts/attribute_residency_residuals.py``). Each builder reproduces a
# real proxy log line shape, sampled from the archived 2026-11-30/12-01
# post-deploy corpus (``~/proxy-usage-reports/
# residency-retention-postdeploy-2026-12-01/raw/``) and the current proxy
# source; only the timestamp, session id and measured values are
# parameterised. ``None`` renders the proxy's literal ``None`` token (Python
# logging of a missing value), never an empty field.


def _residual_ts(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%d %H:%M:%S") + ",000"


def residency_decision_line(
    moment: datetime,
    session: str,
    *,
    measurement: str = "unavailable:stale_view",
    decision: str = "unmeasured_residency_cold",
    residency_source: str = "unknown",
    slot_owner_session: str = "none",
    slot_candidate: str = "none",
    estimated_tokens: int = 57670,
) -> str:
    """A ``routing_resident_prefix`` decision line (archived 2026-12-01 shape)."""
    return (
        f"{_residual_ts(moment)} - INFO - routing_resident_prefix provider=local "
        f"model=Qwen3 decision={decision} n_past_actual=none "
        f"estimated_tokens={estimated_tokens} reuse_ratio=none "
        f"slot_owner_session={slot_owner_session} "
        f"residency_source={residency_source} measurement={measurement} "
        f"min_ratio=0.50 tenants=none occupants=0 session={session} "
        f"threshold_applied=cold threshold_value=38000 "
        f"admission_overhead_ms=0.066 slot_candidate={slot_candidate} "
        f"new_tokens=none"
    )


def status_request_line(
    moment: datetime,
    *,
    snapshot_age_seconds: float | None,
    snapshot_source: str = "ttl_cache",
    slots_stale: bool | None = None,
    slots_stale_reason: str = "None",
) -> str:
    """A ``status_request`` line carrying the published snapshot age.

    Field order and names are copied from the archived corpus line; the age
    and source are the only fields the classifier reads.
    """
    age = "None" if snapshot_age_seconds is None else repr(float(snapshot_age_seconds))
    if slots_stale is None:
        slots_stale = snapshot_age_seconds is None or (
            snapshot_age_seconds > 300.0
        )
    stale = "true" if slots_stale else "false"
    geometry = "none" if snapshot_source == "none" else snapshot_source
    return (
        f"{_residual_ts(moment)} - INFO - status_request active_query=false "
        f"availability_unknown=false available_slots=2 capacity_hint=idle "
        f"client_ip=192.168.0.191 client_ip_source=direct client_port=50870 "
        f"current_model=Qwen3 deadline_capacity_calibrated=true "
        f"deadline_capacity_tokens=42676 latency_ms=7 "
        f"llama_server_running=true local_abandoned_slots=0 "
        f"local_active_query=false local_idle_seconds=546.925 "
        f"local_in_flight_requests=0 local_owner_lease_remaining_seconds=None "
        f"local_owner_session_id=None local_route_available=true "
        f"local_route_cooldown_remaining_s=None local_route_failure_count=0 "
        f"local_route_reason=None measured_in_flight_requests=1 "
        f"model_switch_in_progress=false prefill_eta_assumed_cached_ratio=0.0 "
        f"prefill_eta_calibrated=true prefill_eta_kind=reference_cold_bound "
        f"prefill_eta_rate_bucket=cold prefill_eta_reference_tokens=21499 "
        f"prefill_eta_samples=5 prefill_eta_seconds=90.7 "
        f"prefill_eta_stale=false queue_eta_seconds=90.7 queue_eta_stale=false "
        f"slot_counts_stale=false slots_counts_ms=0 slots_detail_ms=0 "
        f"slots_detail_stale=false slots_geometry_source={geometry} "
        f"slots_max_snapshot_age_seconds=300.0 slots_metrics_available=false "
        f"slots_snapshot_age_seconds={age} slots_snapshot_source={snapshot_source} "
        f"slots_stale={stale} slots_stale_reason={slots_stale_reason} "
        f"slots_upstream_calls=0 status_query_ms=4 status_schema_version=9 "
        f"total_slots=2"
    )


def child_port_fallback_line(
    moment: datetime,
    *,
    model: str = "Qwen",
    router_port: int = 8080,
    source: str = "config",
) -> str:
    """A throttled ``slots_child_port_unavailable`` fallback warning."""
    return (
        f"{_residual_ts(moment)} - WARNING - slots_child_port_unavailable: no "
        f"model child port discovered for model={model} (source={source}); "
        f"falling back to router port {router_port} — every proxy-initiated "
        f"/slots poll will traverse the router and can 500 during giant "
        f"prefills (LP-0MVP7525P008RXMF AC3)"
    )


def local_dispatch_outcome_line(
    moment: datetime,
    session: str,
    *,
    outcome: str = "local_accepted",
    endpoint: str = "http://localhost:8080",
    turn: str = "abcd1234",
) -> str:
    """A ``local_dispatch_outcome`` line (the per-dispatch outcome record)."""
    return (
        f"{_residual_ts(moment)} - INFO - local_dispatch_outcome session={session} "
        f"prompt_fp=81c4d5a8fdcaced43fe8b3bedd9762aca63a3785c34e301800139684983b0bd2 "
        f"outcome={outcome} endpoint={endpoint} turn={turn}"
    )


def prompt_progress_measured_line(
    moment: datetime,
    session: str,
    *,
    total: int = 13323,
    cache: int = 7069,
    processed: int | None = None,
    time_ms: float = 1.0,
    model: str = "Qwen3",
) -> str:
    """A ``prefill_progress_measured`` capture line."""
    if processed is None:
        processed = cache
    ratio = (cache / total) if total else 0.0
    return (
        f"{_residual_ts(moment)} - INFO - prefill_progress_measured "
        f"session={session} model={model} total={total} cache={cache} "
        f"processed={processed} time_ms={time_ms:.1f} "
        f"measured_cached_ratio={ratio:.4f} measured_new_tokens={total - cache} "
        f"priced_new_tokens=1769"
    )


def prompt_progress_capture_skipped_line(
    moment: datetime,
    session: str,
    *,
    reason: str = "not_streaming",
) -> str:
    """A ``prompt_progress_capture_skipped`` line (why capture did not arm)."""
    return (
        f"{_residual_ts(moment)} - INFO - prompt_progress_capture_skipped "
        f"session={session} reason={reason}"
    )


def prompt_progress_outbound_line(
    moment: datetime,
    session: str,
    *,
    pinned: bool = False,
    return_progress: bool = True,
    stream: bool = True,
) -> str:
    """A ``prompt_progress_outbound`` line (what the outbound body asked for)."""
    return (
        f"{_residual_ts(moment)} - INFO - prompt_progress_outbound "
        f"session={session} pinned={'true' if pinned else 'false'} "
        f"return_progress={'true' if return_progress else 'false'} "
        f"stream={'true' if stream else 'false'}"
    )


def local_eviction_line(
    moment: datetime,
    session: str,
    *,
    reason: str = "tenancy_lease_expired",
    slot: str = "none",
    slot_owner_session: str | None = None,
) -> str:
    """A ``local_eviction`` ERROR line (the reclaim chokepoint)."""
    owner = slot_owner_session or session
    return (
        f"{_residual_ts(moment)} - ERROR - local_eviction session={session} "
        f"reason={reason} endpoint=http://localhost:8080 slot={slot} "
        f"slot_owner_session={owner} tenants=none snapshot_planned=False "
        f"endpoint=http://localhost:8080 event=local_eviction reason={reason} "
        f"session_id={session} slot_id=None slot_owner_session={owner} "
        f"snapshot_planned=false tenants=None"
    )


def stream_finished_local_line(
    moment: datetime,
    session: str,
    *,
    stream: bool = True,
    model: str = "Qwen3",
) -> str:
    """A local ``Stream finished`` line; non-streaming carries ``stream=false``."""
    stream_field = "" if stream else "stream=false "
    return (
        f"{_residual_ts(moment)} - INFO - Stream finished: reason=stop "
        f"tokens=30000/200/30200 {stream_field}session={session} "
        f"provider=local model={model} request=[{{'type': 'text', 'text': 'x'}}]"
    )


def stream_started_local_line(
    moment: datetime,
    session: str,
    *,
    model: str = "Qwen3",
) -> str:
    """A local ``Stream started`` line."""
    return (
        f"{_residual_ts(moment)} - INFO - Stream started: provider=local "
        f"model={model} session={session} "
        f"request=[{{'type': 'text', 'text': 'x'}}]"
    )


def write_proxy_log(
    directory: Path,
    lines: Sequence[str],
    name: str = "proxy.log",
) -> Path:
    """Write ``lines`` (one log line each) to ``directory/<name>``; return it."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text("\n".join(lines) + "\n")
    return path
