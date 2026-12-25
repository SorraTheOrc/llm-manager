"""Prefill-ETA calibration and the local admission guard (LP-0MVGDUV5E005UWBQ).

Problem
-------

When every local slot is busy, a request enters the bounded contention queue
(bounded by ``contention_queue_max_wait_seconds``, 30 s in the shipped
config — swept from 60 s in LP-0MVT1146V007WXA4, which halved 120 s in
LP-0MVIQ0EXV00673HO) and waits. For a large
cache-cold prompt the local prefill cannot finish inside that budget, so the
wait is a *guaranteed loss*: the request burns up to the full wait and then
falls back to a remote provider anyway (measured 2026-10-19/20: 5,805 waits
→ 855 dispatched, 4,947 = 85 % abandoned after up to the previous 120 s).

The guard
---------

Before entering the queue (and before a dispatch that would start another
concurrent prefill), the proxy costs the projected prefill (in milliseconds)
from *observed* local dispatches and compares it with the caller's wait
budget::

    eta_prefill = base_prefill_ms + coded_tokens * coded_ms_per_token
                + new_tokens * prefill_ms_per_token

where ``base_prefill_ms`` is a per-request **fixed overhead** fitted as the
regression intercept (LP-0MWLZGHN50003SKC): process, queue hand-off and
first-byte cost are paid once per dispatch, independent of prompt size. Before
the intercept existed that cost was absorbed into ``coded_ms_per_token``, so a
99 %-cached follow-up inherited a near-cold price (22.6 s for 49 new tokens
behind a 7.9 k prompt, against a measured 436 ms first byte); with the
intercept it prices at the overhead plus a near-zero cached term (~0.5 s).
``coded_tokens = est_tokens * cached_ratio`` (the prompt prefix served
from the prompt cache) and ``new_tokens = est_tokens * (1 - cached_ratio)``
(the tokens that must actually be prefilled). A cache-warm prompt therefore
stays admissible — its expensive ``new_tokens`` term is small — while a large
cache-cold prompt is refused *immediately* instead of parking for the full
queue budget.

Occupancy (LP-0MVICD2YW004DJPV)
-------------------------------

The own-prefill term alone is not the wait a newcomer faces. With prefills
serialised (``local_max_concurrent_prefills: 1``) an in-flight prefill
occupies the gate first, so the true wait is its own prefill **plus** the
remaining service of the gate ahead of it::

    projected_wait = eta_prefill * (busy_slots + 1)

``projected_wait_seconds`` is the single source of truth for that number: the
admission guard compares it against the budget, and ``status_estimate``
publishes it as ``queue_eta_seconds``, so the verdict a dispatcher paces
against can never drift from the verdict the guard enforces. Measuring the
own term alone admitted waits that the proxy's own published
``queue_eta_seconds`` already flagged as unservable (2026-10-21 window:
302 queued waits -> 261 fell back after queueing, 215 at the full 120 s
budget, 25,804 s of aggregate wasted wait).

The occupancy term is also the floor used when per-slot prefill progress is
unobservable (``prefill_progress_unobservable``, ``alive=False``): an
in-flight prefill is treated as occupying the gate for at least the
calibrated estimate, never as "free soon". The change is fail-open by
construction — it can only refuse admits that were already guaranteed to
lose, never admit more than before.

Occupant-evidence pricing (LP-0MVOFVCA2008DQVE)
-----------------------------------------------

The symmetric ``eta * busy_slots`` term prices an occupant at the
*newcomer's* own prefill, which is structurally wrong for heterogeneous
traffic: a small warm prompt behind a huge cold prefill was priced at a few
seconds and admitted, then cancelled by ``local_prefill_deadline_seconds``
with zero prefill progress (measured 2026-10-25: own ETA 7.1 s, elapsed
120.1 s, ``progress=None alive=False in_flight=True``). The occupancy term
therefore also accepts the **measured remaining service** of the in-flight
prefills (from each occupant's live dispatch record; since
LP-0MVS9YK9P006M1NQ this is re-priced from the occupant's remaining uncached
*new tokens* at the contended rate rather than decayed from its optimistic
admission ETA) and both bounds — the queue wait budget *and* the prefill
deadline — are evaluated against the projected time to first byte. Measured
evidence can only raise the symmetric floor, never lower it, so a missing
record keeps today's behaviour byte-for-byte.

Calibration is data-driven: every local dispatch records a sample
``(coded_tokens, new_tokens, dispatch_to_first_byte_ms)`` from the existing
``dispatch_first_byte_ms`` log line (service time, i.e. excluding the queue
wait), keyed by ``(model, context bucket)``, in a bounded rolling window. The
sample's cache ratio is the dispatch's **measured** ``prompt_progress`` reuse
when one exists and the routing prediction only when none does
(LP-0MWRWBJPP001Q5JX): a cross-session prompt-cache hit is therefore recorded
as a hit, not as a whole-prompt cold prefill that drags the fitted cold rate
down. The sample's basis (``measured`` / ``predicted``) is logged so the
window's composition is attributable. A **three-coefficient** least-squares fit
produces the per-bucket coefficients — a per-request fixed overhead
(``base_prefill_ms``, the intercept) plus the two token rates. The intercept
is identified by centring the token columns; a window that cannot identify it
(an all-cold window, an all-warm window, or varying cache ratios at one fixed
prompt size) falls back to the legacy through-origin two-coefficient fit with
``base_prefill_ms == 0.0``, whose rates absorb the overhead exactly as before,
so cold and uncalibrated pricing is byte-for-byte unchanged. When
a bucket has too few samples the guard is **inert** — it admits, i.e. today's
queueing behaviour is unchanged — so the guard can never reject on a guess.
Fitted coefficients pass through a conservatism factor (an over-estimate
prefers the cheap-but-fast remote call over a futile 120 s wait) and are
clamped to plausible bounds.

Conservative pricing for large prompts (LP-0MVKUKF65008D5UN)
---------------------------------------------------------------

The point fit is *optimistic* for large prompts: observed first-byte times for
this workload span p50 16 s … p90 189 s … max 591 s, and a 19,940-token
prompt was once modelled at 19.9 s while a 41,682-token prompt actually took
~86 s to first byte. For prompts >= ``CONSERVATIVE_MIN_TOKENS`` (32k) the
projected prefill is therefore priced from a conservative percentile of the
observed ``dispatch_first_byte_ms`` in the ``(model, bucket)`` window
(default p75, ``local_admission_guard_eta_percentile``) instead of the point
estimate alone, and never below the window's measured p50. Combined with the
C2 deadline bound (``local_prefill_deadline_seconds``, LP-0MVKUKEU80022C3U)
an infeasible large prompt is refused at admission instead of starting a
prefill the deadline will cancel. Setting the percentile to 0 restores the
point estimate byte-for-byte (documented rollback).

The percentile uplift is applied to the **token terms only**
(LP-0MWLZGHN50003SKC): ``base_prefill_ms`` is added once and is never inflated,
because the per-request fixed overhead is not a per-token quantity. A warm
prompt priced at the percentile floor therefore cannot be re-inflated by the
intercept.

Rollout control
---------------

``server.local_admission_guard_policy``:

- ``reject`` (default) — refuse admission when ETA exceeds the budget.
- ``observe`` — log the decision (``decision=admit|reject``) but never
  refuse; use this to validate calibration on live traffic before enforcing.
- ``off`` — do not evaluate the guard at all (today's behaviour).

The published estimate (``prefill_eta_seconds`` / ``queue_eta_seconds`` on
``/llama/local/status``) is computed from the same coefficients so dispatchers
can pace themselves *before* launching a session.

Semantics of the published number (LP-0MVSD5RJW008F1IB)
--------------------------------------------------------

``prefill_eta_seconds`` is a **cache-cold reference-prompt bound**, not a
per-request estimate: it costs the reference prompt (a robust recent dispatch
size, see :func:`reference_tokens`) with ``cached_ratio`` assumed ``0.0``, i.e.
nothing served from the prompt cache. The payload and the ``status_request``
log line both publish that context (``prefill_eta_kind`` =
``reference_cold_bound``, ``prefill_eta_assumed_cached_ratio`` = ``0.0`` and
``prefill_eta_reference_tokens``), so a dispatcher cannot mistake the bound for
its own request's cost. A dispatcher that knows its prompt size and cache state
should price *its own* request with :func:`estimate_prefill_seconds` (the same
per-request path the admission guard enforces).

What the ETA cannot see (LP-0MWRQ6ZID000HZAZ)
---------------------------------------------

The ETA prices **per-session KV residency, not llama-server's cross-session
prompt cache**. ``cached_ratio`` is a per-``(model, session)`` ratio — the share
of the prompt served from the slot's own KV — while llama-server's
``--cache-ram`` prompt cache (``40960`` MiB in the shipped ``models.ini``; see
``docs/dev/prompt-cache-tuning.md``) is shared *across* sessions. A dispatch
logged with ``cached_ratio=0.0`` can therefore still be **warm** and fast to
first byte: that cache is unpriced input, not a zero-cost one.

Why the gap is unobservable at admission
-----------------------------------------

Warmth cannot be read on the admission hot path. There is no synchronous
``/slots`` probe there — ``/slots`` was measured held for more than 15 s during
a prompt batch (LP-0MUXTW4MD003TVIC) — so ``proxy/residency.py`` serves a
*cached* snapshot instead, and the ETA is priced from a prediction
(``expected_cached_ratio``), never from the cache's actual contents. What
warmth there was becomes knowable only **after the fact**:
``update_cached_ratio`` records turn N's usage from its own response and
``record_measured_divergence`` corrects turn N+1, so the turn being priced is
always scored from the best prior guess.

This blind spot is a named limitation, distinct from
LP-0MWRQ6LSV009DVP4 — a **measured** resident prefix (``n_past_actual``) that is
available in the admission path but not yet wired into the ETA. That one is a
defect and is fixable. Cross-session prompt-cache warmth is now observable at
admission through the bounded warm-prefix index (``proxy/warm_prefix.py``,
LP-0MWRWBPFV00339XP): a measured reuse from another session raises the ratio
and the guard line names ``cache_ratio_source=measured_prefix``. The warmth is
priced when ``local_cross_session_warmth_enabled`` is enabled (default; ``0``
restores the old predicted-ratio pricing); the measured-cache-abort early
release stays armed as the over-credit backstop.
"""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger("llama-proxy")

# ---------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------

POLICY_REJECT = "reject"
POLICY_OBSERVE = "observe"
POLICY_OFF = "off"
VALID_POLICIES = (POLICY_REJECT, POLICY_OBSERVE, POLICY_OFF)
DEFAULT_POLICY = POLICY_REJECT

# ---------------------------------------------------------------------------
# ETA pricing basis (LP-0MWRQ6LSV009DVP4, parent AC1/AC6)
# ---------------------------------------------------------------------------
#
# The admission guard historically priced the ETA from the *predicted* cache
# ratio (``expected_cached_ratio``), even when a *measured* resident prefix
# (the session's live ``context_tokens``, or its last measured dispatch) was
# available on the same admission path. That discarded evidence made a prompt
# whose KV prefix was already resident look cold on last turn's estimate:
# measured 2026-11-21, ``prefill_eta_accuracy`` read 863.4 % median absolute
# relative error (predicted p50 34.95 s vs observed p50 3.44 s).
#
# ``measured`` (default) prices ``new_tokens`` from
# ``min(n_past_actual, estimated_tokens)`` whenever a measured source exists —
# ``measured`` (live ``context_tokens``) or ``measured_last_dispatch`` (the
# ``(model, session)`` measurement store). ``session_slot`` (slot owned, size
# unknown, ``n_past_actual is None``) and every unmeasured/absent/stale view
# keep the predicted ratio: pricing them warm would admit arbitrarily large
# prompts on an unverified assumption.
#
# ``predicted`` is the single-value rollback (parent AC6): it restores the
# pre-change predicted-ratio pricing byte-for-byte at both the guard and the
# stamped dispatch evidence.
ETA_PRICING_BASIS_MEASURED = "measured"
ETA_PRICING_BASIS_PREDICTED = "predicted"
VALID_ETA_PRICING_BASES = (ETA_PRICING_BASIS_MEASURED, ETA_PRICING_BASIS_PREDICTED)
DEFAULT_ETA_PRICING_BASIS = ETA_PRICING_BASIS_MEASURED
ETA_PRICING_BASIS_KEY = "local_eta_pricing_basis"

#: Cached ratio assumed when residency is **unmeasured** for this prompt
#: (LP-0MWM0CT2J006H0RX). Zero means the whole prompt is priced cold — the
#: structurally conservative assumption, not a sample-tuned average: a
#: predicted/credited ratio is not evidence that this prompt's prefix is
#: resident, and assuming any positive ratio can under-forecast a genuinely
#: cold prompt by an unbounded factor (group-2: 43 319 tokens priced 99.5 %
#: warm -> 89.4 s forecast against a 180.1 s stall). This makes the signed
#: under-forecast error bound explicit: for unmeasured prompts the forecast is
#: the cold upper bound, so p95(observed - forecast) <= 0 by construction.
#: Rollback: ``local_eta_pricing_basis: predicted`` restores the pre-change
#: predicted-ratio pricing byte-for-byte.
ASSUMED_UNMEASURED_CACHED_RATIO = 0.0

#: Pricing-basis vocabulary stamped on every decision that priced a prompt
#: (LP-0MXHNW6BQ009JO2B AC2/AC5, threaded through by LP-0MXN97TNG009A1KT AC3).
#: ``measured`` — a measured resident prefix priced the new tokens;
#: ``predicted`` — a predicted/caller ratio priced them with no cold
#: assumption; ``cold_assumed`` — residency was unmeasured, so the whole
#: prompt was priced as a cold stranger. Never blank, and never ``measured``
#: without the evidence that produced it.
PRICING_BASIS_MEASURED = "measured"
PRICING_BASIS_PREDICTED = "predicted"
PRICING_BASIS_COLD_ASSUMED = "cold_assumed"

#: Minimum routing-gate cached ratio that counts as **gate-confirmed warm
#: cache** for pricing reconciliation (LP-0MXUAJRHO005ROMN). Only a gate that
#: already holds concrete warmth evidence (``cached_ratio >= 0.9``, e.g. the
#: recorded ``cached_ratio=1.00 new_tokens=4 cache_state=warm`` line) may
#: override a guard measurement; a weak or absent gate ratio never does.
GATE_WARM_CACHE_RATIO = 0.9
#: Minimum token-price disagreement for gate/guard reconciliation: an
#: identical measured ratio can still differ by one token from the gate's
#: integer truncation, which is rounding, not an implausibly small prefix.
GATE_RECONCILE_MIN_TOKEN_GAP = 2
#: Which estimator governed ``new_tokens`` on a decision
#: (LP-0MXUAJRHO005ROMN AC3): ``gate`` when gate-confirmed warm evidence was
#: reconciled over an implausibly small guard measurement, ``guard`` otherwise.
NEW_TOKENS_SOURCE_GATE = "gate"
NEW_TOKENS_SOURCE_GUARD = "guard"

# ---------------------------------------------------------------------------
# Defaults (evidence 2026-10-19/20 window: 254 new tok/s solitary ≈ 3.9 ms per
# fresh token; a cache-served prefix costs a small fraction of that, 0.5 ms).
#
# NOTE ON THE 1.1 ms FIGURE in the intake brief: applying 1.1 ms to *cached*
# tokens rejects the AC5 case (a 90 %-cached 100k prompt costs
# 0.9*100k*1.1 ms + 0.1*100k*3.9 ms = 138 s > the deadline budget then
# shipped, 120 s). The cached
# term is therefore calibrated from warm dispatches with a cheap default,
# which keeps cache-warm prompts admissible while still rejecting the
# cache-cold 100k prompt (390 s > the then-shipped 120 s deadline).
# ---------------------------------------------------------------------------

DEFAULT_CODED_MS_PER_TOKEN = 0.5
DEFAULT_PREFILL_MS_PER_TOKEN = 3.9

#: Conservative ETA pricing (LP-0MVKUKF65008D5UN): percentile of the observed
#: ``dispatch_first_byte_ms`` window that large prompts are priced at.
#: 0 disables the percentile pricing (documented rollback — the estimator is
#: byte-for-byte the point estimate).
DEFAULT_ETA_PERCENTILE = 75.0
ETA_PERCENTILE_KEY = "local_admission_guard_eta_percentile"

#: Prompts >= this many tokens ("large prompt") are priced at the configured
#: percentile of observed first-byte times, never below the bucket's measured
#: p50 (AC2). Smaller prompts keep the point estimate exactly (small-prompt
#: behaviour unchanged, AC3).
CONSERVATIVE_MIN_TOKENS = 32_768

#: Minimum samples in a ``(model, bucket)`` window before the guard may
#: reject. Below this the guard is inert (today's behaviour is unchanged).
MIN_CALIBRATION_SAMPLES = 5

#: Cached-ratio at or above which a prompt is "warm" and is priced on the
#: pre-existing solitary path regardless of co-residency
#: (LP-0MVS9Y76R004B5M8). Warm prompts complete quickly, so contention cannot
#: make them unservable; keeping their pricing byte-for-byte unchanged is the
#: parent scope guardrail (``cached_ratio`` / coded-token path untouched).
WARM_CACHE_RATIO = 0.9

#: Cold-sample predicate (Q410 AC1): a sample enters the COLD window only
#: when the MEASURED cache reuse is below 10 % AND at least 32 000 tokens
#: were actually processed — i.e. a genuinely-cold large prefill. Cache-hit
#: samples (``processed`` near 0, first byte < 1 s) are excluded by the same
#: predicate.
COLD_MAX_CACHED_RATIO = 0.10
COLD_MIN_PROCESSED_TOKENS = 32_000
COLD_MIN_FIRST_BYTE_MS = 1_000.0

#: Rollback key for the ABANDONED-prefill sample source
#: (LP-0MWGAEBWJ00334W2, option 1). An abandoned prefill (a dispatch the
#: prefill deadline or the max-prefill ceiling cancels) never emits a first
#: byte, so it can never feed the cold window from the first-byte path. The
#: eviction path therefore records one sample from the LATEST ``prompt_progress``
#: observation (``total``/``cache``/``processed``/``time_ms``) instead. Setting
#: this key to ``0``/``false``/``off`` restores the pre-change sample source
#: exactly (completed prefills only). Absent keeps the target behaviour enabled;
#: a present-but-unreadable value fails open to the pre-change behaviour,
#: mirroring ``measured_cache_abort.AbortSettings.from_config``.
EVICTION_COLD_SAMPLE_KEY = "local_deadline_cold_sample_enabled"

#: Rolling-window size per ``(model, bucket)``.
WINDOW_SAMPLES = 200

#: Reference prompt size used for the published status estimate when no
#: dispatch has been observed yet for the current model.
DEFAULT_REFERENCE_TOKENS = 32_000

#: Discriminator published next to ``prefill_eta_seconds`` (payload and
#: ``status_request`` log line): the value is a cache-cold reference-prompt
#: bound, never a per-request estimate (LP-0MVSD5RJW008F1IB AC2).
PREFILL_ETA_KIND = "reference_cold_bound"

#: The cache state the published bound assumes: nothing cached at all. The
#: admission guard prices a real request with the request's own
#: ``cached_ratio``; only the *published* bound is hard-coded cold.
PREFILL_ETA_ASSUMED_CACHED_RATIO = 0.0

#: Rolling-median window for the published reference prompt
#: (LP-0MVSD5RJW008F1IB AC4): the reference is the median of the last N
#: observed dispatch prompt sizes, so one huge dispatch cannot pin the
#: published bound for the rest of the window. ``0`` restores the pre-change
#: behaviour exactly (the single most recent dispatch size).
REFERENCE_WINDOW_KEY = "local_admission_guard_reference_window_samples"
DEFAULT_REFERENCE_WINDOW_SAMPLES = 20

#: Ceiling applied to the published reference prompt size (tokens;
#: LP-0MVSD5RJW008F1IB AC4). ``0``/absent = no ceiling (pre-change behaviour).
REFERENCE_MAX_TOKENS_KEY = "local_admission_guard_reference_max_tokens"
DEFAULT_REFERENCE_MAX_TOKENS = 0

#: Hard cap on the retained prompt-size history per model, so a long-lived
#: process cannot grow the reference sample unboundedly. The configured window
#: is clamped to this value.
REFERENCE_HISTORY_SAMPLES = 200

#: Applied to *fitted* coefficients: over-estimating the prefill makes the
#: guard prefer the fast remote call, which is the safe direction.
CONSERVATISM_FACTOR = 1.2

# Clamps applied to fitted coefficients (fail-safe against outliers).
MIN_CODED_MS_PER_TOKEN = 0.05
#: Cached-token rate ceiling, revised by LP-0MWLZGHN50003SKC. Once the
#: regression carries a per-request fixed overhead (``base_prefill_ms``), a
#: fitted cached rate above the cheap default (0.5 ms/token) means the window
#: cannot separate cached service from overhead — the intercept now owns that
#: term. The pre-change ceiling (3.0 ms/token, ~77 % of the cold rate) let warm
#: samples push the cached coefficient towards the cold rate, which is what
#: mis-priced a 99 %-cached follow-up at 22.6 s. Cached service is near-instant
#: (< 0.1 ms/token measured), so 0.5 ms/token is still a conservative cap.
MAX_CODED_MS_PER_TOKEN = 0.5
MIN_PREFILL_MS_PER_TOKEN = 1.0
MAX_PREFILL_MS_PER_TOKEN = 30.0

# Per-request fixed prefill overhead (milliseconds), the intercept of the
# per-``(model, bucket)`` regression (LP-0MWLZGHN50003SKC).
#
# Process/queue/hand-off cost is paid once per dispatch, independent of prompt
# size; without an intercept term it is absorbed into the cached per-token rate
# and a warm (99 %-cached) follow-up inherits a near-cold price. The intercept
# is fitted when the window can identify it (see :func:`_fit`); a window whose
# centred token columns are collinear cannot, and falls back to the legacy
# two-coefficient through-origin fit (``base_prefill_ms == 0.0``, the structural
# value of the no-intercept model, whose slopes absorb the overhead exactly as
# before — this keeps cold pricing and uncalibrated buckets byte-for-byte
# unchanged). ``DEFAULT_BASE_PREFILL_MS`` is the sane fallback for an otherwise
# identifiable fit whose intercept is numerically unusable: never a fabricated
# 0.
DEFAULT_BASE_PREFILL_MS = 150.0
MIN_BASE_PREFILL_MS = 0.0
MAX_BASE_PREFILL_MS = 2_000.0

# Default local-prefill deadline (seconds).  0 disables the bound.
#: When the projected first-byte ETA is >= this value the guard refuses
#: local dispatch so we never start a prefill the deadline will later
#: cancel (LP-0MVKUKEU80022C3U).
DEFAULT_PREFILL_DEADLINE_SECONDS = 90
PREFILL_DEADLINE_KEY = "local_prefill_deadline_seconds"

#: Upper bounds of the context buckets: <16k, 16k-64k, 64k-128k, >=128k.
CONTEXT_BUCKET_BOUNDS = (16_384, 65_536, 131_072)

# ---------------------------------------------------------------------------
# Cold-prefill admission budget (LP-0MVN3KMGI009BZ0D / LP-0MVN4LBEQ005QRVL)
# ---------------------------------------------------------------------------

#: Hard cap on the NEW (to-be-prefilled) tokens admitted for a local dispatch.
#: 0 disables the cap (the documented rollback / legacy default), so a config
#: without the key behaves exactly as before.
COLD_PREFILL_BUDGET_KEY = "local_cold_prefill_budget_tokens"
DEFAULT_COLD_PREFILL_BUDGET_TOKENS = 0

#: Prompt size from which conservative percentile pricing engages. Defaults to
#: the pre-existing hard-coded floor (``CONSERVATIVE_MIN_TOKENS``, 32 768) so
#: an absent key is byte-for-byte today's behaviour.
ETA_PERCENTILE_MIN_TOKENS_KEY = "local_admission_guard_eta_percentile_min_tokens"
DEFAULT_ETA_PERCENTILE_MIN_TOKENS = CONSERVATIVE_MIN_TOKENS

#: Fraction of the prefill deadline a budgeted prompt's conservative ETA must
#: fit inside (``budget_safety_fraction x local_prefill_deadline_seconds``; the
#: derivation is stated once in ``proxy/config.yaml`` at
#: ``local_admission_guard_budget_safety_fraction``). 0.0 disables the bound and
#: leaves the bare token budget (legacy/rollback).
BUDGET_SAFETY_FRACTION_KEY = "local_admission_guard_budget_safety_fraction"
DEFAULT_BUDGET_SAFETY_FRACTION = 0.0

#: Opt-in free-gate bound (LP-0MVXWQQ20002HAX4): when the PREFILL gate is free,
#: bound admission by the deadline-relative safety budget instead of the
#: queue-wait budget. ``false`` (default) keeps the queue budget governing
#: every admission — the documented rollback and the shipped state.
FREE_GATE_DEADLINE_BUDGET_KEY = "local_admission_guard_free_gate_deadline_budget"
DEFAULT_FREE_GATE_DEADLINE_BUDGET = False

#: Client-visible queue deadline (seconds) the prefill deadline must stay
#: strictly below, so the proxy answers before the client gives up.
CLIENT_QUEUE_DEADLINE_SECONDS = 900.0

# ---------------------------------------------------------------------------
# Deadline token capacity (LP-0MW957RB3000ER79)
# ---------------------------------------------------------------------------

#: Distinct admission reason for the deadline token capacity bound. The bound
#: expresses ``local_prefill_deadline_seconds`` as an explicit number of cold
#: tokens, so a prompt whose cold prefill (whole prompt when residency is
#: unmeasured; measured new tokens when a measured prefill record exists)
#: cannot finish inside the deadline is refused up front with its own reason
#: instead of being relabelled as a deadline/safety-budget miss. Waiting
#: cannot help a request that is itself too large, so the reason is a
#: request-property (``too_large``) refusal — see
#: ``admission_reserve.CAPACITY_TOO_LARGE_REASONS``.
REASON_DEADLINE_CAPACITY = "prefill_eta_exceeds_capacity"


@dataclass(frozen=True)
class DeadlineCapacity:
    """Explicit cold token capacity derived from the prefill deadline.

    ``tokens`` is ``floor(deadline_seconds * 1000 / cold_ms_per_token)`` — the
    largest whole prompt the priced cold rate proves can finish inside
    ``local_prefill_deadline_seconds``. It is derived from the **same** cold
    calibration the admission guard prices cold large prompts with (cold
    window fit, conservatism factor and any conservative percentile uplift),
    so the published capacity and the enforced ordinary ETA cannot drift.

    ``tokens`` is ``None`` when no deadline is configured or the rate is
    unusable. ``calibrated`` records whether the cold window held enough
    MEASURED samples: an uncalibrated cold window never manufactures a
    refusal (fail-open), while the default-rate number is still published so
    operators can see the capacity a fresh process approaches.
    """

    tokens: int | None
    cold_ms_per_token: float | None
    calibrated: bool
    deadline_seconds: float

# ---------------------------------------------------------------------------
# Rolling calibration window (module scope = one proxy process)
# ---------------------------------------------------------------------------

#: Basis of the cache ratio a priced-window sample was recorded with
#: (LP-0MWRWBJPP001Q5JX). ``measured`` means the dispatch's MEASURED
#: ``prompt_progress`` reuse (``measured_prefill.MeasuredPrefill``);
#: ``predicted`` means no usable measurement existed and the routing prediction
#: was kept. Recorded per sample so the window's composition is attributable.
WINDOW_RATIO_BASIS_MEASURED = "measured"
WINDOW_RATIO_BASIS_PREDICTED = "predicted"
VALID_WINDOW_RATIO_BASES = (WINDOW_RATIO_BASIS_MEASURED, WINDOW_RATIO_BASIS_PREDICTED)

#: ``(model, bucket) -> deque[(coded_tokens, new_tokens, service_ms)]``
_samples: dict[tuple[str, int], deque] = {}
#: Co-residency-aware calibration window (LP-0MVS9Y76R004B5M8): the same
#: shape as ``_samples`` but populated only by dispatches observed while the
#: gate was contended (``busy_slots >= 1`` at admission, or another session's
#: live dispatch active at first-byte time). Prefill is serialised but
#: prefill+decode batching is not: an occupant that is *generating* halves the
#: newcomer's prefill throughput, so contended samples describe a materially
#: slower distribution (measured 2-4x lower t/s). Pricing a contended
#: admission from the mixed solitary-dominated window is therefore optimistic.
_contended_samples: dict[tuple[str, int], deque] = {}
#: ``(model, bucket) -> deque[(coded, new, ms)]`` — the genuinely-cold
#: calibration window (Q410 AC1). Fed ONLY from MEASURED cold prefill records
#: (``MeasuredPrefill.measured_cached_ratio < 0.10`` and ``processed``
#: ``>= 32 000`` via :func:`record_cold_measured_sample`), so a
#: cache-hit-polluted mixed window can never price a large cold prompt
#: optimistically. When the window is uncalibrated, large-prompt pricing is
#: inert (AC2): it admits exactly like an uncalibrated bucket, never a
#: fallback to the mixed window's optimistic rate.
_cold_samples: dict[tuple[str, int], deque] = {}
#: ``model -> prompt_tokens`` of the most recent observed dispatch.
_last_prompt_tokens: dict[str, int] = {}
#: ``model -> deque[prompt_tokens]`` of recent dispatch prompt sizes, the
#: robust source of the published reference (LP-0MVSD5RJW008F1IB AC4).
_recent_prompt_tokens: dict[str, deque] = {}

# ---------------------------------------------------------------------------
# Calibration persistence across restarts (LP-0MXRHA4W70039U80 AC1)
# ---------------------------------------------------------------------------

#: Environment override for the calibration snapshot file, mirroring
#: ``LLAMA_PROXY_PROVIDER_STATE_FILE`` in ``proxy/provider.py``.
PREFILL_ETA_STATE_FILE_ENV = "LLAMA_PROXY_PREFILL_ETA_STATE_FILE"

#: Schema version of the persisted calibration snapshot. A foreign version is
#: ignored (never migrated): a newer proxy writes a newer file, and an older
#: proxy must not half-read it — it starts from the bounded cold prior instead
#: (AC2), exactly like a clean start.
CALIBRATION_STATE_VERSION = 1

#: Minimum wall interval between automatic snapshot writes. The calibration
#: windows are rolling histories of up to :data:`WINDOW_SAMPLES` samples per
#: ``(model, bucket)`` accumulated over many hours, so a restart loses at most
#: the samples recorded inside this interval — a bounded fraction of the
#: history the admission guard is calibrated from.
PERSIST_MIN_INTERVAL_SECONDS = 30.0

#: Target calibration snapshot file. ``None`` until the proxy configures it at
#: startup (:func:`configure_calibration_state`), which disables persistence
#: so library/test use never writes a stray state file.
_state_file: Path | None = None
#: Monotonic time of the last snapshot write (throttling state).
_last_state_write: float = 0.0


def default_calibration_state_file() -> Path:
    """Default persisted prefill-ETA calibration snapshot path.

    Defaults to ``proxy/prefill-eta-state.json`` (beside
    ``proxy/provider-state.json`` and ``proxy/grandfathering-state.json``).
    Override with the ``LLAMA_PROXY_PREFILL_ETA_STATE_FILE`` environment
    variable.
    """
    override = os.environ.get(PREFILL_ETA_STATE_FILE_ENV)
    if override:
        return Path(override)
    return Path(__file__).parent.parent / "prefill-eta-state.json"


def configure_calibration_state(path: str | Path | None) -> Path | None:
    """Set (or clear, with ``None``) the calibration snapshot target.

    The proxy calls this at startup with :func:`default_calibration_state_file`
    before :func:`load_calibration_state`; ``None`` disables persistence
    entirely (the library/test default, so a test that never configures a
    snapshot writes nothing). Returns the effective path.
    """
    global _state_file
    if path is None:
        _state_file = None
        return None
    target = Path(path)
    _state_file = target
    return target


def _serialise_windows(
    windows: dict[tuple[str, int], deque],
) -> dict[str, dict[str, list[list[float]]]]:
    """``{model: {bucket: [[coded, new, ms], ...]}}`` for *windows*."""
    serialised: dict[str, dict[str, list[list[float]]]] = {}
    for (model, bucket), samples in windows.items():
        entries = [[int(coded), int(new), float(ms)] for coded, new, ms in samples]
        serialised.setdefault(model, {})[str(bucket)] = entries
    return serialised


def save_calibration_state(
    path: str | Path | None = None, *, force: bool = False
) -> bool:
    """Persist the calibration windows to *path* (atomic, throttled).

    Serialises the three rolling windows (``_samples``, ``_contended_samples``,
    ``_cold_samples``) plus the reference-prompt history (``_last_prompt_tokens``
    / ``_recent_prompt_tokens``, so the published reference survives a restart
    too) to a versioned JSON document, written via a temp file in the target
    directory plus ``os.replace`` so a concurrent reader never observes a
    partial file. The default target is the value configured by
    :func:`configure_calibration_state` (the startup path); until one is set
    this is a no-op returning ``False``.

    Writes are throttled to one per :data:`PERSIST_MIN_INTERVAL_SECONDS` unless
    *force* is set (tests and shutdown-style snapshots use ``force``). A
    snapshot only ever makes a restart strictly *more* calibrated than a fresh
    process, so the small throttled write on the dispatch path is by design
    (mirroring the provider-state cold-path write).

    Returns ``True`` when a snapshot was written.

    Raises:
        OSError/ValueError: on a failed write — callers persist best-effort
            via :func:`persist_calibration_state_best_effort` and never let
            the error reach the routing/dispatch path.
    """
    global _last_state_write
    target = Path(path) if path is not None else _state_file
    if target is None:
        return False
    now = time.monotonic()
    if not force and now - _last_state_write < PERSIST_MIN_INTERVAL_SECONDS:
        return False
    payload = {
        "version": CALIBRATION_STATE_VERSION,
        "saved_at": time.time(),
        "samples": _serialise_windows(_samples),
        "contended_samples": _serialise_windows(_contended_samples),
        "cold_samples": _serialise_windows(_cold_samples),
        "last_prompt_tokens": {m: int(t) for m, t in _last_prompt_tokens.items()},
        "recent_prompt_tokens": {
            m: [int(t) for t in history]
            for m, history in _recent_prompt_tokens.items()
        },
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent), prefix=target.name + ".", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    _last_state_write = now
    logger.debug("prefill-eta-state: wrote calibration snapshot to %s", target)
    return True


def _parse_sample_entries(raw: object) -> list[tuple[int, int, float]]:
    """Coerce persisted ``[coded, new, ms]`` lists, dropping bad entries.

    A malformed entry is skipped while valid siblings survive, so one corrupt
    row never discards a whole window.
    """
    if not isinstance(raw, list):
        return []
    entries: list[tuple[int, int, float]] = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            continue
        coded, new, ms = item
        if isinstance(coded, bool) or isinstance(new, bool):
            continue
        if not isinstance(coded, (int, float)) or not isinstance(new, (int, float)):
            continue
        try:
            ms_float = float(ms)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(ms_float) or ms_float <= 0.0:
            continue
        c = int(coded)
        n = int(new)
        if c < 0 or n < 0:
            continue
        entries.append((c, n, ms_float))
    return entries


def _restore_windows(
    raw: object, windows: dict[tuple[str, int], deque]
) -> int:
    """Install validated ``(model, bucket)`` windows from *raw*; count restored."""
    if not isinstance(raw, dict):
        return 0
    restored = 0
    for model, buckets in raw.items():
        if not isinstance(model, str) or not isinstance(buckets, dict):
            continue
        for bucket_str, samples in buckets.items():
            try:
                bucket = int(bucket_str)
            except (TypeError, ValueError):
                continue
            entries = _parse_sample_entries(samples)[:WINDOW_SAMPLES]
            if not entries:
                continue
            windows[(model, bucket)] = deque(entries, maxlen=WINDOW_SAMPLES)
            restored += 1
    return restored


def _restore_reference_history(raw: dict) -> None:
    """Restore ``_last_prompt_tokens`` / ``_recent_prompt_tokens`` from *raw*."""
    _last_prompt_tokens.clear()
    raw_last = raw.get("last_prompt_tokens")
    if isinstance(raw_last, dict):
        for model, tokens in raw_last.items():
            if not isinstance(model, str) or isinstance(tokens, bool):
                continue
            if not isinstance(tokens, (int, float)):
                continue
            value = int(tokens)
            if value > 0:
                _last_prompt_tokens[model] = value
    _recent_prompt_tokens.clear()
    raw_recent = raw.get("recent_prompt_tokens")
    if isinstance(raw_recent, dict):
        for model, history in raw_recent.items():
            if not isinstance(model, str) or not isinstance(history, list):
                continue
            values: list[int] = []
            for tokens in history:
                if isinstance(tokens, bool) or not isinstance(tokens, (int, float)):
                    continue
                value = int(tokens)
                if value > 0:
                    values.append(value)
            values = values[-REFERENCE_HISTORY_SAMPLES:]
            if values:
                _recent_prompt_tokens[model] = deque(
                    values, maxlen=REFERENCE_HISTORY_SAMPLES
                )


def load_calibration_state(path: str | Path | None = None) -> tuple[int, int]:
    """Restore calibration windows and reference history from disk.

    Reads the snapshot written by :func:`save_calibration_state` and **replaces**
    (never merges) the module-level windows, so a reload is deterministic and a
    stale in-memory window cannot survive it. Sample triples are validated and
    truncated to :data:`WINDOW_SAMPLES`; the reference history is truncated to
    :data:`REFERENCE_HISTORY_SAMPLES`.

    Corruption tolerance (mirrors ``load_provider_state``): a missing,
    unreadable, malformed, non-object or foreign-version file logs a message
    and restores nothing — calibration then starts from the bounded cold prior
    (AC2), never from guessed coefficients. This function never raises.

    Returns ``(restored_mixed, restored_cold)`` — the number of
    ``(model, bucket)`` windows restored into ``_samples`` +
    ``_contended_samples``, and into ``_cold_samples``.
    """
    target = Path(path) if path is not None else _state_file
    if target is None:
        return (0, 0)
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except FileNotFoundError:
        logger.info(
            "prefill-eta-state: no calibration snapshot at %s; starting from "
            "the fresh-process cold prior",
            target,
        )
        return (0, 0)
    except (OSError, ValueError) as exc:
        logger.warning(
            "prefill-eta-state: ignoring unreadable snapshot %s: %s",
            target,
            exc,
        )
        return (0, 0)
    if not isinstance(raw, dict):
        logger.warning(
            "prefill-eta-state: ignoring malformed snapshot %s (top-level "
            "payload is not an object)",
            target,
        )
        return (0, 0)
    if raw.get("version") != CALIBRATION_STATE_VERSION:
        logger.warning(
            "prefill-eta-state: ignoring snapshot %s with version %r "
            "(expected %d) — foreign file, starting from the fresh-process "
            "cold prior",
            target,
            raw.get("version"),
            CALIBRATION_STATE_VERSION,
        )
        return (0, 0)
    samples: dict[tuple[str, int], deque] = {}
    contended: dict[tuple[str, int], deque] = {}
    cold: dict[tuple[str, int], deque] = {}
    restored_mixed = _restore_windows(raw.get("samples"), samples)
    restored_mixed += _restore_windows(raw.get("contended_samples"), contended)
    restored_cold = _restore_windows(raw.get("cold_samples"), cold)
    _samples.clear()
    _samples.update(samples)
    _contended_samples.clear()
    _contended_samples.update(contended)
    _cold_samples.clear()
    _cold_samples.update(cold)
    _restore_reference_history(raw)
    logger.info(
        "prefill-eta-state: restored %d mixed and %d cold calibration windows "
        "from %s",
        restored_mixed,
        restored_cold,
        target,
    )
    return (restored_mixed, restored_cold)


def persist_calibration_state_best_effort(*, force: bool = False) -> bool:
    """Persist the calibration snapshot, swallowing (but logging) failures.

    Called from the sample recorders on the dispatch path. A failed persist
    only means the process's calibration is lost on the next restart — no
    worse than the pre-persistence behaviour — so it must never raise into the
    stream.
    """
    try:
        return save_calibration_state(force=force)
    except Exception:
        logger.warning(
            "prefill-eta-state: failed to persist calibration snapshot",
            exc_info=True,
        )
        return False


def reset() -> None:
    """Clear all calibration state (test helper / config reload)."""
    global _last_state_write
    _samples.clear()
    _contended_samples.clear()
    _cold_samples.clear()
    _last_prompt_tokens.clear()
    _recent_prompt_tokens.clear()
    # A reset process is a fresh process: the next automatic snapshot must
    # not be throttled by a pre-reset write.
    _last_state_write = 0.0


def bucket_for(prompt_tokens: int) -> int:
    """Return the context-bucket index for *prompt_tokens*.

    Buckets are the intervals delimited by :data:`CONTEXT_BUCKET_BOUNDS`;
    prefill cost per token grows with context length, so coefficients are
    fitted per bucket rather than per model alone.
    """
    try:
        tokens = int(prompt_tokens or 0)
    except (TypeError, ValueError):
        tokens = 0
    for index, bound in enumerate(CONTEXT_BUCKET_BOUNDS):
        if tokens < bound:
            return index
    return len(CONTEXT_BUCKET_BOUNDS)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def _server_config(config: dict | None) -> dict:
    """Return the ``server`` sub-config (tolerating a flat dict)."""
    if not isinstance(config, dict):
        return {}
    server_cfg = config.get("server", config)
    return server_cfg if isinstance(server_cfg, dict) else {}


def _float_setting(server_cfg: dict, key: str, default: float) -> float:
    raw = server_cfg.get(key, default)
    if raw is None:
        return float(default)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(value) or value < 0:
        return float(default)
    return value


def _int_setting(server_cfg: dict, key: str, default: int) -> int:
    return int(_float_setting(server_cfg, key, float(default)))


def _warn_malformed(server_cfg: dict, key: str, default: object) -> None:
    """Warn that a present-but-unusable setting fell back to *default*.

    ``_float_setting`` is deliberately silent (it is on the hot path); the
    budget knobs are startup-visible so a typo must be diagnosable rather
    than silently inert (LP-0MVN4LBEQ005QRVL AC2).
    """
    raw = server_cfg.get(key)
    if raw is None:
        return
    try:
        value = float(raw)
    except (TypeError, ValueError):
        value = float("nan")
    if not math.isfinite(value) or value < 0:
        logger.warning(
            "Invalid %s=%r — using %r (expected a finite number >= 0)",
            key,
            raw,
            default,
        )


@dataclass(frozen=True)
class GuardConfig:
    """Resolved ``server.local_admission_guard_*`` settings."""

    policy: str
    min_samples: int
    window_samples: int
    reference_tokens: int
    #: Projected-first-byte deadline (seconds); 0 disables the bound.
    prefill_deadline_seconds: float = float(DEFAULT_PREFILL_DEADLINE_SECONDS)
    #: Percentile of the observed first-byte window large prompts are priced
    #: at (LP-0MVKUKF65008D5UN); 0 disables conservative pricing.
    eta_percentile: float = DEFAULT_ETA_PERCENTILE
    #: Hard cap on NEW (to-be-prefilled) tokens admitted locally; 0 disables
    #: (LP-0MVN4LBEQ005QRVL, enforced by LP-0MVN4LBZ500281Z7).
    cold_prefill_budget_tokens: int = DEFAULT_COLD_PREFILL_BUDGET_TOKENS
    #: Prompt size from which percentile pricing engages (default 32 768).
    eta_percentile_min_tokens: int = DEFAULT_ETA_PERCENTILE_MIN_TOKENS
    #: Fraction of the deadline a budgeted prompt's conservative ETA must fit
    #: inside
    #: (``budget_safety_fraction * local_prefill_deadline_seconds``); 0.0
    #: disables the bound.
    budget_safety_fraction: float = DEFAULT_BUDGET_SAFETY_FRACTION
    #: Rolling-median window for the published reference prompt
    #: (LP-0MVSD5RJW008F1IB AC4); 0 restores the single-most-recent-dispatch
    #: behaviour byte-for-byte (documented rollback).
    reference_window_samples: int = DEFAULT_REFERENCE_WINDOW_SAMPLES
    #: Ceiling on the published reference prompt size (tokens); 0 = none.
    reference_max_tokens: int = DEFAULT_REFERENCE_MAX_TOKENS
    #: Free-gate bound (LP-0MVXWQQ20002HAX4). When True, a request that finds
    #: the PREFILL gate free is bounded by the deadline-relative safety budget
    #: instead of the queue-wait budget: it never queues, so its only wait is
    #: its own prefill. DEFAULT FALSE — the queue budget keeps governing every
    #: admission, so an enabled deployment is a deliberate, measured choice
    #: (see ``docs/routing.md`` for the trade-off evidence).
    free_gate_deadline_budget: bool = DEFAULT_FREE_GATE_DEADLINE_BUDGET
    #: ETA pricing basis (LP-0MWRQ6LSV009DVP4 AC1/AC6): ``measured`` prices
    #: ``new_tokens`` from a measured resident prefix when one is supplied;
    #: ``predicted`` is the pre-change predicted-ratio pricing (rollback).
    eta_pricing_basis: str = DEFAULT_ETA_PRICING_BASIS


def resolve_config(config: dict | None) -> GuardConfig:
    """Resolve the guard settings from the merged server config (fail-open)."""
    server_cfg = _server_config(config)
    raw_policy = str(
        server_cfg.get("local_admission_guard_policy", DEFAULT_POLICY)
        or DEFAULT_POLICY
    ).strip().lower()
    if raw_policy not in VALID_POLICIES:
        logger.warning(
            "Invalid local_admission_guard_policy=%r — using %r (valid: %s)",
            server_cfg.get("local_admission_guard_policy"),
            DEFAULT_POLICY,
            ", ".join(VALID_POLICIES),
        )
        raw_policy = DEFAULT_POLICY
    min_samples = max(1, _int_setting(
        server_cfg, "local_admission_guard_min_samples", MIN_CALIBRATION_SAMPLES,
    ))
    window = max(
        min_samples,
        _int_setting(
            server_cfg, "local_admission_guard_window_samples", WINDOW_SAMPLES,
        ),
    )
    reference = max(1, _int_setting(
        server_cfg, "local_admission_guard_reference_tokens",
        DEFAULT_REFERENCE_TOKENS,
    ))
    # LP-0MVSD5RJW008F1IB AC4: the reference statistic is a rolling median (so a
    # single huge dispatch cannot pin the published bound) with an optional
    # ceiling. ``0`` for either key keeps the pre-change behaviour: window 0 =
    # the single most recent dispatch size, ceiling 0 = uncapped.
    _warn_malformed(
        server_cfg, REFERENCE_WINDOW_KEY, DEFAULT_REFERENCE_WINDOW_SAMPLES
    )
    _warn_malformed(
        server_cfg, REFERENCE_MAX_TOKENS_KEY, DEFAULT_REFERENCE_MAX_TOKENS
    )
    reference_window = max(0, _int_setting(
        server_cfg, REFERENCE_WINDOW_KEY, DEFAULT_REFERENCE_WINDOW_SAMPLES,
    ))
    reference_max = max(0, _int_setting(
        server_cfg, REFERENCE_MAX_TOKENS_KEY, DEFAULT_REFERENCE_MAX_TOKENS,
    ))
    deadline = _float_setting(
        server_cfg, PREFILL_DEADLINE_KEY, float(DEFAULT_PREFILL_DEADLINE_SECONDS),
    )
    percentile = _float_setting(
        server_cfg, ETA_PERCENTILE_KEY, float(DEFAULT_ETA_PERCENTILE),
    )
    if not 0.0 <= percentile <= 100.0:
        logger.warning(
            "Invalid %s=%r — using %r (valid: 0.0-100.0; 0 disables)",
            ETA_PERCENTILE_KEY,
            server_cfg.get(ETA_PERCENTILE_KEY),
            DEFAULT_ETA_PERCENTILE,
        )
        percentile = DEFAULT_ETA_PERCENTILE
    _warn_malformed(
        server_cfg, COLD_PREFILL_BUDGET_KEY, DEFAULT_COLD_PREFILL_BUDGET_TOKENS
    )
    _warn_malformed(
        server_cfg,
        ETA_PERCENTILE_MIN_TOKENS_KEY,
        DEFAULT_ETA_PERCENTILE_MIN_TOKENS,
    )
    _warn_malformed(
        server_cfg, BUDGET_SAFETY_FRACTION_KEY, DEFAULT_BUDGET_SAFETY_FRACTION
    )
    budget_tokens = max(0, _int_setting(
        server_cfg, COLD_PREFILL_BUDGET_KEY, DEFAULT_COLD_PREFILL_BUDGET_TOKENS,
    ))
    percentile_min_tokens = max(1, _int_setting(
        server_cfg,
        ETA_PERCENTILE_MIN_TOKENS_KEY,
        DEFAULT_ETA_PERCENTILE_MIN_TOKENS,
    ))
    safety_fraction = _float_setting(
        server_cfg, BUDGET_SAFETY_FRACTION_KEY, DEFAULT_BUDGET_SAFETY_FRACTION,
    )
    # Free-gate bound (LP-0MVXWQQ20002HAX4): opt-in, default off (the queue
    # budget keeps governing every admission). Any value other than a
    # true boolean-ish token reads as False, so a config typo can never widen
    # admission — this rung must fail closed.
    raw_free_gate = server_cfg.get(
        FREE_GATE_DEADLINE_BUDGET_KEY, DEFAULT_FREE_GATE_DEADLINE_BUDGET
    )
    if isinstance(raw_free_gate, str):
        free_gate = raw_free_gate.strip().lower() in ("1", "true", "yes", "on")
    else:
        free_gate = raw_free_gate is True
    if safety_fraction > 1.0:
        logger.warning(
            "Invalid %s=%r — using %r (valid: 0.0-1.0; 0 disables)",
            BUDGET_SAFETY_FRACTION_KEY,
            server_cfg.get(BUDGET_SAFETY_FRACTION_KEY),
            DEFAULT_BUDGET_SAFETY_FRACTION,
        )
        safety_fraction = DEFAULT_BUDGET_SAFETY_FRACTION
    # ETA pricing basis (LP-0MWRQ6LSV009DVP4 AC6): ``measured`` (default) or
    # ``predicted`` (the single-value rollback). A malformed value keeps the
    # target behaviour — a typo must not silently disable the fix.
    raw_basis = str(
        server_cfg.get(ETA_PRICING_BASIS_KEY, DEFAULT_ETA_PRICING_BASIS)
        or DEFAULT_ETA_PRICING_BASIS
    ).strip().lower()
    if raw_basis not in VALID_ETA_PRICING_BASES:
        logger.warning(
            "Invalid %s=%r — using %r (valid: %s)",
            ETA_PRICING_BASIS_KEY,
            server_cfg.get(ETA_PRICING_BASIS_KEY),
            DEFAULT_ETA_PRICING_BASIS,
            ", ".join(VALID_ETA_PRICING_BASES),
        )
        raw_basis = DEFAULT_ETA_PRICING_BASIS
    if budget_tokens > 0 and percentile_min_tokens > budget_tokens:
        logger.warning(
            "%s=%d exceeds %s=%d — percentile pricing would never engage, so "
            "the band guard is silently dead; lower the percentile floor or "
            "raise the budget",
            ETA_PERCENTILE_MIN_TOKENS_KEY,
            percentile_min_tokens,
            COLD_PREFILL_BUDGET_KEY,
            budget_tokens,
        )
    return GuardConfig(
        policy=raw_policy,
        min_samples=min_samples,
        window_samples=window,
        reference_tokens=reference,
        prefill_deadline_seconds=deadline,
        eta_percentile=percentile,
        cold_prefill_budget_tokens=budget_tokens,
        eta_percentile_min_tokens=percentile_min_tokens,
        budget_safety_fraction=safety_fraction,
        reference_window_samples=reference_window,
        reference_max_tokens=reference_max,
        free_gate_deadline_budget=free_gate,
        eta_pricing_basis=raw_basis,
    )


def validate_prefill_timeout_ordering(config: dict | None) -> list[str]:
    """Return FATAL problems with the local prefill timeout ordering.

The admitted-request lifetime must be strictly increasing so each bound fires
before the next one and all of them fire before the client gives up
(LP-0MVN4LBEQ005QRVL AC3)::

        contention_queue_max_wait_seconds (30)
          < local_dispatch_queue_wait_budget_seconds (45)
          < local_prefill_deadline_seconds (120)
          < local_dispatch_first_byte_timeout_seconds (840)
          < local_dispatch_max_prefill_seconds (900)
          < client queue deadline (900 s)

A violating configuration is a startup FATAL: a deadline below the admission
budget cuts off requests the guard legitimately admitted, and a deadline at or
above the client's own deadline loses the race it exists to win. A zero
(disabled) value is skipped rather than ordered — ``0`` means "no bound". The
backend-start queue-wait budget is ordered only when an operator ships it (its
absence leaves the pre-change verdict intact).
"""
    server_cfg = _server_config(config)
    # Inert fallback only: an absent queue key defaults the policy to
    # ``fallback`` (nothing queues), so this default never applies to a
    # running proxy — only the shipped config value (30 s) governs.
    queue_budget = _float_setting(
        server_cfg, "contention_queue_max_wait_seconds", 60.0
    )
    deadline = _float_setting(
        server_cfg, PREFILL_DEADLINE_KEY, float(DEFAULT_PREFILL_DEADLINE_SECONDS)
    )
    first_byte = _float_setting(
        server_cfg, "local_dispatch_first_byte_timeout_seconds", 840.0
    )
    max_prefill = _float_setting(
        server_cfg, "local_dispatch_max_prefill_seconds", 900.0
    )
    # The backend-start queue-wait budget (LP-0MX91FB4U003EV5J). It is
    # INERT when absent: a synthetic/minimal config that never sets it keeps
    # its pre-change ordering verdict (the queue gate itself falls back to its
    # 45 s code default at runtime). When an operator ships it, it must sit
    # strictly above the admission queue budget and strictly below the prefill
    # deadline — the two bounds it replaces.
    queue_wait_budget: float | None = None
    if "local_dispatch_queue_wait_budget_seconds" in server_cfg:
        queue_wait_budget = _float_setting(
            server_cfg, "local_dispatch_queue_wait_budget_seconds", 0.0
        )

    problems: list[str] = []
    if queue_wait_budget is not None and queue_wait_budget > 0:
        if queue_budget > 0 and queue_budget >= queue_wait_budget:
            problems.append(
                "FATAL: contention_queue_max_wait_seconds="
                f"{queue_budget:g} must be < "
                "local_dispatch_queue_wait_budget_seconds="
                f"{queue_wait_budget:g} (the proxy contention queue and the "
                "backend slot queue are different waits)"
            )
        if deadline > 0 and queue_wait_budget >= deadline:
            problems.append(
                "FATAL: local_dispatch_queue_wait_budget_seconds="
                f"{queue_wait_budget:g} must be < local_prefill_deadline_seconds="
                f"{deadline:g} (a queued dispatch must be released before the "
                "prefill deadline fires)"
            )
    if deadline > 0 and queue_budget > 0 and queue_budget >= deadline:
        problems.append(
            "FATAL: contention_queue_max_wait_seconds="
            f"{queue_budget:g} must be < local_prefill_deadline_seconds="
            f"{deadline:g} (an admitted request must not be cut off before "
            "its wait budget expires)"
        )
    if deadline > 0 and first_byte > 0 and deadline >= first_byte:
        problems.append(
            "FATAL: local_prefill_deadline_seconds="
            f"{deadline:g} must be < "
            "local_dispatch_first_byte_timeout_seconds="
            f"{first_byte:g} (the deadline must be the bound that fires)"
        )
    if first_byte > 0 and max_prefill > 0 and first_byte > max_prefill:
        problems.append(
            "FATAL: local_dispatch_first_byte_timeout_seconds="
            f"{first_byte:g} must be <= local_dispatch_max_prefill_seconds="
            f"{max_prefill:g} (a record cannot outlive its lifetime wedge)"
        )
    if deadline > 0 and deadline >= CLIENT_QUEUE_DEADLINE_SECONDS:
        problems.append(
            "FATAL: local_prefill_deadline_seconds="
            f"{deadline:g} must be < the client queue deadline "
            f"{CLIENT_QUEUE_DEADLINE_SECONDS:g} s (otherwise the proxy races "
            "the client instead of answering first)"
        )
    return problems


# ---------------------------------------------------------------------------
# Sample recording + calibration
# ---------------------------------------------------------------------------

def resolve_window_ratio(
    predicted_ratio: float | None,
    measured_ratio: float | None,
) -> tuple[float, str]:
    """Choose the cache ratio a priced-window sample is recorded with.

    LP-0MWRWBJPP001Q5JX (path (c) of the prompt-cache assessment in
    ``docs/dev/prompt-cache-tuning.md``): the priced window must be fitted from
    the reuse llama-server actually observed, not from the routing prediction.
    The prediction is per-``(model, session)`` and defaults to ``0.0`` for a
    session with no entry, so a cross-session prompt-cache hit entered the
    window as ``(coded=0, new=<whole prompt>, ms≈130)`` — a phantom-cold
    sample that halved the fitted cold-prefill rate.

    Returns ``(ratio, basis)``. When a finite *measured_ratio* exists the
    measured ratio and ``"measured"`` are returned; otherwise the *predicted*
    ratio and ``"predicted"`` — byte-for-byte the pre-change behaviour for an
    unmeasured dispatch (fail-open). Never raises; malformed inputs fall back
    to the prediction.
    """
    try:
        predicted = float(predicted_ratio)
    except (TypeError, ValueError):
        predicted = 0.0
    if not math.isfinite(predicted):
        predicted = 0.0
    predicted = min(1.0, max(0.0, predicted))
    if measured_ratio is None:
        return predicted, WINDOW_RATIO_BASIS_PREDICTED
    try:
        measured = float(measured_ratio)
    except (TypeError, ValueError):
        return predicted, WINDOW_RATIO_BASIS_PREDICTED
    if not math.isfinite(measured):
        return predicted, WINDOW_RATIO_BASIS_PREDICTED
    return min(1.0, max(0.0, measured)), WINDOW_RATIO_BASIS_MEASURED


def record_dispatch_sample(
    model: str | None,
    prompt_tokens: int,
    cached_ratio: float,
    service_ms: float,
    contended: bool = False,
    ratio_basis: str = WINDOW_RATIO_BASIS_PREDICTED,
) -> None:
    """Record one observed local prefill (rolling calibration window).

    Called from the local streaming loop where ``dispatch_first_byte_ms`` is
    logged. *service_ms* is ``dispatch_to_first_byte_ms`` (queue wait already
    removed) so the fit describes prefill cost, not contention.

    *contended* (LP-0MVS9Y76R004B5M8) tags the sample's co-residency: True
    when the gate was observed contended at admission (``busy_slots >= 1``)
    or another session's live dispatch record was active at first-byte time.
    Contended samples are stored in their own per-``(model, bucket)`` window so
    a contended admission can be priced from the co-residency distribution
    instead of the solitary-dominated mixed window (measured 2-4x optimistic).

    *ratio_basis* (LP-0MWRWBJPP001Q5JX) records whether *cached_ratio* is the
    dispatch's **measured** cache reuse or the routing **prediction**, so the
    window's composition is attributable (``prefill_calibration_sample`` log
    line). Callers resolve it with :func:`resolve_window_ratio`.

    Never raises: a metric path must not break a stream. Invalid inputs
    (missing model, non-positive tokens/time, non-finite values) are ignored.
    """
    try:
        model_key = str(model or "").strip()
        if not model_key:
            return
        tokens = int(prompt_tokens or 0)
        if tokens <= 0:
            return
        ms = float(service_ms)
        if not math.isfinite(ms) or ms <= 0:
            return
        try:
            ratio = float(cached_ratio)
        except (TypeError, ValueError):
            ratio = 0.0
        if not math.isfinite(ratio):
            ratio = 0.0
        ratio = min(1.0, max(0.0, ratio))
        basis = str(ratio_basis or "").strip().lower()
        if basis not in VALID_WINDOW_RATIO_BASES:
            basis = WINDOW_RATIO_BASIS_PREDICTED
        coded = int(tokens * ratio)
        new = max(0, tokens - coded)
        bucket = bucket_for(tokens)
        window_map = _contended_samples if contended else _samples
        window = window_map.get((model_key, bucket))
        if window is None:
            window = deque(maxlen=WINDOW_SAMPLES)
            window_map[(model_key, bucket)] = window
        window.append((coded, new, ms))
        # Attribution (LP-0MWRWBJPP001Q5JX AC1): which ratio this sample was
        # recorded with, so the window's composition is auditable. Debug level
        # — the production attribution is the router's per-dispatch
        # ``dispatch_first_byte_ms`` line (``window_ratio_basis=``), and this
        # line makes the same fact available to tests and operators who enable
        # debug logging.
        logger.debug(
            "prefill_calibration_sample model=%s bucket=%d tokens=%d coded=%d "
            "new=%d cached_ratio=%.4f ratio_basis=%s contended=%s service_ms=%.1f",
            model_key,
            bucket,
            tokens,
            coded,
            new,
            ratio,
            basis,
            "true" if contended else "false",
            ms,
        )
        _last_prompt_tokens[model_key] = tokens
        history = _recent_prompt_tokens.get(model_key)
        if history is None:
            history = deque(maxlen=REFERENCE_HISTORY_SAMPLES)
            _recent_prompt_tokens[model_key] = history
        history.append(tokens)
    except Exception:  # pragma: no cover - defensive
        logger.debug("record_dispatch_sample failed", exc_info=True)
    # The rolling window changed: keep the snapshot current (throttled, so a
    # dispatch flood cannot hammer the disk; a restart loses at most the recent
    # window's tail). Best-effort — a failed write never reaches the stream.
    persist_calibration_state_best_effort()


def record_cold_measured_sample(
    model: str | None,
    prompt_tokens: int,
    measured_cached_ratio: float | None,
    processed_tokens: int | None,
    service_ms: float,
) -> None:
    """Record one genuinely-cold MEASURED prefill into the cold window.

    Q410 AC1/Q2(option a): the sample is fed from the measured-prefill
    capture (``measured_prefill.MeasuredPrefill.measured_cached_ratio`` /
    ``processed``) at the point the measurement is finalised, keeping the
    existing priced window (:func:`record_dispatch_sample`) untouched.

    Cold predicate (AC1): ``measured_cached_ratio < COLD_MAX_CACHED_RATIO``
    AND ``processed_tokens >= COLD_MIN_PROCESSED_TOKENS``, excluding
    cache-hit samples (``processed`` near 0, first byte < 1 s). Samples that
    do not satisfy the predicate are silently dropped — the cold window only
    ever contains genuinely-cold large prefill observations, so a fit from it
    cannot be polluted by cache-hit optimism.

    Identical fail-open contract to :func:`record_dispatch_sample`: never
    raises, invalid inputs are ignored, and the priced window is not
    touched.
    """
    try:
        model_key = str(model or "").strip()
        if not model_key:
            return
        tokens = int(prompt_tokens or 0)
        if tokens <= 0:
            return
        ms = float(service_ms)
        if not math.isfinite(ms) or ms <= 0:
            return
        try:
            ratio = float(measured_cached_ratio)
        except (TypeError, ValueError):
            ratio = 1.0
        if not math.isfinite(ratio):
            ratio = 1.0
        processed = int(processed_tokens or 0)
        # Cold predicate (AC1): measured-cold AND genuinely large. A cache
        # hit (``measured_cached_ratio`` >= 0.10, or ``processed`` ~ 0 / a
        # sub-second first byte) must never price the cold rate.
        if ratio >= COLD_MAX_CACHED_RATIO or processed < COLD_MIN_PROCESSED_TOKENS:
            return
        if ms < COLD_MIN_FIRST_BYTE_MS:
            return
        coded = int(tokens * ratio)
        new = processed
        bucket = bucket_for(tokens)
        window = _cold_samples.get((model_key, bucket))
        if window is None:
            window = deque(maxlen=WINDOW_SAMPLES)
            _cold_samples[(model_key, bucket)] = window
        window.append((coded, new, ms))
        # The sample is an observed dispatch: keep the published reference
        # statistic (``reference_tokens``) fed from genuinely-cold samples
        # too, mirroring the priced path so a cold-heavy window still
        # publishes a truthful reference prompt size.
        _last_prompt_tokens[model_key] = tokens
        history = _recent_prompt_tokens.get(model_key)
        if history is None:
            history = deque(maxlen=REFERENCE_HISTORY_SAMPLES)
            _recent_prompt_tokens[model_key] = history
        history.append(tokens)
    except Exception:  # pragma: no cover - defensive
        logger.debug("record_cold_measured_sample failed", exc_info=True)
    # The cold window changed: keep the snapshot current (throttled, best-effort).
    persist_calibration_state_best_effort()


def record_abandoned_prefill_sample(
    model: str | None,
    prompt_tokens: int | None,
    cache_tokens: int | None,
    processed_tokens: int | None,
    service_ms: float | None,
) -> bool:
    """Record one cold sample from a prefill abandoned at the deadline/ceiling.

    LP-0MWGAEBWJ00334W2 (option 1, producer-confirmed). The certified window
    proves the shipped source can never calibrate the large-prompt buckets: a
    dispatch the prefill deadline cancels never emits a first byte, so
    :func:`record_cold_measured_sample`'s first-byte call site can never see it,
    and bucket 2 (65k+) can never supply the sample that would let the capacity
    bound refuse its own prompts. This entry point is the missing source: it is
    called on the abandonment path with the **latest** ``prompt_progress``
    observation of that dispatch.

    The four arguments are exactly the fields a ``prompt_progress`` event
    carries (``total``, ``cache``, ``processed``, ``time_ms``), so the sample is
    built only from evidence the proxy observes in production:

    ``prompt_tokens``
        The prompt's whole size (``total``). It selects the context bucket, so
        a 90k dispatch feeds bucket 2 even when it only prefilled part of it.
    ``cache_tokens``
        The reused prefix (``cache``). A dispatch measured at/above
        :data:`WARM_CACHE_RATIO` reuse is warm *by the codebase's own
        definition* (it is priced on the warm path), so its abandonment is not
        cold evidence and the sample is dropped.
    ``processed_tokens``
        The position the prefill reached (``processed``, which includes the
        reused prefix — llama-server reports ``n_prompt_tokens_processed``).
        This is the "tokens actually prefilled" the work item cites (the
        certified window's 180 s eviction reached 43 414); it must clear
        :data:`COLD_MIN_PROCESSED_TOKENS`.
    ``service_ms``
        The dispatch's own measured elapsed (``time_ms``). It must clear
        :data:`COLD_MIN_FIRST_BYTE_MS`, and the progress must exceed the reused
        prefix — a run that only replayed its cached prefix measured nothing
        about the cold rate.

    The sample is recorded as ``(cached=0, new=processed, ms=time_ms)``: no
    cache credit is claimed, because ``time_ms`` already covers every position
    traversed and every position is charged the one fitted rate. Claiming a
    separate cached term for the same tokens would double-count them and make
    the cold window *more optimistic* than the prior it exists to correct
    (the shipped first-byte path has that shape only because its ``processed``
    is the completed total and its cache share is below
    :data:`COLD_MAX_CACHED_RATIO`).

    Fail-open contract identical to :func:`record_cold_measured_sample`: never
    raises, invalid/inconsistent inputs are ignored, the priced window
    (:func:`record_dispatch_sample`) is untouched. Returns ``True`` when the
    sample entered the cold window (tests and the log line use it).
    """
    try:
        model_key = str(model or "").strip()
        if not model_key:
            return False
        total = int(prompt_tokens or 0)
        if total <= 0:
            return False
        try:
            ms = float(service_ms)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(ms) or ms < COLD_MIN_FIRST_BYTE_MS:
            return False
        positions = int(processed_tokens or 0)
        if positions < COLD_MIN_PROCESSED_TOKENS:
            return False
        cache = int(cache_tokens or 0)
        # Inconsistent observations are ignored, never guessed at.
        if cache < 0 or cache > total or positions > total or positions <= cache:
            return False
        if cache / total >= WARM_CACHE_RATIO:
            return False
        bucket = bucket_for(total)
        window = _cold_samples.get((model_key, bucket))
        if window is None:
            window = deque(maxlen=WINDOW_SAMPLES)
            _cold_samples[(model_key, bucket)] = window
        window.append((0, positions, ms))
        # Mirror the other recorders: an abandoned dispatch is still an
        # observed dispatch, so it keeps the published reference statistic fed.
        _last_prompt_tokens[model_key] = total
        history = _recent_prompt_tokens.get(model_key)
        if history is None:
            history = deque(maxlen=REFERENCE_HISTORY_SAMPLES)
            _recent_prompt_tokens[model_key] = history
        history.append(total)
        # A cold sample entered the window: keep the snapshot current.
        persist_calibration_state_best_effort()
        return True
    except Exception:  # pragma: no cover - defensive
        logger.debug("record_abandoned_prefill_sample failed", exc_info=True)
        return False


def eviction_cold_sample_enabled(config: dict | None) -> bool:
    """Whether an abandoned prefill may feed the cold window (rollback key).

    Reads :data:`EVICTION_COLD_SAMPLE_KEY` from the ``server`` section
    (tolerating a flat dict and ``None``). Absent keeps the target behaviour
    enabled so a partially configured deploy does not silently leave the
    defect in place; a present-but-unreadable or explicitly false value
    restores the pre-change sample source (completed prefills only).
    """
    try:
        if config is None:
            return True
        if not isinstance(config, Mapping):
            return False
        server_cfg = config.get("server", config)
        if not isinstance(server_cfg, Mapping):
            return False
        if EVICTION_COLD_SAMPLE_KEY not in server_cfg:
            return True
        value = server_cfg.get(EVICTION_COLD_SAMPLE_KEY)
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return value != 0
        if isinstance(value, str):
            normalised = value.strip().lower()
            if normalised in {"1", "true", "yes", "on", "enabled"}:
                return True
            if normalised in {"0", "false", "no", "off", "disabled", ""}:
                return False
        return False
    except Exception:  # pragma: no cover - defensive
        return False


@dataclass(frozen=True)
class Coefficients:
    """Fitted (or default) per-token prefill coefficients, in milliseconds.

    ``eta_percentile`` / ``percentile_ms`` / ``floor_ms`` / ``uplift`` are
    the conservative-pricing diagnostics (LP-0MVKUKF65008D5UN): for large
    prompts (>= ``CONSERVATIVE_MIN_TOKENS``) the coefficients are uplifted so
    the reference prompt prices at the configured percentile (never below the
    window's p50); ``percentile_ms``/``floor_ms`` are those observed
    first-byte thresholds (``None`` when conservative pricing did not apply)
    and ``uplift`` is 1.0 when the point estimate already dominates.
    """

    coded_ms_per_token: float
    prefill_ms_per_token: float
    samples: int
    calibrated: bool
    #: Per-request fixed prefill overhead (milliseconds), the regression
    #: intercept (LP-0MWLZGHN50003SKC). Paid once per dispatch regardless of
    #: prompt size; ``0.0`` on the legacy two-coefficient fallback (its slopes
    #: absorb the overhead, exactly as before this coefficient existed).
    base_prefill_ms: float = 0.0
    eta_percentile: float = 0.0
    percentile_ms: float | None = None
    floor_ms: float | None = None
    uplift: float = 1.0
    #: Co-residency calibration bucket this estimate was priced from
    #: (LP-0MVS9Y76R004B5M8): ``contended`` (priced from the contended
    #: window), ``solitary`` (priced from the solitary window), or
    #: ``solitary_fallback`` (a contended admission that fell back to the
    #: solitary window because the contended window is not yet calibrated).
    rate_bucket: str = "solitary"
    #: Number of samples in the contended window for this ``(model, bucket)``
    #: — always reported for diagnosis, independent of ``rate_bucket``.
    contended_samples: int = 0
    #: Number of samples in the genuinely-cold (MEASURED) window for this
    #: ``(model, bucket)`` (Q410 AC1) — always reported for diagnosis,
    #: independent of ``rate_bucket``.
    cold_samples: int = 0


def _solve(
    sum_cc: float, sum_cn: float, sum_nn: float, sum_cm: float, sum_nm: float
) -> tuple[float, float] | None:
    """Least-squares solve of ``a*coded + b*new ~ ms``; None when singular."""
    det = sum_cc * sum_nn - sum_cn * sum_cn
    scale = max(sum_cc * sum_nn, 1e-9)
    if abs(det) <= 1e-6 * scale:
        return None
    a = (sum_cm * sum_nn - sum_nm * sum_cn) / det
    b = (sum_cc * sum_nm - sum_cn * sum_cm) / det
    return a, b


def _fit(
    samples: list[tuple[int, int, float]],
) -> tuple[float | None, float | None, float | None] | None:
    """Fit per-bucket prefill coefficients from *samples*.

    Model (LP-0MWLZGHN50003SKC)::

        eta_ms = base_prefill_ms
               + coded_tokens * coded_ms_per_token
               + new_tokens   * prefill_ms_per_token

    Least squares on the normal equations. The intercept is identified by
    **centring** the token columns: with ``c' = c - mean(c)`` and
    ``n' = n - mean(n)`` the intercept column is orthogonal to both, so
    ``base = mean(ms) - a*mean(c) - b*mean(n)`` and ``(a, b)`` solve the 2x2
    centred system. Centring also keeps the normal matrix well conditioned for
    token counts that span four orders of magnitude (the raw intercept column
    would mix scales of 1 and 1e10).

    A window whose centred token columns are collinear — an all-cold window
    (``coded == 0``), an all-warm window (``new == 0``), or varying cache
    ratios at one fixed prompt size — cannot identify the intercept. It falls
    back to the legacy two-coefficient through-origin fit with
    ``base_prefill_ms == 0.0``: the structural value of the no-intercept model,
    whose slopes absorb the overhead exactly as before this change. That keeps
    cold and identical-size windows byte-for-byte unchanged.

    Returns ``(coded_ms, prefill_ms, base_prefill_ms)``; a coefficient the
    window cannot identify is returned as ``None`` so the caller keeps the sane
    default *unscaled* for it. ``base_prefill_ms`` is ``0.0`` on the legacy
    two-coefficient fallback (its structural intercept) and ``None`` when an
    otherwise identifiable solve produced a numerically unusable intercept, so
    the caller can keep ``DEFAULT_BASE_PREFILL_MS`` rather than a fabricated 0.
    Returns ``None`` when nothing is identifiable.
    """
    count = len(samples)
    if count == 0:
        return None
    sum_c = sum_n = sum_m = 0.0
    sum_cc = sum_cn = sum_nn = sum_cm = sum_nm = 0.0
    for coded, new, ms in samples:
        sum_c += coded
        sum_n += new
        sum_m += ms
        sum_cc += coded * coded
        sum_cn += coded * new
        sum_nn += new * new
        sum_cm += coded * ms
        sum_nm += new * ms
    # Three-coefficient fit in centred coordinates (the intercept column is
    # then orthogonal to both token columns).
    mean_c = sum_c / count
    mean_n = sum_n / count
    mean_m = sum_m / count
    centred_cc = centred_nn = centred_cn = 0.0
    centred_cm = centred_nm = 0.0
    for coded, new, ms in samples:
        dc = coded - mean_c
        dn = new - mean_n
        dm = ms - mean_m
        centred_cc += dc * dc
        centred_nn += dn * dn
        centred_cn += dc * dn
        centred_cm += dc * dm
        centred_nm += dn * dm
    det = centred_cc * centred_nn - centred_cn * centred_cn
    scale = max(centred_cc * centred_nn, 1e-9)
    if abs(det) > 1e-6 * scale:
        a = (centred_cm * centred_nn - centred_nm * centred_cn) / det
        b = (centred_cc * centred_nm - centred_cm * centred_cn) / det
        if math.isfinite(a) and math.isfinite(b):
            base = mean_m - a * mean_c - b * mean_n
            # ``None`` when the intercept is numerically unusable: the caller
            # substitutes DEFAULT_BASE_PREFILL_MS (never a fabricated 0).
            return a, b, (base if math.isfinite(base) else None)
    # Degenerate window: only the legacy two-coefficient model is identified.
    # Its intercept is structurally absent (0.0), never a fabricated estimate.
    solved = _solve(sum_cc, sum_cn, sum_nn, sum_cm, sum_nm)
    if solved is not None:
        return solved[0], solved[1], 0.0
    if sum_nn > 0 and sum_cc <= 0:
        return (None, sum_nm / sum_nn, 0.0)
    if sum_cc > 0 and sum_nn <= 0:
        return (sum_cm / sum_cc, None, 0.0)
    return None


def _clamp(value: float, low: float, high: float) -> float:
    if not math.isfinite(value):
        return low
    return min(high, max(low, value))


def _percentile(values: list[float], pct: float) -> float:
    """Linear-interpolated *pct* (0-100) of *values* (sorted ascending)."""
    n = len(values)
    if n == 0:
        return 0.0
    if n == 1:
        return float(values[0])
    idx = (pct / 100.0) * (n - 1)
    lower = min(n - 1, int(math.floor(idx)))
    upper = min(n - 1, lower + 1)
    frac = max(0.0, min(1.0, idx - lower))
    return values[lower] * (1.0 - frac) + values[upper] * frac


def _median(values: list[float]) -> float:
    """Median of *values* (the p50 percentile of the sorted window)."""
    return _percentile(sorted(values), 50.0)


def _fit_coefficients_from_samples(
    samples: list[tuple[int, int, float]],
    guard_cfg: GuardConfig,
    prompt_tokens: int,
    rate_bucket: str,
    contended_samples: int,
    cold_samples: int = 0,
) -> Coefficients:
    """Fit coefficients from a given sample list and compute diagnostics.

    Shared by :func:`coefficients` for the solitary, contended and genuinely-
    cold windows (LP-0MVS9Y76R004B5M8, Q410 AC1), so the conservative-uplift
    and clamp logic is applied identically regardless of which window priced
    the estimate. ``cold_samples`` reports the genuinely-cold window's sample
    count for diagnosis (Q410), independent of ``rate_bucket``.
    """
    if len(samples) < guard_cfg.min_samples:
        # Uncalibrated bucket: the legacy defaults model has no intercept term,
        # so this path is byte-for-byte the pre-change estimate (the item's
        # "uncalibrated buckets preserved byte-for-byte" constraint).
        return Coefficients(
            coded_ms_per_token=DEFAULT_CODED_MS_PER_TOKEN,
            prefill_ms_per_token=DEFAULT_PREFILL_MS_PER_TOKEN,
            base_prefill_ms=0.0,
            samples=len(samples),
            calibrated=False,
            eta_percentile=guard_cfg.eta_percentile,
            rate_bucket=rate_bucket,
            contended_samples=contended_samples,
            cold_samples=cold_samples,
        )
    fitted = _fit(samples)
    if fitted is None:
        return Coefficients(
            coded_ms_per_token=DEFAULT_CODED_MS_PER_TOKEN,
            prefill_ms_per_token=DEFAULT_PREFILL_MS_PER_TOKEN,
            base_prefill_ms=0.0,
            samples=len(samples),
            calibrated=False,
            eta_percentile=guard_cfg.eta_percentile,
            rate_bucket=rate_bucket,
            contended_samples=contended_samples,
            cold_samples=cold_samples,
        )
    fitted_coded, fitted_prefill, fitted_base = fitted
    coded_ms = (
        fitted_coded * CONSERVATISM_FACTOR
        if fitted_coded is not None
        else DEFAULT_CODED_MS_PER_TOKEN
    )
    prefill_ms = (
        fitted_prefill * CONSERVATISM_FACTOR
        if fitted_prefill is not None
        else DEFAULT_PREFILL_MS_PER_TOKEN
    )
    # The intercept is scaled by the same conservatism factor as the token
    # terms (an over-estimate is the safe direction). ``fitted_base`` is 0.0 on
    # the legacy two-coefficient fallback, so that path stays byte-for-byte; an
    # identifiable solve whose intercept is numerically unusable keeps the sane
    # default (never a fabricated 0).
    base_ms = (
        fitted_base * CONSERVATISM_FACTOR
        if fitted_base is not None
        else DEFAULT_BASE_PREFILL_MS * CONSERVATISM_FACTOR
    )
    coded_ms = _clamp(
        coded_ms,
        MIN_CODED_MS_PER_TOKEN,
        MAX_CODED_MS_PER_TOKEN,
    )
    prefill_ms = _clamp(
        prefill_ms,
        MIN_PREFILL_MS_PER_TOKEN,
        MAX_PREFILL_MS_PER_TOKEN,
    )
    base_ms = _clamp(
        base_ms,
        MIN_BASE_PREFILL_MS,
        MAX_BASE_PREFILL_MS,
    )
    # Conservative pricing for large prompts (LP-0MVKUKF65008D5UN): cost the
    # projected prefill from a conservative percentile of the observed
    # first-byte times rather than the optimistic point estimate. The uplift is
    # anchored to the bucket's MEDIAN sample (``ref_coded``/``ref_new``): the
    # median prompt priced this way lands exactly on the percentile threshold,
    # and a prompt at that size never prices below the window's p50. An
    # identical-sample window (p50 == p75 == point estimate) yields uplift 1.0,
    # so calibration windows without variance are byte-for-byte unchanged.
    #
    # The uplift scales the TOKEN terms only (LP-0MWLZGHN50003SKC): the
    # per-request fixed overhead is paid once and is never part of a per-token
    # conservative inflation, so a warm prompt at the percentile floor cannot
    # be re-inflated by the intercept.
    percentile_ms = None
    floor_ms = None
    uplift = 1.0
    if (
        guard_cfg.eta_percentile > 0.0
        and prompt_tokens >= guard_cfg.eta_percentile_min_tokens
    ):
        ref_coded = _median([float(c) for c, _, _ in samples])
        ref_new = _median([float(n) for _, n, _ in samples])
        token_ms = ref_coded * coded_ms + ref_new * prefill_ms
        pred_ref_ms = base_ms + token_ms
        service = sorted(float(ms) for _, _, ms in samples)
        percentile_ms = _percentile(service, guard_cfg.eta_percentile)
        floor_ms = _percentile(service, 50.0)
        target_ms = max(percentile_ms, floor_ms)
        if token_ms > 0.0 and target_ms > pred_ref_ms:
            # Scale the token terms so ``base + token_ms*uplift == target``;
            # the intercept itself is added once and never inflated.
            uplift = (target_ms - base_ms) / token_ms
            coded_ms *= uplift
            prefill_ms *= uplift
            coded_ms = _clamp(
                coded_ms,
                MIN_CODED_MS_PER_TOKEN,
                MAX_CODED_MS_PER_TOKEN,
            )
            prefill_ms = _clamp(
                prefill_ms,
                MIN_PREFILL_MS_PER_TOKEN,
                MAX_PREFILL_MS_PER_TOKEN,
            )
    return Coefficients(
        coded_ms_per_token=coded_ms,
        prefill_ms_per_token=prefill_ms,
        samples=len(samples),
        calibrated=True,
        base_prefill_ms=base_ms,
        eta_percentile=guard_cfg.eta_percentile,
        percentile_ms=percentile_ms,
        floor_ms=floor_ms,
        uplift=uplift,
        rate_bucket=rate_bucket,
        contended_samples=contended_samples,
        cold_samples=cold_samples,
    )


def coefficients(
    model: str | None,
    prompt_tokens: int,
    config: dict | None = None,
    contended: bool = False,
    cached_ratio: float = 0.0,
) -> Coefficients:
    """Return the coefficients to use for *model* at *prompt_tokens*.

    Falls back to the sane defaults (``calibrated=False``) when the bucket has
    fewer than ``min_samples`` observations or the fit is unusable — in which
    case the guard stays inert and today's behaviour is preserved.

    The coefficients come from the three-coefficient fit
    (``base_prefill_ms + coded*coded_ms_per_token + new*prefill_ms_per_token``,
    LP-0MWLZGHN50003SKC): the intercept prices the per-request fixed overhead
    separately from the cached rate, so a 99 %-cached follow-up prices at the
    overhead plus a near-zero cached term instead of near the cold rate. A
    window that cannot identify the intercept (all-cold, all-warm, or one fixed
    prompt size) falls back to the legacy through-origin fit with
    ``base_prefill_ms == 0.0``, keeping cold pricing byte-for-byte.

    For large prompts (``prompt_tokens >= CONSERVATIVE_MIN_TOKENS``) with a
    configured ``eta_percentile > 0`` the fitted coefficients are uplifted so
    the bucket's reference prompt prices at that percentile of the observed
    first-byte times (never below its measured p50) — the conservative-ETA
    change (LP-0MVKUKF65008D5UN). Smaller prompts and ``eta_percentile: 0``
    (rollback) return the un-uplifted point estimate byte-for-byte.

    *cached_ratio* (Q410 AC2) distinguishes a genuinely-cold large prompt
    (priced from the cold window) from a WARM large prompt (``ratio``
    ``>= WARM_CACHE_RATIO``), which keeps the pre-change mixed/contended
    selection byte-for-byte so a calibrated warm admit can never turn inert
    (parent warm-prompt guardrail).

    *contended* (LP-0MVS9Y76R004B5M8) selects the co-residency window: when
    True the estimate is priced from the contended window if it holds
    ``min_samples`` observations, else it falls back to the solitary window
    and reports ``rate_bucket='solitary_fallback'`` (never a guessed
    multiplier). When False the estimate is priced from the solitary window
    and reports ``rate_bucket='solitary'``. ``contended_samples`` always
    reports the contended window's sample count for diagnosis.
    """
    guard_cfg = resolve_config(config)
    model_key = str(model or "").strip()
    bucket = bucket_for(prompt_tokens)
    try:
        ratio = min(1.0, max(0.0, float(cached_ratio)))
    except (TypeError, ValueError):
        ratio = 0.0
    # Q410 AC2: for COLD prompts at/above the conservative percentile floor
    # (the large-prompt regime this feature corrects) the estimate is priced
    # from the genuinely-COLD window ONLY, never the mixed window's
    # optimistic rate. When the cold window is uncalibrated, large-prompt
    # pricing is INERT (admit, exactly today's uncalibrated behaviour) and
    # reports ``rate_bucket=cold`` with the observed ``cold_samples`` so the
    # reason is legible. WARM prompts (``cached_ratio >= WARM_CACHE_RATIO``)
    # keep the pre-change mixed/contended selection byte-for-byte: their
    # expensive ``new_tokens`` term is already small, so cold-window routing
    # could only ever turn a calibrated warm admit into an inert one (parent
    # warm-prompt guardrail). Small prompts (below the floor) likewise keep
    # the existing selection (parent AC1 "small-prompt calibration must not be
    # degraded").
    cold_window = _cold_samples.get((model_key, bucket))
    cold = list(cold_window) if cold_window else []
    cold_count = len(cold)
    if (
        prompt_tokens >= guard_cfg.eta_percentile_min_tokens
        and ratio < WARM_CACHE_RATIO
    ):
        return _fit_coefficients_from_samples(
            cold,
            guard_cfg,
            prompt_tokens,
            "cold",
            _contended_count(guard_cfg, model_key, bucket),
            cold_samples=cold_count,
        )
    solitary_window = _samples.get((model_key, bucket))
    solitary = list(solitary_window) if solitary_window else []
    contended_window = _contended_samples.get((model_key, bucket))
    contended_window_samples = list(contended_window) if contended_window else []
    contended_count = len(contended_window_samples)
    if contended:
        if contended_count >= guard_cfg.min_samples:
            return _fit_coefficients_from_samples(
                contended_window_samples,
                guard_cfg,
                prompt_tokens,
                "contended",
                contended_count,
            )
        return _fit_coefficients_from_samples(
            solitary,
            guard_cfg,
            prompt_tokens,
            "solitary_fallback",
            contended_count,
        )
    return _fit_coefficients_from_samples(
        solitary, guard_cfg, prompt_tokens, "solitary", contended_count,
    )


def _contended_count(
    guard_cfg: GuardConfig, model_key: str, bucket: int
) -> int:
    """Sample count of the contended window (diagnostic, never a decision)."""
    contended_window = _contended_samples.get((model_key, bucket))
    return len(contended_window) if contended_window else 0


def _cold_donor_bucket(
    model_key: str, bucket: int, min_samples: int
) -> int | None:
    """The most conservative calibrated cold bucket to borrow a rate from.

    LP-0MXNUGADE008126B. Cold samples only accumulate for genuinely-cold LARGE
    prefills (``processed_tokens >= COLD_MIN_PROCESSED_TOKENS``, 32 000), so the
    small prompt buckets can never contain them — measured 2026-12-15,
    ``deadline_capacity_tokens=unknown`` on **every** free-pool guard line while
    every busy-pool line showed 46 153. A free-pool request is by definition one
    that got through, so its ``new_tokens`` is small: the rule was evaluated in a
    bucket that cannot hold its own input.

    Borrowing the **largest** calibrated bucket's cold window is conservative by
    construction: per-token prefill cost grows with context length, so the
    long-context rate over-estimates a short prompt's cost and therefore
    under-states the capacity it affords.
    """
    if min_samples <= 0:
        return None
    best: int | None = None
    for (model_name, candidate_bucket), samples in _cold_samples.items():
        if model_name != model_key or candidate_bucket == bucket:
            continue
        if not samples or len(samples) < min_samples:
            continue
        if best is None or candidate_bucket > best:
            best = candidate_bucket
    return best


def _cold_coefficients_for(
    model: str | None, prompt_tokens: int, config: dict | None
) -> Coefficients:
    """Cold-window coefficients for *prompt_tokens*' ``(model, bucket)``.

    Always prices from the genuinely-cold MEASURED window (never the mixed or
    contended windows), applying the same conservatism factor and conservative
    percentile uplift the guard applies to a cold large prompt. This is the
    single rate basis for the deadline token capacity
    (LP-0MW957RB3000ER79), so the capacity can never drift from the ordinary
    cold priced ETA.

    When the prompt's own bucket has no calibrated cold window — which is true of
    every small prompt, because cold samples only exist for >= 32 000-token cold
    prefills (LP-0MXNUGADE008126B) — the **most conservative calibrated** bucket
    is borrowed so the deadline capacity is known rather than ``unknown`` and the
    free-pool deadline price can finally apply.
    """
    guard_cfg = resolve_config(config)
    model_key = str(model or "").strip()
    bucket = bucket_for(prompt_tokens)
    cold_window = _cold_samples.get((model_key, bucket))
    cold = list(cold_window) if cold_window else []
    if len(cold) < guard_cfg.min_samples:
        donor = _cold_donor_bucket(model_key, bucket, guard_cfg.min_samples)
        if donor is not None:
            cold = list(_cold_samples.get((model_key, donor)) or [])
    return _fit_coefficients_from_samples(
        cold,
        guard_cfg,
        prompt_tokens,
        "cold",
        _contended_count(guard_cfg, model_key, bucket),
        cold_samples=len(cold),
    )


def deadline_capacity(
    model: str | None,
    prompt_tokens: int,
    config: dict | None = None,
) -> DeadlineCapacity:
    """Derive the explicit cold token capacity from the prefill deadline.

    ``deadline_capacity_tokens = floor(local_prefill_deadline_seconds * 1000 /
    cold_ms_per_token)`` where ``cold_ms_per_token`` is the rate the admission
    guard prices cold large prompts with (cold-window fit, conservatism factor
    and conservative percentile uplift included). The result is published on
    ``/llama/local/status`` and carried on every admission decision, so the
    number an operator reads and the number the guard enforces are derived
    from one place (LP-0MW957RB3000ER79 AC1).

    Fail-open: a zero/absent deadline, or an unusable rate, yields
    ``tokens=None``. An uncalibrated cold window yields a number derived from
    the default rate but ``calibrated=False`` — callers must never refuse on
    an uncalibrated capacity (AC5).
    """
    guard_cfg = resolve_config(config)
    try:
        deadline = float(guard_cfg.prefill_deadline_seconds or 0.0)
    except (TypeError, ValueError):
        deadline = 0.0
    try:
        tokens = max(0, int(prompt_tokens or 0))
    except (TypeError, ValueError):
        tokens = 0
    coeffs = _cold_coefficients_for(model, tokens, config)
    try:
        rate = float(coeffs.prefill_ms_per_token or 0.0)
    except (TypeError, ValueError):
        rate = 0.0
    usable_rate = math.isfinite(rate) and rate > 0.0
    if deadline <= 0.0 or not usable_rate:
        return DeadlineCapacity(
            tokens=None,
            cold_ms_per_token=(rate if usable_rate else None),
            calibrated=bool(coeffs.calibrated),
            deadline_seconds=deadline,
        )
    capacity = int(math.floor((deadline * 1000.0) / rate))
    return DeadlineCapacity(
        tokens=max(0, capacity),
        cold_ms_per_token=rate,
        calibrated=bool(coeffs.calibrated),
        deadline_seconds=deadline,
    )


def estimate_prefill_seconds(
    model: str | None,
    prompt_tokens: int,
    cached_ratio: float = 0.0,
    config: dict | None = None,
    contended: bool = False,
) -> tuple[float, Coefficients]:
    """Estimated prefill seconds for *prompt_tokens* and its cache state.

    Returns ``(seconds, coefficients)``. Coefficients come from the rolling
    per-``(model, bucket)`` calibration when available, otherwise from the
    defaults (``coefficients.calibrated is False``). The price is the fitted
    per-request fixed overhead plus the two per-token terms
    (``base_prefill_ms + coded*coded_ms_per_token + new*prefill_ms_per_token``);
    ``base_prefill_ms`` is ``0.0`` on the legacy two-coefficient fallback. For
    large prompts the estimate is priced conservatively (see
    :func:`coefficients`): at or above the configured percentile of observed
    first-byte times, and never below the window's p50 (LP-0MVKUKF65008D5UN).

    *contended* (LP-0MVS9Y76R004B5M8) prices from the contended co-residency
    window when it is calibrated; it is threaded through to
    :func:`coefficients` so the chosen bucket is reported on the returned
    coefficients.
    """
    try:
        tokens = max(0, int(prompt_tokens or 0))
    except (TypeError, ValueError):
        tokens = 0
    try:
        ratio = min(1.0, max(0.0, float(cached_ratio)))
    except (TypeError, ValueError):
        ratio = 0.0
    coeffs = coefficients(model, tokens, config, contended=contended, cached_ratio=ratio)
    coded = tokens * ratio
    new = tokens - coded
    # The per-request fixed overhead is paid once and added to the two
    # per-token terms (LP-0MWLZGHN50003SKC). ``base_prefill_ms`` is 0.0 on the
    # legacy two-coefficient fallback, so cold pricing is byte-for-byte.
    seconds = (
        coeffs.base_prefill_ms
        + coded * coeffs.coded_ms_per_token
        + new * coeffs.prefill_ms_per_token
    ) / 1000.0
    return max(0.0, seconds), coeffs


# ---------------------------------------------------------------------------
# Occupancy-aware projected wait (LP-0MVICD2YW004DJPV)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ProjectedWait:
    """The settlement of one newcomer's wait against the occupied gate.

    ``own_prefill_seconds`` is the newcomer's own calibrated prefill;
    ``occupancy_seconds`` is the service the already-occupied prefill gate
    owes before the newcomer can start; ``projected_seconds`` is their sum —
    the quantity ``/llama/local/status`` publishes as ``queue_eta_seconds``
    (``eta * (busy_slots + 1)``) and the *only* number the admission guard may
    compare against a wait budget (LP-0MVICD2YW004DJPV).
    """

    own_prefill_seconds: float
    occupancy_seconds: float
    projected_seconds: float
    busy_slots: int
    coefficients: Coefficients
    #: The **measured** occupant service taken into this projection's occupancy
    #: term (LP-0MVV29YDQ00437N6): the live prefilling occupants' remaining
    #: prefill service or dispatch-lease hold, whichever is larger, from their
    #: own records. ``0.0`` when no occupant evidence was supplied or usable —
    #: which is exactly the fail-open case, where the symmetric
    #: ``eta * busy_slots`` floor alone governs. Reported so a refusal can be
    #: attributed to measured blocker evidence rather than inferred.
    measured_occupancy_seconds: float = 0.0
    #: Whether the measured occupant term skipped at least one verified-idle
    #: foreign lease (LP-0MXMI4TYQ002JJSC). Reported so a reduced occupancy is
    #: never mistaken for a faster model / calibration change.
    occupant_verified_idle: bool = False


def projected_wait_seconds(
    model: str | None,
    prompt_tokens: int,
    cached_ratio: float = 0.0,
    busy_slots: int = 0,
    config: dict | None = None,
    occupant_prefill_seconds: float | None = None,
    contended: bool | None = None,
    occupant_verified_idle: bool = False,
) -> ProjectedWait:
    """Projected pre-gate wait for a newcomer behind *busy_slots* occupants.

    Single source of truth for the occupancy-aware wait: the admission guard
    (this module) and the published ``queue_eta_seconds`` (``status_estimate``)
    both call it, so the verdict a client is paced against can never drift
    from the verdict the guard enforces (LP-0MVICD2YW004DJPV AC2).

    The occupancy term is the calibrated prefill repeated once per occupied
    gate slot. That is also the *floor* used when per-slot prefill progress is
    unobservable (``prefill_progress_unobservable``, ``alive=False``): an
    in-flight prefill must be treated as occupying the gate for at least the
    calibrated estimate, never as "free soon" (AC4).

    *occupant_prefill_seconds* is the **measured** remaining service owed by
    the in-flight prefills, projected from each occupant's own admission
    evidence and live dispatch lease (LP-0MVOFVCA2008DQVE, extended by
    LP-0MVV29YDQ00437N6 to the diagnosed blocker class: a prefilling holder
    that keeps the slot past its prefill). It can only raise the occupancy term
    above the symmetric floor, never lower it: pricing the occupant at the
    newcomer's own ETA is structurally wrong when a small warm prompt queues
    behind a huge cold prefill (measured 2026-10-25: an own ETA of 7.1 s
    waited 120 s behind a single occupant and was cancelled at the deadline).
    ``None``/unparseable values leave the floor verdict byte-for-byte
    unchanged, so every caller that does not probe the live records keeps
    today's behaviour.

    *occupant_verified_idle* (LP-0MXMI4TYQ002JJSC) records that the measured
    occupant term skipped at least one verified-idle foreign lease; it only
    annotates the projection/log so a reduced occupancy is attributable.

    *contended* (LP-0MVS9Y76R004B5M8) selects the co-residency calibration
    window: when True the newcomer's own prefill is priced from the contended
    window (it is behind an occupied gate); when False/None from the solitary
    window. The default ``None`` keeps every existing caller byte-for-byte on
    the solitary window. Warm prompts (``cached_ratio >= WARM_CACHE_RATIO``)
    are always priced on the solitary path so their pricing is unchanged by
    co-residency (parent scope guardrail).

    ``own_prefill_seconds`` includes the fitted per-request fixed overhead
    (``base_prefill_ms``, LP-0MWLZGHN50003SKC), so the projected wait and the
    admission verdict count it exactly once alongside the per-token terms.
    """
    try:
        ratio_float = min(1.0, max(0.0, float(cached_ratio or 0.0)))
    except (TypeError, ValueError):
        ratio_float = 0.0
    # Warm prompts stay on the solitary path byte-for-byte (AC5).
    use_contended = bool(contended) and ratio_float < WARM_CACHE_RATIO
    eta, coeffs = estimate_prefill_seconds(
        model, prompt_tokens, cached_ratio, config, contended=use_contended
    )
    try:
        busy = max(0, int(busy_slots or 0))
    except (TypeError, ValueError):
        busy = 0
    occupancy = eta * busy
    try:
        measured_occupancy = max(0.0, float(occupant_prefill_seconds or 0.0))
    except (TypeError, ValueError):
        measured_occupancy = 0.0
    occupancy = max(occupancy, measured_occupancy)
    return ProjectedWait(
        own_prefill_seconds=eta,
        occupancy_seconds=occupancy,
        projected_seconds=eta + occupancy,
        busy_slots=busy,
        coefficients=coeffs,
        measured_occupancy_seconds=measured_occupancy,
        occupant_verified_idle=bool(occupant_verified_idle),
    )


# ---------------------------------------------------------------------------
# Admission decision
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AdmissionDecision:
    """Outcome of the prefill-ETA admission check for one request."""

    admit: bool
    reason: str
    eta_prefill_seconds: float | None
    budget_seconds: float | None
    policy: str
    calibrated: bool
    samples: int
    #: Occupancy-aware projection (LP-0MVICD2YW004DJPV). ``None`` on an inert
    #: decision that never costed the prompt (``policy_off`` / ``no_budget``).
    projected_wait_seconds: float | None = None
    eta_occupancy_seconds: float | None = None
    busy_slots: int = 0
    in_flight_prefills: int = 0
    #: Occupied PREFILL gate ahead of this request — reported for diagnosis
    #: on every decision (LP-0MVXWQQ20002HAX4): the in-flight prefill count
    #: capped by the prefill cap, never the generating concurrency. The *wait*
    #: term is costed against it only under the opt-in free-gate rung, so this
    #: field always shows "how much of ``busy_slots`` is a prefill".
    gate_occupancy: int = 0
    #: The bound the projected wait was actually compared against, in seconds
    #: (LP-0MVXWQQ20002HAX4). With the opt-in free-gate rung enabled and the
    #: prefill gate free this is the deadline's safety budget, not the
    #: queue-wait budget: a request that never queues is bounded by its own
    #: prefill. ``budget_seconds`` keeps its historical meaning (the resolved
    #: queue-wait budget) on every decision.
    bound_seconds: float | None = None
    #: Projected first-byte deadline (seconds) used by this decision.
    prefill_deadline_seconds: float = 0.0
    #: New (uncached, to-be-prefilled) tokens priced by this decision
    #: (LP-0MVN4LBZ500281Z7).
    new_tokens: int = 0
    #: The current context size (prompt estimate) this decision priced — the
    #: ``estimated_tokens`` the routing probe handed the guard, so the decision
    #: log line and the per-request outcome/fallback lines can name it beside
    #: ``new_tokens`` / ``budget_tokens``.
    estimated_tokens: int = 0
    #: Configured cold-prefill budget in new tokens (0 = cap disabled).
    budget_tokens: int = 0
    #: The *configured* ``local_cold_prefill_budget_tokens`` this decision was
    #: evaluated against (LP-0MXHNW6BQ009JO2B AC2, stamped by
    #: LP-0MXN97TNG009A1KT AC3). Distinct from ``budget_tokens``, which may be
    #: raised by the free-pool deadline price.
    cold_budget_tokens: int = 0
    #: Which basis priced the prompt (LP-0MXHNW6BQ009JO2B AC2/AC5):
    #: ``measured`` | ``predicted`` | ``cold_assumed`` — see the
    #: ``PRICING_BASIS_*`` vocabulary. Never blank.
    pricing_basis: str = ""
    #: ``budget_safety_fraction * prefill_deadline_seconds`` — the ETA a
    #: budgeted prompt must fit inside (0 = bound disabled).
    deadline_budget_seconds: float = 0.0
    #: Co-residency calibration bucket used for this decision's own-prefill
    #: term (LP-0MVS9Y76R004B5M8): ``contended`` | ``solitary`` |
    #: ``solitary_fallback``.
    rate_bucket: str = "solitary"
    #: Samples in the contended window for the priced ``(model, bucket)`` at
    #: decision time (always reported; 0 when none observed).
    contended_samples: int = 0
    #: Samples in the genuinely-cold (MEASURED) window for the priced
    #: ``(model, bucket)`` at decision time (Q410 AC1; always reported, 0 when
    #: none observed) — the count that justifies a ``rate_bucket=cold``
    #: decision, or the reason a large prompt went inert (fewer than
    #: ``min_samples``).
    cold_samples: int = 0
    #: Deadline token capacity published/enforced by this decision
    #: (LP-0MW957RB3000ER79): ``floor(local_prefill_deadline_seconds * 1000 /
    #: cold_ms_per_token)``. Carried on EVERY decision so the log line and the
    #: ``/llama/local/status`` payload are derived from one number.
    deadline_capacity_tokens: int | None = None
    #: Whether the cold window behind ``deadline_capacity_tokens`` was
    #: calibrated. An uncalibrated window never refuses (fail-open).
    deadline_capacity_calibrated: bool = False
    #: The cold prefill rate (ms/token) the capacity was derived from.
    cold_ms_per_token: float | None = None
    #: Basis on which the capacity was compared: ``measured`` (measured new
    #: tokens) or ``cold`` (whole-prompt cold projection, residency
    #: unmeasured). ``legacy`` when the caller supplied no residency signal
    #: and the bound was therefore not enforced (byte-for-byte legacy path).
    capacity_basis: str = "cold"
    #: The token count actually compared against ``deadline_capacity_tokens``
    #: (whole prompt for ``cold``, measured new tokens for ``measured``).
    capacity_priced_tokens: int = 0
    #: The **measured** occupant hold this decision priced into its occupancy
    #: term (LP-0MVV29YDQ00437N6): the live prefilling occupants' remaining
    #: prefill service or dispatch-lease hold, whichever is larger, read from
    #: their own records. ``0.0`` on the fail-open path (no usable occupant
    #: evidence), so a refusal can be attributed to measured blocker evidence
    #: from the ``occupant_hold_s`` field on the decision log line rather than
    #: inferred from the aggregate occupancy term. ``None`` only when no
    #: projection was costed at all (``policy_off`` / cold-prefill refusal).
    occupant_hold_seconds: float | None = None
    #: True when the occupancy projection skipped at least one verified-idle
    #: foreign lease (LP-0MXMI4TYQ002JJSC) — the pricing line reports it so a
    #: reduced occupancy is never mistaken for a faster model.
    occupant_verified_idle: bool = False
    #: Basis the ``new_tokens`` price was derived from (LP-0MWRQ6LSV009DVP4
    #: AC1): ``measured`` when a measured resident prefix priced the request,
    #: ``predicted`` when the predicted ratio did (or the ``predicted``
    #: rollback is configured). Additive — every pre-change line reports
    #: ``predicted``, which is exactly what those decisions used.
    eta_pricing_basis: str = ETA_PRICING_BASIS_PREDICTED
    #: True when a free prefill gate priced this request up to the
    #: deadline-derived capacity instead of the flat cold cap
    #: (LP-0MXMI4WQ7006KYS4 AC4: which bound was used is on the decision).
    free_pool_deadline_price: bool = False
    #: Why the effective cold-prefill token cap is what it is
    #: (LP-0MXUAJS6G005RHW3 AC2): ``BUDGET_CAP_REASON_*`` — the raised free-pool
    #: deadline price when it fired, otherwise the guard that kept the flat
    #: cap (``free_pool_price_disabled``, ``interactive_priority``,
    #: ``prefill_gate_busy``, ``capacity_unresolved``,
    #: ``capacity_not_above_flat_cap``, ``cap_disabled`` or ``policy_off``).
    #: Never blank on a guard-decided request, so the line always says why a
    #: refusal compared 25 000 instead of the deadline capacity.
    budget_cap_reason: str = ""
    #: The cache ratio this decision actually priced ``new_tokens`` with
    #: (LP-0MWRQ6LSV009DVP4 AC2): the measured reuse ratio when
    #: ``eta_pricing_basis == measured``, else the predicted ratio. The stamp
    #: reads this so the dispatch record's ``cached_ratio`` / ``new_tokens``
    #: match the price ``prefill_eta_accuracy`` scores.
    eta_pricing_ratio: float | None = None
    #: Routing-gate warmth evidence handed to the guard
    #: (LP-0MXUAJRHO005ROMN): the gate's cached ratio and new-token price.
    #: ``None`` when the caller supplied no gate evidence. Both estimators
    #: stay on the decision so the log can show the disagreement and which
    #: source governed.
    gate_cached_ratio: float | None = None
    gate_new_tokens: int | None = None
    #: The guard's own price before any gate reconciliation — equals
    #: ``new_tokens`` whenever the guard governed. Logged so the gate/guard
    #: disagreement is auditable from the decision line alone.
    guard_new_tokens: int = 0
    #: ``gate`` | ``guard`` — which estimator's ``new_tokens`` governed this
    #: decision (LP-0MXUAJRHO005ROMN AC3).
    new_tokens_source: str = ""
    #: Per-request fixed prefill overhead (milliseconds) the own-prefill price
    #: included (LP-0MWLZGHN50003SKC). ``0.0`` on the legacy two-coefficient
    #: fallback and on inert decisions that never costed the prompt, so a
    #: reconciliation of the priced terms never invents an overhead.
    base_prefill_ms: float = 0.0
    #: The prompt's **coded** (cache-reused) token term the own-prefill price
    #: costed (LP-0MWLZGI7B0097D15): ``prompt_tokens * eta_pricing_ratio`` —
    #: the exact ``coded`` term :func:`estimate_prefill_seconds` multiplies by
    #: ``coded_ms_per_token``. Float, not an int, so the logged line
    #: reconciles: ``base_prefill_ms + coded_tokens * coded_ms_per_token +
    #: new_tokens * prefill_ms_per_token == eta_prefill_s * 1000``. ``0.0`` on
    #: a decision that never costed the prompt (every path with no priced
    #: ETA: ``policy_off``, ``no_budget``, the token-count refusals).
    coded_tokens: float = 0.0
    #: The per-token rates (milliseconds) the own-prefill price was actually
    #: computed with (LP-0MWLZGI7B0097D15), copied from the priced
    #: :class:`Coefficients` (so the calibration bucket and its conservative
    #: uplift are already baked in). ``0.0`` when the prompt was never costed,
    #: so a reconciliation never invents a rate.
    coded_ms_per_token: float = 0.0
    prefill_ms_per_token: float = 0.0

    @property
    def active(self) -> bool:
        """True when the guard actually made a decision (not inert)."""
        return self.reason in (
            "within_budget",
            "eta_exceeds_budget",
            "prefill_eta_exceeds_deadline",
            "prefill_budget_exceeded",
            "prefill_eta_exceeds_safety_budget",
            REASON_DEADLINE_CAPACITY,
        )


def wait_budget_seconds(config: dict | None, priority: str | None = None) -> float:
    """The caller's local queue-wait budget (seconds).

    ``high`` priority never queues, so its *queue* budget is 0 (the
    pre-existing "never queue" behaviour). That does not make it unbounded:
    ``evaluate_admission`` still applies the prefill deadline and its
    deadline-relative safety budget to it, exactly as it does for every other
    priority (LP-0MVZF3JZ9009LTN2) — those bounds are what actually cancel an
    accepted dispatch, so refusing at admission is strictly cheaper than
    accepting and detouring at the deadline. Otherwise the budget is
    ``contention_queue_max_wait_seconds`` resolved through the canonical queue
    config (so clamps and warnings match the queue).
    """
    try:
        from proxy.priority import PRIORITY_HIGH, parse_priority

        if parse_priority(priority) == PRIORITY_HIGH:
            return 0.0
    except Exception:
        pass
    try:
        from proxy.router import _get_contention_queue_config

        return float(
            _get_contention_queue_config(_server_config(config))["max_wait_seconds"]
        )
    except Exception:
        return 0.0


def _admission_bound_seconds(guard_cfg: GuardConfig) -> float:
    """The guard's projected-wait admission bound (0 disables the bound).

    Single derivation of the number ``evaluate_admission`` compares the
    projected wait against: the prefill deadline
    (``local_prefill_deadline_seconds``). The guard and the published status
    payload both read it from here, so the advertised admission bound can
    never drift from the enforced one (LP-0MXAH59SM005A8LL AC1/AC3).
    """
    try:
        return float(guard_cfg.prefill_deadline_seconds or 0.0)
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return 0.0


def admission_budget_seconds(config: dict | None) -> float:
    """The projected-wait bound at/above which the admission guard REFUSES.

    This is the *admission* number (today the prefill deadline,
    ``local_prefill_deadline_seconds``), distinct from the *queue-wait*
    budget a caller is paced against (:func:`wait_budget_seconds`,
    ``contention_queue_max_wait_seconds``). A default-priority caller is
    subject to both; the queue comparison is inapplicable to a caller that
    never queues (``high`` priority), for which this bound is the governing
    one. Returns ``0.0`` when the bound is disabled or unresolvable — callers
    publish ``None`` rather than a fabricated ``0``.
    """
    try:
        return _admission_bound_seconds(resolve_config(config))
    except Exception:  # pragma: no cover - defensive
        return 0.0


#: Rollback key for the free-pool deadline price (LP-0MXMI4WQ7006KYS4). Default
#: **off** in code so the legacy flat cap is byte-identical unless a deployment
#: opts in; the shipped ``proxy/config.yaml`` sets it true.
FREE_POOL_DEADLINE_PRICE_KEY = "local_free_pool_deadline_price"

#: Why the effective cold-prefill token cap was (or was not) raised to the
#: deadline-derived capacity (LP-0MXUAJS6G005RHW3 AC2). Logged verbatim as
#: ``budget_cap_reason=`` on every ``local_admission_guard`` decision line so a
#: refusal comparing the flat 25 000 cap is attributable without guessing.
BUDGET_CAP_REASON_RAISED = "free_pool_deadline_price"
BUDGET_CAP_REASON_PRICE_DISABLED = "free_pool_price_disabled"
BUDGET_CAP_REASON_INTERACTIVE = "interactive_priority"
BUDGET_CAP_REASON_GATE_BUSY = "prefill_gate_busy"
BUDGET_CAP_REASON_CAPACITY_UNRESOLVED = "capacity_unresolved"
BUDGET_CAP_REASON_CAPACITY_NOT_ABOVE = "capacity_not_above_flat_cap"
BUDGET_CAP_REASON_CAP_DISABLED = "cap_disabled"
BUDGET_CAP_REASON_POLICY_OFF = "policy_off"


def _free_pool_deadline_price_enabled(config: dict | None) -> bool:
    """Whether a free prefill gate may price up to the deadline capacity."""
    try:
        server_cfg = config.get("server", config) if isinstance(config, dict) else {}
        if isinstance(server_cfg, dict) and FREE_POOL_DEADLINE_PRICE_KEY in server_cfg:
            return bool(server_cfg[FREE_POOL_DEADLINE_PRICE_KEY])
        if isinstance(config, dict) and FREE_POOL_DEADLINE_PRICE_KEY in config:
            return bool(config[FREE_POOL_DEADLINE_PRICE_KEY])
    except Exception:  # pragma: no cover - defensive
        return False
    return False


def _is_interactive_priority(priority: str | None) -> bool:
    """True for the priority class that must keep the flat cold cap.

    ``high`` never queues and is the latency-sensitive class the flat cap exists
    to protect, so raising its ceiling would buy local share with exactly the
    interactive wait the cap was sized to avoid.
    """
    try:
        from proxy.priority import PRIORITY_HIGH, parse_priority

        return parse_priority(priority) == PRIORITY_HIGH
    except Exception:
        return str(priority or "").strip().lower() == "high"


def evaluate_admission(
    config: dict | None,
    model: str | None,
    prompt_tokens: int,
    cached_ratio: float,
    priority: str | None = None,
    *,
    busy_slots: int = 0,
    in_flight_prefills: int | None = None,
    occupant_prefill_seconds: float | None = None,
    occupant_verified_idle: bool = False,
    contended: bool | None = None,
    capacity_admitted: bool = False,
    residency_measured: bool | None = None,
    measured_n_past: int | None = None,
    gate_cached_ratio: float | None = None,
    gate_new_tokens: int | None = None,
    free_slot: bool = False,
) -> AdmissionDecision:
    """Decide whether a local dispatch can finish inside the wait budget.

    Two independent bounds, both enforced when the policy is ``reject``:

    1. **Budget bound (LP-0MVGDUV5E005UWBQ).** The *projected wait*
       (own prefill plus the remaining service of the occupied prefill
       gate, :func:`projected_wait_seconds`) is compared against the wait
       budget (``contention_queue_max_wait_seconds``).

    2. **Deadline bound (LP-0MVKUKEU80022C3U).** The projected time to first
       byte — own-prefill ETA plus the occupied gate — is compared against
       ``local_prefill_deadline_seconds`` (default
       ``DEFAULT_PREFILL_DEADLINE_SECONDS``). When it would
       exceed the deadline the guard refuses so we never start a dispatch
       that the deadline will later cancel. Including the occupancy term is
       the LP-0MVOFVCA2008DQVE residual fix: a warm 7 s prompt admitted
       behind a 120 s occupant was cancelled with zero prefill progress.

    *busy_slots* is the number of occupied gate slots ahead of this request
    (``max(generating concurrency, prefills in flight)``); *in_flight_prefills*
    is the in-flight PREFILL count, which is what the occupancy term is costed
    against when the caller supplies it — a decoder-only neighbour does not
    occupy the serialised prefill gate (LP-0MVXWQQ20002HAX4). ``None`` (the
    default) means the caller did not observe the prefill gate, so
    ``busy_slots`` keeps its historical meaning. It is also carried for the
    decision log so an unobservable-progress gate is diagnosable (AC4/AC6).
    *occupant_prefill_seconds* is the measured
    remaining prefill service read from the occupants' own dispatch records
    (raises, never lowers, the symmetric occupancy floor).

    *contended* (LP-0MVS9Y76R004B5M8) selects the co-residency calibration
    window for the own-prefill term: ``None`` (default) derives it from the
    admission — ``busy_slots >= 1`` prices from the contended window when it
    is calibrated and falls back to the solitary window when it is not
    (``rate_bucket=contended|solitary|solitary_fallback`` on the decision);
    an explicit value overrides the derivation.

    *capacity_admitted* (LP-0MVXWQQ20002HAX4) marks a request the capacity
    gate (:func:`proxy.capacity_admission.evaluate_capacity_admission`) has
    already admitted against MEASURED idle slot-time. That gate has priced the
    request's projected slot-seconds and enforced the same deadline bound, so
    the flat cold-prefill token cap — a static proxy for the same cost — must
    not override it; the measured bounds below still apply unchanged. Every
    other path keeps the flat cap, so the documented protection for the idle
    bypass is preserved and disabling the capacity gate is a complete
    rollback.

    ``gate_occupancy`` (reported on the decision and the log line) is the
    in-flight PREFILL count capped by the prefill cap — the gate that is
    actually serialised (``local_max_concurrent_prefills``). The *wait* term
    is costed against it only under the opt-in free-gate rung
    (``local_admission_guard_free_gate_deadline_budget``); with the rung off
    (shipped) the occupancy term keeps its historical ``busy_slots`` meaning,
    so a decoder-only neighbour is charged exactly as before. The field is
    always reported so the difference between "the pool is generating" and
    "the prefill gate is busy" is legible from the log.

    Fail-open by construction: the guard is inert (``admit=True``) when the
    policy is ``off``, the bucket is not yet calibrated, or **no bound can be
    resolved at all** (no queue-wait budget *and* neither the deadline nor the
    deadline-relative safety budget enabled). Only a calibrated projected
    wait, or a calibrated ETA, that exceeds a bound refuses admission, and only
    when the policy is ``reject`` (``observe`` logs the same verdict without
    refusing).

    ``high`` priority is bounded exactly like every other priority
    (LP-0MVZF3JZ9009LTN2): it never queues, so only the queue-wait comparison
    is inapplicable — the prefill deadline and the safety budget still apply,
    because those are what actually cancel an accepted dispatch.

    *residency_measured* (LP-0MW957RB3000ER79) is the caller's residency
    signal for the deadline token capacity. ``True`` prices this request's
    **measured new tokens** (``prompt * (1 - cached_ratio)``); ``False`` prices
    the **whole prompt cold** because residency is unmeasured (the predicted
    warm ratio is not evidence); ``None`` (the default) leaves the capacity
    bound inert, preserving the byte-for-byte legacy behaviour for callers
    that have no residency signal. When the capacity is calibrated and the
    priced tokens exceed it, the request is refused with the distinct
    :data:`REASON_DEADLINE_CAPACITY` before the calibration-dependent bounds,
    because a request that is itself too large cannot be healed by waiting
    (AC1/AC2/AC3).

    *measured_n_past* (LP-0MWRQ6LSV009DVP4 AC1) is the session's **measured**
    resident prefix (``n_past_actual``) resolved by the caller from the cached
    residency view, or ``None`` when no measured source exists
    (``session_slot`` with an unknown size, ``non_resident``, ``unknown``, a
    stale view, or the ``predicted`` rollback). When
    ``server.local_eta_pricing_basis`` is ``measured`` (the default) and it is
    not ``None``, ``new_tokens`` is priced from
    ``min(measured_n_past, prompt_tokens)`` — the real prefill work — instead
    of the predicted ratio; when it is ``None`` and the caller marked the
    residency unmeasured (``residency_measured is False``), the prompt is
    priced at the conservative assumed ratio (whole prompt cold, the explicit
    under-forecast bound) rather than the assumed-warm prediction
    (LP-0MWM0CT2J006H0RX). The decision reports the basis
    (``eta_pricing_basis``) and the priced ratio (``eta_pricing_ratio``) so the
    stamped dispatch evidence and ``prefill_eta_accuracy`` score the enforced
    figure. ``predicted`` ignores both entirely (the byte-for-byte rollback).

    *gate_cached_ratio* / *gate_new_tokens* are the routing gate's
    confirmation for this same prompt (LP-0MXUAJRHO005ROMN): when the guard
    resolved a measured prefix but its price is implausibly small against
    gate-confirmed warm cache (gate ratio >= :data:`GATE_WARM_CACHE_RATIO`)
    and charges more new tokens than the gate, the gate's price governs
    instead. Reconciliation applies ONLY when the guard actually resolved a
    measured resident prefix — an unmeasured prompt keeps the documentary
    cold pricing (LP-0MWM0CT2J006H0RX), and the ``predicted`` rollback
    disables it byte-for-byte. The decision reports both estimators'
    ``new_tokens`` and which source governed.

    *free_slot* (LP-0MXBETZGJ004QT8G) marks the direct (free-slot) dispatch
    path: the caller found a free local slot and will dispatch immediately
    rather than queue for a slot. With the free-gate deadline-bound rung on
    (``local_admission_guard_free_gate_deadline_budget``), that path is bounded
    by the deadline-relative safety budget even when one in-flight prefill
    occupies the serialised prefill gate (``gate_occupancy == 1``) — the
    request waits only behind that occupant, not in the queue. The queue-entry
    path (``free_slot=False``) and a legacy caller that did not observe the
    gate keep the queue-wait bound unchanged.
    """
    guard_cfg = resolve_config(config)
    # Deadline token capacity (LP-0MW957RB3000ER79). Initialised inert and
    # computed after the policy gate so ``policy: off`` never evaluates it.
    capacity = DeadlineCapacity(
        tokens=None,
        cold_ms_per_token=None,
        calibrated=False,
        deadline_seconds=float(guard_cfg.prefill_deadline_seconds or 0.0),
    )
    capacity_basis = (
        "legacy" if residency_measured is None
        else ("measured" if residency_measured else "cold")
    )
    capacity_priced_tokens = 0

    try:
        ratio = min(1.0, max(0.0, float(cached_ratio or 0.0)))
    except (TypeError, ValueError):
        ratio = 0.0
    # Measured-basis pricing (LP-0MWRQ6LSV009DVP4 AC1). When a measured resident
    # prefix is supplied (the guard resolved it from the cached residency view)
    # and the configured basis is ``measured`` (default), price ``new_tokens``
    # from ``min(n_past_actual, estimated_tokens)`` instead of the predicted
    # ratio. When residency is explicitly UNMEASURED for this prompt
    # (``residency_measured is False`` and no measured prefix was resolved),
    # price it at the conservative assumed ratio — the whole prompt cold
    # (LP-0MWM0CT2J006H0RX) — instead of trusting an assumed-warm prediction: a
    # predicted/credited ratio is not evidence (group-2's 43 319-token prompt
    # was priced 99.5 % warm from a prior-turn ratio and stalled the full
    # deadline). ``residency_measured is None`` is the legacy no-signal path and
    # keeps the predicted ratio; ``predicted`` (the rollback) ignores the
    # measurement and the conservative assumption entirely, so the pre-change
    # numbering is byte-for-byte.
    priced_ratio = ratio
    eta_basis = ETA_PRICING_BASIS_PREDICTED
    priced_new_tokens: int | None = None
    if guard_cfg.eta_pricing_basis == ETA_PRICING_BASIS_MEASURED:
        try:
            measured = None if measured_n_past is None else max(0, int(measured_n_past))
        except (TypeError, ValueError):
            measured = None
        try:
            estimated = max(0, int(prompt_tokens or 0))
        except (TypeError, ValueError):
            estimated = 0
        if measured is not None and estimated > 0:
            reusable = min(measured, estimated)
            priced_ratio = min(1.0, max(0.0, reusable / float(estimated)))
            priced_new_tokens = max(0, estimated - reusable)
            eta_basis = ETA_PRICING_BASIS_MEASURED
        elif residency_measured is False:
            priced_ratio = ASSUMED_UNMEASURED_CACHED_RATIO
    if priced_new_tokens is not None:
        new_tokens = priced_new_tokens
    else:
        try:
            new_tokens = max(
                0, int(round(float(prompt_tokens or 0) * (1.0 - priced_ratio)))
            )
        except (TypeError, ValueError):
            new_tokens = 0
    try:
        prompt_token_count = max(0, int(prompt_tokens or 0))
    except (TypeError, ValueError):
        prompt_token_count = 0
    # Gate/guard pricing reconciliation (LP-0MXUAJRHO005ROMN): a gate that has
    # proven this prompt warm (cached_ratio >= 0.9) must not be disagreed with
    # by a guard measurement that is implausibly small (e.g. the recorded
    # 2026-12-18 case: gate new_tokens=4, guard measured prefix=4 tokens out
    # of 34 219 => guard new_tokens=34 215 refused against the 25 000 cap).
    # The guard's own residency signal still has to exist: an unmeasured
    # prompt keeps cold pricing (LP-0MWM0CT2J006H0RX), and the predicted
    # rollback ignores the measured basis entirely (byte-for-byte).
    guard_new_tokens = new_tokens
    gate_ratio_value: float | None = None
    gate_new_value: int | None = None
    new_tokens_source = NEW_TOKENS_SOURCE_GUARD
    if gate_cached_ratio is not None:
        try:
            raw_gate_ratio = float(gate_cached_ratio)
        except (TypeError, ValueError):
            raw_gate_ratio = float("nan")
        if math.isfinite(raw_gate_ratio):
            gate_ratio_value = min(1.0, max(0.0, raw_gate_ratio))
            if gate_new_tokens is not None:
                try:
                    gate_new_value = max(
                        0, min(prompt_token_count, int(gate_new_tokens))
                    )
                except (TypeError, ValueError):
                    gate_new_value = None
            if gate_new_value is None:
                gate_new_value = max(
                    0, int(prompt_token_count * (1.0 - gate_ratio_value))
                )
    if (
        eta_basis == ETA_PRICING_BASIS_MEASURED
        and measured_n_past is not None
        and gate_ratio_value is not None
        and gate_ratio_value >= GATE_WARM_CACHE_RATIO
        and gate_new_value is not None
        and new_tokens > gate_new_value + GATE_RECONCILE_MIN_TOKEN_GAP
    ):
        priced_ratio = gate_ratio_value
        new_tokens = gate_new_value
        new_tokens_source = NEW_TOKENS_SOURCE_GATE
    # Pricing basis (LP-0MXHNW6BQ009JO2B AC2/AC5): derived from the existing
    # ``eta_pricing_basis`` / ``capacity_basis`` machinery — no second pricing
    # model. A measured prefix prices it; otherwise a residency the caller
    # marked unmeasured (``capacity_basis == cold``) is a cold assumption, and
    # every other predicted-ratio price reports ``predicted``.
    if eta_basis == ETA_PRICING_BASIS_MEASURED:
        pricing_basis = PRICING_BASIS_MEASURED
    elif capacity_basis == "cold":
        pricing_basis = PRICING_BASIS_COLD_ASSUMED
    else:
        pricing_basis = PRICING_BASIS_PREDICTED
    cold_budget_tokens = int(guard_cfg.cold_prefill_budget_tokens)
    # The coded term the price is built from (LP-0MWLZGI7B0097D15): the exact
    # ``prompt_tokens * priced_ratio`` that :func:`estimate_prefill_seconds`
    # multiplies by ``coded_ms_per_token``, so the two per-token terms and the
    # intercept reconstruct ``eta_prefill_s`` from the decision and the log
    # line alone. Reported only where the prompt was actually costed (see the
    # ``AdmissionDecision`` field docs).
    coded_tokens = prompt_token_count * priced_ratio

    try:
        occupancy = max(0, int(busy_slots or 0))
    except (TypeError, ValueError):
        occupancy = 0
    try:
        in_flight = max(0, int(in_flight_prefills or 0))
    except (TypeError, ValueError):
        in_flight = 0
    # The PREFILL gate ahead of this request. ``in_flight_prefills is None``
    # means the caller did not observe the prefill gate (a legacy call site),
    # so ``busy_slots`` keeps its historical meaning. Reported on every
    # decision; it drives the wait term only under the opt-in free-gate rung.
    gate_occupancy = (
        occupancy if in_flight_prefills is None else min(occupancy, in_flight)
    )

    # The effective cold-prefill budget (LP-0MXMI4WQ7006KYS4 / LP-0MXNUGADE008126B).
    # Declared before the closures so the inert decisions report the budget that
    # was actually compared — an inert line used to show the flat cap even when a
    # free-pool deadline price had raised it (and the rule was invisible in the
    # log).
    budget_cap_tokens: int | None = None
    free_pool_deadline_price = False
    budget_cap_reason = BUDGET_CAP_REASON_POLICY_OFF

    def _inert(reason: str, eta: float | None = None, budget: float | None = None,
               coeffs: Coefficients | None = None,
               projected: ProjectedWait | None = None) -> AdmissionDecision:
        adjudicated = (
            coeffs
            if coeffs is not None
            else (projected.coefficients if projected else None)
        )
        return AdmissionDecision(
            admit=True,
            reason=reason,
            eta_prefill_seconds=eta,
            budget_seconds=budget,
            bound_seconds=budget,
            policy=guard_cfg.policy,
            calibrated=bool(coeffs.calibrated) if coeffs else False,
            samples=coeffs.samples if coeffs else 0,
            projected_wait_seconds=(
                projected.projected_seconds if projected else None
            ),
            eta_occupancy_seconds=(
                projected.occupancy_seconds if projected else None
            ),
            busy_slots=occupancy,
            in_flight_prefills=in_flight,
            gate_occupancy=gate_occupancy,
            prefill_deadline_seconds=guard_cfg.prefill_deadline_seconds,
            new_tokens=new_tokens,
            estimated_tokens=prompt_token_count,
            budget_tokens=(
                budget_cap_tokens
                if budget_cap_tokens is not None
                else guard_cfg.cold_prefill_budget_tokens
            ),
            cold_budget_tokens=cold_budget_tokens,
            pricing_basis=pricing_basis,
            free_pool_deadline_price=free_pool_deadline_price,
            budget_cap_reason=budget_cap_reason,
            deadline_budget_seconds=_deadline_budget_seconds(guard_cfg),
            rate_bucket=adjudicated.rate_bucket if adjudicated else "solitary",
            contended_samples=(
                adjudicated.contended_samples if adjudicated else 0
            ),
            cold_samples=adjudicated.cold_samples if adjudicated else 0,
            occupant_hold_seconds=(
                projected.measured_occupancy_seconds if projected else None
            ),
            occupant_verified_idle=(
                projected.occupant_verified_idle
                if projected
                else bool(occupant_verified_idle)
            ),
            eta_pricing_basis=eta_basis,
            eta_pricing_ratio=priced_ratio,
            gate_cached_ratio=gate_ratio_value,
            gate_new_tokens=gate_new_value,
            guard_new_tokens=guard_new_tokens,
            new_tokens_source=new_tokens_source,
            base_prefill_ms=(
                adjudicated.base_prefill_ms if adjudicated else 0.0
            ),
            # The priced components travel with the coeffs that produced
            # ``eta``: an inert decision that still costed the prompt (an
            # uncalibrated bucket priced from the defaults) stays reconcilable,
            # while a never-priced inert decision reports zeros.
            coded_tokens=coded_tokens if adjudicated is not None else 0.0,
            coded_ms_per_token=(
                adjudicated.coded_ms_per_token if adjudicated else 0.0
            ),
            prefill_ms_per_token=(
                adjudicated.prefill_ms_per_token if adjudicated else 0.0
            ),
            deadline_capacity_tokens=capacity.tokens,
            deadline_capacity_calibrated=capacity.calibrated,
            cold_ms_per_token=capacity.cold_ms_per_token,
            capacity_basis=capacity_basis,
            capacity_priced_tokens=capacity_priced_tokens,
        )

    def _capacity_refusal() -> AdmissionDecision:
        """Build the deadline-token-capacity refusal decision.

        A request whose cold basis exceeds the capacity cannot be served
        locally at all, so the verdict is ``too_large`` and, like the flat
        cold-prefill cap, carries the token evidence instead of a priced ETA
        (``observe`` logs it without refusing).
        """
        return AdmissionDecision(
            admit=guard_cfg.policy == POLICY_OBSERVE,
            reason=REASON_DEADLINE_CAPACITY,
            eta_prefill_seconds=None,
            budget_seconds=wait_budget_seconds(config, priority),
            policy=guard_cfg.policy,
            calibrated=True,
            samples=0,
            projected_wait_seconds=None,
            eta_occupancy_seconds=None,
            busy_slots=occupancy,
            in_flight_prefills=in_flight,
            gate_occupancy=gate_occupancy,
            prefill_deadline_seconds=guard_cfg.prefill_deadline_seconds,
            new_tokens=new_tokens,
            estimated_tokens=prompt_token_count,
            budget_tokens=(
                budget_cap_tokens
                if budget_cap_tokens is not None
                else guard_cfg.cold_prefill_budget_tokens
            ),
            cold_budget_tokens=cold_budget_tokens,
            pricing_basis=pricing_basis,
            free_pool_deadline_price=free_pool_deadline_price,
            budget_cap_reason=budget_cap_reason,
            deadline_budget_seconds=_deadline_budget_seconds(guard_cfg),
            eta_pricing_basis=eta_basis,
            eta_pricing_ratio=priced_ratio,
            gate_cached_ratio=gate_ratio_value,
            gate_new_tokens=gate_new_value,
            guard_new_tokens=guard_new_tokens,
            new_tokens_source=new_tokens_source,
            deadline_capacity_tokens=capacity.tokens,
            deadline_capacity_calibrated=capacity.calibrated,
            cold_ms_per_token=capacity.cold_ms_per_token,
            capacity_basis=capacity_basis,
            capacity_priced_tokens=capacity_priced_tokens,
        )

    if guard_cfg.policy == POLICY_OFF:
        return _inert("policy_off")
    # Cold-prefill budget (LP-0MVN4LBZ500281Z7, parent AC1): a FLAT cap on the
    # new (uncached) tokens, checked BEFORE every other bound so it can never
    # be skipped — not by an uncalibrated bucket, not by a zero wait budget
    # (``high`` priority), not by the idle/economic bypass. It prices GPU
    # compute, not queue patience, so it is calibration-independent.
    #
    # Free-pool deadline price (LP-0MXMI4WQ7006KYS4 AC1/AC2/AC4): the flat cap is
    # ~1.8x tighter than the deadline it protects (25 000 tokens vs 46 153 from
    # 171 s at the logged cold rate), and measured 2026-12-14 every remaining
    # lost-local promotion was `too_large` while 68 % of size refusals happened
    # with `busy_slots=0` — a prefill started there blocks nothing. When the
    # PREFILL gate is FREE and the caller is NON-INTERACTIVE, the deadline-derived
    # price is the honest bound: it is what the deadline actually affords.
    #
    # The gate test keys on the prefill gate (``in_flight_prefills`` and
    # ``gate_occupancy``), NOT on ``busy_slots`` (LP-0MXUAJS6G005RHW3): a slot
    # running a decode is busy but not prefilling — prefills are serialised and
    # decoding is not — so it blocks no prefill gate. Requiring ``busy_slots=0``
    # made the rung dead on every line with a decoder neighbour: production
    # 2026-12-19 showed alternating lines on one session, `busy_slots=0` raising
    # the cap to 46 153 and `busy_slots=1 in_flight_prefills=0 gate_occupancy=0`
    # falling back to 25 000 and refusing 30 869-token prompts. A legacy caller
    # that does not report ``in_flight_prefills`` keeps the old occupancy rule
    # because ``gate_occupancy`` then equals ``busy_slots``.
    #
    # Three guards keep it from becoming a general cap raise:
    #  * only a free prefill gate (`in_flight` and `gate_occupancy` zero) — a
    #    genuinely prefill-busy request keeps the flat cap, so nothing is queued
    #    behind a bigger prefill;
    #  * only a non-interactive priority — ``high`` keeps the flat cap whatever
    #    the pool state;
    #  * the derived number is what is used, never a constant; it comes from
    #    the cold window when calibrated, otherwise from the same default rate
    #    the guard prices cold prompts with (LP-0MXOF6MMF003ZGCB).
    # ``local_free_pool_deadline_price: false`` restores the flat cap everywhere.
    #
    # The deadline capacity is resolved once on every guard-decided request
    # (LP-0MXUAJS6G005RHW3 AC1/AC2), even when the cap is NOT raised, so the
    # decision line carries the number the flat cap was compared with and
    # ``budget_cap_reason`` names the guard that kept it flat. Before this the
    # refusal line reported `deadline_capacity_tokens=unknown budget_tokens=25000`
    # whenever the raise did not fire, which read as "capacity unresolvable"
    # whatever the real reason was.
    budget_cap_tokens = guard_cfg.cold_prefill_budget_tokens
    _capacity = deadline_capacity(model, prompt_tokens, config)
    capacity = _capacity
    if budget_cap_tokens <= 0:
        budget_cap_reason = BUDGET_CAP_REASON_CAP_DISABLED
    elif not _free_pool_deadline_price_enabled(config):
        budget_cap_reason = BUDGET_CAP_REASON_PRICE_DISABLED
    elif _is_interactive_priority(priority):
        budget_cap_reason = BUDGET_CAP_REASON_INTERACTIVE
    elif in_flight != 0 or gate_occupancy != 0:
        budget_cap_reason = BUDGET_CAP_REASON_GATE_BUSY
    elif not _capacity.tokens:
        budget_cap_reason = BUDGET_CAP_REASON_CAPACITY_UNRESOLVED
    # LP-0MXOF6MMF003ZGCB: an UNCALIBRATED capacity is used here too. The
    # cold window has never reached min_samples in this workload (max 3
    # samples in the whole log history vs 5), so requiring calibration made
    # this rule permanently dead. The rate an uncalibrated capacity uses is
    # the default 3.9 ms/token — the same rate the guard already prices
    # cold prompts with (`cold_ms_per_token=3.9000` on every cold line) — so
    # this is the rate-consistent deadline price, not a guess. AC5 still
    # holds in the other direction: `capacity_exceeded` requires
    # `capacity.calibrated`, so an uncalibrated capacity can never *refuse*
    # — it may only raise this cap, and only on a free, non-interactive gate.
    elif int(_capacity.tokens) > budget_cap_tokens:
        budget_cap_tokens = int(_capacity.tokens)
        free_pool_deadline_price = True
        budget_cap_reason = BUDGET_CAP_REASON_RAISED
        # Keep the decision's capacity fields consistent with the cap
        # it just used (LP-0MXON3884004OD66): `deadline_capacity_tokens`
        # is otherwise filled by a later, separate computation that is
        # skipped on this path, so the line said `budget_tokens=46153`
        # beside `deadline_capacity_tokens=unknown`.
        capacity = _capacity
    else:
        budget_cap_reason = BUDGET_CAP_REASON_CAPACITY_NOT_ABOVE
    if (
        budget_cap_tokens > 0
        and new_tokens > budget_cap_tokens
        and not capacity_admitted
    ):
        return AdmissionDecision(
            admit=guard_cfg.policy == POLICY_OBSERVE,
            reason="prefill_budget_exceeded",
            eta_prefill_seconds=None,
            budget_seconds=wait_budget_seconds(config, priority),
            policy=guard_cfg.policy,
            calibrated=False,
            samples=0,
            projected_wait_seconds=None,
            eta_occupancy_seconds=None,
            busy_slots=occupancy,
            in_flight_prefills=in_flight,
            gate_occupancy=gate_occupancy,
            prefill_deadline_seconds=guard_cfg.prefill_deadline_seconds,
            new_tokens=new_tokens,
            estimated_tokens=prompt_token_count,
            budget_tokens=budget_cap_tokens,
            cold_budget_tokens=cold_budget_tokens,
            pricing_basis=pricing_basis,
            # The capacity in scope — including the one the free-pool price just
            # used (LP-0MXOQYD96006WUYL): without it half the lines that prove
            # the rule fired reported `deadline_capacity_tokens=unknown`.
            deadline_capacity_tokens=capacity.tokens,
            deadline_capacity_calibrated=capacity.calibrated,
            cold_ms_per_token=capacity.cold_ms_per_token,
            deadline_budget_seconds=_deadline_budget_seconds(guard_cfg),
            eta_pricing_basis=eta_basis,
            eta_pricing_ratio=priced_ratio,
            gate_cached_ratio=gate_ratio_value,
            gate_new_tokens=gate_new_value,
            guard_new_tokens=guard_new_tokens,
            new_tokens_source=new_tokens_source,
            capacity_basis=capacity_basis,
            free_pool_deadline_price=free_pool_deadline_price,
            budget_cap_reason=budget_cap_reason,
        )
    # Deadline token capacity (LP-0MW957RB3000ER79). The bound is expressed in
    # cold tokens (``local_prefill_deadline_seconds * 1000 / cold_ms_per_token``)
    # and priced against the whole prompt when residency is unmeasured or the
    # measured new tokens when a measured prefill record exists. It is only
    # evaluated when the caller supplied a residency signal (``None`` keeps the
    # legacy behaviour byte-for-byte) and the cold window is calibrated
    # (``AC5`` fail-open). The refusal is a request-property (``too_large``)
    # bound: it overrides the *temporal* queue-budget reason, but the ordinary
    # deadline and deadline-relative safety bounds keep their own (already
    # binding) reason when they fire — in that case the capacity is redundant,
    # so reporting the deadline is the truthful attribution.
    capacity_exceeded = False
    if residency_measured is not None:
        try:
            whole_tokens = max(0, int(prompt_tokens or 0))
        except (TypeError, ValueError):
            whole_tokens = 0
        capacity_priced_tokens = new_tokens if residency_measured else whole_tokens
        capacity_exceeded = (
            capacity.tokens is not None
            and capacity.calibrated
            and capacity_priced_tokens > capacity.tokens
        )
    budget = wait_budget_seconds(config, priority)
    # No queue-wait budget means the caller never queues (``high`` priority, or
    # an unresolvable queue config): there is no queue wait to compare against,
    # so that one comparator is skipped. The prefill deadline and its
    # deadline-relative safety budget are a different question — they bound
    # every accepted dispatch, because they are what cancels it — so they are
    # still evaluated below (LP-0MVZF3JZ9009LTN2). Measured evidence: 43 of 126
    # ``prefill_deadline`` evictions in 24 h were ``priority=high`` with no bound
    # enforced at all (LP-0MVZ5WV6W008UO5F AC1).
    has_queue_budget = budget > 0.0
    # Co-residency selector (LP-0MVS9Y76R004B5M8): a contended admission
    # (occupied gate ahead) must be priced from the contended calibration
    # window when calibrated; an explicit override wins over the derivation.
    _contended = occupancy >= 1 if contended is None else bool(contended)
    # The gate the newcomer must wait for is the PREFILL gate: prefills are
    # serialised, decoding is not (LP-0MVXWQQ20002HAX4). A decoder-only
    # neighbour therefore contributes no occupancy term — its throughput cost
    # is already inside the contended rate bucket the own-ETA is priced from.
    # That correction is part of the OPT-IN free-gate rung
    # (``local_admission_guard_free_gate_deadline_budget``): with it off the
    # occupancy term keeps its historical ``busy_slots`` meaning byte-for-byte.
    wait_occupancy = (
        gate_occupancy
        if guard_cfg.free_gate_deadline_budget
        else occupancy
    )
    # Gate-consistency reconciliation (LP-0MXRHA5NO0051675): the measured
    # occupant term is the remaining service of the in-flight PREFILLS. Under
    # the free-gate rung the symmetric occupancy is already priced against the
    # observed prefill gate (``gate_occupancy``), and a never-queue class
    # (``high``: no queue budget) with an explicitly observed FREE gate
    # (``in_flight_prefills == 0``) has no prefill ahead of it — a stale or
    # marker-less foreign record must not price the free slot out of a
    # dispatch probe the gate observation says can start now.
    measured_occupancy_seconds = occupant_prefill_seconds
    if (
        not has_queue_budget
        and guard_cfg.free_gate_deadline_budget
        and in_flight_prefills is not None
        and gate_occupancy == 0
    ):
        measured_occupancy_seconds = 0.0
    projected = projected_wait_seconds(
        model,
        prompt_tokens,
        priced_ratio,
        wait_occupancy,
        config,
        occupant_prefill_seconds=measured_occupancy_seconds,
        contended=_contended,
        occupant_verified_idle=occupant_verified_idle,
    )
    coeffs = projected.coefficients
    eta = projected.own_prefill_seconds
    if not coeffs.calibrated:
        # A calibrated cold capacity still refuses an otherwise-inert prompt:
        # the capacity is derived from the cold window, independent of the
        # priced bucket's coefficient fit.
        if capacity_exceeded:
            return _capacity_refusal()
        return _inert("insufficient_samples", eta, budget, coeffs, projected)
    deadline = _admission_bound_seconds(guard_cfg)
    deadline_budget = _deadline_budget_seconds(guard_cfg)
    # A FREE prefill gate means the request never queues: its only wait is its
    # own prefill, so the deadline-relative safety budget is the honest bound
    # rather than the queue-wait budget (LP-0MVXWQQ20002HAX4). OPT-IN: the
    # queue budget keeps governing every admission unless the operator enables
    # ``local_admission_guard_free_gate_deadline_budget``, because the deadline
    # bound still admits the occasional prompt the measured deadline then
    # cancels (see ``docs/routing.md`` for the 20-admitted / 6-doomed replay
    # evidence).
    bound = budget
    # Free-gate deadline-bound rung (LP-0MVXWQQ20002HAX4): a request that never
    # queues is bounded by its own prefill against the deadline-relative
    # safety budget instead of the queue-wait budget. LP-0MXBETZGJ004QT8G: the
    # direct (free-slot) dispatch path also ``never queues`` for a slot when
    # one in-flight prefill occupies the serialised prefill gate
    # (``gate_occupancy == 1``) — the 429 -> 766 rise's refusals all carried
    # that shape and were refused by the queue bound with the safety budget
    # unused. The explicit direct-path marker and an observed gate
    # (``in_flight_prefills is not None``) scope the widening; the queue-entry
    # path and legacy callers keep the queue bound.
    if (
        guard_cfg.free_gate_deadline_budget
        and (
            gate_occupancy == 0
            or (
                free_slot
                and in_flight_prefills is not None
                and gate_occupancy == 1
            )
        )
        and deadline_budget > 0.0
    ):
        bound = max(bound, deadline_budget)
    if has_queue_budget:
        within = projected.projected_seconds <= bound
    else:
        # Nothing queues, so the queue-wait comparison is inapplicable; the
        # time bounds below are the governing comparators. With every bound
        # disabled (no queue budget, no deadline, no safety budget) nothing can
        # refuse the dispatch and the guard stays inert — the documented
        # rollback path keeps its exact pre-change meaning.
        if deadline <= 0 and deadline_budget <= 0.0:
            if capacity_exceeded:
                return _capacity_refusal()
            return _inert("no_budget")
        within = True
        # Report the bound actually enforced: the tighter time bound, since
        # ``budget_seconds`` stays 0 by definition for a never-queue dispatch.
        bound = deadline_budget if deadline_budget > 0.0 else deadline
    reason = "within_budget" if within else "eta_exceeds_budget"
    admit = within or guard_cfg.policy == POLICY_OBSERVE
    # Second independent bound: deadline check (LP-0MVKUKEU80022C3U).
    # If the projected TIME TO FIRST BYTE (own prefill + the occupied gate
    # ahead of it) reaches the prefill deadline we refuse *now* so we never
    # start a dispatch the deadline will later cancel. The own-prefill term
    # alone is not the wait a newcomer faces: with prefills serialised the
    # occupant's remaining prefill is spent inside the same deadline window
    # (LP-0MVOFVCA2008DQVE residual, measured 2026-10-25).
    # The deadline is the dominant reason when it fires (AC1) and, like
    # the budget bound, honours ``observe`` (log but never refuse).
    if deadline > 0 and projected.projected_seconds >= deadline:
        reason = "prefill_eta_exceeds_deadline"
        admit = guard_cfg.policy == POLICY_OBSERVE
    # Third bound, deadline-RELATIVE (LP-0MVN4LBZ500281Z7 / parent AC3): when a
    # budget is configured, a prompt must fit inside
    # ``budget_safety_fraction * local_prefill_deadline_seconds``, not merely
    # inside the deadline. This is what stops a prompt whose BAND is slow from
    # slipping past the flat token cap priced at the fast band's rate.
    if deadline_budget > 0.0 and eta > deadline_budget:
        reason = "prefill_eta_exceeds_safety_budget"
        admit = guard_cfg.policy == POLICY_OBSERVE
    # Deadline token capacity (LP-0MW957RB3000ER79): a request-property bound
    # overrides a temporal one. When the deadline or safety budget already
    # fires on the same cold price the capacity is redundant, so the deadline
    # reason is the truthful attribution; otherwise the capacity is the
    # binding constraint and gets its own distinct reason.
    if capacity_exceeded and reason not in (
        "prefill_eta_exceeds_deadline",
        "prefill_eta_exceeds_safety_budget",
    ):
        reason = REASON_DEADLINE_CAPACITY
        admit = guard_cfg.policy == POLICY_OBSERVE
    # Never-queue temporal deferral (LP-0MXRHA5NO0051675): ``high`` has no
    # queue-wait budget, so its historical ``budget_seconds`` is 0.0. When the
    # request's OWN prefill fits the deadline and its deadline-relative safety
    # budget but the projected wait (own prefill + the occupied gate ahead of
    # it) breaks the enforced bound, the refusal is a temporary WAIT rather
    # than a property of the prompt: report the waitable temporal reason with
    # the enforced bound as the budget, so a caller derives a real bounded
    # retry timer from the overshoot instead of seeing
    # ``prefill_eta_exceeds_deadline`` with ``budget_s=0.0`` (2026-12-17 02:35
    # dispatch-probe refusals). A prompt whose OWN prefill breaks the bound
    # keeps the existing deadline/safety reason — waiting cannot heal it.
    if (
        not has_queue_budget
        and reason
        in ("prefill_eta_exceeds_deadline", "prefill_eta_exceeds_safety_budget")
        and (deadline <= 0.0 or eta < deadline)
        and (deadline_budget <= 0.0 or eta <= deadline_budget)
    ):
        reason = "eta_exceeds_budget"
        positive_bounds = [b for b in (deadline, deadline_budget) if b > 0.0]
        if positive_bounds:
            budget = min(positive_bounds)
    return AdmissionDecision(
        admit=admit,
        reason=reason,
        eta_prefill_seconds=eta,
        budget_seconds=budget,
        bound_seconds=bound,
        policy=guard_cfg.policy,
        calibrated=True,
        samples=coeffs.samples,
        projected_wait_seconds=projected.projected_seconds,
        eta_occupancy_seconds=projected.occupancy_seconds,
        busy_slots=occupancy,
        in_flight_prefills=in_flight,
        gate_occupancy=gate_occupancy,
        prefill_deadline_seconds=deadline,
        new_tokens=new_tokens,
        estimated_tokens=prompt_token_count,
        budget_tokens=budget_cap_tokens,
        cold_budget_tokens=cold_budget_tokens,
        pricing_basis=pricing_basis,
        free_pool_deadline_price=free_pool_deadline_price,
        budget_cap_reason=budget_cap_reason,
        deadline_budget_seconds=deadline_budget,
        rate_bucket=coeffs.rate_bucket,
        contended_samples=coeffs.contended_samples,
        cold_samples=coeffs.cold_samples,
        occupant_hold_seconds=projected.measured_occupancy_seconds,
        occupant_verified_idle=projected.occupant_verified_idle,
        eta_pricing_basis=eta_basis,
        eta_pricing_ratio=priced_ratio,
        gate_cached_ratio=gate_ratio_value,
        gate_new_tokens=gate_new_value,
        guard_new_tokens=guard_new_tokens,
        new_tokens_source=new_tokens_source,
        base_prefill_ms=coeffs.base_prefill_ms,
        coded_tokens=coded_tokens,
        coded_ms_per_token=coeffs.coded_ms_per_token,
        prefill_ms_per_token=coeffs.prefill_ms_per_token,
        deadline_capacity_tokens=capacity.tokens,
        deadline_capacity_calibrated=capacity.calibrated,
        cold_ms_per_token=capacity.cold_ms_per_token,
        capacity_basis=capacity_basis,
        capacity_priced_tokens=capacity_priced_tokens,
    )


def _deadline_budget_seconds(guard_cfg: GuardConfig) -> float:
    """``budget_safety_fraction * prefill_deadline_seconds`` (0 = disabled).

    Single source of truth for the deadline-relative budget: the admission
    guard, the decision log and the rejection headers all read it, so the
    advertised threshold can never drift from the enforced one.
    """
    if guard_cfg.budget_safety_fraction <= 0.0:
        return 0.0
    if guard_cfg.prefill_deadline_seconds <= 0.0:
        return 0.0
    return guard_cfg.budget_safety_fraction * guard_cfg.prefill_deadline_seconds


def _strict_non_negative_float(value: object) -> float | None:
    """``value`` as a finite non-negative float, else ``None`` (no fallback).

    ``_float_setting`` substitutes a *default* for anything it cannot read,
    which is right for a hot-path setting but wrong for the benefit gate's
    comparator: a defaulted deadline would manufacture a budget the operator
    never configured. This variant reports "unusable" instead.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number < 0.0:
        return None
    return number


def prefill_deadline_budget_seconds(config: dict | None) -> float | None:
    """The request's own prefill-deadline budget (seconds) — parent AC1/AC3.

    Public single source of truth for the comparator the measured-cache
    benefit gate (``proxy.measured_cache_abort``) prices against: the
    admission guard's
    ``budget_safety_fraction * local_prefill_deadline_seconds`` (the derivation
    is stated once, in ``proxy/config.yaml`` at
    ``local_admission_guard_budget_safety_fraction``), falling back to the bare
    ``local_prefill_deadline_seconds`` when the fraction is explicitly ``0``
    (the documented "no safety margin" rollback — *not* a disabled budget).
    Both the advertised threshold and the enforced one come from here, so they
    can never drift.

    Returns ``None`` when the budget is unusable: either key absent, empty, a
    bool/string that is not numeric, NaN/inf, or negative — and a deadline of
    ``0`` (which the deadline backstop itself treats as disabled). Fail-open
    is the caller's job: an unusable budget must never manufacture an abort.
    """
    guard_cfg = resolve_config(config)
    server_cfg = _server_config(config)
    deadline = _strict_non_negative_float(server_cfg.get(PREFILL_DEADLINE_KEY))
    fraction = _strict_non_negative_float(
        server_cfg.get(BUDGET_SAFETY_FRACTION_KEY)
    )
    if deadline is None or deadline <= 0.0 or fraction is None or fraction > 1.0:
        return None
    budget = _deadline_budget_seconds(guard_cfg)
    if budget > 0.0:
        return budget
    # A fraction of 0 is the documented rollback ("no safety margin"), not a
    # disabled comparator: compare against the bare deadline.
    return guard_cfg.prefill_deadline_seconds


# ---------------------------------------------------------------------------
# Published estimate for /llama/local/status
# ---------------------------------------------------------------------------

def reference_tokens(model: str | None, config: dict | None = None) -> int:
    """Prompt size to cost for the published cache-cold bound.

    A robust statistic of recently served traffic keeps the published number
    truthful without letting one outlier define it
    (LP-0MVSD5RJW008F1IB AC4): the reference is the **median** of the last
    ``local_admission_guard_reference_window_samples`` (default 20) observed
    dispatch prompt sizes for *model*, capped by
    ``local_admission_guard_reference_max_tokens`` when set. A single 119K
    dispatch therefore cannot pin the published bound for the rest of the
    window, while the typical prompt drives it.

    Rollback (documented, no code change):
    ``local_admission_guard_reference_window_samples: 0`` restores the
    pre-change behaviour byte-for-byte (the single most recent dispatch size),
    and leaving ``local_admission_guard_reference_max_tokens`` absent/0 leaves
    the reference uncapped. Without any observed dispatch the configured
    ``local_admission_guard_reference_tokens`` (default 32k) is used.
    """
    guard_cfg = resolve_config(config)
    model_key = str(model or "").strip()
    observed = 0
    try:
        window = int(guard_cfg.reference_window_samples or 0)
        if window > 0:
            history = _recent_prompt_tokens.get(model_key)
            if history:
                recent = sorted(float(v) for v in list(history)[-window:])
                observed = int(round(_median(recent)))
        else:
            # Documented rollback: the single most recent dispatch size.
            observed = int(_last_prompt_tokens.get(model_key, 0) or 0)
    except (TypeError, ValueError):
        observed = 0
    tokens = observed if observed > 0 else int(guard_cfg.reference_tokens)
    ceiling = int(guard_cfg.reference_max_tokens or 0)
    if ceiling > 0:
        tokens = min(tokens, ceiling)
    return max(1, tokens)


def per_slot_prefill_eta_seconds(
    model: str | None,
    context_tokens: int | None,
    config: dict | None = None,
) -> float | None:
    """Calibrated prefill cost of one slot's loaded context (AC3).

    Published per-slot on ``/llama/local/status`` (LP-0MVGDUVGE0024YAI AC3):
    the single source of truth is the shared calibration this module owns, so
    the status endpoint never grows a second estimator. Returns ``None``
    rather than a misleading ``0`` when the slot's prompt progress is unknown
    (modern llama.cpp builds dropped ``n_past``/``n_prompt_tokens_processed``)
    or not positive — a prefill whose size cannot be observed must not be
    presented as free.
    """
    try:
        tokens = int(context_tokens or 0)
    except (TypeError, ValueError):
        return None
    if tokens <= 0:
        return None
    try:
        seconds, _coeffs = estimate_prefill_seconds(model, tokens, 0.0, config)
    except Exception:  # pragma: no cover - defensive
        return None
    return round(seconds, 1)


def status_estimate(
    config: dict | None,
    model: str | None,
    total_slots: int = 0,
    available_slots: int = 0,
    active_queries: int = 0,
) -> dict:
    """Published prefill/queue ETA for ``/llama/local/status``.

    ``prefill_eta_seconds`` is the cost of prefilling the reference prompt
    (assumed cache-cold — the conservative case) and is labelled as such:
    ``prefill_eta_kind`` (``reference_cold_bound``),
    ``prefill_eta_assumed_cached_ratio`` (``0.0``) and
    ``prefill_eta_reference_tokens`` publish the semantics and the reference
    size next to the number (LP-0MVSD5RJW008F1IB AC2), so the bound can never
    be mistaken for the caller's own request cost. ``queue_eta_seconds`` is
    what a *newcomer* would wait before its first byte: the reference prefill
    repeated for every currently occupied slot, plus its own prefill. It is
    computed by the same :func:`projected_wait_seconds` the admission guard
    uses, so the published number and the enforced verdict cannot drift apart
    (LP-0MVICD2YW004DJPV AC2).

    **Two budgets, published under different names** (LP-0MXAH59SM005A8LL).
    They answer different questions and are never interchangeable:

    * ``prefill_budget_seconds`` (and its explicit alias
      ``prefill_queue_wait_budget_seconds``) is the **queue-wait budget**: how
      long a *default-priority* caller is paced against before it should
      defer (``contention_queue_max_wait_seconds``). ``budget_priority`` says
      which priority that number applies to (``"default"``); a ``high``
      priority session never queues, so its queue budget is ``0``. Both are
      ``None`` when no budget is resolvable — never a fabricated ``0``.
    * ``prefill_admission_budget_seconds`` is the **admission bound**: the
      projected wait at or above which :func:`evaluate_admission` itself
      refuses (today the prefill deadline, ``local_prefill_deadline_seconds``).
      It is the bound that governs a caller whose queue-wait comparison is
      inapplicable (one that never queues), and the tighter of the two numbers
      is the effective bound for a queuing caller. It is read from the same
      helper the guard compares against (:func:`admission_budget_seconds`), so
      a config change moves the published bound and the enforced threshold
      together. ``None`` when the bound is disabled or unresolvable.

    Fail-open: any error yields ``None`` fields rather than a broken payload.
    """
    try:
        tokens = reference_tokens(model, config)
        try:
            total = int(total_slots or 0)
            available = int(available_slots or 0)
            active = int(active_queries or 0)
        except (TypeError, ValueError):
            total, available, active = 0, 0, 0
        if total > 0:
            busy = max(0, total - available)
        else:
            busy = max(0, active)
        # Co-residency (LP-0MVS9Y76R004B5M8): a newcomer behind an occupied
        # gate is itself contended, so the own-prefill term is priced from the
        # contended window when it is calibrated (exactly as the admission
        # guard derives it from ``busy_slots >= 1``), so the published ETA and
        # the enforced verdict cannot drift apart.
        queue_eta = projected_wait_seconds(
            model, tokens, 0.0, busy, config, contended=busy >= 1
        )
        eta = queue_eta.own_prefill_seconds
        coeffs = queue_eta.coefficients
        # The admission guard's own budget (the contention-queue max wait, 0
        # for high-priority that never queues): the same number a dispatcher
        # must pace a session against (LP-0MVGDUVGE0024YAI AC3). ``None``
        # when no budget is resolvable, never a fabricated ``0``.
        try:
            budget = wait_budget_seconds(config)
        except Exception:  # pragma: no cover - defensive
            budget = 0.0
        budget_published = round(float(budget), 1) if float(budget) > 0 else None
        # The ADMISSION bound (LP-0MXAH59SM005A8LL): the projected wait the
        # guard itself refuses at/above, read from the same helper the guard
        # compares against (``local_prefill_deadline_seconds``), so the
        # published bound and the enforced threshold cannot drift. ``None``
        # when the bound is disabled/unresolvable — never a fabricated ``0``.
        admission_published = None
        try:
            admission = admission_budget_seconds(config)
        except Exception:  # pragma: no cover - defensive
            admission = 0.0
        if float(admission) > 0:
            admission_published = round(float(admission), 1)
        # Deadline token capacity (LP-0MW957RB3000ER79): the deadline expressed
        # as an explicit number of cold tokens, derived from the same cold
        # calibration the guard prices with, so a dispatcher can compare a
        # prompt's size against it before launching a session.
        capacity = deadline_capacity(model, tokens, config)
        return {
            "prefill_eta_seconds": round(eta, 1),
            "queue_eta_seconds": round(queue_eta.projected_seconds, 1),
            "queue_eta_occupancy_seconds": round(queue_eta.occupancy_seconds, 1),
            "queue_eta_busy_slots": queue_eta.busy_slots,
            # Labelling (AC2): the value is a cache-cold reference-prompt
            # bound, never the caller's own request cost.
            "prefill_eta_kind": PREFILL_ETA_KIND,
            "prefill_eta_assumed_cached_ratio": PREFILL_ETA_ASSUMED_CACHED_RATIO,
            "prefill_eta_reference_tokens": tokens,
            "prefill_eta_samples": coeffs.samples,
            "prefill_eta_calibrated": coeffs.calibrated,
            "prefill_eta_rate_bucket": coeffs.rate_bucket,
            "prefill_eta_contended_samples": coeffs.contended_samples,
            "prefill_eta_cold_samples": coeffs.cold_samples,
            "prefill_budget_seconds": budget_published,
            # The same queue-wait budget under a name that says what it is
            # (LP-0MXAH59SM005A8LL): the number a default-priority caller is
            # PACED against, never the number the guard refuses above.
            "prefill_queue_wait_budget_seconds": budget_published,
            # The ADMISSION bound: the projected wait the guard refuses
            # at/above (the prefill deadline). Distinct from the queue-wait
            # budget above; priority-independent, so it is what governs a
            # caller that never queues.
            "prefill_admission_budget_seconds": admission_published,
            # Which priority the published queue-wait budget applies to. The
            # asymmetry is documented rather than changed: ``high`` never
            # queues (budget 0), so a consumer must not pace it against the
            # default-priority number. ``None`` when no budget is published.
            "budget_priority": "default" if budget_published is not None else None,
            # Deadline token capacity (LP-0MW957RB3000ER79 AC1): published next
            # to the reference prompt so a dispatcher can see how many cold
            # tokens the deadline buys. ``deadline_capacity_calibrated`` says
            # whether the cold window has enough MEASURED samples; an
            # uncalibrated number is informational and never enforced.
            "deadline_capacity_tokens": capacity.tokens,
            "deadline_capacity_calibrated": capacity.calibrated,
            "deadline_capacity_cold_ms_per_token": (
                round(capacity.cold_ms_per_token, 4)
                if capacity.cold_ms_per_token is not None
                else None
            ),
        }
    except Exception:  # pragma: no cover - defensive
        logger.debug("status_estimate failed", exc_info=True)
        return {
            "prefill_eta_seconds": None,
            "queue_eta_seconds": None,
            "queue_eta_occupancy_seconds": None,
            "queue_eta_busy_slots": None,
            "prefill_eta_kind": PREFILL_ETA_KIND,
            "prefill_eta_assumed_cached_ratio": PREFILL_ETA_ASSUMED_CACHED_RATIO,
            "prefill_eta_reference_tokens": None,
            "prefill_eta_samples": 0,
            "prefill_eta_calibrated": False,
            "prefill_eta_rate_bucket": "solitary",
            "prefill_eta_contended_samples": 0,
            "prefill_eta_cold_samples": 0,
            "prefill_budget_seconds": None,
            "prefill_queue_wait_budget_seconds": None,
            "prefill_admission_budget_seconds": None,
            "budget_priority": None,
            "deadline_capacity_tokens": None,
            "deadline_capacity_calibrated": False,
            "deadline_capacity_cold_ms_per_token": None,
        }


# ---------------------------------------------------------------------------
# Suggested retry delay for a refused request
# ---------------------------------------------------------------------------

def suggested_retry_after_seconds(
    eta_prefill_seconds: float | None,
    budget_seconds: float | None,
    maximum: int = 60,
) -> int:
    """``Retry-After`` hint (whole seconds, >= 1) for a refused request.

    A refusal means the projected prefill cannot fit the caller's budget; the
    useful hint is how much *longer* the local prefill would take than the
    caller was prepared to wait (rounded up, capped at *maximum*).
    """
    try:
        eta = float(eta_prefill_seconds or 0.0)
        budget = float(budget_seconds or 0.0)
    except (TypeError, ValueError):
        return 1
    delay = int(math.ceil(max(0.0, eta - budget)))
    return max(1, min(int(maximum or 1), delay))


def record_guard_decision(
    decision: AdmissionDecision,
    *,
    provider: str | None = None,
    session_id: str | None = None,
    model: str | None = None,
    priority: str | None = None,
    reason_label: str | None = None,
    free_slot: bool = False,
    occupant_service_seconds: float | None = None,
    occupant_lease_seconds: float | None = None,
    ratio_source: str | None = None,
) -> None:
    """Emit the ``local_admission_guard`` log line for *decision*.

    Active decisions are logged with their verdict (``decision=admit|reject``)
    and enforced flag. An **inert** decision (LP-0MVZF4SU10032OZH AC1) is
    logged as an admit: it never refuses, so the verdict and the enforced
    flag are unchanged, but the line carries ``reason=inert_admit
    reason_inert=<original reason>`` so a later ``prefill_deadline`` eviction
    of that dispatch is attributable from the log alone (measured 47 of 126
    in 24 h were invisible before this). The line is parsed by the
    proxy-usage-analysis skill, which counts admits and refusals (AC2) and
    splits ``inert_unlogged`` by ``reason_inert`` when it can (AC3).

    The occupancy evidence is part of the line (LP-0MVICD2YW004DJPV AC6): own
    ETA, occupancy term, projected wait, budget, busy slots and in-flight
    prefills, then the verdict — so a refusal (or a surprising admit) is
    diagnosable from the log alone. ``eta_prefill_s`` keeps its historical
    meaning (the own-prefill term) so existing parsers keep working.

    LP-0MWL0LX3B004U3OR AC4: ``occupant_service_s`` (the measured remaining
    prefill service) and ``occupant_lease_s`` (the raw adaptive lease hold) are
    logged alongside ``occupant_hold_s`` (the priced term), so an over-priced
    occupancy refusal is provable from one log line — a service of seconds
    against a lease of minutes with a small priced term shows the cap worked.
    Callers that do not supply the split log ``0.0`` for both, exactly as
    before.

    *reason_label* overrides the logged reason so the direct (free-slot)
    dispatch guard (LP-0MVIQ0F8T002FS42) is distinguishable from the
    queue-entry guard: the same decision emitted one step earlier is logged
    ``reason=eta_exceeds_budget_direct`` (with ``free_slot=true``), and the
    line is emitted exactly once — the caller must not log a second copy.
    The deadline refusal (LP-0MVKUKEU80022C3U) keeps its own reason
    (``prefill_eta_exceeds_deadline``) on BOTH paths; ``free_slot=true``
    already identifies the direct path, so the override does not apply.
    """
    # A cold-prefill budget refusal is logged even though it carries no ETA:
    # the cap is calibration-independent, so its evidence is the token counts
    # (AC7, LP-0MVN4LBZ500281Z7), not a priced estimate. The deadline token
    # capacity (LP-0MW957RB3000ER79) is likewise a token-count refusal that
    # carries no priced ETA, so it must be logged too.
    if (
        decision.active
        and decision.eta_prefill_seconds is None
        and decision.reason
        not in ("prefill_budget_exceeded", REASON_DEADLINE_CAPACITY)
    ):
        return
    # The logged ``decision`` is the guard's *verdict* (admit/reject); the
    # ``enforced`` flag distinguishes an enforced refusal from an ``observe``
    # rollout, so the usage report can count would-be refusals during a
    # validation window. An INERT decision (LP-0MVZF4SU10032OZH AC1) is never
    # a rejection — the guard admitted without adjudicating (``no_budget`` /
    # ``insufficient_samples`` — an uncalibrated bucket — or ``policy_off``)
    # — so its verdict stays ``admit`` and the line additionally carries
    # ``reason=inert_admit reason_inert=<original reason>``. That is what the
    # prefill-deadline attribution CLI splits ``inert_unlogged`` by (AC2);
    # the verdict and enforced flag are untouched, so the line can never be
    # misread as a refusal.
    if decision.active:
        verdict = (
            "reject"
            if str(decision.reason).startswith("eta_exceeds_budget")
            or str(decision.reason).startswith("prefill_eta_exceeds_deadline")
            or str(decision.reason).startswith("prefill_eta_exceeds_safety_budget")
            or str(decision.reason).startswith("prefill_budget_exceeded")
            or str(decision.reason).startswith(REASON_DEADLINE_CAPACITY)
            else "admit"
        )
        reason_suffix = ""
    else:
        verdict = "admit"
        reason_suffix = f" reason_inert={decision.reason}"
    projected = (
        decision.projected_wait_seconds
        if decision.projected_wait_seconds is not None
        else decision.eta_prefill_seconds
    )
    if projected is None:
        # A cold-prefill budget refusal carries no priced ETA (the cap is
        # calibration-independent), so the projection falls back to 0.0 and
        # the token evidence carries the decision (LP-0MVN4LBZ500281Z7 AC7).
        projected = 0.0
    # The deadline refusal keeps its own reason on both paths so AC1 holds
    # literally (``reason=prefill_eta_exceeds_deadline``); ``free_slot``
    # already distinguishes the direct dispatch.
    effective_label = reason_label
    if reason_label and str(decision.reason).startswith(
        ("prefill_eta_exceeds_deadline", "prefill_eta_exceeds_safety_budget",
         "prefill_budget_exceeded", REASON_DEADLINE_CAPACITY)
    ):
        effective_label = decision.reason
    reason_logged = (
        "inert_admit" if not decision.active else (effective_label or decision.reason)
    )
    enforced = "false" if decision.admit else "true"
    logger.info(
        "local_admission_guard decision=%s reason=%s%s enforced=%s "
        "eta_prefill_s=%.1f eta_occupancy_s=%.1f occupant_hold_s=%.1f "
        "occupant_service_s=%.1f occupant_lease_s=%.1f "
        "occupant_verified_idle=%s "
        "projected_wait_s=%.1f "
        "budget_s=%.1f bound_s=%.1f deadline_s=%.1f deadline_budget_s=%.1f "
        "new_tokens=%d estimated_tokens=%d budget_tokens=%d "
        "deadline_capacity_tokens=%s capacity_basis=%s cold_ms_per_token=%s "
        "capacity_priced_tokens=%d "
        "rate_bucket=%s contended_samples=%d cold_samples=%d "
        "busy_slots=%d in_flight_prefills=%d gate_occupancy=%d "
        "free_slot=%s priority=%s policy=%s model=%s samples=%d provider=%s "
        "session=%s eta_pricing_basis=%s eta_pricing_ratio=%s "
        "coded_tokens=%.1f coded_ms_per_token=%.4f "
        "prefill_ms_per_token=%.4f base_prefill_ms=%.4f "
        "free_pool_deadline_price=%s budget_cap_reason=%s "
        "deadline_capacity_calibrated=%s "
        "gate_cached_ratio=%s gate_new_tokens=%s guard_new_tokens=%d "
        "new_tokens_source=%s cache_ratio_source=%s",
        verdict,
        reason_logged,
        reason_suffix,
        enforced,
        float(decision.eta_prefill_seconds or 0.0),
        float(decision.eta_occupancy_seconds or 0.0),
        # Measured blocker evidence (LP-0MVV29YDQ00437N6): 0.0 on the fail-open
        # path, so "the occupant owed nothing" is never implied by a zero.
        float(decision.occupant_hold_seconds or 0.0),
        # Priced components (LP-0MWL0LX3B004U3OR AC4): measured service vs raw
        # lease hold, so an over-priced occupancy verdict is attributable.
        float(occupant_service_seconds or 0.0),
        float(occupant_lease_seconds or 0.0),
        "true" if decision.occupant_verified_idle else "false",
        float(projected),
        float(decision.budget_seconds or 0.0),
        float(
            decision.bound_seconds
            if decision.bound_seconds is not None
            else (decision.budget_seconds or 0.0)
        ),
        float(decision.prefill_deadline_seconds or 0.0),
        float(decision.deadline_budget_seconds or 0.0),
        int(decision.new_tokens or 0),
        int(decision.estimated_tokens or 0),
        int(decision.budget_tokens or 0),
        (
            str(decision.deadline_capacity_tokens)
            if decision.deadline_capacity_tokens is not None
            else "unknown"
        ),
        decision.capacity_basis or "cold",
        (
            f"{float(decision.cold_ms_per_token):.4f}"
            if decision.cold_ms_per_token is not None
            else "unknown"
        ),
        int(decision.capacity_priced_tokens or 0),
        decision.rate_bucket or "solitary",
        int(decision.contended_samples or 0),
        int(decision.cold_samples or 0),
        int(decision.busy_slots or 0),
        int(decision.in_flight_prefills or 0),
        int(decision.gate_occupancy or 0),
        "true" if free_slot else "false",
        priority or "unknown",
        decision.policy,
        model or "unknown",
        decision.samples,
        provider or "unknown",
        session_id or "unknown",
        # ETA pricing basis (LP-0MWRQ6LSV009DVP4 AC1): additive, after every
        # pre-existing field, so existing log consumers are unaffected.
        decision.eta_pricing_basis or ETA_PRICING_BASIS_PREDICTED,
        (
            f"{float(decision.eta_pricing_ratio):.4f}"
            if decision.eta_pricing_ratio is not None
            else "unknown"
        ),
        # Priced components (LP-0MWLZGI7B0097D15): additive, after every
        # pre-existing field, so an over-priced ETA is reconciled
        # arithmetically from this one line. ``eta_prefill_s`` keeps its
        # historical meaning (the own-prefill term).
        float(decision.coded_tokens or 0.0),
        float(decision.coded_ms_per_token or 0.0),
        float(decision.prefill_ms_per_token or 0.0),
        float(decision.base_prefill_ms or 0.0),
        # Which cap the guard actually used and why (LP-0MXUAJS6G005RHW3 AC2):
        # additive, after every pre-existing field. `budget_cap_reason` names
        # the guard that raised the flat cap to the deadline capacity or kept
        # it flat; `deadline_capacity_calibrated` says whether that capacity
        # came from a calibrated cold window or the default cold rate.
        "true" if decision.free_pool_deadline_price else "false",
        decision.budget_cap_reason or "unknown",
        "true" if decision.deadline_capacity_calibrated else "false",
        # Gate/guard reconciliation evidence (LP-0MXUAJRHO005ROMN AC3):
        # additive, after every pre-existing field. ``gate_new_tokens`` and
        # ``guard_new_tokens`` show both estimators; ``new_tokens_source``
        # names which one governed ``new_tokens`` on the same line.
        (
            f"{float(decision.gate_cached_ratio):.4f}"
            if decision.gate_cached_ratio is not None
            else "unknown"
        ),
        (
            str(decision.gate_new_tokens)
            if decision.gate_new_tokens is not None
            else "unknown"
        ),
        int(decision.guard_new_tokens or 0),
        decision.new_tokens_source or NEW_TOKENS_SOURCE_GUARD,
        ratio_source or "unspecified",
    )
