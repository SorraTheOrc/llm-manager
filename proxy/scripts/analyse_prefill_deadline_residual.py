#!/usr/bin/env python3
"""Measure and attribute ``local_eviction_after_acceptance reason=prefill_deadline``.

LP-0MVRMOT0N005136O (evidence half of the AC3 closure verdict on
LP-0MVO8H7VQ003B12I). Given a proxy log window this produces the dataset the
closure verdict needs:

- the count of post-acceptance evictions **per reason** (eviction-scoped, see
  :func:`count_evictions_by_reason`), so the residual ``prefill_deadline``
  count and the Option D ``measured_cache_deficit`` conversion are reported
  side by side (AC5) — a fall in one must never be read as the residual
  disappearing;
- the **user-traffic vs audit-session split** using the same classifier as the
  parent AC4 measurement (:data:`AUDIT_SESSION_PREFIX`, mirroring
  ``.pi/skills/proxy-usage-analysis/scripts/reporting.py``), with the hourly
  rate for each class (AC3);
- the ``estimated_tokens`` / ``new_tokens`` / ``eta_prefill_s`` / ``elapsed_s``
  distributions of the ``prefill_deadline`` events, so a window can be compared
  with the 22-event/7.4 h baseline (LP-0MVO8H7VQ003B12I) and the 114-event
  fix-item window (LP-0MVQIT9QY007QU27) (AC3);
- a **per-event cause attribution** into occupancy / capacity / predicted-warmth
  with the evidence columns the rules consumed (AC4), including whether another
  tenant held the pool, whether the backend reported *any* prefill progress in
  the dispatch window, and whether the dispatch started inside an
  abandoned-prefill backlog window;
- a **stall-weighted rate** (``Σ elapsed_s / window_hours``, split by reason and
  by user/audit) beside the per-event rate, with stall percentiles and the
  share of aborts that were sub-second (LP-0MW7V30AZ007JB5Z). A count of
  events cannot price a defect: a 0.4 s ``measured_cache_deficit`` detour and a
  180 s ``prefill_deadline`` stall are the same +1 to the (b2) event rate and
  wildly different to the user;
- a **by-class split of ``abandoned_slot_drain`` refusals**
  (LP-0MXAZWCP80004FJN, parent AC6): every
  ``routing_skip_local reason=abandoned_slot_drain`` refusal is attributed to
  the live ``abandoned_slot_recorded`` entry that caused it and classified
  ``genuine`` / ``starved`` / ``unclassified``, with the
  ``cooldown_remaining`` distribution (count, p50, p90, max) per class, the
  check against the deployed drain bound, and the reconciliation of every
  refusal to a recorded entry. ``class=`` is read from the line and the entry
  when the window carries it (LP-0MXAZWA50007O7SI); a pre-change window is
  classified from the entry's paired eviction (zero observed progress **and**
  no resolved ``llama_task_id`` ⇒ ``starved``) and any evidence-absent entry
  stays ``unclassified`` so the remainder is reported, never hidden. Every
  class — and therefore an explicit **zero** ``starved`` row — is always
  emitted, so "no refusals at all" is a stated number, not an omitted key.

Profile of the evidence, and why it is proxy-log-only
-----------------------------------------------------

Every figure is derived from the on-disk log stream, so a proxy restart inside
the window is a **recorded re-base event**, not a reason to discard the window:
no in-process counter is consumed. (The same reasoning the 2026-10-25
post-deploy measurement recorded for its certified window.)

``llama-server.log`` is used for two optional surfaces, both valid only when the
file covers exactly the analysed window (its lines carry no wall-clock
timestamp): the release→backend-cancel joiner
(:func:`release_cancel_accounting`), which attributes every proxy release of an
accepted local dispatch to a backend task lifecycle segment and publishes the
post-release **occupancy tail per interruption class**
(:func:`tail_by_interruption_class`: ``deadline`` / ``watchdog`` /
``measured_cache`` / ``other`` — tokens evaluated after the cancel, progress
lines after the cancel and the cancel→stop seconds distribution, every class
always emitted including a zero row), and the window
accounting cross-check in :func:`backend_prefill_accounting`, which compares the
number of completed prefills in ``llama-server`` with the number of local
streams the proxy actually consumed. The joiner's seconds basis
(``seconds_basis_tok_s``) is derived **only from Qwen-attributed prompt-eval
lines**: a two-server glob that also carries the embeddings child's ~100 tok/s
lines would otherwise pollute the median that prices cancel→stop latency
(LP-0MW957SKX0079QKC; see :func:`_attribute_prompt_eval_rates`). When a
llama-server log is supplied the abandoned-prefill windows are bounded by the
**observed** backend stop
(:func:`abandoned_prefill_windows`); without one they degrade to the legacy
token/rate estimate, and the report says so (`measured_available=False`).

Event grammar consumed (all from ``admission_events`` / ``measured_prefill`` /
the dispatch monitor; see ``proxy/proxy/admission_events.py``)::

    local_eviction_after_acceptance session=S reason=R estimated_tokens=N
        new_tokens=N eta_prefill_s=F elapsed_s=F slot_id=S llama_task_id=T endpoint=E
    measured_cache_abort session=S model=M reason=measured_cache_deficit total=N
        cache=N measured_new_tokens=N priced_new_tokens=F deficit_ratio=F ...
    prefill_progress_measured session=S model=M total=N cache=N processed=N
        time_ms=F measured_cached_ratio=F measured_new_tokens=N priced_new_tokens=F
    lease_extended_during_prefill session=S progress=X alive=X in_flight=X buffer=X
    status_request ... available_slots=N capacity_hint=H
        local_in_flight_requests=N local_owner_session_id=S ...
    Stream finished: reason=R tokens=A/B/C session=S provider=local ...

    # LP-0MWM0CPQN009SHJR retry-outcome join (emission: proxy/retry_outcome.py):
    #
    local_dispatch_outcome session=S prompt_fp=F outcome=O endpoint=E [turn=T]
    dispatch_first_byte_ms=... session=S ... [turn=T]     # local first byte
    ttft_seconds=F session=S provider=O model=M [turn=T]   # remote first byte

    The eviction line additionally carries ``prompt_fp=F`` and ``turn=T``
    (appended after the release-context fields), the correlation key the join
    matches on.

Usage::

    python3 proxy/scripts/analyse_prefill_deadline_residual.py \\
        --start "2026-10-29 14:08:10" --end "2026-10-30 14:08:10" --json

    # stall-weighted cost: 180 s is the shipped backstop (AC2's ``>= deadline
    # - 1 s`` bucket); pass --deadline-seconds if the deployed
    # local_prefill_deadline_seconds differs (the analyser is log-only and
    # never reads proxy config)
    python3 proxy/scripts/analyse_prefill_deadline_residual.py \\
        --start ... --end ... --deadline-seconds 180 --json

    # release→cancel accounting + corrected window model: point at the
    # llama-server log(s) covering exactly the same window (comma-separated
    # paths/globs); every release is then joined to a backend task lifecycle
    python3 proxy/scripts/analyse_prefill_deadline_residual.py \\
        --start ... --end ... \\
        --llama-log /var/log/llama-proxy/llama-server.log-2026-10-30

    # the abandoned-drain class split is emitted in every report; pass the
    # deployed ``server.local_abandoned_drain_bound_seconds`` when it differs
    # from the 6.6 s default so "refusals longer than the bound" stays honest
    python3 proxy/scripts/analyse_prefill_deadline_residual.py \\
        --start ... --end ... --drain-bound-seconds 6.6 --json

The JSON payload is the recorded dataset; the prose report is written from it
(``docs/dev/prefill-deadline-residual.md``) so the ACs stay reproducible after
the log files rotate away.

Analysis only: nothing here reads or changes proxy configuration, so it cannot
alter an admission decision or a deadline.
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import re
import sys
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

DEFAULT_LOG_DIR = "/var/log/llama-proxy"
DEFAULT_LOG_GLOB = "proxy.log*"

#: Eviction reasons that release an ACCEPTED dispatch before its first byte
#: (``admission_events.EVICTION_REASONS_AFTER_ACCEPTANCE``). The residual class
#: and the Option D conversion are the first two.
REASON_PREFILL_DEADLINE = "prefill_deadline"
REASON_MEASURED_CACHE_DEFICIT = "measured_cache_deficit"

#: The distinct prefill-watchdog release reasons introduced by
#: LP-0MWKQJHSM000CI6W. Before that change the post-acceptance eviction line
#: carried only the umbrella ``no_progress_watchdog`` label even when the sweep
#: had computed one of these, so the per-reason split could be met by
#: relabelling. They are ordinary reasons to :func:`reason_split` (which groups
#: by whatever value the line carries), and are named here so a consumer can
#: tell an early abort from a genuine wedge without hard-coding strings.
REASON_PREFILL_ETA_EXCEEDED = "prefill_eta_exceeded"
REASON_PREFILL_STALLED = "prefill_stalled"
REASON_PREFILL_MAX_EXCEEDED = "prefill_max_exceeded"

#: The queue-wait release (LP-0MX91FB4U003EV5J): an accepted dispatch the
#: backend never STARTED, released because its explicit queue-wait budget
#: (``local_dispatch_queue_wait_budget_seconds``) was spent. Counted as its own
#: bucket so a queue wait is never folded into the prefill ETA cut it replaced
#: (both used to land under ``prefill_eta_exceeded``).
REASON_PREFILL_QUEUE_WAIT_EXCEEDED = "prefill_queue_wait_exceeded"

#: The umbrella the watchdog falls back to when no distinct reason applies.
REASON_NO_PROGRESS_WATCHDOG = "no_progress_watchdog"

#: Every distinct watchdog release reason (used by the reconciliation test).
WATCHDOG_RELEASE_REASONS: tuple[str, ...] = (
    REASON_PREFILL_ETA_EXCEEDED,
    REASON_PREFILL_STALLED,
    REASON_PREFILL_MAX_EXCEEDED,
    REASON_PREFILL_QUEUE_WAIT_EXCEEDED,
    REASON_NO_PROGRESS_WATCHDOG,
)

#: The ``llama_task_id_reason`` that means the cached ``/slots`` snapshot named a
#: task for the dispatch's slot and it was not the session's (LP-0MW959RRO008AAH9).
#: This is the field the group-2 baseline counted (20 of 184 evictions), so the
#: never-started share stays comparable across the split (LP-0MWM0CP4B001088M
#: AC3).
TASK_ID_REASON_NOT_STARTED = "task_id_not_started"

#: The eviction fields the release-context classification reads. The last three
#: were added by LP-0MWKQJHSM000CI6W and are simply absent on a pre-split line;
#: every other key pre-dates both changes, so this surface adds no log field.
RELEASE_CONTEXT_SOURCE_FIELDS = (
    "reason",
    "session",
    "slot_id",
    "llama_task_id_reason",
    "task_started",
    "progress_observed",
    "queue_wait_s",
    "elapsed_s",
)

#: Queue-wait buckets, in reporting order (seconds of measured contention-queue
#: wait before admission). ``unknown`` is a first-class value, never ``0``.
QUEUE_WAIT_BUCKET_LABELS: tuple[str, ...] = (
    "zero",
    "(0, 1]",
    "(1, 5]",
    "(5, 30]",
    "> 30",
    "unknown",
)

RELEASE_CONTEXT_NOTE = (
    "Release-context classification of the post-acceptance evictions: counts "
    "and Σ elapsed_s / h by emitted reason, by ``task_started``, by "
    "``progress_observed`` and by queue-wait bucket. ``task_started=no`` is "
    "further split by whether the slot was resolvable at all, because a "
    "dispatch whose slot is unknown is *not attributable* — that is not the "
    "same evidence as a known slot with no backend task, and only the latter "
    "is ``llama_task_id_reason=task_id_not_started`` (the field the group-2 "
    "baseline counted). A line logged before the split carries none of the "
    "three fields and is reported as ``unknown``, never inferred."
)

#: Retry-outcome vocabulary (LP-0MWM0CPQN009SHJR). ``none`` means the analyser
#: observed no next dispatch of the session inside the window — it is a join
#: result, never an emitted outcome (the proxy only emits ``local_accepted`` /
#: ``local_refused`` / ``remote`` on ``local_dispatch_outcome`` lines).
RETRY_OUTCOME_LOCAL_ACCEPTED = "local_accepted"
RETRY_OUTCOME_LOCAL_REFUSED = "local_refused"
RETRY_OUTCOME_REMOTE = "remote"
RETRY_OUTCOME_NONE = "none"

#: When one client turn emits several outcome lines (a refusal that then
#: escalates remotely), the turn's terminal outcome is the first name present,
#: in this order — remote wins over an admitted local dispatch, which wins
#: over a bare refusal.
RETRY_OUTCOME_PRECEDENCE: tuple[str, ...] = (
    RETRY_OUTCOME_REMOTE,
    RETRY_OUTCOME_LOCAL_ACCEPTED,
    RETRY_OUTCOME_LOCAL_REFUSED,
)

RETRY_JOIN_OUTCOME_VOCABULARY: tuple[str, ...] = (
    RETRY_OUTCOME_LOCAL_ACCEPTED,
    RETRY_OUTCOME_LOCAL_REFUSED,
    RETRY_OUTCOME_REMOTE,
    RETRY_OUTCOME_NONE,
)

#: The ``retry_join`` block's published latency percentiles (AC3).
RETRY_JOIN_PERCENTILES = (50, 95)

#: The eviction/outcome/first-byte fields the retry join reads, so a reader can
#: see that the block consumes no pre-existing key (AC4: the diff is logging
#: plus analysis).
RETRY_JOIN_SOURCE_FIELDS: tuple[str, ...] = (
    "session",
    "prompt_fp",
    "outcome",
    "turn",
    "ts",
    "elapsed_s",
)

#: The "same prompt" tolerance: identical ``prompt_fp`` values (SHA-256 of the
#: request's ``messages`` list), so sampling parameters never change it.
RETRY_JOIN_TOLERANCE = (
    "Two dispatches carry the 'same prompt' when their ``prompt_fp`` values "
    "are equal. The fingerprint is the SHA-256 of the request's ``messages`` "
    "list (canonical JSON), so sampling/generation parameters are ignored and "
    "only a changed message list (new turn content) changes it."
)

#: Coverage caveat for every retry-join figure (AC6).
RETRY_JOIN_CAVEAT = (
    "The join is log-only and cross-turn: an abort is matched to the next "
    "dispatch of the same session (by timestamp), and a single turn's several "
    "outcome lines are collapsed to one terminal outcome (precedence: "
    "remote > local_accepted > local_refused). It cannot correlate across a "
    "client restart that changes the session id, nor across sessions; a retry "
    "that lands after the window close is reported as never-completed, not as "
    "escaped. A first-byte latency is measured only when the retry produced a "
    "local or remote first byte inside the window."
)

RETRY_JOIN_NOTE = (
    "Retry-outcome join (LP-0MWM0CPQN009SHJR): what the caller of each "
    "post-acceptance abort experienced next — the next dispatch outcome of the "
    "same session (local accepted / local refused / remote / none), the time "
    "from the abort to first byte on a completed retry, and whether the retry "
    "carried the same prompt. Per abort reason this reports the share retried, "
    "median/p95 extra latency to first byte, and the share that never completed "
    "in the window, so a 15 s abort that lands a remote retry immediately reads "
    "differently from one that leaves the request unanswered."
)
#: The parent AC4 classifier (LP-0MVOAQDB4002D56G): agent audit runs use session
#: ids prefixed ``audit-``; every other session — including an unattributed one
#: — is user traffic. Mirrors ``reporting.AUDIT_SESSION_PREFIX`` so the two
#: reports stay comparable; do not "improve" it here, that would break AC2.
AUDIT_SESSION_PREFIX = "audit-"

#: Admission priced at most this fraction of the prompt as new compute ⇒ the
#: decision asserted ≈90 %+ cache reuse (a *warmth prediction*, not a
#: measurement). The 0.10 line is above every fake-warm observation in the
#: reference windows (17–182 priced tokens on ~56 k prompts ⇒ ≤0.004) and below
#: every honest cold dispatch (which prices 100 %), so it separates the classes
#: without a fitted threshold.
PRICED_WARM_RATIO_MAX = 0.10

#: A measured re-prefill this many times larger than the priced compute means
#: the warmth prediction was materially wrong (not rounding). F5's replay model
#: used the same order of magnitude (priced 131 vs measured 12 727 = 97×).
MEASURED_DEFICIT_RATIO_MIN = 4.0

#: Conservative prompt-eval rate for the *abandoned-prefill backlog* estimate
#: (tokens/s). This is F5's replay rate (LP-0MVR7IXAI002QXXD: the baseline
#: window's prompt-eval p10) and the same value LP-0MVS03KCV005BTGE used to
#: price early-abort waste, so the backlog figure is comparable with both.
#:
#: **Retained only as the legacy comparison basis** (LP-0MVW8S8ZK001ZZRV). It
#: prices a whole remaining prompt, which the measurement refuted: a released
#: prefill is cancelled at the backend's next socket write, so the backlog is
#: the in-flight `ubatch` (p90 cancel→stop 6.6 s at the measured 155.51 tok/s
#: on the 2026-10-29 window), not `tokens / 43.1` seconds — two to three orders
#: of magnitude smaller. The model of record is ``basis="measured_stop"`` in
#: :func:`abandoned_prefill_windows` (observed stop latency and tokens actually
#: evaluated after the cancel); this constant still drives
#: ``basis="legacy_rate_estimate"`` rows and ``legacy_duration_s`` so the
#: published legacy figures stay reproducible and comparable.
#: See ``docs/dev/abandoned-prefill-release-cancel.md``.
ABANDONED_PREFILL_RATE_TOK_S = 43.1

#: Slack allowed between an abort and a following dispatch that is treated as
#: the same retry burst (the router retries immediately after the 503).
BACKLOG_START_SLACK_SECONDS = 5.0

#: Tolerance on a window's re-parsed end when asking whether a drain was still
#: running at a lease expiry (LP-0MX1T8X72005F4TO). Window rows are written at
#: second resolution, so a stop at ``…:16.4`` re-parses as ``…:16``; one second
#: keeps the comparison from turning a 0.4 s drain into "stopped before expiry".
DRAIN_EXPIRY_TOLERANCE_SECONDS = 1.0

#: How far back a same-prompt measurement is borrowed as cluster evidence.
CLUSTER_HORIZON_SECONDS = 900.0

#: ``routing_skip_local`` reason emitted by the abandoned-drain session gate
#: (``proxy/proxy/router_helpers.py``). The refusal is a *deferral*; the same
#: reason is also logged when a ``starved`` entry is skipped and the retry is
#: admitted (``deferral=no``), which is **not** a refusal
#: (LP-0MXAZWA50007O7SI AC2).
REASON_ABANDONED_SLOT_DRAIN = "abandoned_slot_drain"

#: Abandonment classes (LP-0MXAZW503008YHN2 AC1). ``starved`` is the victim of
#: another session's prefill occupancy — zero measured prefill progress and no
#: resolved ``llama_task_id`` — so nothing can be draining. ``unclassified`` is
#: a *report-only* value: an entry/window with no evidence either way is
#: reported as an unmatched remainder instead of being folded into a class the
#: runtime gate would have to guess (the gate itself stays conservative and
#: treats absence as ``genuine``).
ABANDONMENT_CLASS_GENUINE = "genuine"
ABANDONMENT_CLASS_STARVED = "starved"
ABANDONMENT_CLASS_UNCLASSIFIED = "unclassified"

#: Every class the report always emits, in a stable order.
ABANDONMENT_CLASSES: tuple[str, ...] = (
    ABANDONMENT_CLASS_GENUINE,
    ABANDONMENT_CLASS_STARVED,
    ABANDONMENT_CLASS_UNCLASSIFIED,
)

#: The shipped ``server.local_abandoned_drain_bound_seconds``
#: (``DEFAULT_ABANDONED_DRAIN_BOUND_SECONDS`` in ``router_helpers``): the
#: measured ``cancel → stop processing`` p90 6.585 s, one ``ubatch`` at
#: 155.51 tok/s. Used only to define "a refusal longer than the bound" in the
#: report, so it is an explicit argument (``--drain-bound-seconds``) rather
#: than a value silently read from proxy configuration — this analyser is
#: deliberately log-only.
DEFAULT_ABANDONED_DRAIN_BOUND_S = 6.6

#: How close before an ``abandoned_slot_recorded`` line its producing
#: ``local_eviction_after_acceptance`` line may sit. The proxy emits them in
#: the same millisecond; the slack absorbs a clock tick without pairing an
#: unrelated earlier eviction.
ABANDONED_RECORD_EVICTION_PAIR_S = 2.0

#: How far back a *weaker* legacy signal may sit when the window carries no
#: ``local_eviction_after_acceptance`` line for an abandonment (most tenancy
#: evictions log ``local_eviction`` instead). Longer than the 180 s prefill
#: deadline so a full-deadline dispatch's last progress observation is still
#: in scope, shorter than the 900 s registry TTL so a previous dispatch's
#: evidence is not borrowed.
ABANDONED_RECORD_EVIDENCE_HORIZON_S = 300.0

#: LP-0MXBBYCR8005SCNH: a **dispatch** ``lease_released`` event. Anchored so
#: the audit-tier ``audit_lease_released`` line (a different lease, same
#: suffix) is never mistaken for one. This is the same grammar the served-
#: dispatch report consumed; it now lives in :class:`WindowLog` so there is a
#: single parser in the analysis scripts.
LEASE_RELEASED_RE = re.compile(r"(?<![\w-])lease_released\b")

#: The local stream-start marker (``Stream started: provider=local ...``).
LOCAL_STREAM_STARTED = "Stream started: provider=local"

#: A terminal ``Stream finished`` reason that is **not** an answer to the
#: caller: ``error`` is the synthetic error terminal (e.g. a local ReadError)
#: and ``client_disconnect`` is a client-side cancellation. Both leave the
#: turn unanswered.
NON_ANSWER_TERMINAL_REASONS: frozenset[str] = frozenset({"error", "client_disconnect"})

LINE_TS = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),(\d+)")
FIELD = re.compile(r"([A-Za-z_]+)=(\S+)")

#: ``llama-server.log`` task-lifecycle grammar (the log carries no wall-clock
#: timestamp; only the order of these lines is available).
LLAMA_LAUNCH = re.compile(r"launch_slot_: id\s+(\d+)\s*\|\s*task\s+(-?\d+)\s*\|")
LLAMA_PROGRESS = re.compile(
    r"update_slots: id\s+(\d+)\s*\|\s*task\s+(-?\d+)\s*\|\s*"
    r"prompt processing progress, n_tokens = (\d+)"
)
LLAMA_TASK_CANCEL = re.compile(r"stop: cancel task, id_task = (-?\d+)")
LLAMA_STOP = re.compile(
    r"release: id\s+(\d+)\s*\|\s*task\s+(-?\d+)\s*\|\s*"
    r"stop processing: n_tokens = (\d+)"
)
LLAMA_OPERATOR_CANCEL = re.compile(
    r"operator\(\): http client error: Connection handling canceled"
)
#: A ``prompt eval time`` line's rate in tokens/s. Kept unanchored so the
#: previous matching breadth (including a ``slot print_timing:`` prefix) is
#: preserved — the attribution below only changes *which* lines contribute.
LLAMA_EVAL_TIME = re.compile(
    r"prompt eval time\s*=.*?([\d.]+)\s*tokens per second"
)
#: The ``[<port>]`` child prefix a router-mode line starts with. The prefix is
#: the backend instance's listening port (see ``llama_log_parser.py``); a bare
#: ``slot print_timing:`` line has no port.
LLAMA_EVAL_PORT = re.compile(r"^\s*\[(\d+)\]\s*")
#: Router parent line announcing a child instance and its port:
#: ``spawning server instance with name=Qwen on port 32999``. Mirrors
#: ``llama_log_parser.SPAWN_MODEL_PORT_RE`` so the two tools agree on how a
#: model is bound to a port.
LLAMA_SPAWN_MODEL_PORT = re.compile(r"name=([A-Za-z0-9._-]+) on port (\d+)")

#: The local model the seconds basis must be derived from. The embeddings child
#: (``name=mxbai-embed …``) also emits ``prompt eval time`` lines at roughly half
#: the chat model's rate; mixing them pollutes the median (LP-0MW957SKX0079QKC).
#: The live identity is ``Qwen`` (LP-0MXFC2AGX003PAQV); historical logs that say
#: ``Qwen3`` are still attributed.
LLAMA_QWEN_MODEL = "Qwen"
LLAMA_QWEN3_MODEL = "Qwen3"
LLAMA_MODEL_NAMES = (LLAMA_QWEN_MODEL, LLAMA_QWEN3_MODEL)

#: How a file's Qwen port was discovered (matches
#: ``llama_log_parser._resolve_port``).
LLAMA_PORT_SOURCE_SPAWN = "spawn_line"
LLAMA_PORT_SOURCE_INFERRED = "inferred"
LLAMA_PORT_SOURCE_NONE = "none"

#: Machine-readable ``unjoined_reason`` vocabulary for the release→cancel joiner.
UNJOINED_NO_LLAMA_LOG = "no_llama_log"
UNJOINED_NO_BACKEND_SEGMENT = "no_backend_segment"
UNJOINED_CANCEL_WITHOUT_TASK_ID = "cancel_without_task_id"

#: Interruption classes for the post-release backend occupancy tail
#: (LP-0MXQ2WX2L003PVEO AC1): a release reason grouped by the abort mechanism
#: that cut the dispatch. Every class is emitted in the report — including an
#: explicit zero row — so "no releases of this class in the window" is a
#: stated number, never an omitted key.
INTERRUPTION_CLASS_DEADLINE = "deadline"
INTERRUPTION_CLASS_WATCHDOG = "watchdog"
INTERRUPTION_CLASS_MEASURED_CACHE = "measured_cache"
INTERRUPTION_CLASS_OTHER = "other"

#: Stable emission order of the interruption classes.
INTERRUPTION_CLASS_ORDER = (
    INTERRUPTION_CLASS_DEADLINE,
    INTERRUPTION_CLASS_WATCHDOG,
    INTERRUPTION_CLASS_MEASURED_CACHE,
    INTERRUPTION_CLASS_OTHER,
)

#: Release reason -> interruption class. The watchdog reasons mirror
#: ``WATCHDOG_PREFILL_ABORT_REASONS`` plus its umbrella label
#: (``no_progress_watchdog``); any reason not listed falls into ``other``.
RELEASE_REASON_TO_INTERRUPTION_CLASS = {
    "prefill_deadline": INTERRUPTION_CLASS_DEADLINE,
    "prefill_eta_exceeded": INTERRUPTION_CLASS_WATCHDOG,
    "prefill_stalled": INTERRUPTION_CLASS_WATCHDOG,
    "prefill_max_exceeded": INTERRUPTION_CLASS_WATCHDOG,
    "no_progress_watchdog": INTERRUPTION_CLASS_WATCHDOG,
    "measured_cache_deficit": INTERRUPTION_CLASS_MEASURED_CACHE,
}


def interruption_class_for_reason(reason: str | None) -> str:
    """Return the interruption class for a release *reason* (``other`` if unknown)."""
    return RELEASE_REASON_TO_INTERRUPTION_CLASS.get(reason or "", INTERRUPTION_CLASS_OTHER)

#: Coverage caveat for every llama-server-derived surface (the log has no clock).
LLAMA_COVERAGE_NOTE = (
    "Valid only when the llama-server log covers exactly the analysed window; "
    "llama-server lines carry no wall-clock timestamp, so releases are joined "
    "to backend task segments in log order (a proxy line's explicit "
    "llama_task_id/slot_id takes precedence when present)."
)

#: The proxy's prefill-deadline backstop (``local_prefill_deadline_seconds`` in
#: ``proxy/config.yaml``), used **only** to define the ``>= deadline - 1 s``
#: stall bucket. This analyser is deliberately log-only — it never reads proxy
#: configuration — so the value is an explicit, overridable argument
#: (``--deadline-seconds``) and every payload names the threshold it used
#: instead of silently inheriting a constant that a config change invalidated
#: (the 2026-10-31 widening 120 s → 180 s is exactly such a change).
DEFAULT_PREFILL_DEADLINE_S = 180.0

#: Slack under the deadline that still counts as "the client waited the whole
#: deadline" (AC2's ``>= deadline - 1 s`` bucket).
NEAR_DEADLINE_SLACK_S = 1.0

#: An abort faster than this is a *detour*, not a stall (AC2 ``< 1 s``).
SUB_SECOND_STALL_S = 1.0

#: A stall shorter than this is still materially different from a deadline wait
#: (AC2 ``< 5 s``); the boundary exists so the report can name the fast class.
SHORT_STALL_S = 5.0

#: Percentiles published per reason and per session class (AC2).
STALL_PERCENTILES = (50, 90, 95, 99)

#: The eviction fields the stall cost reads. Every one already exists on
#: :class:`EvictionEvent` and is already emitted on the
#: ``local_eviction_after_acceptance`` line, so this surface adds no log field
#: and cannot change proxy behaviour (AC6, asserted by a test).
STALL_SOURCE_FIELDS = ("reason", "session", "elapsed_s")

STALL_COST_NOTE = (
    "Stall-weighted cost of the evictions in this window: Σ elapsed_s over the "
    "window hours, split by reason and by session class, with per-reason stall "
    "percentiles and the counts of aborts under 1 s, under 5 s and within "
    f"{NEAR_DEADLINE_SLACK_S:g} s of the deadline. A "
    "measured_cache_deficit detour is the early detector working; a "
    "prefill_deadline stall is the client waiting the whole deadline. The two "
    "are counted equally by an event rate and are not equivalent in cost, so "
    "read this block beside the per-event rate rather than instead of it."
)

ATTRIBUTION_OCCUPANCY = "occupancy"
ATTRIBUTION_CAPACITY = "capacity"
ATTRIBUTION_PREDICTED_WARMTH = "predicted-warmth"

#: LP-0MX5CBOE6007SFA0: the basis that attributed an occupancy verdict.
#: ``session_intervals`` uses the reconstructed local stream intervals (plus
#: the two pre-existing session-scoped signals) and ignores the global count;
#: ``in_flight_count`` is the named legacy fallback for windows captured before
#: the ``Stream started: provider=local`` grammar existed; ``no_polls`` is a
#: legacy event window with no status poll at all; ``mixed`` is the aggregate
#: value when the events in one window used more than one basis.
OCCUPANCY_BASIS_SESSION_INTERVALS = "session_intervals"
OCCUPANCY_BASIS_IN_FLIGHT_COUNT = "in_flight_count"
OCCUPANCY_BASIS_NO_POLLS = "no_polls"
OCCUPANCY_BASIS_MIXED = "mixed"
OCCUPANCY_BASES = (
    OCCUPANCY_BASIS_SESSION_INTERVALS,
    OCCUPANCY_BASIS_IN_FLIGHT_COUNT,
    OCCUPANCY_BASIS_NO_POLLS,
)

#: Why the legacy fallback is weaker: the global in-flight count cannot tell a
#: neighbouring session from the evicted session's own draining prefill.
LEGACY_OCCUPANCY_BASIS_CAVEAT = (
    "legacy occupancy basis: this window has no 'Stream started: "
    "provider=local' lines (pre-stream-start grammar), so occupancy falls back "
    "to the global local_in_flight_requests/measured_in_flight_requests >= 2 "
    "count (plus a different session's local owner id, lease extension or local "
    "completion). The global count cannot distinguish a neighbouring session "
    "from the evicted session's own draining prefill."
)

RULES = {
    ATTRIBUTION_OCCUPANCY: (
        "another tenant occupied the slot pool during the dispatch window, "
        "attributed from session-scoped evidence first: a different session's "
        "local stream interval (Stream started: provider=local to Stream "
        "finished: provider=local or the eviction) overlapping [dispatch_start, "
        "eviction_ts], a lease_extended_during_prefill from a DIFFERENT "
        "session, or a different session's provider=local stream finishing "
        "inside the window. Legacy windows without stream-start lines (basis "
        "in_flight_count) additionally accept a status poll reporting "
        "local_in_flight_requests>=2 or a different session's local owner id"
    ),
    ATTRIBUTION_PREDICTED_WARMTH: (
        "no other tenant, and admission priced <="
        f"{PRICED_WARM_RATIO_MAX:.0%} of the prompt as new compute (a warmth "
        "prediction), while the evidence contradicts that price: either the "
        "backend reported NO prefill progress at all inside the 120 s window, "
        "or the same prompt cluster measured a re-prefill >="
        f"{MEASURED_DEFICIT_RATIO_MIN:g}x the priced compute"
    ),
    ATTRIBUTION_CAPACITY: (
        "no other tenant and an honest cold price (priced ratio >"
        f"{PRICED_WARM_RATIO_MAX:.0%}): the GPU could not deliver the priced "
        "prefill inside the deadline"
    ),
}


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvictionEvent:
    ts: datetime
    session: str
    reason: str
    estimated_tokens: int
    new_tokens: int
    eta_prefill_s: float | None
    elapsed_s: float
    endpoint: str
    llama_task_id: int | None = None
    slot_id: int | None = None
    #: ``llama_task_id_reason`` when a known slot could not be attributed.
    task_id_reason: str | None = None
    #: ``task_started``/``progress_observed`` are tri-state: ``None`` means the
    #: line predates the split (LP-0MWKQJHSM000CI6W), which is **not** ``no``.
    task_started: bool | None = None
    progress_observed: bool | None = None
    #: Measured contention-queue wait stamped at admission (``None`` = unknown).
    queue_wait_s: float | None = None
    #: LP-0MWM0CPQN009SHJR: the retry-join correlation key — the stable prompt
    #: identity recorded on the eviction line (``None`` on a pre-change line).
    prompt_fp: str | None = None
    #: The per-request correlation id stamped on the record, when present.
    turn: str | None = None

    @property
    def dispatch_start(self) -> datetime:
        return self.ts - timedelta(seconds=self.elapsed_s)

    @property
    def priced_cached_ratio(self) -> float:
        if self.estimated_tokens <= 0:
            return 0.0
        return max(0.0, 1.0 - (self.new_tokens / self.estimated_tokens))


@dataclass(frozen=True)
class AbandonedSlotRecord:
    """One ``abandoned_slot_recorded`` line (the registry entry's provenance).

    ``explicit_class`` is the ``class=`` token the observability change
    (LP-0MXAZWA50007O7SI) appended; ``None`` on a pre-change line, where the
    class has to be derived from the paired eviction. ``ttl_s`` is the entry's
    registry lifetime — the *legacy* deferral bound, which is exactly what the
    by-class cooldown distribution has to expose.
    """

    ts: datetime
    session: str
    slot: int | None = None
    slot_source: str | None = None
    reason: str | None = None
    ttl_s: float | None = None
    progress_observed: bool | None = None
    explicit_class: str | None = None

    def is_live(self, ts: datetime) -> bool:
        """Whether the entry may still defer a dispatch at *ts*.

        An unknown lifetime is treated as live: the report must never drop a
        refusal's attribution because the entry's TTL was not printed.
        """
        if ts < self.ts:
            return False
        if self.ttl_s is None:
            return True
        return (ts - self.ts).total_seconds() < self.ttl_s


@dataclass(frozen=True)
class AbandonedDrainEvent:
    """One ``routing_skip_local reason=abandoned_slot_drain`` line.

    The gate emits the same reason for a **deferral** (a refusal) and for a
    ``starved`` entry that is *skipped* so the retry is admitted
    (``deferral=no``). Only the deferral is a refusal; conflating the two would
    count the fix's admitted retries as its refusals.
    """

    ts: datetime
    session: str
    cooldown_remaining_s: float | None = None
    entry: str | None = None
    explicit_class: str | None = None
    bound_s: float | None = None
    deferral: str | None = None

    @property
    def is_refusal(self) -> bool:
        return self.deferral != "no"


@dataclass(frozen=True)
class DispatchOutcome:
    """One ``local_dispatch_outcome`` line (LP-0MWM0CPQN009SHJR).

    The proxy emits one of these for a local admission (``local_accepted``), a
    local refusal (``local_refused``) and a remote serve (``remote``). A single
    client turn can emit several as the provider chain moves; the join collapses
    them with :data:`RETRY_OUTCOME_PRECEDENCE`.
    """

    ts: datetime
    session: str
    outcome: str
    prompt_fp: str | None = None
    turn: str | None = None
    #: LP-0MXBBYCR8005SCNH: source line order, so consumers can replay events
    #: that share a millisecond in their original order.
    seq: int = 0


@dataclass(frozen=True)
class FirstByte:
    """A first byte for a session, local (``dispatch_first_byte_ms``) or
    remote (``ttft_seconds``).

    ``provider`` is ``"local"`` or the remote ``provider=`` token; ``turn`` is
    the per-request id both lines already carry, used to pair the first byte
    with its outcome line.
    """

    ts: datetime
    session: str
    provider: str
    turn: str | None = None
    seq: int = 0


@dataclass(frozen=True)
class LeaseReleaseEvent:
    """One dispatch ``lease_released`` line (LP-0MXBBYCR8005SCNH).

    ``stalled_for_s`` and ``progress_observed`` are optional because a line may
    predate either field; absence stays ``None`` (unknown), never ``0``/``no``.
    The parse is shared with the served-dispatch report so both scripts read
    the same grammar through :class:`WindowLog`.
    """

    ts: datetime
    session: str
    reason: str
    elapsed_s: float | None = None
    stalled_for_s: float | None = None
    progress_observed: bool | None = None
    turn: str | None = None
    seq: int = 0


@dataclass(frozen=True)
class LocalStreamStart:
    """One ``Stream started: provider=local`` line — a local turn's stream."""

    ts: datetime
    session: str
    turn: str | None = None
    seq: int = 0


@dataclass(frozen=True)
class StreamFinishedEvent:
    """One ``Stream finished`` line, any provider (LP-0MXBBYCR8005SCNH)."""

    ts: datetime
    session: str | None
    provider: str | None
    reason: str | None
    turn: str | None = None
    seq: int = 0


@dataclass(frozen=True)
class StreamErrorEvent:
    """One ``Stream error`` line, any provider (LP-0MXBBYCR8005SCNH)."""

    ts: datetime
    session: str | None
    provider: str | None
    error: str | None
    turn: str | None = None
    seq: int = 0


@dataclass(frozen=True)
class Measurement:
    ts: datetime
    session: str
    total: int
    cache: int
    measured_new_tokens: int
    priced_new_tokens: float | None

    @property
    def measured_cached_ratio(self) -> float:
        return (self.cache / self.total) if self.total > 0 else 0.0


@dataclass(frozen=True)
class ProgressSignature:
    """The ``progress=0`` signature the 22-event baseline was attributed by.

    The parent AC4 measurement classified its events by
    ``lease_extended_during_prefill … progress=None alive=False in_flight=True``
    repeated for the whole lease plus
    ``prefill_wait_exceeds_threshold waited=30s progress=0``. Those two lines
    are captured here so the same signature is reported against any window
    (AC2: the two reports must stay comparable).
    """

    ts: datetime
    session: str
    kind: str
    progress: str


@dataclass(frozen=True)
class StatusPoll:
    ts: datetime
    in_flight_requests: int
    available_slots: int | None
    capacity_hint: str
    #: LP-0MW8VP0XR007UGQF: backend slots the measured signals reported as
    #: occupied (union of ``/slots`` ``is_processing`` and fresh log-derived
    #: progress). ``None`` in a window captured before the field existed.
    measured_in_flight_requests: int | None = None
    #: LP-0MX5CBOE6007SFA0: the session owner recorded beside
    #: ``local_in_flight_requests``. Corroboration only on the legacy
    #: ``in_flight_count`` basis; ``None`` when the line predates the field.
    owner_session_id: str | None = None


@dataclass
class LlamaTaskLifecycle:
    """One backend task segment parsed from ``llama-server.log`` (log order).

    A segment begins at its ``launch_slot_: … processing task`` line and
    accumulates the ``prompt processing progress`` batches, any
    ``stop: cancel task`` line, the ``prompt eval time`` line and the terminal
    ``release: … stop processing`` line. Bare ``operator(): … Connection
    handling canceled`` lines are *not* segments (they carry no task id); they
    are tracked separately on :class:`LlamaLifecycle` so a release paired with
    one is reported as an unjoined-with-cancel, never as a joined task.
    """

    task_id: int | None = None
    slot_id: int | None = None
    launch_index: int = -1
    line_index: int = -1
    progress: list[int] = field(default_factory=list)
    cancel_seen: bool = False
    cancel_after_n_tokens: int = 0
    stop_seen: bool = False
    stop_n_tokens: int | None = None
    eval_time_seen: bool = False
    eval_time_after_cancel: bool = False

    @property
    def progress_after_cancel(self) -> list[int]:
        """Progress lines recorded after the task's cancel line."""
        if not self.cancel_seen:
            return []
        return [n for n in self.progress if n > self.cancel_after_n_tokens]

    @property
    def tokens_after_cancel(self) -> int:
        """Tokens evaluated after the cancel, from the progress lines only."""
        if not self.cancel_seen or not self.progress:
            return 0
        return max(0, self.progress[-1] - self.cancel_after_n_tokens)


@dataclass
class LlamaLifecycle:
    """Parsed ``llama-server.log``: ordered task segments and the observed rate.

    ``observed_rate_tok_s`` is the median ``… tokens per second`` value from the
    file's **Qwen-attributed** ``prompt eval time`` lines — the only seconds
    basis the joiner and the measured window model may use (never
    :data:`ABANDONED_PREFILL_RATE_TOK_S`). The Qwen port comes from the router's
    ``name=Qwen on port <n>`` spawn line, falling back to the single
    otherwise-unannounced eval-line port; the embeddings child's lines are
    excluded (LP-0MW957SKX0079QKC). When no port can be resolved the basis is
    ``None`` rather than a median over mixed models, and
    :attr:`rate_unavailable_reason` says why.

    ``operator_cancels`` holds the line indices of bare ``operator(): …
    Connection handling canceled`` lines — today's cancel shape, which carries no
    task id — so they can be paired (as unjoined-with-cancel) with the releases
    that triggered them.

    The attribution fields are the diagnostic surface AC2/AC3 require: which
    ports were used, which were excluded, how many eval lines contributed, and
    (when the basis is ``None``) the reason.
    """

    segments: list[LlamaTaskLifecycle] = field(default_factory=list)
    operator_cancels: list[int] = field(default_factory=list)
    observed_rate_tok_s: float | None = None
    source: str | None = None
    lines: int = 0
    qwen3_ports: list[int] = field(default_factory=list)
    port_source: str = LLAMA_PORT_SOURCE_NONE
    excluded_ports: list[int] = field(default_factory=list)
    contributing_eval_lines: int = 0
    excluded_eval_lines: int = 0
    eval_lines_total: int = 0
    rate_unavailable_reason: str | None = None


@dataclass
class ReleaseJoin:
    """The outcome of joining one proxy release to the backend log.

    ``segment`` is the :class:`LlamaTaskLifecycle` the release maps to, or
    ``None`` when the release is unjoined (including a release paired with a
    bare ``operator()`` cancel, which has no task lifecycle).
    ``operator_cancel`` records that the release was paired with such a cancel
    line (``cancel_observed=True`` with ``task_id=None``). ``join_basis``
    states how the join was made (AC1: record how each join was made).
    """

    segment: LlamaTaskLifecycle | None = None
    operator_cancel: bool = False
    join_basis: str = "unjoined"


@dataclass
class WindowLog:
    """Everything parsed from one window, indexed for attribution."""

    evictions: list[EvictionEvent] = field(default_factory=list)
    measurements: list[Measurement] = field(default_factory=list)
    lease_extensions: list[tuple[datetime, str]] = field(default_factory=list)
    progress_signatures: list[ProgressSignature] = field(default_factory=list)
    local_completions: list[tuple[datetime, str]] = field(default_factory=list)
    status_polls: list[StatusPoll] = field(default_factory=list)
    #: LP-0MWM0CPQN009SHJR: the retry-outcome join's raw material.
    dispatch_outcomes: list[DispatchOutcome] = field(default_factory=list)
    first_bytes: list[FirstByte] = field(default_factory=list)
    #: LP-0MXAZWCP80004FJN: abandoned-drain refusals and the recorded entries
    #: they must reconcile against.
    abandoned_drain_events: list[AbandonedDrainEvent] = field(default_factory=list)
    abandoned_records: list[AbandonedSlotRecord] = field(default_factory=list)
    #: LP-0MXAZWCP80004FJN: ``(ts, session, progress)`` from
    #: ``lease_extended_during_prefill``. ``progress`` is the numeric prefill
    #: progress last measured for the session, or ``None`` when the line
    #: reported none (``progress=None``). This is the fallback evidence for a
    #: pre-change abandonment whose exact eviction line is absent.
    lease_progress: list[tuple[datetime, str, int | None]] = field(default_factory=list)
    #: LP-0MXBBYCR8005SCNH: per-turn outcome attribution's raw material. The
    #: lease/stream grammar now lives here once, so the served-dispatch report
    #: and this analyser share one parser instead of two.
    lease_releases: list[LeaseReleaseEvent] = field(default_factory=list)
    local_stream_starts: list[LocalStreamStart] = field(default_factory=list)
    stream_finishes: list[StreamFinishedEvent] = field(default_factory=list)
    stream_errors: list[StreamErrorEvent] = field(default_factory=list)
    #: Source-line order for the events appended by :func:`_parse_line`.
    line_seq: int = field(default=0, repr=False)
    lines_in_window: int = 0
    duplicate_lines_dropped: int = 0
    files_read: int = 0

    def measurements_for(self, session: str, start: datetime, end: datetime) -> list[Measurement]:
        return [
            m for m in self.measurements if m.session == session and start <= m.ts <= end
        ]

def _seconds(value: float) -> timedelta:
    return timedelta(seconds=value)


def parse_timestamp(line: str) -> datetime | None:
    match = LINE_TS.match(line)
    if not match:
        return None
    # LP-0MXBBYCR8005SCNH: accept any digit count after the comma (the
    # served-dispatch report historically allowed more than three) while still
    # truncating to milliseconds, so the folded parser keeps its output.
    fraction = (match.group(2) + "000")[:3]
    return datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S").replace(
        microsecond=int(fraction) * 1000
    )


def parse_fields(line: str) -> dict[str, str]:
    return dict(FIELD.findall(line))


def _int(value: str | None) -> int:
    try:
        return max(0, int(str(value)))
    except (TypeError, ValueError):
        return 0


def _maybe_int(value: str | None) -> int | None:
    """``int`` or ``None`` — ``unknown``/absent ids must not become ``0``."""
    if value is None or value == "unknown":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _float(value: str | None) -> float | None:
    if value is None or value == "unknown":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number else None


def _tri_state(value: str | None) -> bool | None:
    """Parse a ``yes``/``no`` log field, keeping absence as ``None``.

    LP-0MWKQJHSM000CI6W added ``task_started`` and ``progress_observed`` to the
    eviction line; a window logged before it carries neither. Mapping absence to
    ``False`` would report every pre-split abort as "task not started", so the
    distinction is preserved deliberately.
    """
    if value is None:
        return None
    token = str(value).strip().lower()
    if token == "yes":
        return True
    if token == "no":
        return False
    return None


def _maybe_queue_wait(value: str | None) -> float | None:
    """Parse ``queue_wait_s``; ``unknown``/absent stays ``None`` (never 0)."""
    return _float(value)


def _maybe_str(value: str | None) -> str | None:
    """Keep a string field, mapping ``unknown``/absent to ``None``.

    LP-0MWM0CPQN009SHJR: a pre-change eviction line carries neither
    ``prompt_fp`` nor ``turn``; absence must stay ``None`` (unattributable),
    never a fabricated empty string, so the join can report it as unknown.
    """
    if value is None or value == "unknown" or value == "":
        return None
    return value


def read_log_lines(paths, failures: list[str] | None = None) -> list[str]:
    """Read every line of *paths*, transparently decompressing ``.gz`` files.

    Unreadable files are skipped and their names appended to *failures*, so a
    caller can report a silently short window instead of publishing a count
    that quietly lost a rotation file.
    """
    lines: list[str] = []
    for path in paths:
        opener = gzip.open if str(path).endswith(".gz") else open
        try:
            with opener(path, "rt", errors="replace") as handle:  # type: ignore[call-overload]
                lines.extend(handle.read().splitlines())
        except OSError:
            if failures is not None:
                failures.append(str(path))
            continue
    return lines


def parse_window(
    lines, start: datetime, end: datetime, *, deduplicate: bool = True
) -> WindowLog:
    """Parse *lines* into a :class:`WindowLog` restricted to ``[start, end)``.

    Identical lines are de-duplicated: rotation preserves pre-restart copies of
    the same log file, so without this the same eviction can be counted twice.
    ``duplicate_lines_dropped`` reports the number removed so the figure is
    auditable rather than silent. ``deduplicate=False`` preserves the historical
    line-counting behaviour of the served-dispatch report, whose output is
    contract-tested byte-for-byte (LP-0MXBBYCR8005SCNH AC2).
    """
    log = WindowLog()
    seen: set[str] = set()
    for raw in lines:
        ts = parse_timestamp(raw)
        if ts is None or not (start <= ts < end):
            continue
        log.lines_in_window += 1
        if deduplicate and raw in seen:
            log.duplicate_lines_dropped += 1
            continue
        seen.add(raw)
        _parse_line(log, ts, raw)
    return log


def _parse_line(log: WindowLog, ts: datetime, line: str) -> None:
    log.line_seq += 1
    seq = log.line_seq
    if "local_eviction_after_acceptance " in line:
        fields = parse_fields(line)
        reason = fields.get("reason")
        if not reason:
            return
        log.evictions.append(
            EvictionEvent(
                ts=ts,
                session=fields.get("session") or "unknown",
                reason=reason,
                estimated_tokens=_int(fields.get("estimated_tokens")),
                new_tokens=_int(fields.get("new_tokens")),
                eta_prefill_s=_float(fields.get("eta_prefill_s")),
                elapsed_s=_float(fields.get("elapsed_s")) or 0.0,
                endpoint=fields.get("endpoint") or "unknown",
                llama_task_id=_maybe_int(fields.get("llama_task_id")),
                slot_id=_maybe_int(fields.get("slot_id")),
                task_id_reason=fields.get("llama_task_id_reason"),
                task_started=_tri_state(fields.get("task_started")),
                progress_observed=_tri_state(fields.get("progress_observed")),
                queue_wait_s=_maybe_queue_wait(fields.get("queue_wait_s")),
                # LP-0MWM0CPQN009SHJR: the retry-join correlation key.
                prompt_fp=_maybe_str(fields.get("prompt_fp")),
                turn=_maybe_str(fields.get("turn")),
            )
        )
        return
    if "abandoned_slot_recorded " in line:
        fields = parse_fields(line)
        session = fields.get("session")
        if session and session != "unknown":
            log.abandoned_records.append(
                AbandonedSlotRecord(
                    ts=ts,
                    session=session,
                    slot=_maybe_int(fields.get("slot")),
                    slot_source=fields.get("slot_source"),
                    reason=fields.get("reason"),
                    ttl_s=_float(fields.get("ttl_s")),
                    progress_observed=_tri_state(fields.get("progress_observed")),
                    explicit_class=_abandonment_class(fields.get("class")),
                )
            )
        return
    if "routing_skip_local " in line:
        fields = parse_fields(line)
        if fields.get("reason") == REASON_ABANDONED_SLOT_DRAIN:
            session = fields.get("session")
            if session:
                log.abandoned_drain_events.append(
                    AbandonedDrainEvent(
                        ts=ts,
                        session=session,
                        cooldown_remaining_s=_float(
                            (fields.get("cooldown_remaining") or "").rstrip("s") or None
                        ),
                        entry=fields.get("entry"),
                        explicit_class=_abandonment_class(fields.get("class")),
                        bound_s=_float(fields.get("bound_s")),
                        deferral=fields.get("deferral"),
                    )
                )
        return
    if "prefill_progress_measured " in line:
        fields = parse_fields(line)
        log.measurements.append(
            Measurement(
                ts=ts,
                session=fields.get("session") or "unknown",
                total=_int(fields.get("total")),
                cache=_int(fields.get("cache")),
                measured_new_tokens=_int(fields.get("measured_new_tokens")),
                priced_new_tokens=_float(fields.get("priced_new_tokens")),
            )
        )
        return
    if "lease_extended_during_prefill " in line:
        fields = parse_fields(line)
        session = fields.get("session")
        if session:
            log.lease_extensions.append((ts, session))
            log.lease_progress.append(
                (ts, session, _maybe_int(fields.get("progress")))
            )
            log.progress_signatures.append(
                ProgressSignature(ts, session, "lease_extended_during_prefill", fields.get("progress") or "unknown")
            )
        return
    if "prefill_wait_exceeds_threshold " in line:
        fields = parse_fields(line)
        session = fields.get("session")
        if session:
            log.progress_signatures.append(
                ProgressSignature(ts, session, "prefill_wait_exceeds_threshold", fields.get("progress") or "unknown")
            )
        return
    if LOCAL_STREAM_STARTED in line:
        # LP-0MXBBYCR8005SCNH: a local turn's stream entry. The turn id makes
        # the turn the unit of outcome attribution (answered vs unanswered).
        fields = parse_fields(line)
        session = fields.get("session")
        if session:
            log.local_stream_starts.append(
                LocalStreamStart(
                    ts=ts,
                    session=session,
                    turn=_maybe_str(fields.get("turn")),
                    seq=seq,
                )
            )
        return
    if LEASE_RELEASED_RE.search(line):
        # LP-0MXBBYCR8005SCNH: the dispatch release half of the release→turn
        # and release→ReadError joins. The anchored regex excludes the
        # audit-tier ``audit_lease_released`` (a different lease).
        fields = parse_fields(line)
        session = fields.get("session")
        if session:
            log.lease_releases.append(
                LeaseReleaseEvent(
                    ts=ts,
                    session=session,
                    reason=fields.get("reason") or "unknown",
                    elapsed_s=_float(fields.get("elapsed_s")),
                    stalled_for_s=_float(fields.get("stalled_for_s")),
                    progress_observed=_tri_state(fields.get("progress_observed")),
                    turn=_maybe_str(fields.get("turn")),
                    seq=seq,
                )
            )
        return
    if "Stream error" in line:
        # LP-0MXBBYCR8005SCNH: stream errors are the failure side of an
        # unanswered turn. Both providers are recorded; consumers filter.
        fields = parse_fields(line)
        log.stream_errors.append(
            StreamErrorEvent(
                ts=ts,
                session=_maybe_str(fields.get("session")),
                provider=_maybe_str(fields.get("provider")),
                error=_maybe_str(fields.get("error")),
                turn=_maybe_str(fields.get("turn")),
                seq=seq,
            )
        )
        return
    if "Stream finished" in line:
        fields = parse_fields(line)
        session = _maybe_str(fields.get("session"))
        provider = _maybe_str(fields.get("provider"))
        log.stream_finishes.append(
            StreamFinishedEvent(
                ts=ts,
                session=session,
                provider=provider,
                reason=_maybe_str(fields.get("reason")),
                turn=_maybe_str(fields.get("turn")),
                seq=seq,
            )
        )
        if "provider=local" in line and session:
            log.local_completions.append((ts, session))
        return
    if "status_request " in line:
        fields = parse_fields(line)
        log.status_polls.append(
            StatusPoll(
                ts=ts,
                in_flight_requests=_int(fields.get("local_in_flight_requests")),
                available_slots=(
                    _int(fields.get("available_slots"))
                    if fields.get("available_slots")
                    else None
                ),
                capacity_hint=fields.get("capacity_hint") or "unknown",
                # LP-0MW8VP0XR007UGQF AC2/AC3: the measured backend occupancy is
                # the same value the availability surface publishes, so the
                # analyser no longer under-counts a busy second slot. ``None``
                # for pre-field windows keeps the fallback to the dispatch
                # count (and so the two reports stay comparable).
                measured_in_flight_requests=(
                    _int(fields.get("measured_in_flight_requests"))
                    if fields.get("measured_in_flight_requests")
                    else None
                ),
                # LP-0MX5CBOE6007SFA0: the owner id travels as legacy-basis
                # corroboration (the status line already carries it).
                owner_session_id=_maybe_str(
                    fields.get("local_owner_session_id")
                ),
            )
        )
        return
    # LP-0MWM0CPQN009SHJR: the retry-outcome join's two raw streams. The proxy
    # emits one ``local_dispatch_outcome`` line per local admission/refusal or
    # remote serve; the first byte on a retry is the pre-existing
    # ``dispatch_first_byte_ms`` (local) or ``ttft_seconds`` (remote) line.
    if "local_dispatch_outcome " in line:
        fields = parse_fields(line)
        session = fields.get("session")
        outcome = fields.get("outcome")
        if session and outcome:
            log.dispatch_outcomes.append(
                DispatchOutcome(
                    ts=ts,
                    session=session,
                    outcome=outcome,
                    prompt_fp=_maybe_str(fields.get("prompt_fp")),
                    turn=_maybe_str(fields.get("turn")),
                    seq=seq,
                )
            )
        return
    if "dispatch_first_byte_ms=" in line:
        fields = parse_fields(line)
        session = fields.get("session")
        if session:
            log.first_bytes.append(
                FirstByte(
                    ts=ts,
                    session=session,
                    provider="local",
                    turn=_maybe_str(fields.get("turn")),
                    seq=seq,
                )
            )
        return
    if "ttft_seconds=" in line:
        fields = parse_fields(line)
        session = fields.get("session")
        if session:
            log.first_bytes.append(
                FirstByte(
                    ts=ts,
                    session=session,
                    provider=fields.get("provider") or "remote",
                    turn=_maybe_str(fields.get("turn")),
                    seq=seq,
                )
            )
        return


# ---------------------------------------------------------------------------
# Counting / split / distributions
# ---------------------------------------------------------------------------


def count_evictions_by_reason(evictions) -> dict[str, int]:
    """Count *eviction-scoped* events, keyed by ``reason``.

    Counting must filter on the ``local_eviction_after_acceptance`` line itself:
    the same ``reason=<...>`` string also appears on the ``measured_cache_abort``
    and lease-release lines of one event, so a raw ``grep -o | wc -l`` on
    ``reason=`` over-counts (LP-0MVS03KCV005BTGE recorded the trap; this
    function is the eviction-scoped form).
    """
    return dict(Counter(event.reason for event in evictions))


def is_audit_session(session: str | None) -> bool:
    """Parent AC4 classifier: ``audit-`` sessions are agent audit traffic."""
    return bool(session) and str(session).startswith(AUDIT_SESSION_PREFIX)


def session_class(session: str | None) -> str:
    return "audit" if is_audit_session(session) else "user"


def _percentiles(values, points=(10, 50, 90)) -> dict[str, float | int | None]:
    numbers = sorted(float(v) for v in values if v is not None)
    if not numbers:
        return {"count": 0, **{f"p{p}": None for p in points}, "min": None, "max": None, "mean": None}
    result: dict[str, float | int | None] = {"count": len(numbers)}
    for point in points:
        result[f"p{point}"] = round(_percentile(numbers, point), 3)
    result["min"] = round(numbers[0], 3)
    result["max"] = round(numbers[-1], 3)
    result["mean"] = round(sum(numbers) / len(numbers), 3)
    return result


def _percentile(sorted_values, point: float) -> float:
    if not sorted_values:
        raise ValueError("empty sequence")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = (len(sorted_values) - 1) * (point / 100.0)
    low = int(rank)
    high = min(low + 1, len(sorted_values) - 1)
    fraction = rank - low
    return float(sorted_values[low]) + (float(sorted_values[high]) - float(sorted_values[low])) * fraction


def distributions(events) -> dict[str, dict]:
    return {
        "estimated_tokens": _percentiles(e.estimated_tokens for e in events),
        "new_tokens": _percentiles(e.new_tokens for e in events),
        "eta_prefill_s": _percentiles(e.eta_prefill_s for e in events),
        "elapsed_s": _percentiles(e.elapsed_s for e in events),
        "priced_cached_ratio": _percentiles(e.priced_cached_ratio for e in events),
    }


def reason_split(events, hours: float) -> dict[str, dict]:
    """Per-reason total, user/audit split and hourly rate for each class."""
    by_reason: dict[str, dict] = {}
    for reason, group in _group_by(events, lambda e: e.reason).items():
        user = sum(1 for e in group if session_class(e.session) == "user")
        audit = len(group) - user
        by_reason[reason] = {
            "total": len(group),
            "user": user,
            "audit": audit,
            "user_per_hour": round(user / hours, 3) if hours else None,
            "audit_per_hour": round(audit / hours, 3) if hours else None,
            "total_per_hour": round(len(group) / hours, 3) if hours else None,
            "distinct_sessions": len({e.session for e in group}),
            "distinct_user_sessions": len({e.session for e in group if session_class(e.session) == "user"}),
        }
    return by_reason


def _group_by(items, key) -> dict:
    grouped: dict = defaultdict(list)
    for item in items:
        grouped[key(item)].append(item)
    return dict(grouped)


def _share(part: int, total: int) -> float:
    """A count's share of a total (0.0 for an empty population)."""
    return round((part / total), 4) if total else 0.0


def _elapsed_buckets(events, deadline_seconds: float) -> dict:
    """The three stall buckets AC2 asks for, over one event population.

    ``under_1s`` is the fast-detour class (``measured_cache_deficit`` does its
    job here), ``under_5s`` widens it slightly, and ``at_or_near_deadline``
    counts the clients that waited the whole backstop. Shares are of the
    population passed in, so a reason with two events and one sub-second abort
    reports 0.5 rather than diluting it against the whole window.
    """
    threshold = round(deadline_seconds - NEAR_DEADLINE_SLACK_S, 3)
    total = len(events)
    sub_second = sum(1 for e in events if e.elapsed_s < SUB_SECOND_STALL_S)
    short = sum(1 for e in events if e.elapsed_s < SHORT_STALL_S)
    near = sum(1 for e in events if e.elapsed_s >= threshold)
    return {
        "under_1s": {"count": sub_second, "share": _share(sub_second, total)},
        "under_5s": {"count": short, "share": _share(short, total)},
        "at_or_near_deadline": {
            "count": near,
            "share": _share(near, total),
            "threshold_s": threshold,
        },
    }


def _stall_row(events, hours: float, deadline_seconds: float, *, keep_values: bool) -> dict:
    """One aggregate stall row: events, Σ seconds, the per-hour rate, shape.

    ``keep_values`` adds the raw per-event ``elapsed_s`` list. Only the
    per-reason-per-class rows keep it: the report layer composes the (b2)
    composite (``prefill_deadline`` + ``measured_cache_deficit``) from those
    two lists, which keeps the composite's definition in one place instead of
    duplicating it here.
    """
    stalls = [float(event.elapsed_s) for event in events]
    total_seconds = round(sum(stalls), 3)
    row = {
        "events": len(events),
        "stall_seconds": total_seconds,
        "stall_seconds_per_hour": (
            round(total_seconds / hours, 3) if hours else 0.0
        ),
        "percentiles": _percentiles(stalls, STALL_PERCENTILES),
        "buckets": _elapsed_buckets(events, deadline_seconds),
    }
    if keep_values:
        row["values"] = [round(value, 3) for value in stalls]
    return row


def stall_cost(
    evictions,
    hours: float,
    deadline_seconds: float = DEFAULT_PREFILL_DEADLINE_S,
) -> dict:
    """The stall-weighted cost of a window's post-acceptance evictions (AC1/AC2).

    Publishes ``stall_seconds_per_hour = Σ elapsed_s / hours`` for the window,
    for each reason and for each reason x session class, beside the existing
    per-event rate (which stays in ``evictions.per_hour`` and ``reason_split``
    unchanged). This is the figure that can reward making aborts faster: two
    ``measured_cache_deficit`` aborts totalling 0.8 s and one
    ``prefill_deadline`` stall totalling 180 s are 1 and 1 to the event rate
    and 0.8 s/h and 180 s/h here.

    Derived only from :data:`STALL_SOURCE_FIELDS`, every one of which the
    ``local_eviction_after_acceptance`` line already carries, so nothing about
    the proxy's emission changes (AC6).
    """
    deadline_seconds = float(deadline_seconds)
    by_reason: dict[str, dict] = {}
    for reason, group in sorted(_group_by(evictions, lambda e: e.reason).items()):
        row = _stall_row(group, hours, deadline_seconds, keep_values=False)
        row["by_session_class"] = {
            cls: _stall_row(
                [event for event in group if session_class(event.session) == cls],
                hours,
                deadline_seconds,
                keep_values=True,
            )
            for cls in ("user", "audit")
        }
        by_reason[str(reason)] = row

    # Any new eviction reason must reach the payload without a code change: the
    # session-class buckets are built from the classifier, not from a reason
    # allowlist.
    total = _stall_row(evictions, hours, deadline_seconds, keep_values=False)
    total["by_session_class"] = {
        cls: _stall_row(
            [event for event in evictions if session_class(event.session) == cls],
            hours,
            deadline_seconds,
            keep_values=False,
        )
        for cls in ("user", "audit")
    }
    return {
        "hours": round(hours, 3),
        "deadline_seconds": deadline_seconds,
        "buckets": {
            "sub_second_s": SUB_SECOND_STALL_S,
            "short_stall_s": SHORT_STALL_S,
            "near_deadline_slack_s": NEAR_DEADLINE_SLACK_S,
        },
        "source_fields": list(STALL_SOURCE_FIELDS),
        "total": total,
        "by_reason": by_reason,
        "note": STALL_COST_NOTE,
    }


def _release_label(value: bool | None) -> str:
    """Render a tri-state release-context flag as ``yes``/``no``/``unknown``."""
    if value is None:
        return "unknown"
    return "yes" if value else "no"


def _queue_wait_bucket(seconds: float | None) -> str:
    """Bucket a measured queue wait; ``None`` (unmeasured) is ``unknown``."""
    if seconds is None:
        return "unknown"
    value = float(seconds)
    if value <= 0:
        return "zero"
    if value <= 1:
        return "(0, 1]"
    if value <= 5:
        return "(1, 5]"
    if value <= 30:
        return "(5, 30]"
    return "> 30"


def _release_aggregate(events, hours: float, population: int) -> dict:
    """One release-context row: events, share, session split, Σ stall."""
    group = list(events)
    user = sum(1 for effect in group if session_class(effect.session) == "user")
    seconds = round(sum(float(effect.elapsed_s) for effect in group), 3)
    return {
        "events": len(group),
        "share": _share(len(group), population),
        "user": user,
        "audit": len(group) - user,
        "stall_seconds": seconds,
        "stall_seconds_per_hour": round(seconds / hours, 3) if hours else 0.0,
    }


def _task_id_reason_counts(events) -> dict:
    counts = Counter(
        effect.task_id_reason for effect in events if effect.task_id_reason
    )
    return dict(sorted(counts.items()))


def _phase_aggregate(events, hours: float, population: int) -> dict:
    """One reason x task_started cell for the residual gate (LP-0MWM0CSDL008RB1E).

    The gate splits every reason into *before-start* (``task_started=no``) and
    *mid-prefill* (``task_started=yes``) and publishes, per cell, the user-class
    event base, the user stall cost and the user p95. This is additive to
    :func:`_release_aggregate`: existing keys are unchanged, only the
    per-session-class stall split and the user p95 are added so a consumer does
    not have to re-parse the raw logs.
    """
    group = list(events)
    user = [effect for effect in group if session_class(effect.session) == "user"]
    audit = [effect for effect in group if session_class(effect.session) != "user"]
    user_seconds = round(sum(float(effect.elapsed_s) for effect in user), 3)
    audit_seconds = round(sum(float(effect.elapsed_s) for effect in audit), 3)
    row = _release_aggregate(group, hours, population)
    row.update(
        {
            "user_stall_seconds": user_seconds,
            "user_stall_seconds_per_hour": (
                round(user_seconds / hours, 3) if hours else 0.0
            ),
            "audit_stall_seconds": audit_seconds,
            "user_p95": _percentiles(
                (float(effect.elapsed_s) for effect in user), (95,)
            )["p95"],
        }
    )
    return row


def release_context_split(evictions, hours: float) -> dict:
    """Classify a window's evictions by release context (V1 AC3).

    LP-0MWM0CP4B001088M AC3: once the umbrella ``no_progress_watchdog`` label
    was split (LP-0MWKQJHSM000CI6W), a window must classify every
    post-acceptance abort by the emitted reason, ``task_started``,
    ``progress_observed`` and the queue-wait bucket, and must make the
    never-started share explicit and comparable with the group-2 baseline
    (20/184 ``llama_task_id_reason=task_id_not_started``).

    Two honesty rules are structural rather than advisory:

    - a pre-split line carries none of the three fields and lands in the
      ``unknown`` row of every dimension (absence is never inferred as ``no``);
    - ``task_started=no`` is published together with a split by whether the
      slot was resolvable, because only a *known* slot with no backend task
      carries ``task_id_not_started`` — a dispatch whose slot is unknown is not
      attributable, which is weaker evidence than a task that never started.
    """
    events = list(evictions)
    population = len(events)
    with_context = [effect for effect in events if effect.task_started is not None]

    by_reason: dict[str, dict] = {}
    for reason, group in sorted(_group_by(events, lambda e: e.reason).items()):
        row = _release_aggregate(group, hours, population)
        row["never_started"] = sum(
            1
            for effect in group
            if effect.task_id_reason == TASK_ID_REASON_NOT_STARTED
        )
        # LP-0MWM0CSDL008RB1E AC1: per-reason before-start / mid-prefill cells,
        # so the residual gate can measure every reason in both phases without
        # re-reading the logs (additive; pre-existing keys untouched).
        row["by_task_started"] = {
            label: _phase_aggregate(
                [
                    effect
                    for effect in group
                    if _release_label(effect.task_started) == label
                ],
                hours,
                population,
            )
            for label in ("yes", "no", "unknown")
        }
        by_reason[str(reason)] = row

    by_task_started = {
        label: _release_aggregate(
            [e for e in events if _release_label(e.task_started) == label],
            hours,
            population,
        )
        for label in ("yes", "no", "unknown")
    }
    by_progress_observed = {
        label: _release_aggregate(
            [e for e in events if _release_label(e.progress_observed) == label],
            hours,
            population,
        )
        for label in ("yes", "no", "unknown")
    }
    by_queue_wait_bucket = {
        label: _release_aggregate(
            [e for e in events if _queue_wait_bucket(e.queue_wait_s) == label],
            hours,
            population,
        )
        for label in QUEUE_WAIT_BUCKET_LABELS
    }

    not_started_reason = [
        effect
        for effect in events
        if effect.task_id_reason == TASK_ID_REASON_NOT_STARTED
    ]
    never_started = _release_aggregate(not_started_reason, hours, population)
    never_started["basis"] = f"llama_task_id_reason={TASK_ID_REASON_NOT_STARTED}"
    never_started["by_task_id_reason"] = _task_id_reason_counts(not_started_reason)
    never_started["by_reason"] = dict(
        sorted(
            Counter(effect.reason for effect in not_started_reason).items()
        )
    )

    task_started_no = [effect for effect in events if effect.task_started is False]
    by_slot = {
        "slot_known": [effect for effect in task_started_no if effect.slot_id is not None],
        "slot_unknown": [effect for effect in task_started_no if effect.slot_id is None],
    }
    task_started_no_by_slot: dict[str, dict] = {}
    for label, group in by_slot.items():
        row = _release_aggregate(group, hours, population)
        row["by_task_id_reason"] = _task_id_reason_counts(group)
        task_started_no_by_slot[label] = row

    priced_as_new = [
        effect
        for effect in events
        if effect.estimated_tokens > 0
        and effect.new_tokens >= effect.estimated_tokens
    ]
    priced = _release_aggregate(priced_as_new, hours, population)

    total_seconds = round(
        sum(float(effect.elapsed_s) for effect in events), 3
    )
    return {
        "hours": round(hours, 3),
        "events": population,
        "events_with_release_context": len(with_context),
        "events_without_release_context": population - len(with_context),
        "stall_seconds": total_seconds,
        "stall_seconds_per_hour": (
            round(total_seconds / hours, 3) if hours else 0.0
        ),
        "source_fields": list(RELEASE_CONTEXT_SOURCE_FIELDS),
        "queue_wait_buckets": list(QUEUE_WAIT_BUCKET_LABELS),
        "by_reason": by_reason,
        "by_task_started": by_task_started,
        "by_progress_observed": by_progress_observed,
        "by_queue_wait_bucket": by_queue_wait_bucket,
        "never_started": never_started,
        "task_started_no_by_slot": task_started_no_by_slot,
        "priced_as_new_compute": priced,
        "note": RELEASE_CONTEXT_NOTE,
    }


# ---------------------------------------------------------------------------
# Retry-outcome join (LP-0MWM0CPQN009SHJR)
# ---------------------------------------------------------------------------


def _terminal_outcome(group: list[DispatchOutcome]) -> str:
    """The terminal outcome of one retry turn, by :data:`RETRY_OUTCOME_PRECEDENCE`.

    A provider chain can emit several ``local_dispatch_outcome`` lines for one
    client request (a local refusal that then escalates remotely, or two local
    admits across an in-request retry); the turn's terminal outcome is the
    first name present in precedence order.
    """
    present = {item.outcome for item in group}
    for name in RETRY_OUTCOME_PRECEDENCE:
        if name in present:
            return name
    return group[-1].outcome if group else RETRY_OUTCOME_NONE


def _join_abort_row(
    event: EvictionEvent,
    outcomes_after: list[DispatchOutcome],
    first_bytes_after: list[FirstByte],
) -> dict:
    """One abort's join row: outcome, same-prompt, latency, completion.

    *outcomes_after* is the session's ``local_dispatch_outcome`` lines strictly
    after the abort (earliest first); *first_bytes_after* the session's first
    bytes strictly after the abort. ``none`` is reported when no next dispatch
    was observed; a first-byte latency is only meaningful for a completed
    retry. Absent correlation keys render ``None`` (never a guessed value).
    """
    row: dict = {
        "ts": event.ts.isoformat(sep=" ", timespec="seconds"),
        "session": event.session,
        "reason": event.reason,
        "elapsed_s": round(float(event.elapsed_s), 3),
        "prompt_fp": event.prompt_fp,
        "turn": event.turn,
    }
    if not outcomes_after:
        row["outcome"] = RETRY_OUTCOME_NONE
        row["retried"] = False
        row["same_prompt"] = None
        row["abort_to_first_byte_s"] = None
        row["completed"] = False
        row["retry_turn"] = None
        row["retry_prompt_fp"] = None
        return row

    first = outcomes_after[0]
    turn = first.turn if first.turn else None
    # Collapse a single turn's several outcome lines (the chain can move local
    # refusal -> remote in one request) to its terminal outcome.
    group = [
        item for item in outcomes_after if turn is None or item.turn == turn
    ]
    outcome = _terminal_outcome(group)
    retry_fp = first.prompt_fp
    same_prompt = None
    if event.prompt_fp and retry_fp:
        same_prompt = event.prompt_fp == retry_fp

    # The retry's first byte: the earliest same-session first-byte line whose
    # turn matches the retry (or simply the earliest after the retry's outcome
    # line when no turn was bound). ``dispatch_first_byte_ms`` for local,
    # ``ttft_seconds`` for remote.
    fb = None
    if turn is not None:
        for candidate in first_bytes_after:
            if candidate.turn == turn and candidate.ts >= first.ts:
                fb = candidate
                break
    if fb is None:
        for candidate in first_bytes_after:
            if candidate.ts >= first.ts:
                fb = candidate
                break
    row["retried"] = outcome != RETRY_OUTCOME_NONE
    row["outcome"] = outcome
    row["same_prompt"] = same_prompt
    row["completed"] = fb is not None
    row["abort_to_first_byte_s"] = (
        round((fb.ts - event.ts).total_seconds(), 3) if fb is not None else None
    )
    row["retry_turn"] = first.turn
    row["retry_prompt_fp"] = first.prompt_fp
    row["first_byte_provider"] = fb.provider if fb is not None else None
    return row


def _retry_stats(rows: list[dict]) -> dict:
    """One aggregate row: aborts, retried share, outcome split, latency, route."""
    total = len(rows)
    outcome = Counter(row["outcome"] for row in rows)
    retried = sum(1 for row in rows if row["retried"])
    completed = sum(1 for row in rows if row["completed"])
    same = sum(1 for row in rows if row["same_prompt"] is True)
    same_unknown = sum(1 for row in rows if row["same_prompt"] is None)
    latencies = [
        float(row["abort_to_first_byte_s"])
        for row in rows
        if row["completed"] and row["abort_to_first_byte_s"] is not None
    ]
    providers = Counter(
        row["first_byte_provider"]
        for row in rows
        if row["completed"] and row.get("first_byte_provider")
    )
    providers_sorted = dict(sorted(providers.items()))
    return {
        "aborts": total,
        "retried": {"count": retried, "share": _share(retried, total)},
        "outcome": {
            name: outcome.get(name, 0) for name in RETRY_JOIN_OUTCOME_VOCABULARY
        },
        "same_prompt": {
            "count": same,
            "share_of_retried": _share(same, retried) if retried else 0.0,
            "unknown": same_unknown,
        },
        "abort_to_first_byte_s": _percentiles(latencies, RETRY_JOIN_PERCENTILES),
        "route_split": {
            "completed": completed,
            "by_provider": providers_sorted,
            "share": {
                name: _share(count, completed)
                for name, count in providers_sorted.items()
            },
            "not_completed": total - completed,
        },
        "completed": {"count": completed, "share": _share(completed, total)},
        "never_completed": {
            "count": total - completed,
            "share": _share(total - completed, total),
        },
    }


def retry_join(log: WindowLog, hours: float) -> dict:
    """Join every post-acceptance abort to the caller's next dispatch (AC1-AC3).

    Per abort the row reports the next dispatch outcome of the same session
    (``local_accepted`` / ``local_refused`` / ``remote`` / ``none``), whether
    that retry carried the same prompt (``prompt_fp`` equality), and the time
    from the abort to the retry's first byte (measured only when the retry
    completed inside the window). Aggregates are published per abort reason
    (share retried, median/p95 extra latency to first byte, share that never
    completed in the window, and the route that served the retry) beside the
    overall row and the same figures split by session class, so the
    user-visible cost can be read without the audit population. Log-only:
    nothing here reads or changes proxy configuration (AC4).
    """
    outcomes = sorted(log.dispatch_outcomes, key=lambda o: (o.ts, o.session))
    first_bytes = sorted(log.first_bytes, key=lambda f: (f.ts, f.session))
    rows: list[dict] = []
    for event in sorted(log.evictions, key=lambda e: (e.ts, e.session)):
        outcomes_after = [
            o for o in outcomes if o.session == event.session and o.ts > event.ts
        ]
        first_after = [
            f for f in first_bytes if f.session == event.session and f.ts > event.ts
        ]
        rows.append(_join_abort_row(event, outcomes_after, first_after))

    by_reason: dict[str, dict] = {}
    for reason, group in _group_by(rows, lambda r: r["reason"]).items():
        by_reason[str(reason)] = _retry_stats(group)
    by_session_class = {
        session_class_name: _retry_stats(
            [row for row in rows if session_class(row["session"]) == session_class_name]
        )
        for session_class_name in ("user", "audit")
    }
    return {
        "hours": round(hours, 3),
        "aborts": len(rows),
        "source_fields": list(RETRY_JOIN_SOURCE_FIELDS),
        "outcome_vocabulary": list(RETRY_JOIN_OUTCOME_VOCABULARY),
        "tolerance": RETRY_JOIN_TOLERANCE,
        "caveat": RETRY_JOIN_CAVEAT,
        "total": _retry_stats(rows),
        "by_reason": by_reason,
        "by_session_class": by_session_class,
        "note": RETRY_JOIN_NOTE,
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Local turn outcome attribution (LP-0MXBBYCR8005SCNH)
# ---------------------------------------------------------------------------


def _iso_ms(ts: datetime | None) -> str | None:
    if ts is None:
        return None
    return ts.isoformat(sep=" ", timespec="milliseconds")


def local_turn_outcomes(log: WindowLog, hours: float) -> dict:
    """Classify every local turn as answered or unanswered.

    LP-0MXBBYCR8005SCNH residual scope. A **local turn** is a ``(session,
    turn)`` pair the proxy admitted locally: either a
    ``local_dispatch_outcome outcome=local_accepted`` line or a ``Stream
    started: provider=local`` line.

    Outcomes are classified from the terminals recorded for that turn:

    * ``answered`` — a local ``Stream finished`` with a non-error reason;
    * ``answered_elsewhere`` — the local attempt did not answer, but a remote
      provider's ``Stream finished`` for the same turn did (fallback);
    * ``unanswered`` — ``error_terminal`` (a synthetic
      ``Stream finished: reason=error`` / ``client_disconnect``) or
      ``no_terminal`` (no terminal chunk from any provider in the window).

    The parent AC4 share uses the ``Stream finished … provider=local`` turn
    denominator (the same 3-of-1,811 baseline and 329-of-3,051 regression);
    ``answered_elsewhere`` and ``client_visible_unanswered`` are reported
    separately so neither silently changes that denominator.

    Every dispatch ``lease_released`` is attached to the session's active turn
    so a turn that saw a release can be reported answered vs unanswered. For
    each unanswered turn the **remote-exit duration** is the interval from the
    turn's failure to the session's next local route re-entry (the next
    ``local_accepted`` or local ``Stream started`` for that session, whichever
    is earlier). A session that never returns locally inside the window
    reports ``null`` and is counted as ``open`` rather than silently dropped.

    The events are read from :class:`WindowLog` only; no second log grammar is
    introduced (AC2).
    """
    hours = max(hours, 0.0)
    # (ts, seq, rank, kind, event) — rank only breaks exact ties when a log was
    # built by hand without sequence numbers.
    events: list[tuple[datetime, int, int, str, object]] = []
    for event in log.dispatch_outcomes:
        if event.outcome == "local_accepted":
            events.append((event.ts, event.seq, 20, "accepted", event))
    for event in log.local_stream_starts:
        events.append((event.ts, event.seq, 30, "stream_started", event))
    for event in log.first_bytes:
        if event.provider == "local":
            events.append((event.ts, event.seq, 40, "first_byte", event))
    for event in log.lease_releases:
        events.append((event.ts, event.seq, 50, "lease_released", event))
    for event in log.stream_errors:
        if event.provider == "local":
            events.append((event.ts, event.seq, 60, "stream_error", event))
    for event in log.stream_finishes:
        # Remote terminals are read too: a local attempt that fell back and was
        # answered elsewhere must not be reported as an unanswered turn.
        events.append((event.ts, event.seq, 70, "stream_finished", event))
    events.sort(key=lambda item: (item[0], item[1], item[2]))

    turns: dict[tuple[str, str], dict] = {}
    current_turn: dict[str, tuple[str, str]] = {}
    reentries: dict[str, list[tuple[datetime, tuple[str, str]]]] = defaultdict(list)
    unmatched_releases = 0

    def ensure(session: str, turn: str | None, ts: datetime, seq: int) -> tuple[str, str]:
        key = (session, turn) if turn else (session, f"#{seq}")
        record = turns.get(key)
        if record is None:
            record = {
                "session": session,
                "turn": turn,
                "start_ts": ts,
                "accepted_ts": None,
                "stream_started_ts": None,
                "first_byte_ts": None,
                "first_byte": None,
                "finishes": [],
                "errors": [],
                "releases": [],
            }
            turns[key] = record
        else:
            record["start_ts"] = min(record["start_ts"], ts)
        return key

    def key_for(session: str | None, turn: str | None) -> tuple[str, str] | None:
        if not session:
            return None
        if turn and (session, turn) in turns:
            return (session, turn)
        return current_turn.get(session)

    for ts, seq, _rank, kind, event in events:
        if kind == "accepted":
            key = ensure(event.session, event.turn, ts, seq)
            turns[key]["accepted_ts"] = ts
            current_turn[event.session] = key
            reentries[event.session].append((ts, key))
        elif kind == "stream_started":
            key = ensure(event.session, event.turn, ts, seq)
            if turns[key]["stream_started_ts"] is None:
                turns[key]["stream_started_ts"] = ts
            current_turn[event.session] = key
            reentries[event.session].append((ts, key))
        elif kind == "first_byte":
            key = key_for(event.session, event.turn)
            if key is not None:
                if turns[key]["first_byte_ts"] is None:
                    turns[key]["first_byte_ts"] = ts
        elif kind == "lease_released":
            key = key_for(event.session, event.turn)
            if key is None:
                unmatched_releases += 1
            else:
                turns[key]["releases"].append((ts, event.reason))
        elif kind == "stream_error":
            key = key_for(event.session, event.turn)
            if key is not None:
                turns[key]["errors"].append((ts, event.error))
        elif kind == "stream_finished":
            if event.turn and (event.session, event.turn) in turns:
                key: tuple[str, str] | None = (event.session, event.turn)
            elif event.provider == "local":
                key = ensure(event.session, event.turn, ts, seq)
            else:
                key = key_for(event.session, event.turn)
            if key is not None:
                turns[key]["finishes"].append((ts, event.reason, event.provider))

    rows: list[dict] = []
    for key, record in turns.items():
        finishes = sorted(record["finishes"], key=lambda item: item[0])
        errors = sorted(record["errors"], key=lambda item: item[0])
        releases = sorted(record["releases"], key=lambda item: item[0])
        local_finishes = [item for item in finishes if item[2] == "local"]
        local_answer = next(
            (
                (ts, reason)
                for ts, reason, _provider in local_finishes
                if (reason or "") not in NON_ANSWER_TERMINAL_REASONS
            ),
            None,
        )
        anywhere_answer = next(
            (
                (ts, reason)
                for ts, reason, _provider in finishes
                if (reason or "") not in NON_ANSWER_TERMINAL_REASONS
            ),
            None,
        )
        if local_answer is not None:
            outcome = "answered"
            cause = None
            terminal_ts, terminal_reason = local_answer
        elif local_finishes:
            # A local terminal already reached the client with an error; that
            # is the local stream's outcome even if a remote answer follows.
            outcome = "unanswered"
            cause = "error_terminal"
            terminal_ts, terminal_reason, _provider = local_finishes[0]
        elif anywhere_answer is not None:
            # The local attempt did not answer, but a remote provider reached a
            # terminal chunk for the same turn: answered elsewhere, not lost.
            outcome = "answered_elsewhere"
            cause = None
            terminal_ts, terminal_reason = anywhere_answer
        elif finishes:
            outcome = "unanswered"
            cause = "error_terminal"
            terminal_ts, terminal_reason, _provider = finishes[0]
        else:
            outcome = "unanswered"
            cause = "no_terminal"
            terminal_reason = errors[0][1] if errors else None
            terminal_ts = (
                errors[-1][0]
                if errors
                else (releases[-1][0] if releases else None)
            )
        failure_ts = terminal_ts or record["start_ts"]
        remote_exit_s: float | None = None
        resumed_ts: datetime | None = None
        if outcome == "unanswered":
            candidates = sorted(
                (
                    (ts, reentry_key)
                    for ts, reentry_key in reentries.get(record["session"], [])
                    if ts > failure_ts and reentry_key != key
                ),
                key=lambda item: item[0],
            )
            if candidates:
                resumed_ts = candidates[0][0]
                remote_exit_s = round(
                    (resumed_ts - failure_ts).total_seconds(), 3
                )
        rows.append(
            {
                "session": record["session"],
                "turn": record["turn"],
                "started_ts": _iso_ms(record["start_ts"]),
                "accepted_ts": _iso_ms(record["accepted_ts"]),
                "stream_started_ts": _iso_ms(record["stream_started_ts"]),
                "first_byte_ts": _iso_ms(record["first_byte_ts"]),
                "outcome": outcome,
                "cause": cause,
                "has_local_terminal": bool(local_finishes),
                "terminal_ts": _iso_ms(terminal_ts),
                "terminal_reason": terminal_reason,
                "failure_ts": _iso_ms(failure_ts),
                "lease_releases": [
                    {"ts": _iso_ms(ts), "reason": reason}
                    for ts, reason in releases
                ],
                "release_reasons": sorted({reason for _ts, reason in releases}),
                "remote_exit_s": remote_exit_s,
                "resumed_ts": _iso_ms(resumed_ts),
                "remote_exit_open": outcome == "unanswered" and remote_exit_s is None,
            }
        )
    rows.sort(key=lambda row: (row["started_ts"] or "", row["session"] or "", row["turn"] or ""))

    # Parent AC4's share uses the ``Stream finished … provider=local`` turn
    # denominator (same as the 3-of-1,811 baseline and 329-of-3,051
    # regression); local attempts whose terminal came from a remote provider or
    # never arrived are reported separately, never folded into that share.
    stream_finished_turns = [row for row in rows if row["has_local_terminal"]]
    answered = [row for row in stream_finished_turns if row["outcome"] == "answered"]
    unanswered_local = [
        row for row in stream_finished_turns if row["outcome"] == "unanswered"
    ]
    answered_elsewhere = [row for row in rows if row["outcome"] == "answered_elsewhere"]
    client_unanswered = [row for row in rows if row["outcome"] == "unanswered"]
    with_release = [row for row in rows if row["lease_releases"]]
    by_reason: dict[str, dict] = {}
    for row in with_release:
        answered_flag = row["outcome"] in ("answered", "answered_elsewhere")
        for reason in row["release_reasons"]:
            bucket = by_reason.setdefault(
                reason,
                {
                    "turns": 0,
                    "answered": 0,
                    "answered_local": 0,
                    "answered_elsewhere": 0,
                    "unanswered": 0,
                },
            )
            bucket["turns"] += 1
            bucket["answered" if answered_flag else "unanswered"] += 1
            if row["outcome"] == "answered":
                bucket["answered_local"] += 1
            elif row["outcome"] == "answered_elsewhere":
                bucket["answered_elsewhere"] += 1
    observed_exit = [
        row["remote_exit_s"]
        for row in client_unanswered
        if row["remote_exit_s"] is not None
    ]
    error_terminal = sum(
        1 for row in client_unanswered if row["cause"] == "error_terminal"
    )
    no_terminal = len(client_unanswered) - error_terminal
    total = len(rows)
    finished_total = len(stream_finished_turns)
    return {
        "hours": round(hours, 3),
        "local_turns": {
            "total": total,
            "per_hour": round(total / hours, 3) if hours else None,
        },
        "local_stream_finished_turns": {
            "total": finished_total,
            "per_hour": round(finished_total / hours, 3) if hours else None,
            "answered": len(answered),
            "answered_share": _share(len(answered), finished_total),
            "unanswered": len(unanswered_local),
            "unanswered_share": _share(len(unanswered_local), finished_total),
        },
        "answered": {
            "total": len(answered),
            "share": _share(len(answered), finished_total),
        },
        "unanswered": {
            "total": len(unanswered_local),
            "share": _share(len(unanswered_local), finished_total),
            "per_hour": round(len(unanswered_local) / hours, 3) if hours else None,
        },
        "answered_elsewhere": {
            "total": len(answered_elsewhere),
            "per_hour": round(len(answered_elsewhere) / hours, 3) if hours else None,
        },
        # Reported separately from the local-stream share (parent AC4): turns
        # where no usable answer reached the client (error terminal or none).
        "client_visible_unanswered": {
            "total": len(client_unanswered),
            "error_terminal": error_terminal,
            "no_terminal": no_terminal,
            "share_of_all_local_turns": _share(len(client_unanswered), total),
        },
        "lease_release_join": {
            "turns": len(with_release),
            "answered": sum(
                1
                for row in with_release
                if row["outcome"] in ("answered", "answered_elsewhere")
            ),
            "answered_local": sum(
                1 for row in with_release if row["outcome"] == "answered"
            ),
            "answered_elsewhere": sum(
                1 for row in with_release if row["outcome"] == "answered_elsewhere"
            ),
            "unanswered": sum(
                1 for row in with_release if row["outcome"] == "unanswered"
            ),
            "by_reason": dict(sorted(by_reason.items())),
            "unmatched_releases": unmatched_releases,
        },
        "remote_exit": {
            "unanswered": len(client_unanswered),
            "observed": len(observed_exit),
            "open": sum(1 for row in client_unanswered if row["remote_exit_open"]),
            "duration_s": _percentiles(observed_exit, points=(50, 90)),
            "definition": (
                "seconds from an unanswered turn's failure to the same session's "
                "next local route re-entry (local_accepted or local Stream started); "
                "null when the session does not return locally inside the window"
            ),
        },
        "turns": rows,
    }


def local_turn_outcome_markdown(block: dict) -> str:
    """Render the ``local_turn_outcomes`` block as a Markdown section."""
    turns = block["local_turns"]
    finished = block["local_stream_finished_turns"]
    answered = block["answered"]
    unanswered = block["unanswered"]
    elsewhere = block["answered_elsewhere"]
    client = block["client_visible_unanswered"]
    join = block["lease_release_join"]
    exit_block = block["remote_exit"]
    duration = exit_block["duration_s"]
    lines = [
        "### Local turn outcomes",
        "",
        f"- Local turns: **{turns['total']}**"
        + (f" ({turns['per_hour']}/h)" if turns["per_hour"] is not None else ""),
        f"- Local `Stream finished` turns: {finished['total']}"
        + (
            f" ({finished['per_hour']}/h)"
            if finished["per_hour"] is not None
            else ""
        )
        + " — the parent AC4 denominator",
        f"- Answered: {answered['total']} ({answered['share']:.1%})",
        f"- Unanswered: {unanswered['total']} ({unanswered['share']:.1%})",
        f"- Answered elsewhere (remote terminal for the same turn): "
        f"{elsewhere['total']}",
        f"- Client-visible unanswered (no usable answer): "
        f"{client['total']} (error terminal {client['error_terminal']}, "
        f"no terminal {client['no_terminal']}; "
        f"{client['share_of_all_local_turns']:.1%} of all local turns)",
        f"- Turns that saw a `lease_released`: {join['turns']} "
        f"(answered {join['answered']} = local {join['answered_local']} + "
        f"elsewhere {join['answered_elsewhere']}, unanswered {join['unanswered']})",
        "",
        "#### Turns by release reason",
        "",
    ]
    if join["by_reason"]:
        lines += [
            "| release reason | turns | answered | local answer | elsewhere | unanswered |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for reason, bucket in join["by_reason"].items():
            lines.append(
                f"| {reason} | {bucket['turns']} | {bucket['answered']} "
                f"| {bucket['answered_local']} | {bucket['answered_elsewhere']} "
                f"| {bucket['unanswered']} |"
            )
    else:
        lines.append("No local turn saw a `lease_released` in the window.")
    lines += [
        "",
        "#### Remote exit after an unanswered turn",
        "",
        f"- Observed: {exit_block['observed']} of {exit_block['unanswered']} "
        f"(open at window end: {exit_block['open']})",
        f"- Duration (s): p50 {duration['p50']}, p90 {duration['p90']}, "
        f"max {duration['max']}",
        "",
        "| started | session | turn | cause | terminal reason | remote exit s |",
        "|---|---|---|---|---|---:|",
    ]
    for row in block["turns"]:
        if row["outcome"] != "unanswered":
            continue
        lines.append(
            f"| {row['started_ts']} | {row['session']} | {row['turn'] or '—'} "
            f"| {row['cause']} | {row['terminal_reason'] or '—'} "
            f"| {row['remote_exit_s'] if row['remote_exit_s'] is not None else '—'} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Release→cancel accounting (backend task lifecycles from llama-server.log)
# ---------------------------------------------------------------------------


def _ports_text(ports) -> str:
    """Render a port list for a diagnostic reason (never an empty string)."""
    listed = ", ".join(str(port) for port in ports)
    return listed or "none"


def _attribute_prompt_eval_rates(lines: list[str]) -> dict:
    """Attribute every ``prompt eval time`` line to a model port (AC1–AC3).

    Rules mirror ``.pi/skills/proxy-usage-analysis/scripts/llama_log_parser.py``:

    1. **Spawn line.** Every ``name=<model> on port <n>`` line binds a port to a
       model. Eval lines whose port was announced for Qwen contribute; ports
       announced for another model (the embeddings child) are excluded. A
       restart may announce a new Qwen port, so *all* Qwen-announced ports
       contribute (the reference parser resolves one port per file; the merged
       log is resolved across files here).
    2. **Single unannounced port.** With no Qwen spawn line — the rotation split
       case — a single eval-line port not announced for another model is
       inferred as Qwen.
    3. **Unusable.** Anything else (multiple unannounced ports, only non-Qwen
       ports, portless lines) yields an empty rate list and a reason: the basis
       is ``None`` rather than a median polluted by another model.

    Returns the attributed ``rates`` plus the diagnostic counts AC2/AC3 require
    (contributing/excluded eval lines, Qwen and excluded ports, the reason the
    basis is unavailable).
    """
    announced: dict[int, str] = {}
    eval_port_counts: Counter[int | None] = Counter()
    samples: list[tuple[int | None, float]] = []
    for line in lines:
        if line.lstrip().startswith("#"):
            continue
        spawn = LLAMA_SPAWN_MODEL_PORT.search(line)
        if spawn is not None:
            announced.setdefault(int(spawn.group(2)), spawn.group(1))
        match = LLAMA_EVAL_TIME.search(line)
        if match is None:
            continue
        prefix = LLAMA_EVAL_PORT.match(line)
        port = int(prefix.group(1)) if prefix is not None else None
        rate = float(match.group(1))
        if not _lazy_is_finite(rate):
            continue
        eval_port_counts[port] += 1
        samples.append((port, rate))

    total = len(samples)
    qwen3_announced = sorted(
        port for port, model in announced.items() if model in LLAMA_MODEL_NAMES
    )
    other_announced = sorted(
        port for port, model in announced.items() if model not in LLAMA_MODEL_NAMES
    )

    attributed_ports: list[int] = []
    port_source = LLAMA_PORT_SOURCE_NONE
    reason: str | None = None
    if qwen3_announced:
        port_source = LLAMA_PORT_SOURCE_SPAWN
        attributed_ports = [port for port in qwen3_announced if eval_port_counts.get(port)]
    else:
        unannounced = sorted(
            port
            for port in eval_port_counts
            if port is not None and port not in other_announced
        )
        if len(unannounced) == 1:
            port_source = LLAMA_PORT_SOURCE_INFERRED
            attributed_ports = unannounced
        elif total == 0:
            reason = "no 'prompt eval time' lines in the llama-server log"
        elif len(unannounced) > 1:
            reason = (
                "no Qwen spawn line and eval-timing lines carry multiple "
                f"unannounced ports ({_ports_text(unannounced)}); the Qwen "
                "port is ambiguous"
            )
        elif eval_port_counts.get(None):
            reason = (
                "no Qwen spawn line and the eval-timing lines carry no "
                "[port] prefix, so the model cannot be attributed"
            )
        else:
            reason = (
                "no Qwen spawn line and every eval-timing line belongs to a "
                f"non-Qwen child port ({_ports_text(other_announced)})"
            )

    attributed = [rate for port, rate in samples if port in set(attributed_ports)]
    if attributed:
        reason = None
    elif reason is None:
        seen = sorted(port for port in eval_port_counts if port is not None)
        if not total:
            reason = "no 'prompt eval time' lines in the llama-server log"
        else:
            reason = (
                "no 'prompt eval time' line on the announced Qwen port(s) "
                f"({_ports_text(qwen3_announced)}); eval ports seen: "
                f"{_ports_text(seen)}"
            )

    excluded_ports = sorted(
        set(other_announced)
        | {
            port
            for port in eval_port_counts
            if port is not None and port not in set(attributed_ports)
        }
    )
    return {
        "rates": attributed,
        "qwen3_ports": attributed_ports or qwen3_announced,
        "port_source": port_source,
        "excluded_ports": excluded_ports,
        "contributing_eval_lines": len(attributed),
        "excluded_eval_lines": total - len(attributed),
        "eval_lines_total": total,
        "reason": reason,
    }


def parse_llama_lifecycle(lines: list[str], source: str | None = None) -> LlamaLifecycle:
    """Parse ``llama-server.log`` *lines* into ordered task segments.

    ``launch_slot_: … processing task`` lines start a new segment (the
    ``task -1`` sampler-chain launches are slot setup and are skipped); a bare
    ``operator(): … Connection handling canceled`` line records an
    operator-cancel event; ``prompt processing progress`` / ``stop: cancel
    task`` / ``release: … stop processing`` / ``prompt eval time`` lines attach
    to the current segment. ``observed_rate_tok_s`` is the median ``… tokens
    per second`` value of the **Qwen-attributed** eval lines (see
    :func:`_attribute_prompt_eval_rates`) — the only seconds basis the joiner
    and the measured window model may use.
    """
    lifecycle = LlamaLifecycle(source=source, lines=len(lines))
    current: LlamaTaskLifecycle | None = None
    # LP-0MXQ2WX2L003PVEO: parallel slots interleave their log lines, so a
    # task's progress / cancel / stop line can arrive after another slot's
    # ``launch_slot_`` line. Attribute every task-id-bearing line to the
    # segment that owns that task id (falling back to ``current`` for legacy
    # task-id-less shapes); otherwise the earlier task's stop is lost and its
    # release looks unexplained.
    by_task: dict[int, LlamaTaskLifecycle] = {}
    for index, line in enumerate(lines):
        if line.lstrip().startswith("#"):
            continue
        launch = LLAMA_LAUNCH.search(line)
        if launch and int(launch.group(2)) != -1:
            current = LlamaTaskLifecycle(
                task_id=int(launch.group(2)),
                slot_id=int(launch.group(1)),
                launch_index=index,
                line_index=index,
            )
            lifecycle.segments.append(current)
            by_task[current.task_id] = current
            continue
        if LLAMA_OPERATOR_CANCEL.search(line):
            lifecycle.operator_cancels.append(index)
            continue
        if current is None:
            continue
        progress = LLAMA_PROGRESS.search(line)
        if progress:
            segment = by_task.get(int(progress.group(2)), current)
            segment.progress.append(int(progress.group(3)))
            continue
        cancel = LLAMA_TASK_CANCEL.search(line)
        if cancel:
            segment = by_task.get(int(cancel.group(1)), current)
            segment.cancel_seen = True
            # The tokens already evaluated at the cancel position: the last
            # progress line before the cancel (the tokens-after-cancel count is
            # ``final n_tokens − this``).
            segment.cancel_after_n_tokens = segment.progress[-1] if segment.progress else 0
            continue
        stop = LLAMA_STOP.search(line)
        if stop:
            segment = by_task.get(int(stop.group(2)), current)
            segment.stop_seen = True
            segment.stop_n_tokens = int(stop.group(3))
            continue
        eval_line = LLAMA_EVAL_TIME.search(line)
        if eval_line:
            current.eval_time_seen = True
            if current.cancel_seen:
                current.eval_time_after_cancel = True
            continue
    attribution = _attribute_prompt_eval_rates(lines)
    lifecycle.qwen3_ports = attribution["qwen3_ports"]
    lifecycle.port_source = attribution["port_source"]
    lifecycle.excluded_ports = attribution["excluded_ports"]
    lifecycle.contributing_eval_lines = attribution["contributing_eval_lines"]
    lifecycle.excluded_eval_lines = attribution["excluded_eval_lines"]
    lifecycle.eval_lines_total = attribution["eval_lines_total"]
    lifecycle.rate_unavailable_reason = attribution["reason"]
    rates = sorted(attribution["rates"])
    if rates:
        lifecycle.observed_rate_tok_s = _percentile(rates, 50.0)
    return lifecycle


def _lazy_is_finite(value: float) -> bool:
    return value == value and value not in (float("inf"), float("-inf"))


def _llama_segment_timeline(llama: LlamaLifecycle) -> list[LlamaTaskLifecycle | None]:
    """One entry per backend lifecycle event in log order; ``None`` = operator cancel.

    Task segments and bare operator-cancel lines are merged by line index so the
    joiner can walk both in the order the backend logged them. ``None`` entries
    keep their own logical position (a release paired with one is
    unjoined-with-cancel).
    """
    entries: list[tuple[int, LlamaTaskLifecycle | None]] = [
        (segment.line_index, segment) for segment in llama.segments
    ]
    entries.extend((index, None) for index in llama.operator_cancels)
    entries.sort(key=lambda item: item[0])
    return [entry for _, entry in entries]


def _pair_releases(
    order: list[EvictionEvent], llama: LlamaLifecycle | None
) -> list[ReleaseJoin]:
    """Join each release to a backend lifecycle entry (AC: nothing is dropped).

    Priority (work item step 2): the release's explicit ``llama_task_id``;
    else its explicit ``slot_id`` matched against unused segments; else the next
    unused lifecycle entry in log order. ``join_basis`` records which rule won;
    a release with no remaining entry stays unjoined
    (:data:`UNJOINED_NO_BACKEND_SEGMENT`), or is paired with the next bare
    ``operator()`` cancel (:data:`UNJOINED_CANCEL_WITHOUT_TASK_ID`).
    """
    joins: list[ReleaseJoin] = [ReleaseJoin() for _ in order]
    if llama is None:
        return joins
    timeline = _llama_segment_timeline(llama)
    used: set[int] = set()

    def _explicit(event: EvictionEvent) -> int | None:
        if event.llama_task_id is not None:
            for index, entry in enumerate(timeline):
                if index not in used and entry is not None and entry.task_id == event.llama_task_id:
                    return index
        if event.slot_id is not None:
            for index, entry in enumerate(timeline):
                if index not in used and entry is not None and entry.slot_id == event.slot_id:
                    return index
        return None

    for i, event in enumerate(order):
        index = _explicit(event)
        if index is None:
            continue
        entry = timeline[index]
        used.add(index)
        basis = "llama_task_id" if event.llama_task_id is not None else "slot_id"
        joins[i] = ReleaseJoin(segment=entry, join_basis=basis)  # type: ignore[arg-type]

    cursor = 0
    for i, event in enumerate(order):
        if joins[i].segment is not None or joins[i].operator_cancel:
            continue
        index = None
        if event.slot_id is not None:
            for candidate in range(cursor, len(timeline)):
                entry = timeline[candidate]
                if candidate in used or entry is None or entry.slot_id != event.slot_id:
                    continue
                index = candidate
                break
        if index is None:
            for candidate in range(cursor, len(timeline)):
                if candidate in used:
                    continue
                index = candidate
                break
        if index is None:
            continue
        entry = timeline[index]
        used.add(index)
        cursor = index + 1
        if entry is None:
            joins[i] = ReleaseJoin(operator_cancel=True, join_basis="log_order")
        else:
            joins[i] = ReleaseJoin(
                segment=entry,
                join_basis="slot_id" if event.slot_id is not None else "log_order",
            )
    return joins


def seconds_basis_payload(llama: LlamaLifecycle | None) -> dict:
    """The seconds-basis provenance block (AC2/AC3).

    Reports the Qwen-only median rate, the ports it came from, the excluded
    (embeddings) ports, the contributing/excluded eval-line counts and — when
    the rate is ``None`` — the reason it could not be attributed. This is the
    diagnostic surface that shows an operator *why* the basis moved instead of
    silently publishing a median over mixed models.
    """
    if llama is None:
        return {
            "tok_s": None,
            "model": LLAMA_QWEN_MODEL,
            "qwen3_ports": [],
            "port_source": LLAMA_PORT_SOURCE_NONE,
            "excluded_ports": [],
            "contributing_eval_lines": 0,
            "excluded_eval_lines": 0,
            "eval_lines_total": 0,
            "reason": "no llama-server log supplied (--llama-log)",
        }
    return {
        "tok_s": llama.observed_rate_tok_s,
        "model": LLAMA_QWEN_MODEL,
        "qwen3_ports": list(llama.qwen3_ports),
        "port_source": llama.port_source,
        "excluded_ports": list(llama.excluded_ports),
        "contributing_eval_lines": llama.contributing_eval_lines,
        "excluded_eval_lines": llama.excluded_eval_lines,
        "eval_lines_total": llama.eval_lines_total,
        "reason": llama.rate_unavailable_reason,
    }


def release_cancel_accounting(
    log: WindowLog,
    llama: LlamaLifecycle | None = None,
) -> dict:
    """Attribute every proxy release of an accepted dispatch to a backend task.

    Given a window's evictions and the (optional) parsed ``llama-server.log``
    covering exactly that window, emit one row per release — joined,
    unjoined-with-reason, or explained-by-another-mechanism — plus the window
    aggregates AC1 requires. Log-only: no in-process counter is consumed.
    """
    order = sorted(log.evictions, key=lambda event: (event.ts, event.session))
    joins = _pair_releases(order, llama)
    rows: list[dict] = []
    cancel_to_stop: list[float] = []
    tokens_total = 0
    observed_cancel = 0
    unjoined_count = 0
    unjoined_reasons: Counter[str] = Counter()
    for event, join in zip(order, joins):
        segment = join.segment
        unjoined = segment is None
        if llama is None:
            unjoined_reason = UNJOINED_NO_LLAMA_LOG
        elif segment is None and join.operator_cancel:
            unjoined_reason = UNJOINED_CANCEL_WITHOUT_TASK_ID
        elif segment is None:
            unjoined_reason = UNJOINED_NO_BACKEND_SEGMENT
        else:
            unjoined_reason = None
        if unjoined:
            unjoined_count += 1
            if unjoined_reason is not None:
                unjoined_reasons[unjoined_reason] += 1
        cancel_observed = bool(
            (segment is not None and segment.cancel_seen) or join.operator_cancel
        )
        if cancel_observed:
            observed_cancel += 1
        tokens_after = segment.tokens_after_cancel if segment is not None else 0
        tokens_total += tokens_after
        if cancel_observed and segment is not None and segment.stop_seen:
            if tokens_after > 0 and llama is not None and llama.observed_rate_tok_s:
                cancel_to_stop_s = round(tokens_after / llama.observed_rate_tok_s, 3)
            else:
                cancel_to_stop_s = 0.0
        else:
            cancel_to_stop_s = None
        if cancel_to_stop_s is not None:
            cancel_to_stop.append(cancel_to_stop_s)
        explained_stop = bool(segment is not None and segment.stop_seen)
        rows.append(
            {
                "session": event.session,
                "reason": event.reason,
                "interruption_class": interruption_class_for_reason(event.reason),
                "released_at": event.ts.isoformat(sep=" ", timespec="seconds"),
                "task_id": segment.task_id if segment is not None else None,
                "slot_id": segment.slot_id if segment is not None else None,
                "join": join.join_basis,
                "unjoined": unjoined,
                "unjoined_reason": unjoined_reason,
                "cancel_observed": cancel_observed,
                "backend_stop_explained": explained_stop,
                "progress_lines_after_cancel": (
                    len(segment.progress_after_cancel) if segment is not None else 0
                ),
                "tokens_evaluated_after_cancel": tokens_after,
                "cancel_to_stop_s": cancel_to_stop_s,
                "prompt_eval_time_emitted": bool(
                    segment is not None and segment.eval_time_seen
                ),
            }
        )
    total = len(order)
    explained = sum(
        1 for join in joins if join.segment is not None and join.segment.stop_seen
    )
    return {
        "releases_total": total,
        "releases_with_observed_cancel": observed_cancel,
        "releases_without_explained_backend_stop": {
            "count": total - explained,
            "share": round((total - explained) / total, 3) if total else 0.0,
        },
        "releases_unjoined": {
            "count": unjoined_count,
            "reasons": dict(unjoined_reasons),
        },
        "cancel_to_stop_seconds": _percentiles(cancel_to_stop),
        "tokens_evaluated_after_cancel": {
            "total": tokens_total,
            "per_release": {
                row["session"]: row["tokens_evaluated_after_cancel"] for row in rows
            },
        },
        "tail_by_interruption_class": tail_by_interruption_class(rows),
        "measured_available": any(
            join.segment is not None and join.segment.stop_seen for join in joins
        ),
        "seconds_basis_tok_s": (
            llama.observed_rate_tok_s if llama is not None else None
        ),
        "seconds_basis": seconds_basis_payload(llama),
        "note": LLAMA_COVERAGE_NOTE,
        "releases": rows,
    }


def tail_by_interruption_class(rows: list[dict]) -> dict[str, dict]:
    """Aggregate the post-release backend occupancy tail per interruption class.

    LP-0MXQ2WX2L003PVEO AC1: quantifies how much backend occupancy (tokens still
    evaluated after the cancel, progress lines after the cancel, and the
    cancel→stop latency) outlives the proxy's logical release, for the
    ``deadline``, ``watchdog`` and ``measured_cache`` abort classes (and any
    ``other`` reason). Every class in :data:`INTERRUPTION_CLASS_ORDER` is always
    emitted, including a zero row with explicit zero counts and ``None``
    percentiles (``_percentiles`` on an empty sample).

    The tail comes from the paired ``llama-server.log`` lifecycle: without one
    every release is unjoined, so the token and progress tails are zero and the
    latency sample is empty — ``measured_available`` on the parent block says
    so. The split itself is still complete (every release counted once).
    """
    grouped: dict[str, list[dict]] = {name: [] for name in INTERRUPTION_CLASS_ORDER}
    for row in rows:
        name = row.get("interruption_class") or INTERRUPTION_CLASS_OTHER
        if name not in grouped:
            name = INTERRUPTION_CLASS_OTHER
        grouped[name].append(row)
    result: dict[str, dict] = {}
    for name in INTERRUPTION_CLASS_ORDER:
        class_rows = grouped[name]
        releases = len(class_rows)
        unexplained = sum(
            1 for row in class_rows if not row.get("backend_stop_explained")
        )
        tokens = [row["tokens_evaluated_after_cancel"] for row in class_rows]
        progress_lines = [row["progress_lines_after_cancel"] for row in class_rows]
        latencies = [
            row["cancel_to_stop_s"]
            for row in class_rows
            if row["cancel_to_stop_s"] is not None
        ]
        result[name] = {
            "releases": releases,
            "joined": sum(1 for row in class_rows if not row["unjoined"]),
            "unjoined": sum(1 for row in class_rows if row["unjoined"]),
            "cancel_observed": sum(
                1 for row in class_rows if row["cancel_observed"]
            ),
            "backend_stop_explained": sum(
                1 for row in class_rows if row.get("backend_stop_explained")
            ),
            "releases_without_explained_backend_stop": {
                "count": unexplained,
                "share": round(unexplained / releases, 3) if releases else 0.0,
            },
            "tail": {
                "tokens_evaluated_after_cancel": {
                    "total": sum(tokens),
                    **_percentiles(tokens),
                },
                "progress_lines_after_cancel": {
                    "total": sum(progress_lines),
                    **_percentiles(progress_lines),
                },
                "cancel_to_stop_seconds": _percentiles(latencies),
            },
        }
    return result


def _llama_log_paths(value: str | None) -> list[Path]:
    """Expand the ``--llama-log`` value: comma-separated paths and/or globs."""
    if not value:
        return []
    paths: list[Path] = []
    seen: set[str] = set()
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        expanded = str(Path(part).expanduser())
        matches = sorted(glob.glob(expanded))
        for match in (matches or [expanded]):
            if match in seen:
                continue
            seen.add(match)
            paths.append(Path(match))
    return paths


def _load_llama_lifecycle(value: str | None) -> tuple[LlamaLifecycle | None, str | None]:
    """Read and parse the llama-server log(s) behind ``--llama-log``.

    Returns ``(lifecycle, llama_spec)`` — ``lifecycle`` is ``None`` when no
    file resolved or every file was unreadable; ``llama_spec`` is the original
    CLI value, kept so the report can say which log(s) it was asked to use.
    """
    if not value:
        return None, None
    paths = _llama_log_paths(value)
    if not paths:
        return None, value
    failures: list[str] = []
    lines = read_log_lines(paths, failures)
    if not lines:
        return None, value
    source = ",".join(str(path) for path in paths)
    return parse_llama_lifecycle(lines, source=source), value


def _llama_coverage(
    llama_spec: str | None, llama: LlamaLifecycle | None, log: WindowLog
) -> dict:
    """How well the backend log can cover this window (AC2 coverage caveat)."""
    if llama_spec is None:
        return {
            "available": False,
            "reason": "no_llama_log",
            "note": LLAMA_COVERAGE_NOTE,
        }
    if llama is None:
        return {
            "available": False,
            "reason": "unreadable_or_no_matching_files",
            "llama_log": llama_spec,
            "note": LLAMA_COVERAGE_NOTE,
        }
    entries = len(_llama_segment_timeline(llama))
    releases = len(log.evictions)
    return {
        "available": True,
        "llama_log": llama_spec,
        "entries": entries,
        "releases": releases,
        "verdict": "exact" if entries == releases else "mismatch",
        "note": LLAMA_COVERAGE_NOTE,
    }


def _coverage_window(
    windows, event: EvictionEvent
) -> dict:
    """Whether *event*'s dispatch start falls inside any *windows* (tuple rows)."""
    start = event.dispatch_start
    covering = [
        (end, reason, tokens, session)
        for begin, end, reason, tokens, session in windows
        if begin <= _seconds_after(start, BACKLOG_START_SLACK_SECONDS) and end >= start
    ]
    if not covering:
        return {"overlap": False, "remaining_s": None}
    end, reason, tokens, _session = max(covering, key=lambda item: item[0])
    return {
        "overlap": True,
        "remaining_s": round((end - start).total_seconds(), 1),
        "reason": reason,
        "tokens": tokens,
    }


# ---------------------------------------------------------------------------
# Per-event attribution (AC4)
# ---------------------------------------------------------------------------


def _legacy_priced_tokens(log: WindowLog, event: EvictionEvent) -> int:
    """Tokens the legacy estimator prices into *event*'s abandoned window.

    The measured deficit logged beside a ``measured_cache_deficit`` release is
    preferred (it is the tokens the retry actually had to recompute); otherwise
    the admission-priced ``new_tokens`` is used. Unchanged provenance from the
    pre-correction model, kept so the legacy basis stays comparable.
    """
    tokens = 0
    if event.reason == REASON_MEASURED_CACHE_DEFICIT:
        candidates = log.measurements_for(
            event.session, _seconds_before(event.ts, 5.0), _seconds_after(event.ts, 5.0)
        )
        if candidates:
            tokens = candidates[0].measured_new_tokens
    if tokens <= 0:
        tokens = event.new_tokens
    return tokens


def abandoned_prefill_windows(
    log: WindowLog,
    paired: list[LlamaTaskLifecycle | None] | None = None,
    llama: LlamaLifecycle | None = None,
) -> list[dict]:
    """One window row per released dispatch, bounded by what was **observed**.

    What is measured (``basis="measured_stop"``, ``bounded=True``): when the
    release is joined to a backend task that logged both a
    ``stop: cancel task, id_task = N`` line and the terminal
    ``slot release: … stop processing`` line, the window ends at the observed
    stop. Its length is the tokens evaluated **after** the cancel (last
    ``n_tokens`` minus the ``n_tokens`` at the cancel position, from the
    ``prompt processing progress`` lines, never from a token-rate constant)
    divided by the **observed** prompt-eval rate of the same log — the median
    ``… tokens per second`` value of its ``prompt eval time`` lines. No wall
    clock exists in ``llama-server.log``, so the stop is positioned at
    ``release + measured stop latency``; the window is therefore valid only for
    a log that covers exactly the analysed window (same caveat as
    :func:`backend_prefill_accounting`).

    What is estimated (``basis="legacy_rate_estimate"``, ``bounded=False``):
    the released dispatch's priced tokens divided by
    :data:`ABANDONED_PREFILL_RATE_TOK_S` (43.1 tok/s — F5's replay rate,
    LP-0MVR7IXAI002QXXD: the baseline window's prompt-eval p10, the same value
    LP-0MVS03KCV005BTGE used to price early-abort waste). That constant prices a
    *whole* remaining prompt and is known to overstate a stopped prefill
    several-fold (measured prompt-eval p50 on the 2026-10-29 log is 158 tok/s),
    so a legacy row is labelled ``estimated=True`` and never mixed silently with
    a measured one. ``legacy_duration_s`` is always exported for comparison.

    Rows are keyed by ``start`` (the proxy release timestamp) and carry
    ``end``/``duration_s``/``bounded``/``basis``/``estimated``/``tokens``/
    ``measured_stop_s``/``legacy_duration_s`` plus the release's
    ``reason``/``session`` for the overlap accounting.

    ``session`` is the finest identity the corpus supports: production
    eviction lines carry ``slot_id=unknown``, so a window is joined to a
    dispatch **by session**, never by slot id
    (LP-0MX1T8X72005F4TO).
    """
    order = sorted(log.evictions, key=lambda e: (e.ts, e.session))
    paired = paired if paired is not None else [None] * len(order)
    rows = []
    for event, seg in zip(order, paired):
        tokens = _legacy_priced_tokens(log, event)
        if tokens <= 0:
            continue
        legacy_duration = tokens / ABANDONED_PREFILL_RATE_TOK_S
        measured_stop_s: float | None = None
        bounded = False
        basis = "legacy_rate_estimate"
        window_tokens = tokens
        if (
            seg is not None
            and seg.cancel_seen
            and seg.stop_seen
            and llama is not None
            and llama.observed_rate_tok_s
        ):
            held = seg.tokens_after_cancel
            if held > 0:
                measured_stop_s = held / llama.observed_rate_tok_s
                bounded = True
                basis = "measured_stop"
                window_tokens = held
        duration = measured_stop_s if bounded else legacy_duration
        assert duration is not None
        rows.append(
            {
                "start": event.ts.isoformat(sep=" ", timespec="seconds"),
                "end": _seconds_after(event.ts, duration).isoformat(
                    sep=" ", timespec="seconds"
                ),
                "duration_s": round(duration, 3),
                "bounded": bounded,
                "basis": basis,
                "estimated": not bounded,
                "tokens": window_tokens,
                "measured_stop_s": (
                    round(measured_stop_s, 3) if measured_stop_s is not None else None
                ),
                "legacy_duration_s": round(legacy_duration, 3),
                "reason": event.reason,
                "session": event.session,
            }
        )
    return rows


def _parse_window_row_start(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d %H:%M:%S")


def _basis_rows(window_rows, basis: str) -> list[tuple[datetime, datetime, str, int, str]]:
    """Covering tuples ``(begin, end, reason, tokens, session)`` for one basis."""
    out: list[tuple[datetime, datetime, str, int, str]] = []
    for row in window_rows:
        start = _parse_window_row_start(row["start"])
        if basis == "measured_stop":
            if not row["bounded"] or row["measured_stop_s"] is None:
                continue
            end = _seconds_after(start, row["measured_stop_s"])
        else:
            end = _seconds_after(start, row["legacy_duration_s"])
        out.append((start, end, row["reason"], row["tokens"], row["session"]))
    return out


def _windows_covering(
    windows, event: EvictionEvent, *, same_session: bool = False
) -> list[tuple[datetime, str, int, str]]:
    """Windows whose span contains *event*'s dispatch start (same slack rule).

    With ``same_session=True`` only windows opened by *event*'s own session are
    considered (LP-0MX1T8X72005F4TO). The session is the finest join key the
    corpus supports: production eviction lines carry ``slot_id=unknown``, so a
    release can be attributed to the session that abandoned the work, never to
    a slot id. A time-only join would let one session's drain explain another
    session's dispatch.
    """
    start = event.dispatch_start
    return [
        (end, reason, tokens, session)
        for begin, end, reason, tokens, session in windows
        if (not same_session or session == event.session)
        and begin <= _seconds_after(start, BACKLOG_START_SLACK_SECONDS)
        and end >= start
    ]


def _own_drain_active_at_expiry(
    windows, event: EvictionEvent
) -> tuple[datetime, str, int, str] | None:
    """The event's **own session's** window still open when it expired.

    This is the parent AC3 shape — "expires its lease with zero progress while
    its session's slot is still draining an abandoned task" — so the drain must
    still be running at the expiry instant, not merely at the dispatch start.
    A retry that started inside its own 16 s drain but expired 109 s later was
    not starved by that drain (LP-0MX1T8X72005F4TO).
    """
    for begin, end, reason, tokens, session in windows:
        if session != event.session:
            continue
        # ``begin`` is the release that opened the window; the releasing
        # dispatch itself expires at that instant, so it can never be starved
        # by its own release — require the drain to have opened strictly
        # before the expiry under test.
        if begin >= event.ts:
            continue
        if begin <= event.ts <= _seconds_after(end, DRAIN_EXPIRY_TOLERANCE_SECONDS):
            return (end, reason, tokens, session)
    return None


def _dual_basis_overlap(window_rows, deadline_events, measured_available: bool) -> dict:
    """The 58/60-style overlap on both bases, stating the verdict basis."""
    legacy_rows = _basis_rows(window_rows, "legacy_rate_estimate")
    measured_rows = _basis_rows(window_rows, "measured_stop")
    total = len(deadline_events)
    legacy_events = sum(1 for e in deadline_events if _windows_covering(legacy_rows, e))
    if measured_available:
        measured_events: int | None = sum(
            1 for e in deadline_events if _windows_covering(measured_rows, e)
        )
        verdict_basis = "measured_stop"
        verdict_events = measured_events
    else:
        measured_events = None
        verdict_basis = "legacy_rate_estimate"
        verdict_events = legacy_events
    return {
        "events": verdict_events,
        "total": total,
        "basis": verdict_basis,
        "measured": {
            "events": measured_events,
            "total": total,
            "basis": "measured_stop",
            "available": measured_available,
        },
        "legacy": {
            "events": legacy_events,
            "total": total,
            "basis": "legacy_rate_estimate",
            "available": True,
        },
    }


def _zero_progress_while_draining(log: WindowLog, window_rows, verdict_basis: str) -> dict:
    """Accepted dispatches that expired their lease with no measured progress
    while their **own session's** abandoned work was still draining (parent AC3
    second half), reported separately from the overlap share.

    Three definitions are reported side by side so the narrowing is visible
    rather than a silent redefinition (LP-0MX1T8X72005F4TO):

    - ``count``/``events`` — session-scoped **and** the drain still active at
      the expiry instant: the AC3 shape;
    - ``dispatch_start_count``/``dispatch_start_events`` — session-scoped, the
      dispatch start inside the window (the pre-scoping definition);
    - ``any_session_dispatch_start_count`` — no session scope, exactly the
      value this key emitted before the scoping change, so older datasets stay
      comparable.
    """
    windows = _basis_rows(window_rows, verdict_basis)
    expired_while_draining: list[dict] = []
    dispatch_start_events: list[dict] = []
    any_session_start_count = 0
    for event in log.evictions:
        if log.measurements_for(event.session, event.dispatch_start, event.ts):
            continue
        own = _own_drain_active_at_expiry(windows, event)
        if own is not None:
            expired_while_draining.append(
                {
                    "ts": event.ts.isoformat(sep=" ", timespec="seconds"),
                    "session": event.session,
                    "reason": event.reason,
                    "window_end": own[0].isoformat(sep=" ", timespec="seconds"),
                }
            )
        covering = _windows_covering(windows, event, same_session=True)
        if covering:
            dispatch_start_events.append(
                {
                    "ts": event.ts.isoformat(sep=" ", timespec="seconds"),
                    "session": event.session,
                    "reason": event.reason,
                    "window_end": covering[0][0].isoformat(
                        sep=" ", timespec="seconds"
                    ),
                }
            )
        if _windows_covering(windows, event):
            any_session_start_count += 1
    return {
        "definition": "same_session_drain_active_at_expiry",
        "count": len(expired_while_draining),
        "events": expired_while_draining,
        "dispatch_start_definition": "same_session_dispatch_start",
        "dispatch_start_count": len(dispatch_start_events),
        "dispatch_start_events": dispatch_start_events,
        "any_session_dispatch_start_definition": "any_session_dispatch_start",
        "any_session_dispatch_start_count": any_session_start_count,
        "total": len(log.evictions),
        "basis": verdict_basis,
        "note": (
            "count is session-scoped and requires the drain to be active at the "
            "expiry instant; slot ids are unknown on production eviction lines, "
            "so the session is the finest join key the corpus supports"
        ),
    }


def _seconds_before(ts: datetime, seconds: float) -> datetime:
    return ts - timedelta(seconds=seconds)


def _seconds_after(ts: datetime, seconds: float) -> datetime:
    return ts + timedelta(seconds=seconds)


def local_stream_intervals(
    log: WindowLog,
) -> list[tuple[str, datetime, datetime | None]]:
    """Reconstruct each session's local stream intervals (LP-0MX5CBOE6007SFA0).

    A local stream interval starts at ``Stream started: provider=local`` and
    ends at that turn's ``Stream finished … provider=local`` line (matched by
    ``turn`` when both lines carry it, otherwise FIFO per session). A start
    with no finish inside the window stays open (``end_ts=None``) so it still
    overlaps a later eviction. A finish with no start inside the window (a
    rotation seam) is *not* turned into a fabricated interval; the pre-existing
    ``other_session_local_completions`` signal already covers it.
    """
    items: list[tuple[datetime, int, int, str, object]] = []
    for event in log.local_stream_starts:
        items.append((event.ts, event.seq, 0, "start", event))
    for event in log.stream_finishes:
        if event.provider == "local" and event.session:
            items.append((event.ts, event.seq, 1, "finish", event))
    items.sort(key=lambda item: (item[0], item[1], item[2]))

    intervals: list[dict] = []
    open_by_turn: dict[tuple[str, str], list[dict]] = defaultdict(list)
    open_by_session: dict[str, list[dict]] = defaultdict(list)

    def _close(record: dict, ts: datetime) -> None:
        record["end_ts"] = ts
        try:
            open_by_session[record["session"]].remove(record)
        except ValueError:
            pass
        turn = record["turn"]
        if turn:
            try:
                open_by_turn[(record["session"], turn)].remove(record)
            except ValueError:
                pass

    for ts, _seq, _order, kind, event in items:
        session = getattr(event, "session", None)
        if not session:
            continue
        if kind == "start":
            turn = getattr(event, "turn", None)
            record = {
                "session": session,
                "turn": turn,
                "start_ts": ts,
                "end_ts": None,
            }
            intervals.append(record)
            open_by_session[session].append(record)
            if turn:
                open_by_turn[(session, turn)].append(record)
            continue
        turn = getattr(event, "turn", None)
        record = None
        if turn:
            candidates = open_by_turn.get((session, turn), [])
            if not candidates:
                # A turn-less start can still close on a turn-bearing finish;
                # never steal a different turn's open interval.
                candidates = [
                    item for item in open_by_session.get(session, [])
                    if item["turn"] is None
                ]
            record = candidates[0] if candidates else None
        else:
            queue = open_by_session.get(session, [])
            record = queue[0] if queue else None
        if record is not None:
            _close(record, ts)
    return [
        (record["session"], record["start_ts"], record["end_ts"])
        for record in intervals
    ]


def _other_session_stream_overlaps(
    log: WindowLog, event: EvictionEvent
) -> list[str]:
    """Different sessions whose local stream interval overlaps the window."""
    start, end = event.dispatch_start, event.ts
    return sorted(
        {
            session
            for session, interval_start, interval_end in local_stream_intervals(log)
            if session != event.session
            and interval_start <= end
            and (interval_end is None or interval_end >= start)
        }
    )


def occupancy_evidence(log: WindowLog, event: EvictionEvent) -> dict:
    """Other-tenant evidence for one dispatch window.

    LP-0MX5CBOE6007SFA0: session-scoped evidence decides occupancy first. A
    window that carries ``Stream started: provider=local`` lines is attributed
    on the ``session_intervals`` basis: a different session's overlapping local
    stream interval, plus the two existing session-scoped signals (a different
    session's lease extension or local completion). The global in-flight count
    is corroboration there and never sets ``tenant_present``.

    A window captured before the stream-start grammar has no intervals, so it
    falls back to the named legacy basis ``in_flight_count`` (or ``no_polls``
    when the event window has no status poll): the same two session-scoped
    signals plus the global count >= 2 and a different session's recorded
    ``local_owner_session_id``. Both bases are published in the payload.
    """
    start, end = event.dispatch_start, event.ts
    other_leases = sorted(
        {
            session
            for ts, session in log.lease_extensions
            if session != event.session and start <= ts <= end
        }
    )
    other_completions = sorted(
        {
            session
            for ts, session in log.local_completions
            if session != event.session and start <= ts <= end
        }
    )
    polls = [p for p in log.status_polls if start <= p.ts <= end]
    # LP-0MW8VP0XR007UGQF AC2: take the larger of the dispatch-record count and
    # the measured backend occupancy. Under a long prefill the dispatch count
    # can stay at 1 while a second slot is genuinely busy (the 2026-11-06
    # window attributed occupancy in only 9 of 60 deadline events); the
    # measured count is the one that sees it. ``None`` measured values (older
    # windows) fall back to the dispatch count, so the two reports stay
    # comparable.
    def _in_flight(p: StatusPoll) -> int:
        measured = p.measured_in_flight_requests
        if measured is None:
            return p.in_flight_requests
        return max(p.in_flight_requests, measured)

    max_in_flight = max((_in_flight(p) for p in polls), default=0)
    own_signatures = [s for s in log.progress_signatures if s.session == event.session and start <= s.ts <= end]
    zero_progress = [s for s in own_signatures if s.progress in ("None", "0", "unknown")]
    min_available = min((p.available_slots for p in polls if p.available_slots is not None), default=None)
    owner_sessions = sorted(
        {p.owner_session_id for p in polls if p.owner_session_id}
    )
    other_owner_sessions = [
        owner for owner in owner_sessions if owner != event.session
    ]
    session_interval_basis = bool(log.local_stream_starts)
    overlapping_streams = (
        _other_session_stream_overlaps(log, event) if session_interval_basis else []
    )
    if session_interval_basis:
        basis = OCCUPANCY_BASIS_SESSION_INTERVALS
        tenant_present = bool(
            other_leases or other_completions or overlapping_streams
        )
    else:
        basis = OCCUPANCY_BASIS_IN_FLIGHT_COUNT if polls else OCCUPANCY_BASIS_NO_POLLS
        tenant_present = bool(
            other_leases
            or other_completions
            or max_in_flight >= 2
            or other_owner_sessions
        )
    return {
        "occupancy_basis": basis,
        "other_session_leases": other_leases,
        "other_session_local_completions": other_completions,
        "other_session_stream_overlaps": overlapping_streams,
        "status_poll_owner_sessions": owner_sessions,
        "other_session_owner_ids": other_owner_sessions,
        "in_flight_requests_max": max_in_flight,
        "available_slots_min": min_available,
        "status_polls": len(polls),
        "tenant_present": tenant_present,
        "own_lease_extensions": sum(
            1 for s in own_signatures if s.kind == "lease_extended_during_prefill"
        ),
        "own_zero_progress_signatures": len(zero_progress),
        "own_prefill_wait_threshold_events": sum(
            1 for s in own_signatures if s.kind == "prefill_wait_exceeds_threshold"
        ),
    }


def cluster_measurement(log: WindowLog, event: EvictionEvent) -> Measurement | None:
    """The nearest same-session measurement whose prompt size matches *event*.

    A retry burst re-sends the same prompt, so a measured dispatch of the same
    ``total`` (within 1 %) inside the burst measures the warmth of the whole
    cluster even when the evicted dispatch itself reported no progress. The
    burst horizon is :data:`CLUSTER_HORIZON_SECONDS` of wall time — wide enough
    for the observed 40-minute retry bursts, narrow enough that an unrelated
    dispatch of a similarly sized prompt is not borrowed.
    """
    candidates = [
        m
        for m in log.measurements
        if m.session == event.session
        and _seconds_before(event.dispatch_start, CLUSTER_HORIZON_SECONDS) <= m.ts <= _seconds_after(event.ts, 30.0)
        and event.estimated_tokens > 0
        and abs(m.total - event.estimated_tokens) <= max(64, 0.01 * event.estimated_tokens)
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda m: abs((m.ts - event.ts).total_seconds()))


def classify_event(log: WindowLog, event: EvictionEvent, occupancy: dict) -> tuple[str, dict]:
    """Classify one event into occupancy / capacity / predicted-warmth (AC4)."""
    in_window = log.measurements_for(event.session, event.dispatch_start, event.ts)
    cluster = cluster_measurement(log, event)
    priced_ratio = (event.new_tokens / event.estimated_tokens) if event.estimated_tokens else 1.0
    measured_deficit_ratio = None
    if cluster is not None and cluster.priced_new_tokens:
        measured_deficit_ratio = cluster.measured_new_tokens / cluster.priced_new_tokens

    evidence = {
        "priced_ratio": round(priced_ratio, 5),
        "priced_cached_ratio": round(event.priced_cached_ratio, 5),
        "backend_progress_observed": bool(in_window),
        "backend_progress_events": len(in_window),
        "cluster_measured_new_tokens": cluster.measured_new_tokens if cluster else None,
        "cluster_priced_new_tokens": cluster.priced_new_tokens if cluster else None,
        "cluster_measured_deficit_ratio": (
            round(measured_deficit_ratio, 3) if measured_deficit_ratio is not None else None
        ),
        "cluster_measured_cached_ratio": (
            round(cluster.measured_cached_ratio, 5) if cluster else None
        ),
    }

    if occupancy["tenant_present"]:
        return ATTRIBUTION_OCCUPANCY, evidence
    warmth_predicted = priced_ratio <= PRICED_WARM_RATIO_MAX
    contradicted = (
        not evidence["backend_progress_observed"]
        or (
            measured_deficit_ratio is not None
            and measured_deficit_ratio >= MEASURED_DEFICIT_RATIO_MIN
        )
    )
    if warmth_predicted and contradicted:
        return ATTRIBUTION_PREDICTED_WARMTH, evidence
    return ATTRIBUTION_CAPACITY, evidence


def backlog_evidence(orphan_windows, event: EvictionEvent) -> dict:
    """Whether the dispatch started inside an abandoned-prefill backlog window.

    *orphan_windows* is the covering-tuple list ``(begin, end, reason, tokens,
    session)`` of one basis (see :func:`_basis_rows`). Kept for callers that
    want a single-basis answer; :func:`attribute_events` uses
    :func:`_coverage_window` on both bases instead.
    """
    result = _coverage_window(orphan_windows, event)
    if not result["overlap"]:
        return {"abandoned_prefill_overlap": False, "abandoned_prefill_remaining_s": None}
    return {
        "abandoned_prefill_overlap": True,
        "abandoned_prefill_remaining_s": result["remaining_s"],
        "abandoned_prefill_reason": result["reason"],
        "abandoned_prefill_tokens": result["tokens"],
    }


def attribute_events(
    log: WindowLog,
    *,
    window_rows: list[dict] | None = None,
    measured_available: bool = False,
) -> list[dict]:
    """One row per ``prefill_deadline`` event with its evidence and verdict.

    The abandoned-prefill overlap is reported on the *verdict* basis (measured
    when the backend log supplied cancel→stop evidence, otherwise the legacy
    estimate) with both basis counts alongside (AC3/AC4 of the window-model
    contract) plus the reason/tokens of the covering window on the verdict
    basis (backwards-compatible with the pre-correction evidence columns).
    """
    if window_rows is None:
        window_rows = abandoned_prefill_windows(log)
    verdict_basis = (
        "measured_stop" if measured_available else "legacy_rate_estimate"
    )
    legacy_windows = _basis_rows(window_rows, "legacy_rate_estimate")
    measured_windows = (
        _basis_rows(window_rows, "measured_stop") if measured_available else None
    )
    rows = []
    for event in [e for e in log.evictions if e.reason == REASON_PREFILL_DEADLINE]:
        occupancy = occupancy_evidence(log, event)
        verdict, evidence = classify_event(log, event, occupancy)
        measured = (
            _coverage_window(measured_windows, event) if measured_windows is not None else None
        )
        legacy = _coverage_window(legacy_windows, event)
        used = measured if measured is not None else legacy
        overlap_fields: dict = {
            "abandoned_prefill_overlap": bool(used and used["overlap"]),
            "abandoned_prefill_basis": verdict_basis,
            "abandoned_prefill_overlap_measured": bool(
                measured is not None and measured["overlap"]
            ),
            "abandoned_prefill_overlap_legacy": legacy["overlap"],
        }
        if used and used["overlap"]:
            overlap_fields["abandoned_prefill_remaining_s"] = used["remaining_s"]
            overlap_fields["abandoned_prefill_reason"] = used["reason"]
            overlap_fields["abandoned_prefill_tokens"] = used["tokens"]
        else:
            overlap_fields["abandoned_prefill_remaining_s"] = None
        rows.append(
            {
                "ts": event.ts.isoformat(sep=" ", timespec="seconds"),
                "session": event.session,
                "session_class": session_class(event.session),
                "estimated_tokens": event.estimated_tokens,
                "new_tokens": event.new_tokens,
                "eta_prefill_s": event.eta_prefill_s,
                "elapsed_s": event.elapsed_s,
                "attribution": verdict,
                "occupancy_basis": occupancy["occupancy_basis"],
                "evidence": {
                    **evidence,
                    **{
                        "other_session_leases": occupancy["other_session_leases"],
                        "other_session_local_completions": occupancy[
                            "other_session_local_completions"
                        ],
                        "other_session_stream_overlaps": occupancy[
                            "other_session_stream_overlaps"
                        ],
                        "status_poll_owner_sessions": occupancy[
                            "status_poll_owner_sessions"
                        ],
                        "other_session_owner_ids": occupancy[
                            "other_session_owner_ids"
                        ],
                        "in_flight_requests_max": occupancy["in_flight_requests_max"],
                        "available_slots_min": occupancy["available_slots_min"],
                        "own_lease_extensions": occupancy["own_lease_extensions"],
                        "own_zero_progress_signatures": occupancy[
                            "own_zero_progress_signatures"
                        ],
                        "own_prefill_wait_threshold_events": occupancy[
                            "own_prefill_wait_threshold_events"
                        ],
                    },
                    **overlap_fields,
                },
            }
        )
    return rows


def _occupancy_basis_summary(
    rows: list[dict], stream_start_lines: int
) -> dict:
    """Aggregate the per-event occupancy bases with counts and caveat."""
    counts = {basis: 0 for basis in OCCUPANCY_BASES}
    for row in rows:
        basis = row.get("occupancy_basis")
        if basis in counts:
            counts[basis] += 1
    used = [basis for basis in OCCUPANCY_BASES if counts[basis]]
    if not used:
        basis = None
    elif len(used) == 1:
        basis = used[0]
    else:
        basis = OCCUPANCY_BASIS_MIXED
    legacy_used = bool(
        counts[OCCUPANCY_BASIS_IN_FLIGHT_COUNT] or counts[OCCUPANCY_BASIS_NO_POLLS]
    )
    return {
        "basis": basis,
        "counts": counts,
        "stream_start_lines": stream_start_lines,
        "caveat": LEGACY_OCCUPANCY_BASIS_CAVEAT if legacy_used else None,
    }


def attribution_summary(
    rows,
    capture_available: bool = True,
    *,
    abandoned_prefill_overlap: dict | None = None,
    zero_progress_while_draining: dict | None = None,
    stream_start_lines: int = 0,
) -> dict:
    counts = Counter(row["attribution"] for row in rows)
    by_class: dict[str, dict[str, int]] = {}
    for row in rows:
        by_class.setdefault(row["session_class"], Counter())[row["attribution"]] += 1
    if abandoned_prefill_overlap is None:
        abandoned_prefill_overlap = {
            "events": sum(1 for row in rows if row["evidence"]["abandoned_prefill_overlap"]),
            "total": len(rows),
        }
    summary = {
        "totals": {name: counts.get(name, 0) for name in RULES},
        "by_session_class": {name: dict(counter) for name, counter in by_class.items()},
        "rules": RULES,
        "occupancy_basis": _occupancy_basis_summary(rows, stream_start_lines),
        "capture_available": capture_available,
        "capture_caveat": (
            None
            if capture_available
            else (
                "no prefill_progress_measured line exists in this window, so the "
                "engine did not report measured progress for ANY dispatch. The "
                "predicted-warmth rule then rests on the admission price alone "
                "(priced ratio) and the zero-progress signature lines; read the "
                "deficit column as unmeasured."
            )
        ),
        "abandoned_prefill_overlap": abandoned_prefill_overlap,
    }
    if zero_progress_while_draining is not None:
        summary["zero_progress_while_draining"] = zero_progress_while_draining
    return summary


# ---------------------------------------------------------------------------
# Optional backend accounting cross-check
# ---------------------------------------------------------------------------


def backend_prefill_accounting(log: WindowLog, llama_log: str) -> dict:
    """Compare backend-completed prefills with proxy-consumed local streams.

    ``llama-server.log`` has no wall-clock timestamps, so this is valid only
    when the file covers exactly the analysed window (the day file of a
    logrotate-daily setup does). ``abandoned_prefills`` is then the number of
    prefills the GPU finished that no proxy stream consumed — the quantitative
    signature of an abandoned-prefill backlog.  *llama_log* may be a
    comma-separated list of paths/globs, like ``--llama-log``.
    """
    paths = _llama_log_paths(llama_log)
    if not paths:
        return {"llama_log": llama_log, "error": "not found"}
    completed = sum(
        1
        for line in read_log_lines(paths)
        if "prompt eval time" in line
    )
    consumed = len(log.local_completions)
    released = len(log.evictions)
    return {
        "llama_log": ",".join(str(path) for path in paths),
        "backend_completed_prefills": completed,
        "proxy_consumed_local_streams": consumed,
        "proxy_released_dispatches": released,
        "abandoned_prefills": completed - consumed,
        "note": (
            "Valid only when the llama-server log covers exactly the analysed "
            "window; llama-server lines carry no wall-clock timestamp."
        ),
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Abandoned-drain refusals split by abandonment class
# ---------------------------------------------------------------------------


def _by_session(items) -> dict[str, list]:
    """Group session-bearing rows, each group sorted by timestamp."""
    grouped: dict[str, list] = defaultdict(list)
    for item in items:
        grouped[item.session].append(item)
    for rows in grouped.values():
        rows.sort(key=lambda row: row.ts)
    return grouped


def _abandonment_class(value: str | None) -> str | None:
    """Return a *known* abandonment class token, or ``None`` when absent.

    Absence is meaningful: a pre-``LP-0MXAZWA50007O7SI`` line carries no
    ``class=`` field, and inventing one would publish a fabricated split.
    """
    if value in (ABANDONMENT_CLASS_GENUINE, ABANDONMENT_CLASS_STARVED):
        return value
    return None


def _paired_eviction(record: AbandonedSlotRecord, evictions) -> EvictionEvent | None:
    """The eviction that produced *record* (same session, at/just before it)."""
    best: EvictionEvent | None = None
    for eviction in evictions:
        if eviction.ts > record.ts:
            continue
        if (record.ts - eviction.ts).total_seconds() > ABANDONED_RECORD_EVICTION_PAIR_S:
            continue
        if (
            record.slot is not None
            and eviction.slot_id is not None
            and eviction.slot_id != record.slot
        ):
            continue
        if best is None or eviction.ts >= best.ts:
            best = eviction
    return best


def _record_class(
    record: AbandonedSlotRecord,
    *,
    evictions,
    measurements,
    lease_progress,
) -> tuple[str, str]:
    """Classify one recorded abandonment as ``(class, basis)``.

    The parent's definition (assumption 1) is ``starved`` = **no measured
    numeric progress and no resolved ``llama_task_id``**. The runtime gate
    treats an evidence-absent path as ``genuine`` (conservative deferral); this
    report deliberately does not — it returns ``unclassified`` so the
    remainder is visible instead of being counted into a class the evidence
    cannot support.

    Evidence ladder, strongest first:

    1. ``class=`` printed on the entry (post-change);
    2. the paired ``local_eviction_after_acceptance`` — the exact runtime
       inputs (``progress_observed`` **and** ``llama_task_id``);
    3. a measured prefill progress for the session in the dispatch horizon
       (positive progress ⇒ ``genuine``);
    4. the last ``lease_extended_during_prefill progress=`` observation — ``None``
       means the proxy measured no progress; weaker, because it cannot see
       whether a ``llama_task_id`` resolved;
    5. otherwise ``unclassified``.
    """
    if record.explicit_class is not None:
        return record.explicit_class, "explicit_record"
    eviction = _paired_eviction(record, evictions)
    if eviction is not None:
        if eviction.progress_observed is None:
            return ABANDONMENT_CLASS_UNCLASSIFIED, "eviction_without_progress_field"
        if eviction.progress_observed is False and eviction.llama_task_id is None:
            return ABANDONMENT_CLASS_STARVED, "legacy_eviction_evidence"
        return ABANDONMENT_CLASS_GENUINE, "legacy_eviction_evidence"
    if _measured_progress_in_horizon(record, measurements):
        return ABANDONMENT_CLASS_GENUINE, "legacy_measured_progress"
    progress, observed = _last_lease_progress(record, lease_progress)
    if observed:
        if progress is not None and progress > 0:
            return ABANDONMENT_CLASS_GENUINE, "legacy_lease_evidence"
        return ABANDONMENT_CLASS_STARVED, "legacy_lease_evidence"
    return ABANDONMENT_CLASS_UNCLASSIFIED, "no_progress_evidence"


def _measured_progress_in_horizon(record: AbandonedSlotRecord, measurements) -> bool:
    """Whether a positive ``prefill_progress_measured`` sits in the horizon."""
    for measurement in measurements:
        if measurement.ts > record.ts:
            break
        if (record.ts - measurement.ts).total_seconds() > ABANDONED_RECORD_EVIDENCE_HORIZON_S:
            continue
        if measurement.measured_new_tokens > 0:
            return True
    return False


def _last_lease_progress(
    record: AbandonedSlotRecord,
    lease_progress,
) -> tuple[int | None, bool]:
    """``(progress, observed)`` for the session's last lease extension.

    ``observed`` is ``False`` when the window carries no extension line for the
    session in the horizon — absence of evidence, **not** evidence of no
    progress. When observed, ``progress is None`` means the proxy reported no
    measured progress (``progress=None``).
    """
    for ts, session, progress in reversed(lease_progress):
        if session != record.session or ts > record.ts:
            continue
        if (record.ts - ts).total_seconds() > ABANDONED_RECORD_EVIDENCE_HORIZON_S:
            return None, False
        return progress, True
    return None, False


def _live_record_for(
    event: AbandonedDrainEvent,
    records_by_session: dict[str, list[AbandonedSlotRecord]],
) -> AbandonedSlotRecord | None:
    """The recorded entry backing *event*: the newest one for the session that
    is still within its registry lifetime at the refusal instant.

    A newer entry is always the effective one, and an earlier entry expires no
    later than it, so a single lookup is sufficient — a refusal whose only
    entry has expired is genuinely unattributable and reported as such.
    """
    rows = records_by_session.get(event.session) or []
    if not rows:
        return None
    position = bisect_right(rows, event.ts, key=lambda row: row.ts) - 1
    if position < 0:
        return None
    record = rows[position]
    return record if record.is_live(event.ts) else None


def _isoformat(ts: datetime) -> str:
    return ts.isoformat(sep=" ", timespec="seconds")


def abandoned_drain_split(
    log: WindowLog,
    *,
    drain_bound_seconds: float = DEFAULT_ABANDONED_DRAIN_BOUND_S,
) -> dict:
    """Count ``abandoned_slot_drain`` refusals by abandonment class (AC1/AC2).

    Every refusal is attributed to **at most one** live ``abandoned_slot_recorded``
    entry for its session, so a deferral is never double counted; refusals with
    no live entry and entries that never deferred a retry are both reported as
    the unmatched remainder. The ``cooldown_remaining`` distribution and the
    over-bound count are emitted for every class, including the ones with zero
    observations, so "no ``starved`` refusals" is an explicit zero row.
    """
    evictions_by_session = _by_session(log.evictions)
    records_by_session = _by_session(log.abandoned_records)
    measurements_by_session = _by_session(log.measurements)
    lease_progress_by_session: dict[str, list] = defaultdict(list)
    for ts, session, progress in log.lease_progress:
        lease_progress_by_session[session].append((ts, session, progress))
    for rows in lease_progress_by_session.values():
        rows.sort(key=lambda row: row[0])
    record_class = {
        id(record): _record_class(
            record,
            evictions=evictions_by_session.get(record.session, []),
            measurements=measurements_by_session.get(record.session, []),
            lease_progress=lease_progress_by_session.get(record.session, []),
        )
        for record in log.abandoned_records
    }

    refusals = sorted(
        (event for event in log.abandoned_drain_events if event.is_refusal),
        key=lambda event: (event.ts, event.session),
    )
    skips = sorted(
        (event for event in log.abandoned_drain_events if not event.is_refusal),
        key=lambda event: (event.ts, event.session),
    )

    class_counts: Counter = Counter()
    attributed_class_counts: Counter = Counter()
    unmatched_class_counts: Counter = Counter()
    basis_counts: Counter = Counter()
    cooldowns: dict[str, list[float]] = defaultdict(list)
    over_bound: Counter = Counter()
    sessions_by_class: dict[str, set[str]] = defaultdict(set)
    per_record_refusals: Counter = Counter()
    unmatched: list[dict] = []
    class_mismatches: list[dict] = []
    refusal_rows: list[dict] = []
    entry_slot_source_counts: Counter = Counter()
    observed_bound_s: set[float] = set()

    for event in refusals:
        record = _live_record_for(event, records_by_session)
        if event.explicit_class is not None:
            cls, basis = event.explicit_class, "explicit_refusal"
        elif record is not None:
            cls, basis = record_class[id(record)]
        else:
            cls, basis = ABANDONMENT_CLASS_UNCLASSIFIED, "no_live_record"

        class_counts[cls] += 1
        basis_counts[basis] += 1
        sessions_by_class[cls].add(event.session)
        if event.cooldown_remaining_s is not None:
            cooldowns[cls].append(event.cooldown_remaining_s)
            if event.cooldown_remaining_s > drain_bound_seconds:
                over_bound[cls] += 1
        if event.bound_s is not None:
            observed_bound_s.add(event.bound_s)

        if record is not None:
            per_record_refusals[id(record)] += 1
            attributed_class_counts[cls] += 1
            entry_slot_source_counts[record.slot_source or "unknown"] += 1
            if event.explicit_class is not None:
                record_cls = record_class[id(record)][0]
                if record_cls != event.explicit_class:
                    class_mismatches.append(
                        {
                            "ts": _isoformat(event.ts),
                            "session": event.session,
                            "refusal_class": event.explicit_class,
                            "entry_class": record_cls,
                            "entry_ts": _isoformat(record.ts),
                        }
                    )
        else:
            unmatched_class_counts[cls] += 1
            entry_slot_source_counts["unmatched"] += 1
            unmatched.append(
                {
                    "ts": _isoformat(event.ts),
                    "session": event.session,
                    "cooldown_remaining_s": event.cooldown_remaining_s,
                    "class": cls,
                }
            )

        refusal_rows.append(
            {
                "ts": _isoformat(event.ts),
                "session": event.session,
                "class": cls,
                "class_basis": basis,
                "cooldown_remaining_s": event.cooldown_remaining_s,
                "entry": event.entry,
                "entry_ts": _isoformat(record.ts) if record is not None else None,
            }
        )

    record_class_counts = Counter(cls for cls, _ in record_class.values())
    record_basis_counts = Counter(basis for _, basis in record_class.values())
    entries_without_refusals = [
        {
            "ts": _isoformat(record.ts),
            "session": record.session,
            "slot": record.slot,
            "slot_source": record.slot_source,
            "class": record_class[id(record)][0],
        }
        for record in log.abandoned_records
        if per_record_refusals[id(record)] == 0
    ]

    skip_class_counts = Counter(
        event.explicit_class or ABANDONMENT_CLASS_UNCLASSIFIED for event in skips
    )

    attributed_total = sum(attributed_class_counts.values())
    double_counted = len(refusals) - attributed_total - len(unmatched)

    by_class = {cls: class_counts.get(cls, 0) for cls in ABANDONMENT_CLASSES}
    return {
        "definition": {
            "refusal": (
                "routing_skip_local reason=abandoned_slot_drain without "
                "deferral=no (a deferral; a starved skip is an admitted retry)"
            ),
            "skip": (
                "routing_skip_local reason=abandoned_slot_drain deferral=no "
                "(class=starved entry skipped; not a refusal)"
            ),
            "classes": list(ABANDONMENT_CLASSES),
            "class_derivation": [
                "explicit class= on the refusal line (post-change)",
                "explicit class= on the live abandoned_slot_recorded entry (post-change)",
                (
                    "legacy: the entry's paired local_eviction_after_acceptance — "
                    "starved iff progress_observed=no AND llama_task_id is unresolved"
                ),
                (
                    "legacy fallback: a positive prefill_progress_measured in the "
                    "dispatch horizon ⇒ genuine; the last "
                    "lease_extended_during_prefill progress= observation — "
                    "progress=None ⇒ starved (weaker: it cannot see the task id)"
                ),
                (
                    "otherwise unclassified: an evidence-absent path is reported as "
                    "an unmatched remainder, never folded into genuine/starved"
                ),
            ],
            "reconciliation": (
                "each refusal is attributed to at most one live recorded entry "
                "(same session, within ttl_s); unmatched refusals and "
                "never-deferred entries are both reported"
            ),
            "drain_bound_seconds": drain_bound_seconds,
        },
        "refusals": {
            "total": len(refusals),
            "by_class": by_class,
            "by_class_share": {
                cls: _share(by_class[cls], len(refusals)) for cls in ABANDONMENT_CLASSES
            },
            "distinct_sessions": {
                cls: len(sessions_by_class.get(cls, ())) for cls in ABANDONMENT_CLASSES
            },
            # The entry provenance an operator also reads directly: on a
            # pre-change window ``assignment`` vs ``endpoint_wide`` is the
            # observable "deferrable" split the 2026-11-28 baseline quoted.
            "by_entry_slot_source": dict(sorted(entry_slot_source_counts.items())),
            "class_basis": dict(sorted(basis_counts.items())),
            "events": refusal_rows,
        },
        "cooldown_remaining_seconds": {
            cls: _percentiles(cooldowns.get(cls, ())) for cls in ABANDONMENT_CLASSES
        },
        "bound_check": {
            "bound_seconds": drain_bound_seconds,
            "source": (
                "--drain-bound-seconds (default: the shipped "
                "server.local_abandoned_drain_bound_seconds 6.6 s)"
            ),
            # The bound the deployed line itself reports (post-change), so an
            # operator can confirm the configured value without reading config.
            "observed_bound_s": sorted(observed_bound_s),
            "by_class": {
                cls: {
                    "count": by_class[cls],
                    "over_bound": over_bound.get(cls, 0),
                    "without_cooldown": by_class[cls]
                    - len(cooldowns.get(cls, ())),
                }
                for cls in ABANDONMENT_CLASSES
            },
            # AC4: the headline zero stated explicitly, not implied by a
            # missing row.
            "starved_refusals": by_class[ABANDONMENT_CLASS_STARVED],
            "starved_refusals_over_bound": over_bound.get(
                ABANDONMENT_CLASS_STARVED, 0
            ),
        },
        "deferral_skips": {
            "total": len(skips),
            "by_class": {
                cls: skip_class_counts.get(cls, 0) for cls in ABANDONMENT_CLASSES
            },
        },
        "recorded_entries": {
            "total": len(log.abandoned_records),
            "by_class": {
                cls: record_class_counts.get(cls, 0) for cls in ABANDONMENT_CLASSES
            },
            "class_basis": dict(sorted(record_basis_counts.items())),
            "by_slot_source": dict(
                sorted(
                    Counter(
                        record.slot_source or "unknown"
                        for record in log.abandoned_records
                    ).items()
                )
            ),
            "by_reason": dict(
                sorted(
                    Counter(
                        record.reason or "unknown" for record in log.abandoned_records
                    ).items()
                )
            ),
            "ttl_seconds": sorted(
                {
                    record.ttl_s
                    for record in log.abandoned_records
                    if record.ttl_s is not None
                }
            ),
        },
        "reconciliation": {
            "refusals_total": len(refusals),
            "refusals_attributed_to_recorded_entry": attributed_total,
            "refusals_attributed_by_class": {
                cls: attributed_class_counts.get(cls, 0)
                for cls in ABANDONMENT_CLASSES
            },
            "refusals_unmatched": len(unmatched),
            "refusals_unmatched_by_class": {
                cls: unmatched_class_counts.get(cls, 0)
                for cls in ABANDONMENT_CLASSES
            },
            "unmatched_refusals": unmatched,
            "entries_total": len(log.abandoned_records),
            "entries_with_refusals": len(per_record_refusals),
            "entries_without_refusals": len(entries_without_refusals),
            "entries_without_refusals_detail": entries_without_refusals,
            "refusals_per_entry": _percentiles(per_record_refusals.values()),
            "class_mismatches": class_mismatches,
            "double_counted": double_counted,
            "checks": {
                "refusals_attributed_at_most_once": double_counted == 0,
                "total_equals_attributed_plus_unmatched": (
                    len(refusals) == attributed_total + len(unmatched)
                ),
                "by_class_equals_attributed_plus_unmatched": all(
                    by_class[cls]
                    == attributed_class_counts.get(cls, 0)
                    + unmatched_class_counts.get(cls, 0)
                    for cls in ABANDONMENT_CLASSES
                ),
                "entries_by_class_equals_classified_entries": (
                    sum(record_class_counts.values()) == len(log.abandoned_records)
                ),
            },
        },
    }


def build_report(
    log: WindowLog,
    start: datetime,
    end: datetime,
    *,
    log_dir: str | None = None,
    llama_log: str | None = None,
    deadline_seconds: float = DEFAULT_PREFILL_DEADLINE_S,
    drain_bound_seconds: float = DEFAULT_ABANDONED_DRAIN_BOUND_S,
) -> dict:
    hours = max((end - start).total_seconds() / 3600.0, 0.0)
    llama, llama_spec = _load_llama_lifecycle(llama_log)
    order = sorted(log.evictions, key=lambda event: (event.ts, event.session))
    joins = _pair_releases(order, llama)
    paired = [join.segment for join in joins]
    window_rows = abandoned_prefill_windows(log, paired=paired, llama=llama)
    # A measured-stop window needs the observed rate to convert post-cancel
    # tokens to seconds; without an attributable Qwen basis the window model
    # honestly degrades to the legacy basis (LP-0MW957SKX0079QKC AC3).
    measured_available = (
        any(join.segment is not None and join.segment.stop_seen for join in joins)
        and llama is not None
        and llama.observed_rate_tok_s is not None
    )
    verdict_basis = (
        "measured_stop" if measured_available else "legacy_rate_estimate"
    )
    rows = attribute_events(
        log, window_rows=window_rows, measured_available=measured_available
    )
    by_reason = count_evictions_by_reason(log.evictions)
    deadline_events = [e for e in log.evictions if e.reason == REASON_PREFILL_DEADLINE]
    report = {
        "window": {
            "start": start.isoformat(sep=" ", timespec="seconds"),
            "end": end.isoformat(sep=" ", timespec="seconds"),
            "hours": round(hours, 3),
        },
        "source": {
            "log_dir": log_dir,
            "files_read": log.files_read,
            "lines_in_window": log.lines_in_window,
            "duplicate_lines_dropped": log.duplicate_lines_dropped,
            "restarts_in_window": _restart_events(log_dir, start, end) if log_dir else [],
        },
        "evictions": {
            "total": len(log.evictions),
            "by_reason": by_reason,
            "per_hour": round(len(log.evictions) / hours, 3) if hours else None,
        },
        "reason_split": reason_split(log.evictions, hours),
        # AC3 (LP-0MWM0CP4B001088M): classify every post-acceptance abort by
        # the emitted reason plus the release context the label split added.
        "release_context_split": release_context_split(log.evictions, hours),
        # AC1-AC3 (LP-0MWM0CPQN009SHJR): join each post-acceptance abort to the
        # caller's next dispatch, so a fast successful retry is distinguished
        # from a request left unanswered.
        "retry_join": retry_join(log, hours),
        # AC1/AC2 (LP-0MXBBYCR8005SCNH): per-local-turn answered vs unanswered,
        # the lease-release join and the remote-exit duration per unanswered
        # turn, all from the one WindowLog parser. Always present so an empty
        # window reports explicit zeros.
        "local_turn_outcomes": local_turn_outcomes(log, hours),
        # AC1/AC2 (LP-0MW7V30AZ007JB5Z): the stall-weighted rate and stall
        # shape beside the per-event rate above. ``deadline_seconds`` is echoed
        # so the ``>= deadline - 1 s`` bucket is always relative to a stated
        # threshold rather than an assumed one.
        "stall_cost": stall_cost(
            log.evictions, hours, deadline_seconds=deadline_seconds
        ),
        "distributions": {
            "prefill_deadline": distributions(deadline_events),
        },
        "abandoned_prefill_windows": {
            "legacy_rate_tok_s": ABANDONED_PREFILL_RATE_TOK_S,
            "seconds_basis_tok_s": (
                llama.observed_rate_tok_s if llama is not None else None
            ),
            "basis": verdict_basis,
            "measured_available": measured_available,
            "coverage": _llama_coverage(llama_spec, llama, log),
            "note": LLAMA_COVERAGE_NOTE,
            "rows": window_rows,
        },
        # AC2/AC3: the Qwen-only basis, with the excluded ports and
        # contributing line counts, so an operator can see why it moved (or
        # why it is None). Always present; ``reason`` names a missing log.
        "seconds_basis": seconds_basis_payload(llama),
        "attribution": attribution_summary(
            rows,
            capture_available=bool(log.measurements),
            abandoned_prefill_overlap=_dual_basis_overlap(
                window_rows, deadline_events, measured_available
            ),
            zero_progress_while_draining=_zero_progress_while_draining(
                log, window_rows, verdict_basis
            ),
            stream_start_lines=len(log.local_stream_starts),
        ),
        # AC1/AC2 (LP-0MXAZWCP80004FJN): the abandoned-drain refusals split by
        # class, with the cooldown distribution and the reconciliation to the
        # recorded entries that caused them. Always present: a window with no
        # drain refusals reports explicit zeros rather than a missing key.
        "abandoned_drain": abandoned_drain_split(
            log, drain_bound_seconds=drain_bound_seconds
        ),
        "events": rows,
    }
    if llama_log:
        report["release_cancel_accounting"] = release_cancel_accounting(log, llama=llama)
        report["backend_prefill_accounting"] = backend_prefill_accounting(log, llama_log)
    return report


def _restart_events(log_dir: str, start: datetime, end: datetime) -> list[dict]:
    """Proxy restarts inside the window (recorded as re-base events, AC1)."""
    lines = read_log_lines(sorted(Path(log_dir).glob(DEFAULT_LOG_GLOB)))
    restarts = []
    for line in lines:
        if "Rotated previous proxy log aside" not in line:
            continue
        ts = parse_timestamp(line)
        if ts is None or not (start <= ts < end):
            continue
        restarts.append(
            {
                "ts": ts.isoformat(sep=" ", timespec="seconds"),
                "line": line.split(" - INFO - ", 1)[-1].strip(),
            }
        )
    return restarts


def _parse_window_arg(value: str) -> datetime:
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%SZ"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    return datetime.fromisoformat(value)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="analyse_prefill_deadline_residual.py",
        description=(
            "Count, split and attribute local_eviction_after_acceptance "
            "events and abandoned_slot_drain refusals in a proxy log window."
        ),
    )
    parser.add_argument("--log-dir", default=DEFAULT_LOG_DIR, help=f"proxy log directory (default {DEFAULT_LOG_DIR})")
    parser.add_argument("--log-glob", default=DEFAULT_LOG_GLOB, help=f"file glob inside --log-dir (default {DEFAULT_LOG_GLOB})")
    parser.add_argument("--start", required=True, help="window start, 'YYYY-MM-DD HH:MM:SS' (UTC)")
    parser.add_argument("--end", required=True, help="window end, 'YYYY-MM-DD HH:MM:SS' (UTC, exclusive)")
    parser.add_argument(
        "--llama-log",
        help=(
            "llama-server log/path-glob(s) covering exactly the window "
            "(comma-separated; enables release→cancel accounting and bounds "
            "the abandoned-prefill windows by observed backend stops)"
        ),
    )
    parser.add_argument("--output", help="write the JSON report here instead of stdout")
    parser.add_argument(
        "--deadline-seconds",
        type=float,
        default=DEFAULT_PREFILL_DEADLINE_S,
        help=(
            "prefill-deadline backstop in seconds, used only to define the "
            "'at or near deadline' stall bucket (default: %(default)s, the "
            "shipped local_prefill_deadline_seconds); log-only analysis cannot "
            "read proxy config, so pass the deployed value if it differs"
        ),
    )
    parser.add_argument(
        "--drain-bound-seconds",
        type=float,
        default=DEFAULT_ABANDONED_DRAIN_BOUND_S,
        help=(
            "the deployed server.local_abandoned_drain_bound_seconds, used only "
            "to define 'a refusal longer than the drain bound' in the "
            "by-class split (default: %(default)s); log-only analysis cannot "
            "read proxy config, so pass the deployed value if it differs"
        ),
    )
    parser.add_argument("--json", action="store_true", help="emit the JSON dataset (default: a short text summary)")
    parser.add_argument(
        "--markdown",
        action="store_true",
        help=(
            "emit only the Markdown local turn outcome section "
            "(answered vs unanswered, lease-release join, remote-exit duration)"
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    start = _parse_window_arg(args.start)
    end = _parse_window_arg(args.end)
    if start >= end:
        print("error: --start must be before --end", file=sys.stderr)
        return 2
    paths = sorted(Path(args.log_dir).glob(args.log_glob))
    if not paths:
        print(f"error: no log files matched {args.log_glob} in {args.log_dir}", file=sys.stderr)
        return 1
    failures: list[str] = []
    log = parse_window(read_log_lines(paths, failures), start, end)
    log.files_read = len(paths) - len(failures)
    for failed in failures:
        print(f"warning: unreadable log file skipped: {failed}", file=sys.stderr)
    report = build_report(
        log,
        start,
        end,
        log_dir=args.log_dir,
        llama_log=args.llama_log,
        deadline_seconds=args.deadline_seconds,
        drain_bound_seconds=args.drain_bound_seconds,
    )
    if failures:
        report["source"]["unreadable_files"] = failures
    if args.markdown:
        print(local_turn_outcome_markdown(report["local_turn_outcomes"]))
        return 0
    payload = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).expanduser().write_text(payload + "\n")
    if args.json:
        print(payload)
        return 0
    print(_text_summary(report))
    if args.output:
        print(f"\nJSON dataset written to {Path(args.output).expanduser()}")
    return 0


def _text_summary(report: dict) -> str:
    window = report["window"]
    reasons = report["evictions"]["by_reason"]
    lines = [
        f"Window {window['start']} → {window['end']} ({window['hours']} h)",
        f"Evictions after acceptance: {report['evictions']['total']} "
        + ", ".join(f"{name}={count}" for name, count in sorted(reasons.items())),
    ]
    split = report["reason_split"].get(REASON_PREFILL_DEADLINE)
    if split:
        lines.append(
            f"prefill_deadline: {split['total']} "
            f"(user {split['user']} / audit {split['audit']}) — "
            f"user {split['user_per_hour']}/h, audit {split['audit_per_hour']}/h"
        )
    cost = report.get("stall_cost")
    if cost:
        total = cost["total"]
        lines.append(
            f"Stall cost: {total['stall_seconds']} s over {cost['hours']} h = "
            f"{total['stall_seconds_per_hour']:.1f} s/h "
            f"({total['events']} events; an event rate counts a 0.4 s detour and "
            "a full-deadline stall equally, this does not)"
        )
        for reason, row in sorted(
            cost["by_reason"].items(),
            key=lambda item: -item[1]["stall_seconds"],
        ):
            user = row["by_session_class"]["user"]
            pct = user["percentiles"]
            lines.append(
                f"  {reason}: user {user['stall_seconds']} s "
                f"({user['stall_seconds_per_hour']:.1f} s/h) over "
                f"{user['events']} event(s); p50={pct['p50']} p90={pct['p90']} "
                f"p95={pct['p95']} p99={pct['p99']} s; "
                f"{user['buckets']['under_1s']['count']} under 1 s, "
                f"{user['buckets']['at_or_near_deadline']['count']} at/near the "
                f"{cost['deadline_seconds']:g} s deadline"
            )
    context = report.get("release_context_split")
    if context:
        started = context["by_task_started"]
        never = context["never_started"]
        lines.append(
            "Release context: task_started yes="
            f"{started['yes']['events']} no={started['no']['events']} "
            f"unknown={started['unknown']['events']}; never-started "
            f"(task_id_not_started) {never['events']} "
            f"({never['share']:.1%}); {context['events_without_release_context']} "
            "line(s) without release context (pre-split)"
        )
    retry = report.get("retry_join")
    if retry and retry.get("aborts"):
        total = retry["total"]
        lat = total["abort_to_first_byte_s"]
        lines.append(
            f"Retry outcome: {total['retried']['count']}/{retry['aborts']} "
            f"aborts retried ({total['retried']['share']:.1%}); outcome "
            + ", ".join(
                f"{name}={count}" for name, count in total["outcome"].items()
            )
            + f"; {total['never_completed']['count']} never completed "
            f"({total['never_completed']['share']:.1%}); abort→first-byte "
            f"p50={lat['p50']} p95={lat['p95']} s (n={lat['count']})"
        )
        for reason, row in sorted(retry["by_reason"].items()):
            rlat = row["abort_to_first_byte_s"]
            outcome = ", ".join(
                f"{name}={count}" for name, count in row["outcome"].items() if count
            )
            route = row["route_split"]
            routes = ", ".join(
                f"{name}={count}"
                for name, count in route["by_provider"].items()
            )
            lines.append(
                f"  {reason}: retried {row['retried']['count']}/{row['aborts']} "
                f"({row['retried']['share']:.1%}) [{outcome or 'none'}]; "
                f"never completed {row['never_completed']['count']} "
                f"({row['never_completed']['share']:.1%}); abort→first-byte "
                f"p50={rlat['p50']} p95={rlat['p95']} s (n={rlat['count']}); "
                f"retry route {routes or 'none'}"
            )
    basis = report.get("seconds_basis")
    if basis is not None:
        if basis["tok_s"] is None:
            lines.append(f"Seconds basis: unavailable — {basis['reason']}")
        else:
            lines.append(
                f"Seconds basis: {basis['tok_s']} tok/s from {basis['model']} "
                f"({basis['contributing_eval_lines']} prompt-eval line(s), "
                f"port_source={basis['port_source']}); excluded ports: "
                f"{basis['excluded_ports'] or 'none'}"
            )
    windows = report.get("abandoned_prefill_windows")
    if windows:
        bounded = sum(1 for row in windows["rows"] if row["bounded"])
        lines.append(
            f"Abandoned-prefill windows: {len(windows['rows'])} releases, "
            f"{bounded} bounded by an observed backend stop "
            f"(basis={windows['basis']}, measured_available={windows['measured_available']})"
        )
    accounting = report.get("release_cancel_accounting")
    if accounting:
        unexplained = accounting["releases_without_explained_backend_stop"]
        unjoined = accounting["releases_unjoined"]
        stop = accounting["cancel_to_stop_seconds"]
        tokens = accounting["tokens_evaluated_after_cancel"]
        lines.append(
            f"Release→cancel: {accounting['releases_total']} releases, "
            f"{accounting['releases_with_observed_cancel']} with an observed "
            f"backend cancel, {unexplained['count']} without an explained stop "
            f"({unexplained['share']:.2%}), {unjoined['count']} unjoined"
        )
        lines.append(
            f"  cancel→stop latency s: p10={stop['p10']} p50={stop['p50']} "
            f"p90={stop['p90']} (n={stop['count']}); "
            f"tokens evaluated after cancel: {tokens['total']}"
        )
        by_class = accounting.get("tail_by_interruption_class") or {}
        for name in INTERRUPTION_CLASS_ORDER:
            entry = by_class.get(name)
            if not entry:
                continue
            class_tokens = entry["tail"]["tokens_evaluated_after_cancel"]
            class_stop = entry["tail"]["cancel_to_stop_seconds"]
            lines.append(
                f"  class={name}: {entry['releases']} releases, "
                f"{entry['cancel_observed']} with an observed cancel, "
                f"tokens after cancel={class_tokens['total']}, "
                f"cancel→stop s p50={class_stop['p50']} p90={class_stop['p90']} "
                f"(n={class_stop['count']})"
            )
    attribution = report["attribution"]["totals"]
    lines.append(
        "Attribution: " + ", ".join(f"{name}={count}" for name, count in sorted(attribution.items()))
    )
    occupancy_basis = report["attribution"].get("occupancy_basis")
    if occupancy_basis:
        counts = ", ".join(
            f"{name}={count}"
            for name, count in occupancy_basis["counts"].items()
            if count
        ) or "none"
        lines.append(
            f"Occupancy basis: {occupancy_basis['basis']} ({counts}); "
            f"stream-start lines: {occupancy_basis['stream_start_lines']}"
        )
        if occupancy_basis.get("caveat"):
            lines.append(f"  caveat: {occupancy_basis['caveat']}")
    overlap = report["attribution"].get("abandoned_prefill_overlap")
    if overlap and "total" in overlap:
        lines.append(
            f"prefill_deadline overlap: {overlap['events']}/{overlap['total']} "
            f"(basis={overlap.get('basis', 'legacy_rate_estimate')})"
        )
    if not report["attribution"]["capture_available"]:
        lines.append("(no measured-prefill capture in this window: attributions rest on price alone)")
    resting = report.get("attribution", {}).get("zero_progress_while_draining")
    if resting:
        lines.append(
            f"Zero-progress lease expiries inside an abandoned window: "
            f"{resting['count']}/{resting['total']} "
            f"(basis={resting['basis']}, "
            f"definition={resting.get('definition', 'dispatch_start')}; "
            f"same-session dispatch-start: "
            f"{resting.get('dispatch_start_count', resting['count'])}/{resting['total']}; "
            f"any-session dispatch-start: "
            f"{resting.get('any_session_dispatch_start_count', resting['count'])}"
            f"/{resting['total']})"
        )
    drain = report.get("abandoned_drain")
    if drain:
        refusals = drain["refusals"]
        bound = drain["bound_check"]
        lines.append(
            "abandoned_slot_drain refusals: "
            + ", ".join(
                f"{cls}={refusals['by_class'][cls]}" for cls in ABANDONMENT_CLASSES
            )
            + f" (total {refusals['total']})"
        )
        for cls in ABANDONMENT_CLASSES:
            dist = drain["cooldown_remaining_seconds"][cls]
            row = bound["by_class"][cls]
            lines.append(
                f"  {cls}: cooldown_remaining_s n={dist['count']} "
                f"p50={dist['p50']} p90={dist['p90']} max={dist['max']}; "
                f"{row['over_bound']} over the {bound['bound_seconds']:g} s bound"
            )
        reconciliation = drain["reconciliation"]
        lines.append(
            "  reconcile: "
            f"{reconciliation['refusals_attributed_to_recorded_entry']}"
            f"/{reconciliation['refusals_total']} refusals attributed to a "
            f"recorded entry, {reconciliation['refusals_unmatched']} unmatched, "
            f"{reconciliation['entries_without_refusals']} entries never deferred, "
            f"{reconciliation['double_counted']} double counted"
        )
    outcome_block = report.get("local_turn_outcomes")
    if outcome_block:
        finished = outcome_block["local_stream_finished_turns"]
        lines.append(
            f"Local turns: {outcome_block['local_turns']['total']}; "
            f"local Stream finished turns {finished['total']} — "
            f"answered {finished['answered']} ({finished['answered_share']:.1%}), "
            f"unanswered {finished['unanswered']} "
            f"({finished['unanswered_share']:.1%})"
        )
        lines.append(
            "  answered elsewhere: "
            f"{outcome_block['answered_elsewhere']['total']}; "
            "client-visible unanswered: "
            f"{outcome_block['client_visible_unanswered']['total']} "
            f"(error terminal "
            f"{outcome_block['client_visible_unanswered']['error_terminal']}, "
            f"no terminal "
            f"{outcome_block['client_visible_unanswered']['no_terminal']})"
        )
        exit_block = outcome_block["remote_exit"]
        lines.append(
            f"  remote exit after unanswered turn: observed "
            f"{exit_block['observed']}/{exit_block['unanswered']}, "
            f"p50={exit_block['duration_s']['p50']}s "
            f"p90={exit_block['duration_s']['p90']}s"
        )
    restarts = report["source"].get("restarts_in_window") or []
    if restarts:
        lines.append(f"Re-base events (restarts) in window: {len(restarts)}")
        for restart in restarts:
            lines.append(f"  {restart['ts']}")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
