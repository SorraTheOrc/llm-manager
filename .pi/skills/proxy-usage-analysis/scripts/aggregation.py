"""Session grouping and aggregation over parsed proxy log events.

A "session" is identified by its session UUID (``session=<uuid>`` on
``Stream started`` / ``Stream finished`` lines). Per-session stats follow the
work item's decisions:

- one row per session (start/avg/max context size, avg/max response size);
- context/response sizes come from the authoritative per-request
  ``tokens=prompt/completion/total`` on ``Stream finished`` lines;
- the initial model assignment is the provider/model of the session's first
  ``Stream started`` line;
- the move to a remote model is attributed from the session's own
  ``routing_skip_local`` or ``routing_skip_provider_context`` line (both carry
  the session and the reason; the provider-context skip also names the
  provider and the ceiling that blocked that attempt), or its own
  session-bearing ``Fallback triggered`` line, falling back to the nearest
  session-less ``Fallback triggered`` line within
  ``FALLBACK_ATTRIBUTION_WINDOW_SECONDS`` (60s) before the first remote stream
  (rotated logs predating the session stamp only), then to a local-lease
  refusal, and finally to the first remote stream time itself. Another
  session's reason is never inherited — the provenance is recorded in
  ``SessionStats.fallback_attribution``;
- every own-evidence tier above is selected **turn-first** by
  :func:`_pick_turn_first_evidence`: an exact ``turn=`` match on the session's
  own line wins over the timestamp, because the proxy emits
  ``Fallback triggered`` from ``_handle_streaming_success()`` *after* the
  pre-flight has started and finished the remote stream it describes, so a
  timestamp-first filter would drop the session's own line. Evidence without a
  turn id keeps the historical at-or-before-the-first-remote-stream rule, so
  rotated logs predating ``turn=`` attribute exactly as before. The recorded
  move time is clamped to the first remote stream, so a late matched line never
  shifts ``context_at_fallback``;
- fast/cheap bucket and slot count come from the slot schedule, keyed by
  session start time.

Window semantics: only events with ``window_start <= ts <= window_end`` are
aggregated. A session is included iff it has at least one in-window
``Stream started``; its start is the first in-window stream.
"""

from __future__ import annotations

import bisect
import math
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import ClassVar

import attribute_residency_residuals
import bucketing
import capacity_signals
from bucketing import ModeTransition
from llama_log_parser import TOTAL as SPEED_TOTAL_BUCKET
from log_parser import (
    BUSY_WINDOW_MARGIN,
    FALLBACK_ATTRIBUTION_WINDOW_SECONDS,
    LOCAL_PROVIDER,
    STATUS_REQUEST,
    LogEvent,
    PrefillMatch,
    pair_stream_events,
    pair_ttft_to_streams,
)

# Hourly local-availability states (LP-0MVKUKG3F0035I85): each hour's state is
# derived **only from timestamped proxy-log evidence** (llama-server eval-timing
# lines carry no per-line timestamps and cannot be attributed to an hour
# deterministically — documented in REFERENCE.md "Limitations"). The four
# states distinguish a wedged gate (lease held by a prefill that never decodes)
# from a genuinely idle GPU, which busy-% alone cannot: busy is computed only
# from paired ``Stream started``/``Stream finished`` events, so an outage where
# work never yields a first byte renders as 0.0% idle.
AVAILABILITY_SERVING = "serving"
AVAILABILITY_PREFILL_ONLY_NO_DECODE = "prefill-only-no-decode"
AVAILABILITY_LEASE_BLOCKED = "lease-blocked"
AVAILABILITY_IDLE = "idle"
# Canonical display order for multi-state hours (serving/prefill are derived
# from decode/dispatch evidence; lease-blocked from refusal evidence).
AVAILABILITY_ORDER = (
    AVAILABILITY_SERVING,
    AVAILABILITY_PREFILL_ONLY_NO_DECODE,
    AVAILABILITY_LEASE_BLOCKED,
)
# Proxy ``reason=`` value that marks a local-lease refusal.
LEASE_ACTIVE_REASON = "local_lease_active"

# Per-session fallback-attribution states (LP-0MVMBMSWR0036RES AC5). Since the
# proxy stamps every ``Fallback triggered`` line with ``session=``, a session's
# reason is taken **only from its own evidence**; the legacy nearest-line
# heuristic survives for rotated logs predating the change (their lines carry
# no ``session=``), so historical windows keep working.
#
# - ``own_fallback`` — the session's own ``Fallback triggered`` line;
# - ``own_skip`` — the session's own ``routing_skip_local`` line (unchanged
#   precedence over the fallback line, which normally carries the same reason);
# - ``own_provider_skip`` — the session's own ``routing_skip_provider_context``
#   line (LP-0MVMBM1Y3001TPRT): a per-provider context-ceiling skip. It outranks
#   the session's own fallback line because it names the provider and the
#   ``limit`` that blocked that chain step, while ``own_skip`` still outranks it
#   (a local-side skip explains why local was not used at all, and the digest
#   of provider-context skips is reported separately);
# - ``legacy_nearest`` — a session-less fallback line within
#   :data:`FALLBACK_ATTRIBUTION_WINDOW_SECONDS` (pre-change rotated logs only);
# - ``lease_denied`` — no fallback line, but the session was refused the local
#   dispatch by another session's lease (``local_dispatch_denied``); the cause
#   is lease/concurrency contention, not an inherited reason;
# - ``unattributed`` — reached remote with no own evidence at all (never
#   inherits another session's reason);
# - ``no_remote_fallback`` — the session never used a remote provider, so no
#   fallback occurred.
FALLBACK_ATTRIBUTION_OWN_FALLBACK = "own_fallback"
FALLBACK_ATTRIBUTION_OWN_SKIP = "own_skip"
# Provider context-ceiling skip (LP-0MVMBM1Y3001TPRT): own session-bearing
# evidence that outranks the own-fallback state, see the comment block above.
FALLBACK_ATTRIBUTION_OWN_PROVIDER_SKIP = "own_provider_skip"
FALLBACK_ATTRIBUTION_LEGACY_NEAREST = "legacy_nearest"
FALLBACK_ATTRIBUTION_LEASE_DENIED = "lease_denied"
FALLBACK_ATTRIBUTION_UNATTRIBUTED = "unattributed"
FALLBACK_ATTRIBUTION_NO_REMOTE = "no_remote_fallback"

# Canonical display order for the report's attribution summary.
FALLBACK_ATTRIBUTION_ORDER = (
    FALLBACK_ATTRIBUTION_OWN_FALLBACK,
    FALLBACK_ATTRIBUTION_OWN_SKIP,
    FALLBACK_ATTRIBUTION_OWN_PROVIDER_SKIP,
    FALLBACK_ATTRIBUTION_LEASE_DENIED,
    FALLBACK_ATTRIBUTION_UNATTRIBUTED,
    FALLBACK_ATTRIBUTION_LEGACY_NEAREST,
    FALLBACK_ATTRIBUTION_NO_REMOTE,
)

# Extra per-hour counters feeding the availability classification, layered on
# the LP-0MTYAZFGN003BYQS counters: ``local_dispatch_attempts`` (every
# ``[local] POST`` to llama-server, including attempts that never stream),
# ``local_denials`` (``local_dispatch_denied`` refusals) and
# ``lease_active_fallbacks`` (``Fallback triggered`` /
# ``contention_queue_fallback_after_queue`` with ``reason=local_lease_active``).

# Provenance of a session's "context size at fallback" (LP-0MVM93DE6009JGBU
# AC4). The value is derived from this session's OWN evidence, in this order:
#
# - ``routing_skip`` — ``estimated_tokens=`` on the session's own
#   ``routing_skip_local`` line at/before its recorded fallback: the estimate
#   the routing decision itself priced;
# - ``remote_stream`` — the prompt tokens (``tokens=prompt/...``) of the
#   session's first remote ``Stream finished`` line;
# - ``session_context`` — the session's own measured context columns
#   (``start_context_size``, else ``max_context_size``) when neither of the
#   above is logged;
# - ``None`` — no token evidence at all. The report renders an explicit
#   ``n/a`` and a limitation note; it never fabricates an estimate.
CONTEXT_AT_FALLBACK_ROUTING_SKIP = "routing_skip"
CONTEXT_AT_FALLBACK_REMOTE_STREAM = "remote_stream"
CONTEXT_AT_FALLBACK_SESSION_CONTEXT = "session_context"

# Provenance of a session's "final-turn new tokens" (LP-0MVZ6EAZR001DX5E): the
# new (uncached) prompt tokens the session's LAST turn cost. It is read from
# that turn's own admission/routing line, in this order:
#
# - ``measured_new_tokens`` — the priced ``new_tokens=`` on that line (the
#   ``local_admission_guard`` decision, or the ``routing_skip_local`` line that
#   skipped local for it). A measured count is never re-derived;
# - ``estimated_uncached`` — ``estimated_tokens= × (1 − cached_ratio=)`` from
#   the same line, the prompt's uncached remainder on logs that predate
#   ``new_tokens=``;
# - ``None`` — the final turn carries no token evidence. The session is
#   excluded from the banded average and tallied as ``n/a``; an earlier turn's
#   figure is never borrowed and a zero is never imputed.
FINAL_TURN_NEW_TOKENS_MEASURED = "measured_new_tokens"
FINAL_TURN_NEW_TOKENS_ESTIMATED = "estimated_uncached"

# Fallback reasons that describe a PROMPT-SIZE decision (the local or remote
# entry's context ceiling) rather than an availability/quality problem. They
# fire as a session's context grows past the configured thresholds, so the
# local-turn coverage section uses them for its context-size interpretation
# note (LP-0MVM93DE6009JGBU). ``warm_cache_bypass`` is the pre-change spelling
# of ``context_too_large`` and is normalised by the parser.
CONTEXT_FALLBACK_REASONS = (
    "context_too_large",
    "large_context_bypass",
    "provider_context_exceeded",
)

AVAILABILITY_COUNTERS = (
    "local_dispatch_attempts",
    "local_served",
    "local_denials",
    "lease_active_fallbacks",
)

UNKNOWN_LABEL = "(unknown)"

# Denial-attribution verdicts (LP-0MVGR2OXT0096OGK M1). ``local_dispatch_denied``
# lines carry no ``lease_state``, so the pool state at each denial is derived
# from the adjacent ``local_admission_guard`` record's *measured* fields:
# ``busy_slots`` (slots decoding), ``in_flight_prefills`` (prefills running)
# and ``free_slot``. The verdict vocabulary is deliberately shallow:
#
# * ``idle_leased`` — no slot decoding and no prefill in flight: the pool
#   reports leases held (``active`` on the denial line) but the GPU measured
#   zero local work. This is the idle-lease false-busy case the item probes.
# * ``prefill_bound`` — at least one prefill running: serialised prefills make
#   this the gating resource, even when decode slots are also occupied.
# * ``saturated`` — slots decoding and no prefill in flight.
# * ``unknown`` — legacy guard line without the pool-state fields.
DENIAL_VERDICT_IDLE_LEASED = "idle_leased"
DENIAL_VERDICT_PREFILL_BOUND = "prefill_bound"
DENIAL_VERDICT_SATURATED = "saturated"
DENIAL_VERDICT_UNKNOWN = "unknown"
DENIAL_VERDICT_ORDER = (
    DENIAL_VERDICT_IDLE_LEASED,
    DENIAL_VERDICT_PREFILL_BOUND,
    DENIAL_VERDICT_SATURATED,
    DENIAL_VERDICT_UNKNOWN,
)
# Marker for a denial whose 60s timestamp block holds no guard record; kept
# out of :data:`DENIAL_VERDICT_ORDER` so it is visibly separate from a
# measured ``unknown`` verdict.
DENIAL_VERDICT_UNATTRIBUTED = "unattributed"

# Seconds either side of a ``local_dispatch_denied`` within which the nearest
# ``local_admission_guard`` reject record is treated as the denial's decision
# block (LP-0MVGR2OXT0096OGK M1). Measured on the 2026-10-27 16:16 →
# 2026-10-28 15:56 window (111 denials, 3,558 guard rejects): the nearest
# guard sits 0-20ms away for the majority (the proxy logs the denial then the
# routing decision), ±30s covers 68.5%, ±60s 73.9% and ±120s 82.9%. 60s is
# the widest bound that still keeps the join inside one contention burst —
# longer windows start attributing to the stale guard of a previous burst, so
# the remainder is reported as ``unattributed`` rather than guessed.
DENIAL_GUARD_JOIN_WINDOW_SECONDS = 60.0

# New-token bands for the admission-verdict split (LP-0MVS9YKHL007UBBZ AC2).
# The band edges are the **conversion harness's** bands
# (``scripts/prefill_admission_conversion.py``), because the report's per-band
# admission → first-byte conversion counts are read against that harness's
# baseline/post-change numbers. ``(label, lower_inclusive, upper_exclusive)``;
# ``None`` upper = unbounded. ``tests/test_admission_rate_bucket_report.py``
# pins the two definitions together so the contract cannot drift silently.
ADMISSION_TOKEN_BANDS: tuple[tuple[str, int, int | None], ...] = (
    ("<8k", 0, 8_000),
    ("8k-20k", 8_000, 20_000),
    ("20k-32k", 20_000, 32_000),
    ("32k-64k", 32_000, 64_000),
    (">=64k", 64_000, None),
)
#: Band for a guard line that carries no priced ``new_tokens`` (every
#: pre-change line): counted so the verdicts still add up, never squashed into
#: ``<8k`` as if it had been priced at zero.
UNKNOWN_BAND_LABEL = "unknown"
#: Rate-bucket key for a guard line with no ``rate_bucket`` field (pre-change
#: logs). Distinct from a real bucket so ``solitary_fallback`` — the *declared*
#: residual-optimism marker — is never confused with an unparsed line.
UNKNOWN_RATE_BUCKET_LABEL = "unknown"
#: Canonical display order for the known rate buckets; any other observed
#: bucket follows alphabetically and the unknown key last.
RATE_BUCKET_ORDER = ("contended", "solitary", "solitary_fallback")

# Unit of the slot-seconds figures on :class:`SlotSecondsStats` (and its
# :class:`PrefillStats` / :class:`DecodeStats` subclasses) and on
# :attr:`BusyStats.prefill_stats` / :attr:`BusyStats.decode_stats`
# (LP-0MVJN45LF009CO2V, LP-0MVJNDOUU0059MMO). A phase is reported as
# slot-seconds — the integral of concurrency, i.e. the sum of the per-stream
# phase durations — which is NOT wall-clock elapsed time.
SLOT_SECONDS_UNIT = "slot-seconds"

# Back-compat alias for the original prefill-only name (LP-0MVJN45LF009CO2V).
PREFILL_UNIT = SLOT_SECONDS_UNIT

# Busy definition (LP-0MVJN9H2I00116FP). Local "busy" is at least one local slot
# occupied **from dispatch to finish** (prefill + decode), not decode only: the
# interval starts at the stream's back-calculated dispatch time
# (``ttft.ts - ttft_ms/1000``) and ends at its ``Stream finished`` line. The
# previous decode-only figure is retained as
# :attr:`BusyStats.decode_busy_seconds` and labels the **lower bound** of the
# busy figure, while the dispatch → finish union labels the **upper bound**:
# a stream with no first-byte line contributes only its decode interval, so the
# upper bound is never overstated by a fabricated prefill.
BUSY_DEFINITION = "dispatch_to_finish"
BUSY_UPPER_BOUND_LABEL = "dispatch → finish union (prefill + decode)"
BUSY_LOWER_BOUND_LABEL = "decode-only union (Stream started → Stream finished)"

# Root-cause classification for stream errors (LP-0MUQO82LJ008F1FS).
# A stream error is the client-visible synthetic ``finish_reason: error``
# (``stream_finish_error``) or its proxy-side companion (``stream_error``);
# the taxonomy attributes it to one of four deterministic buckets,
# validated against the 2026-09-25 → 2026-09-26 window (24 / 6 / 1).
ROOT_CAUSE_STALL = "upstream_stall_after_content"
ROOT_CAUSE_RESTART = "mode_switch_restart"
ROOT_CAUSE_REMOTE = "remote_chain_exhaustion"
ROOT_CAUSE_OTHER = "other"

# Enriched error type that maps to :data:`ROOT_CAUSE_STALL` (the proxy sets
# ``error_type=stall_after_content`` on the synthetic finish event).
ERROR_TYPE_STALL_AFTER_CONTENT = "stall_after_content"

# A restart / mode-switch marker within this many seconds of a local stream
# error classifies it as a restart kill. Evidence from the 2026-09-25 →
# 2026-09-26 window: a 17:27:58 restart preceded 2 kills at 17:28:00; a
# 14:10:19 restart preceded 1 kill; the 10:00 scheduled switch preceded 3
# kills at 10:00:36-37. The explicit restart marker is logged immediately
# before the kill and the ``restart_services`` completion marker immediately
# after, so a symmetric window is used to tolerate log-flush ordering; 120s
# is far wider than the observed ≤3s gap yet tight enough to avoid
# correlating an unrelated local error with a distant restart.
RESTART_CORRELATION_WINDOW_SECONDS = 120

# Error kinds that are stream-level failures and therefore carry a root
# cause. Other error kinds (slot_save, backend_retry, upstream HTTP) are
# infrastructure/informational signals and leave ``root_cause`` unset.
STREAM_ERROR_KINDS = ("stream_finish_error", "stream_error")


@dataclass(frozen=True)
class DenialAttribution:
    """One ``local_dispatch_denied`` joined to its decision-block guard record.

    LP-0MVGR2OXT0096OGK M1: the denial line itself carries no pool state, so
    ``ts`` is the denial time, ``guard_ts``/``guard_reason`` come from the
    adjacent ``local_admission_guard`` reject record, and ``verdict`` is the
    derived :func:`classify_denial_verdict` pool state. The raw measured
    fields are kept so the report can corroborate the verdict
    (``busy_slots=0`` / ``in_flight_prefills=0`` / ``free_slot``).
    """

    ts: datetime
    guard_ts: datetime
    guard_reason: str | None
    verdict: str
    busy_slots: int | None
    in_flight_prefills: int | None
    free_slot: str | None


def classify_denial_verdict(guard: LogEvent) -> str:
    """Derive the pool-state verdict for one guard record (M1).

    Ordered so a running prefill wins over slot occupancy: prefills are
    serialised (``local_max_concurrent_prefills: 1``), so an in-flight prefill
    is the gating resource even when every slot is also decoding. A guard line
    without the measured pool-state fields predates the payload change and
    yields :data:`DENIAL_VERDICT_UNKNOWN` — never a fabricated ``idle_leased``.
    """
    busy = getattr(guard, "busy_slots", None)
    prefills = getattr(guard, "in_flight_prefills", None)
    if busy is None or prefills is None:
        return DENIAL_VERDICT_UNKNOWN
    if prefills >= 1:
        return DENIAL_VERDICT_PREFILL_BOUND
    if busy == 0:
        return DENIAL_VERDICT_IDLE_LEASED
    return DENIAL_VERDICT_SATURATED


def attribute_denials(
    denials: Iterable[LogEvent],
    guards: Iterable[LogEvent],
    window_seconds: float = DENIAL_GUARD_JOIN_WINDOW_SECONDS,
) -> list[DenialAttribution]:
    """Join each denial to its nearest guard reject within ``window_seconds``.

    The proxy logs the ``local_dispatch_denied`` line and then the guard's
    routing decision milliseconds apart, so the nearest guard (either side,
    inclusive bound) inside the timestamp block is the decision that refused
    the dispatch. A denial with no guard in the block is simply omitted: the
    report counts it as ``unattributed`` instead of borrowing a stale record
    from an earlier burst (LP-0MVGR2OXT0096OGK M1).

    ``guards`` should be the ``local_admission_guard`` events with
    ``decision=reject`` — an ``admit`` record did not refuse this dispatch.
    """
    guard_list = sorted(guards, key=lambda e: e.ts)
    guard_ts = [g.ts for g in guard_list]
    out: list[DenialAttribution] = []
    for denial in sorted(denials, key=lambda e: e.ts):
        i = bisect.bisect_left(guard_ts, denial.ts)
        best: LogEvent | None = None
        best_delta: float | None = None
        for j in (i - 1, i):
            if not (0 <= j < len(guard_list)):
                continue
            delta = abs((guard_list[j].ts - denial.ts).total_seconds())
            if best_delta is None or delta < best_delta:
                best, best_delta = guard_list[j], delta
        if best is None or best_delta is None or best_delta > window_seconds:
            continue
        out.append(
            DenialAttribution(
                ts=denial.ts,
                guard_ts=best.ts,
                guard_reason=getattr(best, "reason", None),
                verdict=classify_denial_verdict(best),
                busy_slots=getattr(best, "busy_slots", None),
                in_flight_prefills=getattr(best, "in_flight_prefills", None),
                free_slot=getattr(best, "free_slot", None),
            )
        )
    return out


@dataclass
class AdmissionBandStats:
    """Admission verdicts and conversion counts for one new-token band.

    LP-0MVS9YKHL007UBBZ: ``admit``/``reject`` are event-level guard verdicts
    (a session may make several requests); ``converted``/``unconverted`` are
    **session-level**: a session with an admit is ``converted`` when a local
    first byte follows it, ``unconverted`` when none does — the same join the
    admission-conversion harness performs. A band with no admitted session
    reports ``conversion_share=None`` (not ``0.0``), so "nothing admitted" is
    never read as "nothing converted".
    """

    admit: int = 0
    reject: int = 0
    converted: int = 0
    unconverted: int = 0

    @property
    def conversion_share(self) -> float | None:
        """Converted share of admitted sessions, or ``None`` when none."""
        total = self.converted + self.unconverted
        return (self.converted / total) if total else None

    def to_dict(self) -> dict:
        share = self.conversion_share
        return {
            "admit": self.admit,
            "reject": self.reject,
            "converted": self.converted,
            "unconverted": self.unconverted,
            "conversion_share": round(share, 4) if share is not None else None,
        }


def admission_token_band(new_tokens: int | None) -> str:
    """Return the conversion-harness band for *new_tokens*.

    ``None`` (a pre-change line with no priced token count) maps to
    :data:`UNKNOWN_BAND_LABEL`, matching the harness's own ``band_for``.
    """
    if new_tokens is None:
        return UNKNOWN_BAND_LABEL
    for label, lower, upper in ADMISSION_TOKEN_BANDS:
        if new_tokens >= lower and (upper is None or new_tokens < upper):
            return label
    return UNKNOWN_BAND_LABEL


def _ordered_band_keys(keys: Iterable[str]) -> list[str]:
    """Canonical band order (harness order, ``unknown`` last)."""
    present = set(keys)
    ordered = [label for label, _, _ in ADMISSION_TOKEN_BANDS if label in present]
    if UNKNOWN_BAND_LABEL in present:
        ordered.append(UNKNOWN_BAND_LABEL)
    # Defensive: a band label outside the table can only appear if the tables
    # drift, but never drop data on the floor.
    ordered.extend(sorted(present - set(ordered)))
    return ordered


def _ordered_rate_bucket_keys(keys: Iterable[str]) -> list[str]:
    """Canonical rate-bucket order (known buckets, then extras, ``unknown``)."""
    present = set(keys)
    ordered = [bucket for bucket in RATE_BUCKET_ORDER if bucket in present]
    extras = present - set(ordered) - {UNKNOWN_RATE_BUCKET_LABEL}
    ordered.extend(sorted(extras))
    if UNKNOWN_RATE_BUCKET_LABEL in present:
        ordered.append(UNKNOWN_RATE_BUCKET_LABEL)
    return ordered


def admission_breakdown(summary: AnalysisResult) -> dict:
    """Split the guard's verdicts by ``rate_bucket`` and by new-token band.

    LP-0MVS9YKHL007UBBZ AC2: a regression to the optimistic rate bucket (or to
    ``solitary_fallback``, the uncalibrated-contended fallback) has to be
    visible in the standard report, not only by reading raw lines. The result
    is a plain dict so the markdown report and the ``--json`` summary render
    from one computation::

        {
          "by_rate_bucket": {bucket: {"admit": n, "reject": n}, ...},
          "by_token_band": {band: AdmissionBandStats.to_dict(), ...},
        }

    Buckets and bands with no verdict are **omitted**, never zero-filled: an
    absent ``contended`` bucket means the guard never priced a contended
    admission in the window, which is itself the signal. Events whose
    ``decision`` is neither ``admit`` nor ``reject`` are skipped so the splits
    always sum to the pre-existing ``local_admission_admit`` /
    ``local_admission_reject`` counters.

    An **inert admit** (``reason_inert`` set, LP-0MVZF4SU10032OZH) is skipped
    as well: the guard admitted without pricing the prompt, so it neither
    belongs in a pricing-bucket split nor in the priced-admit counter those
    splits sum to (it is reported separately as
    ``local_admission_inert_admit``).
    """
    rate_buckets: dict[str, dict[str, int]] = {}
    bands: dict[str, AdmissionBandStats] = {}
    admits_by_session: dict[str, list[LogEvent]] = {}

    for event in getattr(summary, "local_admission_events", []) or []:
        decision = getattr(event, "decision", None)
        if decision not in ("admit", "reject"):
            continue
        if getattr(event, "reason_inert", None):
            # Inert admit: nothing was priced, so it cannot inform a pricing
            # bucket or a conversion rate for a priced admission.
            continue
        bucket = getattr(event, "rate_bucket", None) or UNKNOWN_RATE_BUCKET_LABEL
        verdicts = rate_buckets.setdefault(bucket, {"admit": 0, "reject": 0})
        verdicts[decision] += 1
        band = bands.setdefault(
            admission_token_band(getattr(event, "new_tokens", None)),
            AdmissionBandStats(),
        )
        if decision == "admit":
            band.admit += 1
            if event.session:
                admits_by_session.setdefault(event.session, []).append(event)
        else:
            band.reject += 1

    # Session-level conversion join, mirroring the harness: the first *local*
    # first byte for the session converts the admit that preceded it (else the
    # earliest admit). Remote first bytes and sessions with no admit are not
    # joined — a remote serve did not convert a local admission.
    first_byte_ts: dict[str, datetime] = {}
    for event in getattr(summary, "ttft_events", []) or []:
        if not event.session or getattr(event, "ttft_source", None) != "local":
            continue
        seen = first_byte_ts.get(event.session)
        if seen is None or event.ts < seen:
            first_byte_ts[event.session] = event.ts

    for session, admits in admits_by_session.items():
        admits.sort(key=lambda e: e.ts)
        first_ts = first_byte_ts.get(session)
        if first_ts is None:
            band = bands[admission_token_band(admits[0].new_tokens)]
            band.unconverted += 1
            continue
        preceding = [event for event in admits if event.ts <= first_ts] or admits
        band = bands[admission_token_band(preceding[-1].new_tokens)]
        band.converted += 1

    return {
        "by_rate_bucket": {
            bucket: rate_buckets[bucket]
            for bucket in _ordered_rate_bucket_keys(rate_buckets)
        },
        "by_token_band": {
            label: bands[label].to_dict() for label in _ordered_band_keys(bands)
        },
    }


def _near_restart(ts: datetime, restart_signals: Iterable[datetime]) -> bool:
    """Return True when *ts* is within the restart-correlation window of a
    restart or mode-switch marker."""
    for marker_ts in restart_signals:
        delta = abs((ts - marker_ts).total_seconds())
        if delta <= RESTART_CORRELATION_WINDOW_SECONDS:
            return True
    return False


def classify_root_cause(
    ev: LogEvent, restart_signals: Iterable[datetime]
) -> str | None:
    """Classify a parsed stream error into a deterministic root cause.

    Rules (validated against the 2026-09-25 → 2026-09-26 window):

    - ``upstream_stall_after_content`` — the enriched ``error_type`` is
      ``stall_after_content`` (the upstream stalled *after* content was
      delivered, so the proxy cannot re-route).
    - ``mode_switch_restart`` — a ``local`` stream error correlated with a
      restart / mode-switch marker within
      :data:`RESTART_CORRELATION_WINDOW_SECONDS` (the restart killed the
      in-flight llama-server stream).
    - ``remote_chain_exhaustion`` — any other remote-provider stream error.
    - ``other`` — anything else (including a local error with no restart
      marker); never fabricates a cause from missing evidence.

    Returns ``None`` for non-stream error kinds so the CSV/JSON only carry a
    root cause where it is meaningful.
    """
    if ev.kind not in STREAM_ERROR_KINDS:
        return None
    if ev.error_type == ERROR_TYPE_STALL_AFTER_CONTENT:
        return ROOT_CAUSE_STALL
    if ev.provider == LOCAL_PROVIDER and _near_restart(ev.ts, restart_signals):
        return ROOT_CAUSE_RESTART
    if ev.provider and ev.provider != LOCAL_PROVIDER:
        return ROOT_CAUSE_REMOTE
    return ROOT_CAUSE_OTHER


def _bucket_key(bucket: str | None) -> str:
    return "cheap" if bucket == "cheap" else "fast"


_EMPTY = object()


@dataclass
class SessionStats:
    """Aggregated statistics for one session."""

    session_id: str
    start: datetime
    end: datetime
    duration_seconds: float
    messages: int
    local_requests: int
    remote_requests: int
    start_context_size: int | None
    avg_context_size: float | None
    max_context_size: int | None
    avg_response_size: float | None
    max_response_size: int | None
    initial_provider: str
    initial_model: str
    remote_provider: str | None
    remote_model: str | None
    remote_move_time: datetime | None
    fallback_reason: str | None
    bucket: str | None
    slots: int | None
    dispatch_denied: int
    routing_skips: int
    # Provenance of ``fallback_reason`` (LP-0MVMBMSWR0036RES AC5): one of the
    # ``FALLBACK_ATTRIBUTION_*`` states, so a consumer can tell own evidence
    # from the legacy nearest-line heuristic and from a session with none.
    fallback_attribution: str | None = None
    # Per-period context window of the profile active for this session (from
    # the mode profile's slot_schedule ctx_size, or its global
    # local_model_ctx_size when the entry did not pin one); None when not
    # derivable.
    ctx_size: int | None = None
    # Decode speed derived from local streams: total local completion tokens /
    # local active span (first→last local stream event). None when not derivable.
    decode_tok_s: float | None = None
    # Token totals from this session's Stream finished events.
    input_tokens: int = 0
    output_tokens: int = 0
    # Token totals per SERVING ``(provider, model)`` — the provider/model on
    # each ``Stream finished`` line itself rather than the session's initial
    # provider (LP-0MVMHNVKT003PRIK AC4). A session that started local and fell
    # back to a remote provider therefore attributes each stream's tokens to
    # the provider that actually served it. Values are ``(input, output)``.
    tokens_by_model: dict[tuple[str, str], tuple[int, int]] = field(
        default_factory=dict
    )
    # Local turns actually answered (LP-0MVM93DE6009JGBU): a local
    # ``Stream started`` paired FIFO with a local ``Stream finished`` that is
    # not an error. ``local_turns_unanswered`` counts routed local turns left
    # over — reported, never dropped.
    local_turns_answered: int = 0
    local_turns_unanswered: int = 0
    # Context size at the session's local→remote fallback, with its
    # provenance (one of the ``CONTEXT_AT_FALLBACK_*`` states, or ``None``
    # when the logs carry no token evidence — rendered ``n/a``).
    context_at_fallback: int | None = None
    context_at_fallback_source: str | None = None
    # New (uncached) prompt tokens on the session's FINAL turn, with its
    # provenance (one of the ``FINAL_TURN_NEW_TOKENS_*`` states, or ``None``
    # when that turn's admission/routing line carries no token evidence).
    # Additive (LP-0MVZ6EAZR001DX5E): consumers that do not read it are
    # unaffected, and a missing figure is ``None`` — never ``0``.
    final_turn_new_tokens: int | None = None
    final_turn_new_tokens_source: str | None = None
    # Per-session measured-usage coverage (LP-0MVMBM6N400541EH AC3): terminal
    # ``Stream finished`` lines that carried counted ``tokens=`` vs. those that
    # reported no usage at all — ``tokens=missing`` on new logs, an absent
    # ``tokens=`` field on logs predating the marker. A session with
    # ``streams_without_usage`` > 0 has *unknown* context/size figures (blank in
    # the CSV, absent from the context averages) rather than zero ones, and the
    # report names this count instead of leaving the figures unexplained.
    streams_with_usage: int = 0
    streams_without_usage: int = 0
    # Provider of the session's chronologically last stream event (started,
    # finished or buffered reply): the last turn's serving side, so locality
    # of a session's start and end can be compared (LP-0MYBOODZ2001DZPK).
    final_provider: str = ""

    @property
    def fell_back(self) -> bool:
        return self.remote_move_time is not None

    @property
    def local_turn_pct(self) -> float | None:
        """Share of this session's turns answered by local (percent).

        ``local / (local + remote) * 100`` over the session's routed turns, so
        a session that never used remote reads 100.0. ``None`` only when the
        session has no turns at all.
        """
        total = self.local_requests + self.remote_requests
        if total <= 0:
            return None
        return round(self.local_requests / total * 100.0, 1)


@dataclass(frozen=True)
class StatusPollSignals:
    """Status-poll aggregation behind the nightly ``slots_stale`` rate.

    LP-0MVU8O4EL005IYP9 AC1.3. Status polls are aggregated with the reference
    tool's **half-open** ``[window_start, window_end)`` semantics (every other
    section of this module keeps its historical closed interval), because the
    published figure has to reproduce
    ``scripts/capacity_signal_verification.py`` exactly. ``denominator`` counts
    only polls that carry the ``slots_stale`` field: a schema-1 poll has no
    freshness field and is excluded from the rate rather than counted as
    fresh (the derivation itself lives in
    ``scripts/lib/capacity_signals.py``).

    LP-0MVU8O9OC005YQU1 AC2.3 adds the ``capacity_hint`` distribution
    (``hints``: counts and shares per token, unexpected tokens preserved) and
    the ``saturated``-without-live-work tally with both shares. ``hints`` is
    computed by the shared derivation from the parser's typed live-work fields,
    so the nightly figures and ``scripts/capacity_signal_verification.py``
    cannot drift. ``first_poll_ts`` / ``last_poll_ts`` bound the observed poll
    span, which is the coverage proxy the report labels a truncated window
    with (AC2.7).
    """

    status_polls: int = 0
    slots_stale: int = 0
    slots_stale_denominator: int = 0
    slots_stale_rate: float = 0.0
    # ``capacity_hint`` distribution and saturated-without-live-work tally
    # (LP-0MVU8O9OC005YQU1 AC2.3), computed by the shared derivation so the
    # nightly figures and the reference tool cannot diverge.
    hints: capacity_signals.HintSummary = field(
        default_factory=capacity_signals.HintSummary
    )
    # Span of the in-window polls (``None`` when there are none): the honest
    # coverage proxy the section reports, because this analyzer has no
    # file-level coverage model (AC2.7).
    first_poll_ts: datetime | None = None
    last_poll_ts: datetime | None = None


@dataclass
class AnalysisResult:
    window_start: datetime
    window_end: datetime
    sessions: dict[str, SessionStats]
    fallback_events: list[LogEvent]
    routing_skip_events: list[LogEvent]
    dispatch_denied_count: int
    unattributed_events: int
    lines_skipped: int
    total_lines: int
    dispatch_denied_events: list[LogEvent] = field(default_factory=list)
    # Contention-queue events (LP-0MSORQVK50012Q4D F4 AC3): queued requests
    # dispatched local after a slot freed, and queued requests that fell back
    # to a remote provider after the wait/depth caps were exceeded.
    contention_dispatch_events: list[LogEvent] = field(default_factory=list)
    contention_fallback_events: list[LogEvent] = field(default_factory=list)
    # Prefill-ETA admission-guard decisions (LP-0MVGDUV5E005UWBQ): one event per
    # decision taken at the contention-queue point, with ``decision`` = the
    # guard verdict (``admit`` / ``reject``), ``enforced`` = whether it was
    # applied (``false`` in ``observe`` mode), and the projected prefill ETA /
    # wait budget in seconds.
    local_admission_events: list[LogEvent] = field(default_factory=list)
    # Pre-dispatch reserve-endpoint refusals (LP-0MXHMXRI0009E2QK AC4): one
    # event per ``local_admission_reserve admit=false`` line, carrying the
    # refusal ``reason`` and ``pricing_basis`` so the report's refusal figures
    # attribute reserve refusals instead of only the guard's denials.
    local_admission_reserve_refusals: list[LogEvent] = field(default_factory=list)
    # Local routing-gate decisions (LP-0MXUB6XBL009R0HK): one event per
    # ``routing_check`` line in window, carrying the gate's warm evidence
    # (``cache_state`` / ``new_tokens``) for the warm→remote fallback metric.
    # Kept out of every pre-existing counter, so those fields stay unchanged.
    routing_check_events: list[LogEvent] = field(default_factory=list)
    # Status-poll payload events (LP-0MVGR2OXT0096OGK M3): one event per
    # ``status_request`` line inside the window, carrying the calibrated
    # ``prefill_eta_seconds`` prediction and the published ``capacity_hint``.
    status_request_events: list[LogEvent] = field(default_factory=list)
    # Status-poll capacity signals (LP-0MVU8O4EL005IYP9): the half-open
    # stale-rate aggregation the nightly report publishes next to its target.
    capacity_signals: StatusPollSignals = field(default_factory=StatusPollSignals)
    # Denial → guard attribution (LP-0MVGR2OXT0096OGK M1): each
    # ``dispatch_denied`` joined to its decision-block guard reject, with the
    # derived pool-state verdict. The join is lossless (unmatched denials are
    # simply absent — the report counts them as ``unattributed``).
    denial_attributions: list[DenialAttribution] = field(default_factory=list)
    # Idle-aware local admission (LP-0MVGD9Z8Z0055Y5J): one event per economic
    # cold-cache bypass that was overridden because the GPU had been idle for
    # at least ``threshold_seconds`` (``idle_seconds`` = measured idle age).
    idle_admit_events: list[LogEvent] = field(default_factory=list)
    # Residency-aware admission decisions (LP-0MVN1IQTF0037WTG AC5): one event
    # per decision with the *measured* reusable prefix (``n_past_actual``), the
    # request estimate, the resulting ``reuse_ratio``, the slot owner at
    # decision time and whether the ratio came from the live measurement, from
    # slot ownership, or was unavailable.
    residency_events: list[LogEvent] = field(default_factory=list)
    # Slot-ownership pool exhaustion (LP-0MXHNBSR0001E88G AC4): one event per
    # pool-state change (onset, or a change of holders) on a local backend
    # whose pool is fully bound. Counted by the report so starvation is
    # attributable per window instead of inferred from a raw log scan.
    pool_exhausted_events: list[LogEvent] = field(default_factory=list)
    # Post-acceptance eviction events (LP-0MVN1IQTF0037WTG AC6): a resident
    # session's lease/slot was reclaimed, with the closed ``reason`` vocabulary
    # and whether its KV snapshot was persisted for the returning client.
    eviction_events: list[LogEvent] = field(default_factory=list)
    #: Accepted local dispatches evicted before their first byte
    #: (``local_eviction_after_acceptance``). A defect signal, not churn:
    #: LP-0MVN4LCQJ0034S5S / parent AC7(a).
    eviction_after_acceptance_events: list[LogEvent] = field(default_factory=list)
    #: Prefill-deadline overruns (``prefill_deadline_exceeded``,
    #: LP-0MVOAQDB4002D56G): a local prefill was cancelled at the deadline
    #: after admission. AC4's deadline-rate check counts these, split into
    #: user and agent-audit traffic by session id.
    prefill_deadline_events: list[LogEvent] = field(default_factory=list)
    #: Provider-chain exhaustion (``All providers exhausted``): the
    #: client-visible failure AC4 compares against the pre-change window.
    provider_exhausted_events: list[LogEvent] = field(default_factory=list)
    #: Chain-end outcomes (LP-0MW0KZR7A003UFQK): the two mutually exclusive
    #: shapes a fallback chain reports when it cannot serve. ``chain_hold`` is
    #: ``Chain exhausted ... holding <N>s`` (real hold latency);
    #: ``chain_planned_unavailable`` is the fail-fast refusal, which costs no
    #: hold and must never be counted as one. Kept as separate lists so a
    #: report can total both without inferring either from the other's
    #: absence.
    chain_hold_events: list[LogEvent] = field(default_factory=list)
    chain_planned_unavailable_events: list[LogEvent] = field(default_factory=list)
    # Parsed error events (stream errors, slot_save failures, backend_retry
    # timeouts, upstream HTTP errors) inside the window.
    error_events: list[LogEvent] = field(default_factory=list)
    # Compaction events (LP-0MTHCTLAF00147IT): compaction_event, backstop, and
    # churn events observed inside the window.
    compaction_events: list[LogEvent] = field(default_factory=list)
    # llama-server decode/prompt-eval speed stats (set by reporting.run_analysis).
    speed: object | None = None
    # Local-model utilization (busy time etc.); None when no local traffic.
    busy: BusyStats | None = None
    # GPU busy-time measured from power consumption via Prometheus (set by
    # reporting.run_analysis). None when the query fails (best-effort) or
    # when no local traffic exists (the log-based busy is the primary signal).
    gpu_busy: object | None = None  # gpu_busy.GpuBusyResult | None
    # Per-hour activity counters for the report's ``## Summary by hour``
    # table (LP-0MTYAZFGN003BYQS): absolute top-of-hour datetime -> Counter
    # over ``requests_started`` / ``local_attempts`` / ``local_served`` /
    # ``fallbacks`` / ``local_skip``. Counted by each event's own timestamp
    # rather than by session start hour, so a long-running session
    # contributes to every hour it touches. Includes in-window stream events
    # that carry no session UUID.
    hourly_activity: dict[datetime, Counter] = field(default_factory=dict)
    # TTFT (Time to First Token) events parsed from log lines
    # (LP-0MTSSM5SO003PKU0).
    ttft_events: list[LogEvent] = field(default_factory=list)
    # Hold-cycle routing-skip re-emissions (LP-0MUIEO6IP0030CT3):
    # ``routing_skip`` events with ``chain_hold_cycle > 0`` are re-emissions
    # of a single held request restarted across chain-hold cycles
    # (LP-0MU5AIAAY003KVM0), NOT genuine new client demand. They are kept out
    # of every demand/local-skip aggregate (hourly ``local_skip``,
    # ``routing_skip_events``, per-session ``routing_skips``,
    # ``routing_skip_reason_counts``) and surfaced here separately so a stuck
    # hold is distinguishable from a client retry storm.
    hold_cycle_routing_skip_events: list[LogEvent] = field(default_factory=list)
    # Provider context-ceiling skips (LP-0MVMBM1Y3001TPRT): one event per
    # provider whose ``max_context_tokens`` ceiling the estimated prompt
    # exceeded. These are per-request size mismatches recorded by the proxy
    # *before* a remote attempt, so they explain fallback chains that no
    # session-less ``Fallback triggered`` line can attribute.
    provider_context_skip_events: list[LogEvent] = field(default_factory=list)
    # Restart events (``restart`` kind, LP-0MUQO82LJ008F1FS) observed inside
    # the window, carrying the attribution markers (source/actor/reason,
    # LP-0MVC0S6U5003SEDJ) parsed from the log lines so the report can render
    # restart causes deterministically instead of heuristically
    # (LP-0MVC144KS001PDR4). Includes spawn/complete markers and the
    # start-proxy.sh --restart startup attribution line. Restart events
    # already contribute their timestamp to ``restart_signals`` for
    # root-cause correlation (unchanged).
    restart_events: list[LogEvent] = field(default_factory=list)
    # Measured-usage coverage (LP-0MVMHNVKT003PRIK AC4): how many terminal
    # ``Stream finished`` lines were seen in the window at all, and how many of
    # them carried no ``tokens=`` payload (so their context/size figures are
    # unknown rather than zero). ``streams_without_usage_by_provider`` splits
    # the latter by provider, which is what makes "local streams now report
    # usage" auditable.
    streams_finished: int = 0
    streams_without_usage: int = 0
    streams_without_usage_by_provider: Counter = field(default_factory=Counter)
    #: Per-request local prompt sizes inside the window
    #: (LP-0MW1BU9R5006C23N): ``(session_id, prompt_tokens)`` for every local
    #: ``Stream finished`` line that carried counted ``tokens=``. Retained so
    #: the context-size-pressure metric input can measure the share of local
    #: requests at or above the effective per-slot context instead of only a
    #: per-session maximum. Lines without usage (``tokens=missing``) carry no
    #: prompt figure and are therefore absent — never recorded as ``0``.
    local_prompt_samples: list[tuple[str | None, int]] = field(default_factory=list)
    #: Raw log lines the residency-residual classifier joins on
    #: (LP-0MXBECOW0007Q1PJ): collected in one streaming pass so the report
    #: reuses ``attribute_residency_residuals`` over the same evidence instead
    #: of re-reading the log directory. Never counted as parsed events.
    residency_attribution_lines: list[str] = field(default_factory=list)

    @property
    def restart_events_sorted(self) -> list[LogEvent]:
        """Restart events sorted by timestamp (report rendering order)."""
        return sorted(self.restart_events, key=lambda e: e.ts)

    @property
    def hold_cycle_reemission_count(self) -> int:
        """Number of hold-cycle routing-skip re-emissions
        (``chain_hold_cycle > 0``) in the window."""
        return len(self.hold_cycle_routing_skip_events)

    @property
    def total_requests(self) -> int:
        return sum(s.messages for s in self.sessions.values())

    @property
    def local_requests(self) -> int:
        return sum(s.local_requests for s in self.sessions.values())

    @property
    def remote_requests(self) -> int:
        return sum(s.remote_requests for s in self.sessions.values())

    @property
    def fallback_reason_counts(self) -> Counter:
        return Counter(e.reason for e in self.fallback_events if e.reason)

    @property
    def fallback_attribution_counts(self) -> Counter:
        """Session count per fallback-attribution state (LP-0MVMBMSWR0036RES)."""
        return Counter(
            s.fallback_attribution
            for s in self.sessions.values()
            if s.fallback_attribution
        )

    @property
    def routing_skip_reason_counts(self) -> Counter:
        return Counter(e.reason for e in self.routing_skip_events if e.reason)

    @property
    def provider_context_skip_provider_counts(self) -> Counter:
        """Provider context-ceiling skips grouped by provider (LP-0MVMBM1Y3001TPRT)."""
        return Counter(
            e.provider or "(unknown)" for e in self.provider_context_skip_events
        )

    @property
    def provider_context_skip_limit_counts(self) -> Counter:
        """Provider context-ceiling skips grouped by the ``limit`` they hit.

        An event whose line carried no ``limit`` (older rotated logs, AC8) is
        keyed as ``None`` so the caller can report it as unattributed rather
        than silently dropping it.
        """
        return Counter(e.limit for e in self.provider_context_skip_events)

    @property
    def error_counts(self) -> Counter:
        """Error events grouped by error type (event kind)."""
        return Counter(e.kind for e in self.error_events)

    @property
    def error_provider_model_counts(self) -> Counter:
        """Error events grouped by (error type, provider, model)."""
        return Counter((e.kind, e.provider, e.model) for e in self.error_events)

    @property
    def root_cause_counts(self) -> dict[str, dict[str, int]]:
        """Stream-error root-cause counts keyed by error kind then root cause
        (LP-0MUQO82LJ008F1FS).

        Only error events carrying a root cause (``stream_finish_error`` /
        ``stream_error``) are included, so the breakdown is self-describing
        and remains data-driven.
        """
        out: dict[str, Counter] = {}
        for e in self.error_events:
            if e.root_cause:
                out.setdefault(e.kind, Counter())[e.root_cause] += 1
        return {kind: dict(counts) for kind, counts in out.items()}

    @property
    def upstream_error_by_status(self) -> dict[int, int]:
        """Upstream HTTP error events grouped by HTTP status code."""
        counts: dict[int, int] = {}
        for e in self.error_events:
            if e.kind == "upstream_http_error" and e.status is not None:
                counts[e.status] = counts.get(e.status, 0) + 1
        return counts

    @property
    def upstream_error_by_status_provider(self) -> dict[int, dict[str, int]]:
        """Upstream HTTP error events grouped by (status, provider)."""
        result: dict[int, dict[str, int]] = {}
        for e in self.error_events:
            if e.kind == "upstream_http_error" and e.status is not None:
                provider = e.provider or "(unknown)"
                if e.status not in result:
                    result[e.status] = {}
                result[e.status][provider] = result[e.status].get(provider, 0) + 1
        return result

    @property
    def total_tokens(self) -> tuple[int, int, int]:
        """Total tokens across all sessions: (input, output, total).

        *input* = sum of prompt tokens, *output* = sum of completion tokens,
        *total* = input + output (source-of-truth from ``tokens=prompt/completion/total``
        on ``Stream finished`` lines).
        """
        inp = sum(s.input_tokens for s in self.sessions.values())
        out = sum(s.output_tokens for s in self.sessions.values())
        return inp, out, inp + out

    @property
    def token_buckets(self) -> dict[str, tuple[int, int, int]]:
        """Token totals split by fast/cheap bucket: ``{label: (input, output, total)}``."""
        buckets: dict[str, list[tuple[int, int]]] = {}
        for s in self.sessions.values():
            if s.bucket is None:
                continue
            key = _bucket_key(s.bucket)
            buckets.setdefault(key, []).append((s.input_tokens, s.output_tokens))
        result: dict[str, tuple[int, int, int]] = {}
        for key, pairs in buckets.items():
            inp = sum(p[0] for p in pairs)
            out = sum(p[1] for p in pairs)
            result[key] = (inp, out, inp + out)
        return result

    @property
    def local_tokens(self) -> tuple[int, int] | None:
        """Local provider token totals as ``(input, output)``, or ``None``.

        Only streams whose serving provider is ``local`` count. Returns
        ``None`` when the window carries no local token evidence at all, so an
        unmeasured window never reports a measured ``0``.
        """
        local_entries = [
            pair
            for (provider, _model), pair in self.token_by_model.items()
            if provider == LOCAL_PROVIDER
        ]
        if not local_entries:
            return None
        return (
            sum(pair[0] for pair in local_entries),
            sum(pair[1] for pair in local_entries),
        )

    @property
    def token_by_model(self) -> dict[tuple[str, str], tuple[int, int, int]]:
        """Token totals grouped by the SERVING ``(provider, model)``.

        Grouped by the ``provider``/``model`` stamped on each ``Stream
        finished`` line, not by the session's initial provider
        (LP-0MVMHNVKT003PRIK AC4): a session that started local and fell back
        to a remote provider splits its tokens between the two instead of
        attributing every token to the initial provider. Sorted by total
        descending.
        """
        totals: dict[tuple[str, str], list[int]] = {}
        for s in self.sessions.values():
            for key, (inp, out) in s.tokens_by_model.items():
                pair = totals.setdefault(key, [0, 0])
                pair[0] += inp
                pair[1] += out
        result: dict[tuple[str, str], tuple[int, int, int]] = {}
        for key, (inp, out) in totals.items():
            result[key] = (inp, out, inp + out)
        return dict(sorted(result.items(), key=lambda kv: kv[1][2], reverse=True))


def _interpolated_percentile(sorted_values: list[float], p: float) -> float | None:
    """Unrounded linear-interpolation percentile over sorted values.

    ``None`` for an empty sample set. Callers round to the precision their
    figure needs — percent figures round to one decimal (:func:`_percentile`),
    while a 0–1 ratio rounds finer, since ``cached_ratio`` is logged to two
    decimals and rounding it to one would discard real signal.
    """
    n = len(sorted_values)
    if n == 0:
        return None
    if n == 1:
        return sorted_values[0]
    pos = p / 100.0 * (n - 1)
    lo = int(pos)
    frac = pos - lo
    hi = min(lo + 1, n - 1)
    return sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac


def _percentile(sorted_values: list[float], p: float) -> float | None:
    """Linear-interpolation percentile (numpy default) over sorted values.

    Matches the percentile convention used by the rest of the skill
    (``reporting._percentile`` / ``llama_log_parser._percentile``); returns
    ``None`` for an empty sample set and rounds to one decimal place.
    """
    value = _interpolated_percentile(sorted_values, p)
    return round(value, 1) if value is not None else None


@dataclass(frozen=True)
class PrefillSample:
    """One local stream's prefill measurement.

    ``seconds`` is ``None`` for an unknown prefill — a stream that produced no
    first-byte line (aborted request, log gap), so ``first_byte_ts`` is then
    ``None`` as well. ``session`` keeps the pairing attributable per stream.
    """

    session: str | None
    first_byte_ts: datetime | None
    seconds: float | None

    @property
    def known(self) -> bool:
        """Whether this stream's prefill duration is observable."""
        return self.seconds is not None


@dataclass(frozen=True)
class DecodeSample:
    """One local stream's decode (first byte → finish) measurement.

    ``seconds`` is ``None`` for an unknown decode — a stream with no logged
    ``Stream finished`` line (aborted or still running), so its decode time is
    unknown rather than zero. ``session`` keeps the pairing attributable per
    stream.
    """

    session: str | None
    seconds: float | None

    @property
    def known(self) -> bool:
        """Whether this stream's decode duration is observable."""
        return self.seconds is not None


@dataclass(frozen=True)
class SlotSecondsStats:
    """Shared slot-seconds statistics for one local phase.

    Every figure here is **slot-time, not wall-clock**: ``total_seconds`` is
    the sum of the per-stream phase durations (the total phase *work*), so two
    concurrent 10 s prefills contribute 20 slot-seconds while occupying only
    10 s of wall clock. Phase totals are therefore deliberately distinct from
    the wall-clock unions on :class:`BusyStats` and must not be compared
    against them.

    ``streams`` holds one sample per local stream (in stream order). Streams
    whose phase duration cannot be observed are **unknown**: excluded from
    ``samples`` and the percentiles, but retained in
    ``streams``/``stream_count`` so the unknown time is visible rather than
    silently dropped.
    """

    streams: tuple[PrefillSample | DecodeSample, ...] = ()
    unit: str = SLOT_SECONDS_UNIT

    @property
    def samples(self) -> tuple[float, ...]:
        """Known per-stream phase durations in seconds (percentile input)."""
        return tuple(s.seconds for s in self.streams if s.seconds is not None)

    @property
    def count(self) -> int:
        """Number of streams with an observable phase duration."""
        return len(self.samples)

    @property
    def unknown_count(self) -> int:
        """Number of streams whose phase duration could not be observed."""
        return sum(1 for stream in self.streams if not stream.known)

    @property
    def stream_count(self) -> int:
        """All local streams considered: known + unknown phase duration."""
        return len(self.streams)

    @property
    def has_samples(self) -> bool:
        """Whether any stream had an observable phase duration."""
        return self.count > 0

    @property
    def total_seconds(self) -> float:
        """Window total in slot-seconds (sum of the per-stream durations).

        This is total phase *work*, not the wall-clock union of the phase
        intervals (see the class docstring).
        """
        return round(sum(self.samples), 1)

    @property
    def p10(self) -> float | None:
        return _percentile(sorted(self.samples), 10)

    @property
    def p50(self) -> float | None:
        return _percentile(sorted(self.samples), 50)

    @property
    def p90(self) -> float | None:
        return _percentile(sorted(self.samples), 90)

    @property
    def max_seconds(self) -> float | None:
        return round(max(self.samples), 1) if self.samples else None


@dataclass(frozen=True)
class PrefillStats(SlotSecondsStats):
    """Per-stream local prefill (dispatch → first byte) statistics.

    See :class:`SlotSecondsStats` for the shared slot-seconds semantics. A
    stream whose first-byte line is missing is **unknown prefill**.
    """

    streams: tuple[PrefillSample, ...] = ()


@dataclass(frozen=True)
class DecodeStats(SlotSecondsStats):
    """Per-stream local decode (first byte → finish) statistics.

    See :class:`SlotSecondsStats` for the shared slot-seconds semantics. A
    stream with no logged ``Stream finished`` line is **unknown decode**.
    """

    streams: tuple[DecodeSample, ...] = ()


@dataclass
class BusyStats:
    """Local-model utilization over the analysis window.

    "Busy" means at least one local slot is occupied **from dispatch to
    finish** (prefill + decode, LP-0MVJN9H2I00116FP): streams are paired per
    session (FIFO across the full event stream, not just the window), each
    pair's interval starts at its back-calculated dispatch time
    (``ttft.ts - ttft_ms/1000``, falling back to ``Stream started`` when the
    stream has no first-byte line) and ends at ``Stream finished``; each pair
    is clipped to ``[window_start, window_end]`` and the clipped intervals are
    merged so overlapping streams do not double-count.

    ``total_compute_seconds`` is the sum of all clipped stream durations
    (slot-seconds, i.e. the integral of concurrency) on those dispatch →
    finish intervals; ``busy_seconds`` is their union. ``avg_concurrency`` =
    total / busy. The decode-only union (``Stream started`` → ``Stream
    finished``) is retained in :attr:`decode_busy_seconds` — the lower bound
    of the busy figure, whose labelled upper bound is :attr:`busy_seconds`
    (see :data:`BUSY_UPPER_BOUND_LABEL` / :data:`BUSY_LOWER_BOUND_LABEL`).
    """

    window_seconds: float
    busy_seconds: float
    total_compute_seconds: float
    streams: int
    peak_concurrency: int
    avg_concurrency: float
    avg_stream_duration: float
    unfinished_streams: int
    # Streams that started more than ``BUSY_WINDOW_MARGIN`` before the window
    # start and have no logged finish: stale pre-window leftovers from earlier
    # windows, tracked separately from in-window aborts (LP-0MSVRRO3L0056N6C).
    pre_window_unfinished: int
    # Busy seconds attributed to fast/cheap periods (from the slot schedule)
    # and to each absolute wall-clock hour of the window (top-of-hour
    # datetime -> seconds, LP-0MTYAZFGN003BYQS). Absolute-hour keying (not
    # hour-of-day) keeps rolling-window buckets distinct: a 24h window that
    # straddles an hour yields two edge partial buckets with different
    # absolute-hour keys, so no busy duration is double-counted and no row
    # can exceed 100%.
    fast_busy_seconds: float
    cheap_busy_seconds: float
    fast_window_seconds: float
    cheap_window_seconds: float
    hourly_busy: list[tuple[datetime, float]]
    # Per-stream local prefill (dispatch → first byte) statistics
    # (LP-0MVJN45LF009CO2V). Populated when the caller supplies the local
    # TTFT events; ``None`` when they were not supplied at all, so a caller
    # that never asked for prefill is distinguishable from one that found no
    # first-byte lines (an empty :class:`PrefillStats`).
    prefill_stats: PrefillStats | None = None
    # Per-stream local decode (first byte → finish) statistics
    # (LP-0MVJNDOUU0059MMO). Populated alongside ``prefill_stats`` so the
    # report can split phase slot time; unlike prefill it needs no TTFT
    # events, so it is present whenever there is local traffic.
    decode_stats: DecodeStats | None = None
    # Decode-only busy union (``Stream started`` → ``Stream finished``),
    # clipped to the window — the lower bound of the busy figure
    # (LP-0MVJN9H2I00116FP). It is what the report called "busy" before the
    # dispatch → finish redefinition and stays visible for comparability.
    decode_busy_seconds: float = 0.0
    # The same decode-only union split across fast/cheap periods.
    decode_fast_busy_seconds: float = 0.0
    decode_cheap_busy_seconds: float = 0.0
    # Number of paired streams, **inside this window**, whose busy interval
    # was extended backwards to a measured dispatch time; the rest contribute
    # their decode interval only (unknown prefill), which keeps the upper bound
    # honest. Only pairs whose clipped interval is actually counted are
    # included, so this can never exceed :attr:`streams` — the event stream
    # handed to :func:`compute_busy_stats` is margin-widened and also carries
    # pairs from earlier windows (LP-0MVKN85WO007O00H).
    prefill_extended_streams: int = 0

    @property
    def busy_definition(self) -> str:
        """Marker for the busy definition (``dispatch_to_finish``)."""
        return BUSY_DEFINITION

    @property
    def busy_upper_bound_seconds(self) -> float:
        """Upper bound of the busy figure: the dispatch → finish union."""
        return self.busy_seconds

    @property
    def busy_lower_bound_seconds(self) -> float:
        """Lower bound of the busy figure: the decode-only union."""
        return self.decode_busy_seconds

    @property
    def prefill_busy_seconds(self) -> float:
        """Wall-clock prefill occupancy: upper bound − lower bound.

        This is the extra union time contributed by the measured prefills
        (slot-time already spent before the first byte). It is a wall-clock
        union, not the per-stream slot-seconds sum in
        :class:`PrefillStats.total_seconds`.
        """
        return round(max(0.0, self.busy_seconds - self.decode_busy_seconds), 1)

    @property
    def busy_pct(self) -> float:
        return (self.busy_seconds / self.window_seconds * 100.0) if self.window_seconds else 0.0

    @property
    def idle_seconds(self) -> float:
        return max(0.0, self.window_seconds - self.busy_seconds)

    @property
    def idle_pct(self) -> float:
        return (self.idle_seconds / self.window_seconds * 100.0) if self.window_seconds else 0.0


class _SessionBuilder:
    """Accumulates raw event data for one session while streaming."""

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.started: list[LogEvent] = []
        self.finished: list[LogEvent] = []
        # Buffered replies logged with ``stream=false`` (LP-0MVMHNVKT003PRIK):
        # measured usage with no ``Stream started`` to pair, so they contribute
        # tokens but never a busy/stream pairing.
        self.non_stream_finished: list[LogEvent] = []
        # Per-serving-(provider, model) ``[input, output]`` token totals.
        self.tokens_by_model: dict[tuple[str, str], list[int]] = {}
        self.last_seen: datetime | None = None
        self.dispatch_denied = 0
        self.routing_skips: list[LogEvent] = []
        # Local-only stream tracking (decode-speed fallback derivation).
        self.local_first: datetime | None = None
        self.local_last: datetime | None = None
        self.local_completion = 0
        # Measured-usage coverage (LP-0MVMBM6N400541EH AC3): terminal lines with
        # counted ``tokens=`` vs. terminal lines that reported no usage.
        self.streams_with_usage = 0
        self.streams_without_usage = 0

    def add(self, ev: LogEvent) -> None:
        self.last_seen = ev.ts
        if ev.kind == "stream_started":
            self.started.append(ev)
        elif ev.kind == "stream_finished":
            if getattr(ev, "streamed", None) is False:
                self.non_stream_finished.append(ev)
            else:
                self.finished.append(ev)
        elif ev.kind == "routing_skip":
            self.routing_skips.append(ev)
        elif ev.kind == "dispatch_denied":
            self.dispatch_denied += 1
        if ev.kind == "stream_finished":
            self._add_tokens_by_model(ev)
            # Same rule as the window-level coverage counters: a terminal line
            # with neither prompt nor completion counts reported no usage.
            if ev.prompt is None and ev.completion is None:
                self.streams_without_usage += 1
            else:
                self.streams_with_usage += 1
        if ev.provider == LOCAL_PROVIDER and ev.kind in ("stream_started", "stream_finished"):
            if self.local_first is None or ev.ts < self.local_first:
                self.local_first = ev.ts
            if self.local_last is None or ev.ts > self.local_last:
                self.local_last = ev.ts
            if (
                ev.kind == "stream_finished"
                and getattr(ev, "streamed", None) is not False
                and ev.completion is not None
            ):
                self.local_completion += ev.completion

    def _add_tokens_by_model(self, ev: LogEvent) -> None:
        """Accumulate *ev*'s measured tokens under its serving provider/model.

        The provider/model come from the terminal line itself, so tokens are
        attributed to whoever actually served the stream rather than to the
        session's initial provider (LP-0MVMHNVKT003PRIK AC4).
        """
        if ev.prompt is None and ev.completion is None:
            return
        key = (ev.provider or UNKNOWN_LABEL, ev.model or UNKNOWN_LABEL)
        pair = self.tokens_by_model.setdefault(key, [0, 0])
        pair[0] += int(ev.prompt or 0)
        pair[1] += int(ev.completion or 0)


def _mean(values: list) -> float | None:
    return round(sum(values) / len(values), 1) if values else None


def _first_remote(events: Iterable[LogEvent]) -> LogEvent | None:
    for ev in events:
        if ev.provider and ev.provider != LOCAL_PROVIDER:
            return ev
    return None


def _count_local_turns(
    builder: _SessionBuilder,
) -> tuple[int, int]:
    """Return ``(answered, unanswered)`` local turns for one session.

    A turn is *routed to local* by its local ``Stream started`` line and
    *answered* when a local, non-error ``Stream finished`` is logged for it
    (paired FIFO, the convention ``compute_busy_stats`` and
    ``pair_ttft_to_streams`` use). A routed local turn with no non-error
    finish — an errored stream, an aborted request, a log gap — is counted as
    **unanswered** rather than dropped, so the coverage table cannot silently
    over-state local service (LP-0MVM93DE6009JGBU).
    """
    starts = sum(1 for e in builder.started if e.provider == LOCAL_PROVIDER)
    good_finishes = sum(1 for e in builder.finished if e.provider == LOCAL_PROVIDER)
    answered = min(starts, good_finishes)
    return answered, starts - answered


def _final_turn_new_tokens(
    builder: _SessionBuilder,
    admission_guards: list[LogEvent] | None = None,
) -> tuple[int | None, str | None]:
    """Derive ``(new_tokens, source)`` for the session's FINAL turn.

    The final turn is the session's last admission/routing decision that priced
    its uncached prompt: a ``routing_skip_local`` line (local skipped for the
    turn) or a ``local_admission_guard`` line (the guard priced it and either
    admitted or refused the dispatch). Those lines are emitted per request, so
    the chronologically last one belongs to the last turn the session tried to
    serve; neither carries a per-turn record on the returned aggregate, which
    is why the figure is derived here (LP-0MVZ6EAZR001DX5E).

    Order of preference — this session's own evidence only:

    1. the line's measured ``new_tokens=`` (the priced uncached count);
    2. ``estimated_tokens= × (1 − cached_ratio=)`` when the same line carries
       both, i.e. the prompt's uncached remainder on logs predating
       ``new_tokens=``;
    3. ``(None, None)`` — the final turn carries no token evidence. An earlier
       turn's figure is never borrowed and a zero is never imputed; the
       report tallies the session as ``n/a`` instead.
    """
    candidates = list(builder.routing_skips) + list(admission_guards or [])
    if not candidates:
        return None, None
    last = max(candidates, key=lambda e: e.ts)
    measured = getattr(last, "new_tokens", None)
    if measured is not None:
        return int(measured), FINAL_TURN_NEW_TOKENS_MEASURED
    estimated = getattr(last, "estimated_tokens", None)
    ratio = getattr(last, "cached_ratio", None)
    if estimated is not None and ratio is not None and 0.0 <= ratio <= 1.0:
        return (
            int(round(estimated * (1.0 - ratio))),
            FINAL_TURN_NEW_TOKENS_ESTIMATED,
        )
    return None, None


def _context_at_fallback(
    session_id: str,
    anchor_ts: datetime,
    routing_skips: dict[str, list[LogEvent]],
    builder: _SessionBuilder,
    prompt_tokens: list[int],
) -> tuple[int | None, str | None]:
    """Derive ``(context_size, source)`` at a session's remote fallback.

    Order of preference (AC4) — this session's own evidence only, never a
    neighbour's line and never an estimate:

    1. ``estimated_tokens`` from the session's own ``routing_skip_local`` line
       at/before the fallback (the latest such line);
    2. the prompt tokens of the session's first remote ``Stream finished`` at
       or after the first remote ``Stream started``;
    3. the session's own measured context: ``prompt_tokens[0]``, i.e. the
       ``start_context_size`` of the session CSV (``max_context_size`` needs no
       separate branch — it exists only when a prompt measurement does);
    4. ``(None, None)`` — no token evidence, reported as ``n/a``.
    """
    skips = [
        e
        for e in routing_skips.get(session_id, [])
        if e.ts <= anchor_ts and e.estimated_tokens is not None
    ]
    if skips:
        return (
            max(skips, key=lambda e: e.ts).estimated_tokens,
            CONTEXT_AT_FALLBACK_ROUTING_SKIP,
        )
    remote_finishes = sorted(
        (
            e
            for e in builder.finished
            if e.provider
            and e.provider != LOCAL_PROVIDER
            and e.ts >= anchor_ts
            and e.prompt is not None
        ),
        key=lambda e: e.ts,
    )
    if remote_finishes:
        return remote_finishes[0].prompt, CONTEXT_AT_FALLBACK_REMOTE_STREAM
    if prompt_tokens:
        return prompt_tokens[0], CONTEXT_AT_FALLBACK_SESSION_CONTEXT
    return None, None


def _pick_turn_first_evidence(
    events: list[LogEvent],
    first_remote_ts: datetime,
    turn: str | None,
) -> LogEvent | None:
    """Pick this session's own evidence line, turn-first.

    Shared by **every** own-evidence tier — ``own_skip`` (``routing_skip_local``),
    ``own_provider_skip`` (``routing_skip_provider_context``) and
    ``own_fallback`` (``Fallback triggered``) — so no tier keeps a timestamp
    filter ahead of an exact ``turn=`` match
    (LP-0MW8U39FH005GWHY, LP-0MW8U39ZQ007MPQO).

    *events* must already be scoped to one session's own evidence (``e.session
    == session_id``), so the picker can only choose among lines that already
    belong to that session and the no-inheritance guarantee
    (LP-0MVMBMSWR0036RES) is untouched.

    The turn id is an exact join key (LP-0MVMBM467005BT4A), so it decides
    **before** any timestamp:

    - An exact ``turn=`` match wins regardless of when the line was logged. The
      proxy emits ``Fallback triggered`` from ``_handle_streaming_success()``,
      i.e. *after* ``_preflight_streaming_response()`` has consumed the remote
      stream — the observed order is ``[remote] POST`` -> ``Stream started`` ->
      ``Stream finished`` -> ``Fallback triggered``, all carrying the same
      ``turn=``. A timestamp-first filter drops that line.
    - Evidence without a turn id keeps the historical rule — the latest line
      at/before ``first_remote_ts`` — so rotated logs predating the ``turn=``
      field attribute exactly as before.

    A turn id is unique per client request, so an exact match cannot cross
    turns: the relaxed timestamp only widens the window to the turn's own
    lifecycle, never to an unrelated later line.
    """
    if turn:
        exact = [e for e in events if e.turn == turn]
        if exact:
            return max(exact, key=lambda e: e.ts)
    at_or_before = [e for e in events if e.ts <= first_remote_ts]
    if at_or_before:
        return max(at_or_before, key=lambda e: e.ts)
    return None


def _attribute_fallback(
    session_id: str,
    first_remote_ts: datetime,
    routing_skips: dict[str, list[LogEvent]],
    fallback_events: list[LogEvent],
    dispatch_denied: int = 0,
    provider_context_skips: dict[str, list[LogEvent]] | None = None,
    turn: str | None = None,
) -> tuple[datetime | None, str | None, str]:
    """Find (move_time, reason, attribution) for a session that reached remote.

    Priority — a session's own evidence always wins, and another session's
    reason is never inherited (LP-0MVMBMSWR0036RES):

    1. The session's own ``routing_skip_local`` line (it names why local was
       skipped). Selected turn-first: an exact ``turn=`` match wins regardless
       of its timestamp, so late-arriving evidence is attributed; turn-less
       evidence keeps the at/before-the-stream rule (LP-0MW8U39ZQ007MPQO).
    2. The session's own ``routing_skip_provider_context`` line
       (LP-0MVMBM1Y3001TPRT): also session-bearing, and it names the provider +
       ``limit`` whose context ceiling blocked that attempt, so it outranks the
       generic fallback line. Selected turn-first by the same picker as tier 1
       (LP-0MW8U39ZQ007MPQO).
    3. The session's own session-bearing ``Fallback triggered`` line at/before
       the first remote stream (the actual decision line). An exact ``turn=``
       match wins over the timestamp: the proxy logs that line **after** the
       pre-flight has already started and finished the remote stream it
       describes (LP-0MW8U39FH005GWHY), so a timestamp-first filter would drop
       the session's own line and read the session as ``unattributed``.
    4. The nearest **session-less** ``Fallback triggered`` line within
       ``FALLBACK_ATTRIBUTION_WINDOW_SECONDS`` before the first remote stream —
       only rotated logs predating the session stamp can reach this branch; a
       session-bearing line belongs to the session it names.
    5. ``lease_denied`` when the session was refused local dispatch by another
       session's lease (``local_dispatch_denied`` evidence) — the cause is
       concurrency/lease contention, reported as such instead of inheriting a
       neighbouring fallback's reason.
    6. ``unattributed`` when there is no evidence at all.

    A ``routing_skip_local`` line wins over a provider-context skip because it
    explains why local was not used at all, while provider-context skips are
    downstream per-provider ceiling hits recorded while walking the chain;
    both reasons are reported separately (per-session reason and the
    provider-context breakdown), so nothing is lost by this precedence.

    When *turn* is given (the turn id of the session's first remote stream),
    evidence carrying the **same** turn id is preferred at every step: with ids
    present the join is exact, so two interleaved turns of one session can no
    longer be confused (LP-0MVMBM467005BT4A AC3). Without ids the historical
    session/timestamp rules above apply unchanged.

    Every own-evidence tier (1)-(3) is selected by the same picker,
    :func:`_pick_turn_first_evidence`, so the order never depends on which tier
    answered. Tier 4 is the **bounded legacy path**: it applies only to
    session-less lines within ``FALLBACK_ATTRIBUTION_WINDOW_SECONDS`` (60s)
    before the first remote stream, which rotated logs predating the session
    stamp alone can reach. The returned move time is clamped to
    ``first_remote_ts`` on every own-evidence tier, so a late turn-matched line
    never moves the ``context_at_fallback`` anchor past the first remote stream
    it followed.

    Returns ``(None, None, attribution)`` when there is no timestamped
    evidence.
    """

    skips = _pick_turn_first_evidence(
        routing_skips.get(session_id, []), first_remote_ts, turn
    )
    if skips is not None:
        # The move time never lands after the first remote stream, even when the
        # matched line was logged later (same clamp as tier 3);
        # ``context_at_fallback`` anchors on the move time.
        return (
            min(skips.ts, first_remote_ts),
            skips.reason,
            FALLBACK_ATTRIBUTION_OWN_SKIP,
        )
    if provider_context_skips:
        ctx_skip = _pick_turn_first_evidence(
            provider_context_skips.get(session_id, []), first_remote_ts, turn
        )
        if ctx_skip is not None:
            return (
                min(ctx_skip.ts, first_remote_ts),
                ctx_skip.reason,
                FALLBACK_ATTRIBUTION_OWN_PROVIDER_SKIP,
            )
    own = [e for e in fallback_events if e.session == session_id]
    picked = _pick_turn_first_evidence(own, first_remote_ts, turn)
    if picked is not None:
        # The move time never lands after the first remote stream, even when the
        # matched line was logged later: ``context_at_fallback`` anchors on the
        # move time, so a late line must not shift the context anchor.
        return (
            min(picked.ts, first_remote_ts),
            picked.reason,
            FALLBACK_ATTRIBUTION_OWN_FALLBACK,
        )
    earliest = first_remote_ts - timedelta(seconds=FALLBACK_ATTRIBUTION_WINDOW_SECONDS)
    candidates = [
        e
        for e in fallback_events
        if not e.session and earliest <= e.ts <= first_remote_ts
    ]
    if candidates:
        e = max(candidates, key=lambda x: x.ts)
        return e.ts, e.reason, FALLBACK_ATTRIBUTION_LEGACY_NEAREST
    if dispatch_denied > 0:
        # The proxy logged ``local_dispatch_denied session=<this session>
        # owner=<other session>``: local was refused by a lease held
        # elsewhere, so the move is lease/concurrency contention.
        return None, LEASE_ACTIVE_REASON, FALLBACK_ATTRIBUTION_LEASE_DENIED
    return None, None, FALLBACK_ATTRIBUTION_UNATTRIBUTED


def _build_session(
    builder: _SessionBuilder,
    routing_skips: dict[str, list[LogEvent]],
    fallback_events: list[LogEvent],
    schedule: bucketing.SlotSchedule,
    mode_map: bucketing.ModeScheduleMap | None = None,
    provider_context_skips: dict[str, list[LogEvent]] | None = None,
    admission_guards: dict[str, list[LogEvent]] | None = None,
) -> SessionStats:
    started = sorted(builder.started, key=lambda e: e.ts)
    finished = sorted(builder.finished, key=lambda e: e.ts)
    # Buffered (``stream=false``) replies carry measured usage too, so token /
    # context statistics include them even though they never pair with a
    # ``Stream started`` (LP-0MVMHNVKT003PRIK).
    usage_finished = sorted(
        builder.finished + builder.non_stream_finished, key=lambda e: e.ts
    )

    first = started[0] if started else (finished[0] if finished else None)
    start = first.ts if first is not None else builder.last_seen
    end = builder.last_seen or start

    first_provider = first.provider if first is not None else ""
    first_model = first.model if first is not None else ""

    # Last turn's provider (any stream event, including buffered replies), so
    # a session's start and end locality can be compared.
    all_stream_events = started + finished + list(builder.non_stream_finished)
    last_stream = (
        max(all_stream_events, key=lambda e: e.ts) if all_stream_events else None
    )
    final_provider = last_stream.provider if last_stream is not None else ""

    prompt_tokens = [e.prompt for e in usage_finished if e.prompt is not None]
    completion_tokens = [
        e.completion for e in usage_finished if e.completion is not None
    ]

    first_remote = _first_remote(started)
    has_local = any(e.provider == LOCAL_PROVIDER for e in started)

    if first_remote is not None:
        move_ts, reason, attribution = _attribute_fallback(
            builder.session_id,
            first_remote.ts,
            routing_skips,
            fallback_events,
            dispatch_denied=builder.dispatch_denied,
            provider_context_skips=provider_context_skips,
            turn=first_remote.turn,
        )
        if move_ts is None:
            move_ts = first_remote.ts if has_local else None
    else:
        move_ts, reason, attribution = None, None, FALLBACK_ATTRIBUTION_NO_REMOTE

    # Bucket by the operating mode active at the session's first in-window
    # stream (LP-0MSPZUD4G007IYGH): when the logs show mode transitions, the
    # period is the mode's profile period labelled with the mode name; when
    # they do not, the configured ``server.priority_window`` supplies the
    # fast/cheap split (LP-0MVKSXXIR006OBI2), falling back to the legacy
    # slot-count bucketing from the analysis-time schedule.
    period: bucketing.SlotPeriod | None = bucketing.bucket_period(
        start, schedule, mode_map
    )

    local_req = sum(1 for e in started if e.provider == LOCAL_PROVIDER)
    remote_req = len(started) - local_req
    local_answered, local_unanswered = _count_local_turns(builder)

    # Context size at the fallback (LP-0MVM93DE6009JGBU AC4): anchored on the
    # session's own recorded move time when it has local evidence, otherwise
    # on its first remote stream.
    context_at_fallback: int | None = None
    context_source: str | None = None
    if first_remote is not None:
        anchor = move_ts if has_local and move_ts is not None else first_remote.ts
        context_at_fallback, context_source = _context_at_fallback(
            builder.session_id,
            anchor,
            routing_skips,
            builder,
            prompt_tokens,
        )

    # Token totals for this session.
    input_tokens = sum(prompt_tokens)
    output_tokens = sum(completion_tokens)

    # Final-turn new (uncached) tokens (LP-0MVZ6EAZR001DX5E): derived from the
    # session's last admission/routing pricing line — the same per-request
    # evidence the coverage section's context figure reads, so the two can
    # never disagree about which turn they describe.
    final_turn_new_tokens, final_turn_new_tokens_source = _final_turn_new_tokens(
        builder, (admission_guards or {}).get(builder.session_id)
    )

    # Decode speed fallback: total local completion tokens / local active span
    # (first→last local stream event). Only derivable with local completions
    # and a positive span; conservative (includes inter-request gaps).
    decode_tok_s: float | None = None
    if builder.local_completion > 0 and builder.local_first is not None and builder.local_last is not None:
        span = (builder.local_last - builder.local_first).total_seconds()
        if span > 0:
            decode_tok_s = round(builder.local_completion / span, 1)

    return SessionStats(
        session_id=builder.session_id,
        start=start,
        end=end,
        duration_seconds=round((end - start).total_seconds(), 1),
        messages=len(started),
        local_requests=local_req,
        remote_requests=remote_req,
        start_context_size=prompt_tokens[0] if prompt_tokens else None,
        avg_context_size=_mean(prompt_tokens),
        max_context_size=max(prompt_tokens) if prompt_tokens else None,
        avg_response_size=_mean(completion_tokens),
        max_response_size=max(completion_tokens) if completion_tokens else None,
        initial_provider=first_provider,
        initial_model=first_model,
        final_provider=final_provider,
        remote_provider=first_remote.provider if first_remote else None,
        remote_model=first_remote.model if first_remote else None,
        remote_move_time=move_ts,
        fallback_reason=reason,
        fallback_attribution=attribution,
        bucket=period.label if period else None,
        slots=period.slots if period else None,
        ctx_size=period.ctx_size if period else None,
        dispatch_denied=builder.dispatch_denied,
        routing_skips=len(builder.routing_skips),
        decode_tok_s=decode_tok_s,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        tokens_by_model={
            key: (pair[0], pair[1])
            for key, pair in builder.tokens_by_model.items()
        },
        local_turns_answered=local_answered,
        local_turns_unanswered=local_unanswered,
        context_at_fallback=context_at_fallback,
        context_at_fallback_source=context_source,
        final_turn_new_tokens=final_turn_new_tokens,
        final_turn_new_tokens_source=final_turn_new_tokens_source,
        streams_with_usage=builder.streams_with_usage,
        streams_without_usage=builder.streams_without_usage,
    )


def _segment_boundaries(
    start: datetime,
    end: datetime,
    periods: list[bucketing.SlotPeriod],
) -> list[datetime]:
    """All timestamps inside ``(start, end)`` where the hour-of-day or a
    fast/cheap period (slot schedule) boundary falls. Used to attribute busy
    seconds to hours and fast/cheap buckets exactly."""
    boundaries = {start, end}
    t = start.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    while t < end:
        boundaries.add(t)
        t += timedelta(hours=1)
    for period in periods:
        for minutes in (period.start_minutes, period.end_minutes):
            day = start.replace(hour=0, minute=0, second=0, microsecond=0)
            while day <= end:
                cand = day + timedelta(minutes=minutes)
                if start < cand < end:
                    boundaries.add(cand)
                day += timedelta(days=1)
    return sorted(boundaries)



def _period_label_at(
    dt: datetime,
    schedule: bucketing.SlotSchedule,
    mode_map: bucketing.ModeScheduleMap | None,
) -> str:
    """Fast/cheap label for ``dt``.

    Mode-aware when the logs show mode transitions (LP-0MSPZUD4G007IYGH), else
    the configured priority window (LP-0MVKSXXIR006OBI2), else the legacy
    slot-count label from the analysis-time schedule.
    """
    return bucketing.bucket_label(dt, schedule, mode_map)



def _attribute_interval(
    interval_start: datetime,
    interval_end: datetime,
    periods: list[bucketing.SlotPeriod],
    label_at,
    bucket_busy: dict[str, float],
    hourly: dict[datetime, float],
) -> None:
    """Add one merged busy interval's seconds to the fast/cheap and hourly
    buckets it overlaps, splitting at hour and period boundaries.

    ``hourly`` is keyed by the segment's **absolute top-of-hour** datetime
    (not hour-of-day). ``_segment_boundaries`` already splits at hour
    boundaries, so each segment lies inside a single absolute hour
    (LP-0MTYAZFGN003BYQS)."""
    b = _segment_boundaries(interval_start, interval_end, periods)
    for lo, hi in zip(b, b[1:]):
        if hi <= lo:
            continue
        mid = lo + (hi - lo) / 2
        label = label_at(mid)
        bucket_busy[label] = bucket_busy.get(label, 0.0) + (hi - lo).total_seconds()
        hour_key = mid.replace(minute=0, second=0, microsecond=0)
        hourly[hour_key] = hourly.get(hour_key, 0.0) + (hi - lo).total_seconds()


def _prefill_seconds(match: PrefillMatch) -> float | None:
    """Prefill duration (dispatch → first byte) for one paired stream.

    Resolution order, most authoritative first:

    1. ``dispatch_first_byte_ms`` (the paired TTFT event's ``ttft_ms``): the
       dispatch line is written at first byte and carries the total interval
       including the single-slot queue wait.
    2. ``dispatch_to_first_byte_ms + queue_wait_ms``: the logged service/queue
       split of the same interval, summed back to the total when
       ``dispatch_first_byte_ms`` itself is missing from a rotated log.
    3. Pairing the dispatch and first-byte timestamps: ``ttft.ts - stream.ts``.
       Only a **positive** difference is accepted — the proxy logs
       ``Stream started`` at first byte, so a zero/negative delta carries no
       evidence and the stream stays unknown prefill rather than claiming a
       0 s prefill.

    Returns ``None`` when no source yields evidence (unknown prefill).
    """
    ttft = match.ttft
    if ttft is None:
        return None
    if ttft.ttft_ms is not None:
        return max(0.0, ttft.ttft_ms / 1000.0)
    if ttft.dispatch_to_first_byte_ms is not None and ttft.queue_wait_ms is not None:
        return max(0.0, (ttft.dispatch_to_first_byte_ms + ttft.queue_wait_ms) / 1000.0)
    delta = (ttft.ts - match.stream.ts).total_seconds()
    return delta if delta > 0 else None


def _merge_intervals(
    intervals: Iterable[tuple[datetime, datetime]],
) -> list[list[datetime]]:
    """Merge overlapping/touching ``(start, end)`` intervals into a union."""
    ordered = sorted(intervals)
    merged: list[list[datetime]] = []
    for start, end in ordered:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def _compute_prefill_stats(
    matches: Iterable[PrefillMatch],
    window_start: datetime,
    window_end: datetime,
) -> PrefillStats:
    """Per-stream local prefill statistics for the window.

    ``matches`` are the streams paired FIFO to their TTFT events per session
    (the same pairing the busy intervals use), so each stream gets at most
    one prefill interval ``[ttft.ts - ttft_ms/1000, ttft.ts]``. A stream is
    attributed to the window whose bounds contain its first-byte timestamp
    (its ``Stream started`` timestamp when it has no first-byte line, which
    the proxy logs at the same instant); intervals are **not** clipped, so a
    dispatch that started before ``window_start`` keeps its full duration and
    a first byte after ``window_end`` belongs to the next window (no
    double-counting).
    """
    streams: list[PrefillSample] = []
    for match in matches:
        anchor = match.ttft.ts if match.ttft is not None else match.stream.ts
        if not (window_start <= anchor <= window_end):
            continue
        streams.append(
            PrefillSample(
                session=match.stream.session,
                first_byte_ts=match.ttft.ts if match.ttft is not None else None,
                seconds=_prefill_seconds(match),
            )
        )
    return PrefillStats(streams=tuple(streams))


def compute_busy_stats(
    local_events: Iterable[LogEvent],
    window_start: datetime,
    window_end: datetime,
    schedule: bucketing.SlotSchedule,
    mode_map: bucketing.ModeScheduleMap | None = None,
    *,
    ttft_events: Iterable[LogEvent] | None = None,
) -> BusyStats | None:
    """Compute local-model utilization from local stream events.

    ``local_events`` may span a margin beyond the window (see
    ``log_parser.iter_events(margin=...)``); each stream is clipped back to
    ``[window_start, window_end]``. Streams whose start has no paired finish
    are counted in ``unfinished_streams`` (their compute time is unknown, so
    busy time is a conservative lower bound) **only when the stream started
    inside the window or within ``BUSY_WINDOW_MARGIN`` before it**; streams
    that started more than ``BUSY_WINDOW_MARGIN`` before the window are stale
    pre-window leftovers from earlier windows and are tracked separately in
    ``pre_window_unfinished`` (LP-0MSVRRO3L0056N6C). Streams started after
    the window end are not counted (they belong to the next window).
    Fast/cheap attribution is mode-aware when the logs show mode transitions
    (LP-0MSPZUD4G007IYGH), falls back to the configured
    ``server.priority_window`` when they do not (LP-0MVKSXXIR006OBI2), and
    otherwise uses the legacy slot schedule, so busy seconds during cheap
    hours count as cheap even when the analysis runs in fast mode. Returns
    ``None`` when there is no local traffic in the window.

    Busy is the union of **dispatch → finish** intervals (prefill + decode,
    LP-0MVJN9H2I00116FP): each paired stream's interval starts at
    ``ttft.ts - ttft_ms/1000`` when a first-byte line is available and at
    ``Stream started`` otherwise, and ends at ``Stream finished``. Busy,
    total compute, peak/average concurrency, the fast/cheap split and the
    hourly split are all computed on those intervals. The decode-only union
    (``Stream started`` → ``Stream finished``) is retained as
    :attr:`BusyStats.decode_busy_seconds`, the labelled lower bound of the
    busy figure; the dispatch → finish union is the labelled upper bound.
    A stream with no first-byte line falls back to its decode interval, so it
    can only ever contribute its lower-bound time — the busy figure is never
    overstated.

    Start/finish pairs are exact when both lines carry the same ``turn=`` id
    (LP-0MVMBM467005BT4A) and FIFO per session for pre-change lines without
    one, so two interleaved turns of a session keep their own decode/prefill
    durations.

    ``ttft_events`` are the local ``dispatch_first_byte_ms`` TTFT events
    (LP-0MVJN45LF009CO2V). When supplied they are paired to the local
    streams — exactly by ``turn=`` where present, FIFO per session otherwise —
    and reported as :attr:`BusyStats.prefill_stats`:
    p10/p50/p90/max plus the window total of the prefill interval
    ``[ttft.ts - ttft_ms/1000, ttft.ts]``. Every prefill figure is
    **slot-time, not wall-clock** (the per-stream durations are summed, not
    unioned), unlike ``busy_seconds``. When ``dispatch_first_byte_ms`` is
    absent the duration falls back to the logged
    ``dispatch_to_first_byte_ms + queue_wait_ms`` split and then to pairing the
    dispatch and first-byte timestamps (see :func:`_prefill_seconds`). Streams
    with no first-byte line are counted as unknown prefill: excluded from the
    percentiles, retained in the stream count. ``prefill_stats`` is ``None``
    only when ``ttft_events`` was not supplied at all — in that case every
    busy interval falls back to its decode interval, so ``busy_seconds`` and
    ``decode_busy_seconds`` coincide.

    ``decode_stats`` (:class:`DecodeStats`, LP-0MVJNDOUU0059MMO) reports the
    same paired streams' decode durations (first byte → finish) as
    slot-seconds with p10/p50/p90/max, attributed to the window containing the
    stream's first byte and not clipped (matching the prefill samples), so the
    report can split phase slot time into prefill vs decode. It needs no TTFT
    events, so it is present whenever local traffic exists; streams without a
    logged finish are unknown decode.
    """
    started: dict[str, list[LogEvent]] = {}
    finished: dict[str, list[LogEvent]] = {}
    started_events: list[LogEvent] = []
    for ev in local_events:
        if ev.session is None:
            continue
        if ev.kind == "stream_started":
            started.setdefault(ev.session, []).append(ev)
            started_events.append(ev)
        else:
            if getattr(ev, "streamed", None) is False:
                # Buffered reply: measured usage, but no ``Stream started`` to
                # pair with — keeping it out of the FIFO keeps every stream's
                # busy/decode interval correct (LP-0MVMHNVKT003PRIK).
                continue
            finished.setdefault(ev.session, []).append(ev)

    ttft_list = list(ttft_events) if ttft_events is not None else None
    matches = (
        pair_ttft_to_streams(ttft_list, started_events) if ttft_list is not None else []
    )
    # Dispatch start per paired stream: ``ttft.ts - prefill_seconds`` — the
    # prefill interval start from LP-0MVJN9H2I00116FP AC1. Streams with unknown
    # prefill are absent from the map and fall back to their decode interval.
    dispatch_start: dict[int, datetime] = {}
    for match in matches:
        seconds = _prefill_seconds(match)
        if seconds is not None and match.ttft is not None:
            dispatch_start[id(match.stream)] = match.ttft.ts - timedelta(seconds=seconds)

    intervals: list[tuple[datetime, datetime]] = []
    decode_intervals: list[tuple[datetime, datetime]] = []
    decode_samples: list[DecodeSample] = []
    prefill_extended = 0
    unfinished = 0
    pre_window_unfinished = 0
    margin_start = window_start - BUSY_WINDOW_MARGIN
    for session_id, session_starts in started.items():
        ss = sorted(session_starts, key=lambda e: e.ts)
        ff = sorted(finished.get(session_id, []), key=lambda e: e.ts)
        # Exact pairing when both lines of a stream carry the same ``turn=`` id
        # (LP-0MVMBM467005BT4A); FIFO for pre-change logs. ``unpaired_starts``
        # replaces the old ``ss[len(ff):]`` slice so an exact pair can no
        # longer leave a mis-paired start behind.
        pairs, unpaired_starts = pair_stream_events(ss, ff)
        for start_ev, finish_ev in pairs:
            # Decode-only interval (``Stream started`` → ``Stream finished``).
            d_lo, d_hi = max(start_ev.ts, window_start), min(finish_ev.ts, window_end)
            if d_hi > d_lo:
                decode_intervals.append((d_lo, d_hi))
            # Decode slot-seconds (LP-0MVJNDOUU0059MMO): the per-stream
            # duration, attributed to the window containing its first byte
            # (``Stream started``) and not clipped — matching the prefill
            # sample attribution, so both phases cover the same streams.
            if window_start <= start_ev.ts <= window_end:
                decode_samples.append(
                    DecodeSample(
                        session=session_id,
                        seconds=max(0.0, (finish_ev.ts - start_ev.ts).total_seconds()),
                    )
                )
            # Busy interval (dispatch → finish): the same pair extended back to
            # its measured dispatch time when a first-byte line exists.
            measured_dispatch = dispatch_start.get(id(start_ev))
            if measured_dispatch is not None:
                busy_start = measured_dispatch
            else:
                busy_start = start_ev.ts
            b_lo, b_hi = max(busy_start, window_start), min(finish_ev.ts, window_end)
            if b_hi > b_lo:
                intervals.append((b_lo, b_hi))
                # Counted only alongside the interval it annotates: the event
                # stream is margin-widened, so pairs from earlier windows (empty
                # clipped intervals) must not inflate this counter past
                # ``streams`` (LP-0MVKN85WO007O00H).
                if measured_dispatch is not None:
                    prefill_extended += 1
        # Unpaired starts (no logged finish) — FIFO leftovers on pre-change
        # logs, or a start whose own ``turn=`` finish is absent. Only starts
        # within the busy margin before the window (or inside it) count as
        # this window's unfinished; earlier starts are pre-window leftovers;
        # starts after the window end belong to the next window.
        for start_ev in unpaired_starts:
            if start_ev.ts < margin_start:
                pre_window_unfinished += 1
            elif start_ev.ts <= window_end:
                unfinished += 1
                # No finish line: the decode duration is unknown, not zero.
                if window_start <= start_ev.ts:
                    decode_samples.append(DecodeSample(session=session_id, seconds=None))
    prefill_stats = (
        _compute_prefill_stats(matches, window_start, window_end)
        if ttft_list is not None
        else None
    )
    if not intervals:
        # No paired stream duration. Prefill evidence (a known sample or an
        # unknown-prefill stream) can still exist when every stream is
        # unfinished, so only report "no local traffic" when there is none.
        if prefill_stats is None or prefill_stats.stream_count == 0:
            return None

    merged = _merge_intervals(intervals)
    decode_merged = _merge_intervals(decode_intervals)

    busy_seconds = sum((e - s).total_seconds() for s, e in merged)
    decode_busy = sum((e - s).total_seconds() for s, e in decode_merged)
    total_compute = sum((e - s).total_seconds() for s, e in intervals)
    window_seconds = (window_end - window_start).total_seconds()

    # Peak concurrency via a sweep over interval endpoints.
    sweep: list[tuple[datetime, int]] = []
    for s, e in intervals:
        sweep.append((s, +1))
        sweep.append((e, -1))
    sweep.sort(key=lambda x: (x[0], x[1]))
    cur = peak = 0
    for _t, delta in sweep:
        cur += delta
        peak = max(peak, cur)

    periods = bucketing.bucket_periods(schedule, mode_map)

    def label_at(mid: datetime) -> str:
        return _period_label_at(mid, schedule, mode_map)

    bucket_busy: dict[str, float] = {}
    hourly: dict[datetime, float] = {}
    for s, e in merged:
        _attribute_interval(s, e, periods, label_at, bucket_busy, hourly)
    # The retained decode-only lower bound is bucketed the same way (its
    # hourly split is not reported, so the throwaway dict is intentional).
    decode_bucket_busy: dict[str, float] = {}
    for s, e in decode_merged:
        _attribute_interval(s, e, periods, label_at, decode_bucket_busy, {})

    fast_window = cheap_window = 0.0
    bounds = _segment_boundaries(window_start, window_end, periods)
    for lo, hi in zip(bounds, bounds[1:]):
        if hi <= lo:
            continue
        mid = lo + (hi - lo) / 2
        label = _period_label_at(mid, schedule, mode_map)
        if label == "cheap":
            cheap_window += (hi - lo).total_seconds()
        else:
            fast_window += (hi - lo).total_seconds()

    return BusyStats(
        window_seconds=window_seconds,
        busy_seconds=round(busy_seconds, 1),
        total_compute_seconds=round(total_compute, 1),
        streams=len(intervals),
        peak_concurrency=peak,
        avg_concurrency=round(total_compute / busy_seconds, 2) if busy_seconds else 0.0,
        avg_stream_duration=round(total_compute / len(intervals), 1) if intervals else 0.0,
        unfinished_streams=unfinished,
        pre_window_unfinished=pre_window_unfinished,
        fast_busy_seconds=round(bucket_busy.get("fast", 0.0), 1),
        cheap_busy_seconds=round(bucket_busy.get("cheap", 0.0), 1),
        fast_window_seconds=round(fast_window, 1),
        cheap_window_seconds=round(cheap_window, 1),
        hourly_busy=sorted(hourly.items()),
        prefill_stats=prefill_stats,
        decode_stats=DecodeStats(streams=tuple(decode_samples)),
        decode_busy_seconds=round(decode_busy, 1),
        decode_fast_busy_seconds=round(decode_bucket_busy.get("fast", 0.0), 1),
        decode_cheap_busy_seconds=round(decode_bucket_busy.get("cheap", 0.0), 1),
        prefill_extended_streams=prefill_extended,
    )


def compaction_impact(
    sessions: dict[str, SessionStats],
    compaction_events: list[LogEvent],
    config: dict | None = None,
) -> dict:
    """Impact analysis for compacted sessions (LP-0MTHCTLAF00147IT AC3).

    Correlates each compacted session with its subsequent in-window
    routing/fallback outcome (stayed local vs fell back) and estimates
    fallback avoidance: sessions where ``pre_tokens`` met the effective
    large-context threshold but ``post_tokens`` dropped below it would have
    been a large-context bypass without compaction.

    ``config`` supplies the effective large-context thresholds (clamped to
    the per-slot context, matching the routing machinery's
    ``_effective_large_context_thresholds``). When ``config`` is ``None``
    the avoided-fallback heuristic is skipped.

    The compaction event's own ``dry_run`` flag distinguishes "would-have-
    avoided" (advisory) from "avoided" (live). The threshold clamp is
    approximated here from ``local_model_ctx_size / slots`` minus output
    headroom (4096) and the warm-threshold hard-cap, matching
    ``_effective_large_context_thresholds``. When the config clamp cannot be
    computed the raw configured thresholds are compared directly.
    """
    from collections import Counter as _Counter

    effective_warm: int | None = None
    effective_cold: int | None = None
    if config:
        try:
            ctx = int(config.get("local_model_ctx_size") or 0)
            slots = int(config.get("session_slot_pool_size") or 0)
            # Prefer the routing machinery's helper when available; fall back to
            # the same arithmetic so tests (which lack proxy/ on sys.path) still
            # exercise the clamp.
            try:
                from proxy.provider import effective_per_slot_threshold as _cap_fn  # type: ignore[import]

                cap = _cap_fn(ctx, slots)
            except Exception:
                per_slot = (ctx // slots) if slots else 0
                cap = (per_slot - 4096) if per_slot > 4096 else 0
            cold_cfg = int(config.get("local_large_context_cold_cache_threshold") or 0) or None
            warm_cfg = int(config.get("local_large_context_warm_cache_threshold") or 0) or None
            effective_warm = min(warm_cfg, cap) if warm_cfg and cap else (warm_cfg or cap or None)
            effective_cold = cold_cfg  # cold threshold clamp is NOT applied (it is economic-only).
        except Exception:
            effective_warm = None
            effective_cold = None

    sessions_with_compaction: set[str] = {e.session for e in compaction_events if e.kind == "compaction_event" and e.session}
    by_action: _Counter = _Counter()
    by_reason: _Counter = _Counter()
    dry_live: _Counter = _Counter()
    bucket_counts: _Counter = _Counter()
    bucket_dry_live: dict[str, _Counter] = {}
    stayed_local = 0
    fell_back = 0
    would_have_avoided = 0  # dry_run=true, pre above threshold, post below.
    would_still_fallback = 0  # dry_run=true, pre and post both above.
    avoided = 0  # live, pre above / post below (sparse until live rollout).
    backstop_sessions: set[str] = set()

    for ev in compaction_events:
        if ev.kind == "compaction_event":
            if ev.action:
                by_action[ev.action] += 1
            if ev.reason:
                by_reason[ev.reason] += 1
            lab = "dry_run" if ev.dry_run is True else ("live" if ev.dry_run is False else "unknown")
            dry_live[lab] += 1
            if ev.mode:
                bucket_counts[ev.mode] += 1
                bucket_dry_live.setdefault(ev.mode, _Counter())[lab] += 1
            if ev.action in ("backstop_dropped", "backstop_exhausted"):
                if ev.session:
                    backstop_sessions.add(ev.session)
            # Fallback-avoidance heuristic: pre above threshold -> would bypass, post below -> fit.
            if ev.pre_tokens is not None and ev.post_tokens is not None and effective_warm:
                pre_hit = ev.pre_tokens >= effective_warm
                post_fit = ev.post_tokens < effective_warm
                if pre_hit and post_fit:
                    if ev.dry_run is True:
                        would_have_avoided += 1
                    elif ev.dry_run is False:
                        avoided += 1
                elif pre_hit and not post_fit and ev.dry_run is True:
                    would_still_fallback += 1
        elif ev.kind == "compaction_backstop":
            # Backstop is a supplementary machine line; also counts as backstop.* action.
            if ev.action:
                by_action[ev.action] += 1
            dry_live["live"] += 1

    # Session-level routing correlation uses the aggregated session stats.
    for sid in sessions_with_compaction:
        sess = sessions.get(sid)
        if sess is None:
            continue
        if sess.fell_back:
            fell_back += 1
        else:
            stayed_local += 1

    return {
        "sessions_with_compaction": len(sessions_with_compaction),
        "by_action": dict(by_action),
        "by_reason": dict(by_reason),
        "dry_run": {"dry_run": dry_live.get("dry_run", 0), "live": dry_live.get("live", 0), "unknown": dry_live.get("unknown", 0)},
        "bucket_counts": dict(bucket_counts),
        "bucket_dry_live": {k: dict(v) for k, v in bucket_dry_live.items()},
        "stayed_local": stayed_local,
        "fell_back": fell_back,
        "would_have_avoided": would_have_avoided,
        "would_still_fallback": would_still_fallback,
        "avoided": avoided,
        "effective_warm": effective_warm,
        "effective_cold": effective_cold,
        "backstop_sessions": len(backstop_sessions),
    }


@dataclass(frozen=True)
class HourAvailability:
    """One hour's local-model availability classification
    (LP-0MVKUKG3F0035I85).

    ``states`` is a **non-exclusive, canonically ordered** tuple of
    :data:`AVAILABILITY_ORDER` members (or ``(AVAILABILITY_IDLE,)``): a wedged
    hour is simultaneously ``prefill-only-no-decode`` (dispatch attempts with
    no completed local stream) and ``lease-blocked`` (demand refused by the
    foreign lease), and a busy hour can be ``serving`` while still refusing
    other sessions. ``label`` is the render/JSON form: ``+``-joined states.

    The counters are the raw evidence, kept so the classification is
    auditable from the report and the ``--json`` summary.
    """

    hour: datetime
    states: tuple[str, ...]
    local_dispatch_attempts: int = 0
    local_served: int = 0
    local_denials: int = 0
    lease_active_fallbacks: int = 0

    @property
    def label(self) -> str:
        return "+".join(self.states)

    @property
    def is_idle(self) -> bool:
        return self.states == (AVAILABILITY_IDLE,)


def classify_hour(
    hour: datetime,
    *,
    local_dispatch_attempts: int = 0,
    local_served: int = 0,
    local_denials: int = 0,
    lease_active_fallbacks: int = 0,
) -> HourAvailability:
    """Classify one hour from timestamped proxy-log evidence.

    Deterministic and priority-free (states accumulate instead of competing):

    - ``serving`` — at least one local ``Stream finished``: decode happened.
    - ``prefill-only-no-decode`` — local dispatch was attempted
      (``[local] POST`` to llama-server) but no local stream completed, i.e.
      prompt work with no decode. Suppressed when ``serving`` — a completed
      stream already proves decode.
    - ``lease-blocked`` — local demand was refused because another session
      held the dispatch lease (``local_dispatch_denied`` or a
      ``reason=local_lease_active`` fallback).
    - ``idle`` — no dispatch attempt, no refusal and no completed local
      stream: genuinely no local demand (never a false positive for a wedged
      or refused hour).

    Only the log evidence decides; nothing is inferred from wall-clock level
    or from the absence of config. Prefill evidence comes from the proxy's own
    dispatch-attempt marker because llama-server eval lines carry no
    timestamps (see ``REFERENCE.md`` → Limitations).
    """
    present: set[str] = set()
    if local_served > 0:
        present.add(AVAILABILITY_SERVING)
    elif local_dispatch_attempts > 0:
        present.add(AVAILABILITY_PREFILL_ONLY_NO_DECODE)
    if local_denials > 0 or lease_active_fallbacks > 0:
        present.add(AVAILABILITY_LEASE_BLOCKED)
    # Canonical order (:data:`AVAILABILITY_ORDER`), independent of the
    # accumulation order above.
    states = tuple(s for s in AVAILABILITY_ORDER if s in present)
    if not states:
        states = (AVAILABILITY_IDLE,)
    return HourAvailability(
        hour=hour,
        states=tuple(states),
        local_dispatch_attempts=local_dispatch_attempts,
        local_served=local_served,
        local_denials=local_denials,
        lease_active_fallbacks=lease_active_fallbacks,
    )


def hour_availability(hour: datetime, counts: Counter) -> HourAvailability:
    """Classify one hourly-activity counter bucket
    (``AnalysisResult.hourly_activity``)."""
    return classify_hour(
        hour,
        local_dispatch_attempts=counts.get("local_dispatch_attempts", 0),
        local_served=counts.get("local_served", 0),
        local_denials=counts.get("local_denials", 0),
        lease_active_fallbacks=counts.get("lease_active_fallbacks", 0),
    )


def aggregate(
    events: Iterable[LogEvent],
    window_start: datetime,
    window_end: datetime,
    schedule: bucketing.SlotSchedule,
    mode_map: bucketing.ModeScheduleMap | None = None,
) -> AnalysisResult:
    """Group in-window events into sessions and compute per-session stats.

    ``events`` may be any iterable of parsed :class:`LogEvent` (e.g. chained
    across multiple log files). Events outside the window are ignored.

    When ``mode_map`` is given, mode-switch events (``Mode scheduler:
    applied scheduled mode`` for scheduled transitions plus the
    ``Grandfathering: enabled; ... (current=<mode>)`` marker for manual
    switches, LP-0MT1EE315007AKXG; yielded by ``iter_events`` across the
    margin-widened window) are collected into a mode timeline, and each
    session is bucketed by the mode active at its first in-window stream
    (LP-0MSPZUD4G007IYGH).
    """
    builders: dict[str, _SessionBuilder] = {}
    routing_skips: dict[str, list[LogEvent]] = {}
    # Provider context-ceiling skips indexed by session (LP-0MVMBM1Y3001TPRT):
    # per-session attribution input, see ``_attribute_fallback``.
    provider_context_skips: dict[str, list[LogEvent]] = {}
    # Admission-guard decisions carrying a priced ``new_tokens=``, indexed by
    # session (LP-0MVZ6EAZR001DX5E): the final-turn uncached-token derivation
    # prefers this measured figure over an estimate. Kept out of the session
    # builders so no existing per-session aggregate (duration, busy pairing)
    # gains an event.
    admission_guards: dict[str, list[LogEvent]] = {}
    fallback_events: list[LogEvent] = []
    provider_context_skip_events: list[LogEvent] = []
    routing_skip_events: list[LogEvent] = []
    dispatch_denied_events: list[LogEvent] = []
    error_events: list[LogEvent] = []
    contention_dispatch_events: list[LogEvent] = []
    contention_fallback_events: list[LogEvent] = []
    local_admission_events: list[LogEvent] = []
    local_admission_reserve_refusals: list[LogEvent] = []
    routing_check_events: list[LogEvent] = []
    status_request_events: list[LogEvent] = []
    idle_admit_events: list[LogEvent] = []
    residency_events: list[LogEvent] = []
    pool_exhausted_events: list[LogEvent] = []
    eviction_events: list[LogEvent] = []
    eviction_after_acceptance_events: list[LogEvent] = []
    prefill_deadline_events: list[LogEvent] = []
    provider_exhausted_events: list[LogEvent] = []
    chain_hold_events: list[LogEvent] = []
    chain_planned_unavailable_events: list[LogEvent] = []
    compaction_events: list[LogEvent] = []
    # TTFT events (LP-0MTSSM5SO003PKU0)
    ttft_events: list[LogEvent] = []
    # Hold-cycle routing-skip re-emissions (LP-0MUIEO6IP0030CT3):
    # ``chain_hold_cycle > 0`` routing_skip events, recorded separately from
    # the demand aggregates.
    hold_cycle_routing_skip_events: list[LogEvent] = []
    # Per-hour activity counters (LP-0MTYAZFGN003BYQS): absolute top-of-hour
    # datetime -> Counter, counted by each event's own timestamp.
    hourly_activity: dict[datetime, Counter] = {}
    dispatch_denied = 0
    unattributed = 0
    lines_skipped = 0
    total_lines = 0
    attribution_lines: list[str] = []
    # Measured-usage coverage (LP-0MVMHNVKT003PRIK AC4): terminal lines seen
    # and terminal lines whose payload carried no ``tokens=``.
    streams_finished = 0
    streams_without_usage = 0
    streams_without_usage_by_provider: Counter = Counter()
    # Per-request local prompt sizes (LP-0MW1BU9R5006C23N): feeds the
    # context-size-pressure metric input; kept with the session id so each
    # sample is compared against its own profile's per-slot context.
    local_prompt_samples: list[tuple[str | None, int]] = []
    # Local stream events across the (margin-widened) event stream for the
    # busy-time calculation; ``iter_events`` yields a margin beyond the window
    # so boundary-crossing streams pair correctly (clipped in compute_busy_stats).
    local_stream_events: list[LogEvent] = []
    # Local TTFT events (``dispatch_first_byte_ms`` lines) across the same
    # margin-widened stream: paired FIFO to the local streams to derive the
    # per-stream prefill statistics (LP-0MVJN45LF009CO2V). The dispatch line
    # carries no ``provider=`` field, so ``provider is None`` marks it as local
    # (remote ``ttft_seconds=`` lines always name their provider).
    local_ttft_events: list[LogEvent] = []
    # Operating-mode transitions across the (margin-widened) event stream:
    # the mode timeline used for fast/cheap session bucketing. Carries the
    # attribution markers (source/actor/reason) parsed by log_parser
    # (LP-0MVC0S6U5003SEDJ) so the report can render who/what requested the
    # switch (LP-0MVC144KS001PDR4).
    mode_transitions: list[ModeTransition] = []
    # Restart / mode-switch marker timestamps across the (margin-widened)
    # event stream (LP-0MUQO82LJ008F1FS): used to correlate local stream
    # errors with the restart that killed them. Collected before the window
    # filter so an error near the window edge still finds its marker.
    restart_signals: list[datetime] = []
    # In-window restart events carrying attribution (LP-0MVC144KS001PDR4),
    # collected alongside the restart-signal markers above.
    restart_events: list[LogEvent] = []

    for ev in events:
        # Residency-residual attribution evidence (LP-0MXBECOW0007Q1PJ):
        # collect the raw lines the classifier joins on before any counter or
        # window filter; an evidence-only event contributes nothing else.
        if ev.raw is not None and attribute_residency_residuals.is_evidence_line(
            ev.raw
        ):
            attribution_lines.append(ev.raw)
        if ev.kind == "residency_attribution_evidence":
            continue
        if ev.kind == "mode_switch":
            if ev.mode in ("fast", "cheap"):
                mode_transitions.append(
                    ModeTransition(
                        ts=ev.ts,
                        mode=ev.mode,
                        source=ev.source,
                        actor=ev.actor,
                        reason=ev.reason,
                    )
                )
            restart_signals.append(ev.ts)
            if window_start <= ev.ts <= window_end:
                total_lines += 1
            continue
        if ev.kind == "restart":
            restart_signals.append(ev.ts)
            if window_start <= ev.ts <= window_end:
                total_lines += 1
                # Surface attribution (LP-0MVC144KS001PDR4): keep the restart
                # event (with its source/actor/reason markers) for the report.
                restart_events.append(ev)
            continue
        if ev.provider == LOCAL_PROVIDER and ev.kind in ("stream_started", "stream_finished"):
            local_stream_events.append(ev)
        if ev.kind == "ttft" and ev.provider in (None, LOCAL_PROVIDER):
            local_ttft_events.append(ev)
        if ev.kind == "routing_check":
            # Routing-gate evidence (LP-0MXUB6XBL009R0HK) feeds only the
            # additive warm→remote metric; collected in-window and skipped
            # before any pre-existing counter/line tally so those outputs are
            # unchanged.
            if window_start <= ev.ts <= window_end:
                routing_check_events.append(ev)
            continue
        if not (window_start <= ev.ts <= window_end):
            continue
        total_lines += 1
        # Per-hour activity counters (LP-0MTYAZFGN003BYQS): count by the
        # event's own timestamp, so a long-running session contributes to
        # every hour it touches rather than only its first-request hour.
        hour_key = ev.ts.replace(minute=0, second=0, microsecond=0)
        if ev.kind == "stream_started":
            counts = hourly_activity.setdefault(hour_key, Counter())
            counts["requests_started"] += 1
            if ev.provider == LOCAL_PROVIDER:
                counts["local_attempts"] += 1
        elif ev.kind == "stream_finished" and ev.provider == LOCAL_PROVIDER:
            hourly_activity.setdefault(hour_key, Counter())["local_served"] += 1
        if ev.kind == "stream_finished":
            # Measured-usage coverage (LP-0MVMHNVKT003PRIK AC4): count every
            # terminal line, and separately those whose payload carried no
            # token counts ("unknown", not "zero"). Since
            # LP-0MVMBM6N400541EH such lines carry an explicit
            # ``tokens=missing`` marker; the token-presence test also covers
            # rotated logs predating it.
            if ev.prompt is None and ev.completion is None:
                streams_without_usage += 1
                streams_without_usage_by_provider[
                    ev.provider or UNKNOWN_LABEL
                ] += 1
            else:
                streams_finished += 1
                if ev.provider == LOCAL_PROVIDER and ev.prompt is not None:
                    # Per-request local prompt sizes, the context-size-pressure
                    # metric input (LP-0MW1BU9R5006C23N): retained with the
                    # session so each sample is measured against ITS profile's
                    # per-slot context, which differs per operating mode.
                    local_prompt_samples.append((ev.session, ev.prompt))
        elif ev.kind == "local_dispatch":
            # A ``[local] POST`` dispatch attempt (LP-0MVKUKG3F0035I85): counted
            # regardless of whether the attempt ever produced a first byte or a
            # ``Stream finished``, so wedged/prefill-only hours stay visible.
            hourly_activity.setdefault(hour_key, Counter())["local_dispatch_attempts"] += 1
        elif ev.kind == "dispatch_denied":
            hourly_activity.setdefault(hour_key, Counter())["local_denials"] += 1
        elif ev.kind == "fallback":
            counts = hourly_activity.setdefault(hour_key, Counter())
            counts["fallbacks"] += 1
            if ev.reason == LEASE_ACTIVE_REASON:
                counts["lease_active_fallbacks"] += 1
        elif ev.kind == "contention_fallback_after_queue" and ev.reason == LEASE_ACTIVE_REASON:
            # Contention-queue fallback refused by the local lease
            # (``queued_duration=60s reason=local_lease_active``), a second
            # ``local_lease_active`` refusal shape (LP-0MVKUKG3F0035I85).
            hourly_activity.setdefault(hour_key, Counter())["lease_active_fallbacks"] += 1
        elif ev.kind == "routing_skip":
            # Demand counter for genuine skips only: a ``chain_hold_cycle > 0``
            # event is a hold-cycle re-emission, not new client demand
            # (LP-0MUIEO6IP0030CT3).
            if ev.chain_hold_cycle is None or ev.chain_hold_cycle <= 0:
                hourly_activity.setdefault(hour_key, Counter())["local_skip"] += 1
        if ev.kind in (
            "stream_error",
            "stream_finish_error",
            "slot_save_error",
            "backend_retry",
            "upstream_http_error",
            # Typed deterministic-400 errors (LP-0MW959HRZ00231FN, parent AC5):
            # their own taxonomy categories, never folded into
            # ``provider_exhausted`` (which is not an error event at all — it is
            # collected separately as client-visible exhaustion).
            "deterministic_client_error",
            "session_wedged",
        ):
            error_events.append(ev)
            continue
        if ev.kind == "local_dispatch":
            # Dispatch-attempt marker: consumed by the hourly counter above;
            # nothing else aggregates it (no session is attributed to these
            # lines — the echoed request body may itself contain ``session=``
            # text, which is why the parser extracts no fields).
            continue
        if ev.kind == "fallback":
            fallback_events.append(ev)
            continue
        if ev.kind == "dispatch_denied":
            dispatch_denied += 1
            dispatch_denied_events.append(ev)
            if ev.session:
                builders.setdefault(ev.session, _SessionBuilder(ev.session)).add(ev)
            continue
        if ev.kind == "routing_skip":
            if ev.chain_hold_cycle is not None and ev.chain_hold_cycle > 0:
                # Hold-cycle re-emission: keep out of every demand aggregate
                # (routing_skip_events, per-session routing_skips,
                # routing_skip_reason_counts) and record separately.
                hold_cycle_routing_skip_events.append(ev)
            else:
                routing_skip_events.append(ev)
                if ev.session:
                    routing_skips.setdefault(ev.session, []).append(ev)
                    builders.setdefault(ev.session, _SessionBuilder(ev.session)).add(ev)
            continue
        if ev.kind == "provider_context_skip":
            # Provider context-ceiling skip (LP-0MVMBM1Y3001TPRT): a skip, not a
            # stream/fallback event — it never contributes to request, token or
            # fallback-event counts. It is collected globally for the report's
            # provider-context breakdown and indexed by session so
            # ``_attribute_fallback`` can prefer this session's own line.
            provider_context_skip_events.append(ev)
            if ev.session:
                provider_context_skips.setdefault(ev.session, []).append(ev)
                builders.setdefault(ev.session, _SessionBuilder(ev.session)).add(ev)
            continue
        if ev.kind == "contention_dispatch":
            contention_dispatch_events.append(ev)
            continue
        if ev.kind == "contention_fallback_after_queue":
            contention_fallback_events.append(ev)
            continue
        if ev.kind == "local_admission_reserve_refusal":
            local_admission_reserve_refusals.append(ev)
            continue
        if ev.kind == "local_admission_guard":
            local_admission_events.append(ev)
            if ev.session and ev.new_tokens is not None:
                admission_guards.setdefault(ev.session, []).append(ev)
            continue
        if ev.kind == STATUS_REQUEST:
            status_request_events.append(ev)
            continue
        if ev.kind == "idle_admit":
            idle_admit_events.append(ev)
            continue
        if ev.kind == "residency_decision":
            residency_events.append(ev)
            continue
        if ev.kind == "slot_pool_exhausted":
            pool_exhausted_events.append(ev)
            continue
        if ev.kind == "local_eviction_after_acceptance":
            # Must precede nothing else: the parser classifies it as its own
            # kind (never as ``local_eviction``), so no prefix sharing leaks
            # these events into the tenancy bucket.
            eviction_after_acceptance_events.append(ev)
            continue
        if ev.kind == "prefill_deadline_exceeded":
            # LP-0MVOAQDB4002D56G: AC4 deadline-rate evidence. Kept out of
            # every other aggregate (it is not a routing skip, not an eviction
            # counter event) so existing keys keep their meaning.
            prefill_deadline_events.append(ev)
            continue
        if ev.kind == "provider_exhausted":
            provider_exhausted_events.append(ev)
            continue
        if ev.kind == "chain_hold":
            chain_hold_events.append(ev)
            continue
        if ev.kind == "chain_planned_unavailable":
            chain_planned_unavailable_events.append(ev)
            continue
        if ev.kind == "local_eviction":
            eviction_events.append(ev)
            continue
        if ev.kind in ("compaction_event", "compaction_backstop", "compaction_churn"):
            compaction_events.append(ev)
            continue
        if ev.kind == "ttft":
            ttft_events.append(ev)
            continue
        if ev.kind in ("stream_started", "stream_finished"):
            if not ev.session:
                unattributed += 1
                continue
            builder = builders.setdefault(ev.session, _SessionBuilder(ev.session))
            builder.add(ev)
            continue
        lines_skipped += 1

    if mode_map is not None:
        mode_map.transitions = sorted(mode_transitions)

    # Root-cause classification (LP-0MUQO82LJ008F1FS): every stream-level
    # error is attributed to a deterministic cause using the restart / mode
    # markers collected above. Non-stream errors keep ``root_cause=None``.
    for ev in error_events:
        ev.root_cause = classify_root_cause(ev, restart_signals)

    sessions: dict[str, SessionStats] = {}
    for sid, builder in builders.items():
        # Require at least one in-window stream *started* event (events have
        # already been window-filtered above).
        if not builder.started:
            continue
        sessions[sid] = _build_session(
            builder,
            routing_skips,
            fallback_events,
            schedule,
            mode_map,
            provider_context_skips,
            admission_guards,
        )

    busy = compute_busy_stats(
        local_stream_events,
        window_start,
        window_end,
        schedule,
        mode_map,
        ttft_events=local_ttft_events,
    )

    # M1 (LP-0MVGR2OXT0096OGK): attribute each in-window denial to its
    # decision-block guard reject and derive the pool-state verdict. Only
    # ``reject`` records can have refused a dispatch.
    denial_attributions = attribute_denials(
        dispatch_denied_events,
        (e for e in local_admission_events if e.decision == "reject"),
    )

    # Status-poll capacity signals (LP-0MVU8O4EL005IYP9 AC1.3): the events were
    # collected with the closed window filter above, so the half-open rule is
    # applied here — a poll exactly at ``window_end`` belongs to the next
    # window, matching the reference tool's ``[since, until)``. The stale count
    # and denominator come from the shared derivation so the nightly figure and
    # ``scripts/capacity_signal_verification.py`` cannot diverge.
    windowed_status_events = [
        ev
        for ev in status_request_events
        if capacity_signals.in_window(ev.ts, window_start, window_end)
    ]
    stale_count, stale_denominator = capacity_signals.tally_stale(
        ev.slots_stale for ev in windowed_status_events
    )
    # The ``capacity_hint`` distribution and saturated-without-live-work tally
    # (LP-0MVU8O9OC005YQU1 AC2.3) come from the same shared derivation the
    # reference tool uses, fed with the parser's typed live-work fields.
    hint_summary = capacity_signals.summarise_hints(
        (
            ev.capacity_hint,
            capacity_signals.live_local_work(
                ev.local_in_flight_requests,
                ev.local_active_query,
                ev.active_query,
            ),
        )
        for ev in windowed_status_events
    )
    capacity_signal_aggregate = StatusPollSignals(
        status_polls=len(windowed_status_events),
        slots_stale=stale_count,
        slots_stale_denominator=stale_denominator,
        slots_stale_rate=capacity_signals.stale_rate(
            stale_count, stale_denominator
        ),
        hints=hint_summary,
        first_poll_ts=(
            min(ev.ts for ev in windowed_status_events)
            if windowed_status_events
            else None
        ),
        last_poll_ts=(
            max(ev.ts for ev in windowed_status_events)
            if windowed_status_events
            else None
        ),
    )

    return AnalysisResult(
        window_start=window_start,
        window_end=window_end,
        sessions=sessions,
        fallback_events=fallback_events,
        routing_skip_events=routing_skip_events,
        dispatch_denied_count=dispatch_denied,
        unattributed_events=unattributed,
        lines_skipped=lines_skipped,
        total_lines=total_lines,
        dispatch_denied_events=dispatch_denied_events,
        error_events=error_events,
        contention_dispatch_events=contention_dispatch_events,
        contention_fallback_events=contention_fallback_events,
        local_admission_events=local_admission_events,
        local_admission_reserve_refusals=local_admission_reserve_refusals,
        routing_check_events=routing_check_events,
        status_request_events=status_request_events,
        capacity_signals=capacity_signal_aggregate,
        denial_attributions=denial_attributions,
        idle_admit_events=idle_admit_events,
        residency_events=residency_events,
        pool_exhausted_events=pool_exhausted_events,
        eviction_events=eviction_events,
        eviction_after_acceptance_events=eviction_after_acceptance_events,
        prefill_deadline_events=prefill_deadline_events,
        provider_exhausted_events=provider_exhausted_events,
        chain_hold_events=chain_hold_events,
        chain_planned_unavailable_events=chain_planned_unavailable_events,
        compaction_events=compaction_events,
        busy=busy,
        hourly_activity=hourly_activity,
        ttft_events=ttft_events,
        hold_cycle_routing_skip_events=hold_cycle_routing_skip_events,
        provider_context_skip_events=provider_context_skip_events,
        restart_events=restart_events,
        streams_finished=streams_finished,
        streams_without_usage=streams_without_usage,
        streams_without_usage_by_provider=streams_without_usage_by_provider,
        local_prompt_samples=local_prompt_samples,
        residency_attribution_lines=attribution_lines,
    )


# ---------------------------------------------------------------------------
# Performance-metric inputs (LP-0MW1BU9R5006C23N)
# ---------------------------------------------------------------------------
#
# One focused helper per scorecard metric input (parent LP-0MW0FU5Z6006A4P3,
# registry in ``performance_metrics.METRIC_REGISTRY``). Every helper draws on
# data the existing pipeline already produces — parsed proxy events
# (``log_parser``), llama-server eval timings (``llama_log_parser``) and the
# Prometheus GPU telemetry sampler (``gpu_busy``) — so no log field or parsing
# change is needed. No helper renders anything: the report sections are a
# separate work item, and this module's existing output is unchanged.
#
# **The never-mislead rule**: a helper returns ``None`` (rendered "n/a") when
# the window holds no usable samples, never ``0``. A genuine zero is returned
# as ``0.0`` (e.g. zero fallbacks in a window that served requests), because a
# measured zero and an absent measurement are different facts.

#: ``cache_state`` values the proxy emits on local dispatch lines
#: (``proxy/docs/routing.md``). ``restored`` (the ratio was seeded from a
#: persisted snapshot) counts in neither share, so ``warm + cold`` need not
#: reach 100 %.
CACHE_STATE_WARM = "warm"
CACHE_STATE_COLD = "cold"

#: Error kinds that mean a stream *ended* in error: the client-visible
#: synthetic terminal (``Stream finished: reason=error``) and an aborted
#: stream (``Stream error``). Non-terminal error kinds (``slot_save_error``,
#: ``backend_retry``, ``upstream_http_error``) are excluded — they are retries
#: or persistence failures, not a stream outcome.
STREAM_ERROR_KINDS = ("stream_error", "stream_finish_error")

#: Share of the effective per-slot context that counts as "pressure".
#:
#: Aligned with the context-size recommendation's
#: ``recommendations.CONTEXT_PRESSURE_RATIO`` (LP-0MWJOUYUL0005H95): a session
#: reaching 80 % of its own per-slot context is exactly the pressure the
#: report's "Context sizes approaching per-slot limits" recommendation flags.
#: The previous ``1.0`` threshold was structurally unreachable for *served*
#: local requests, because the large-context bypass routes oversized requests
#: away before they are served, so the scorecard row read ``0.0 %`` every
#: window.
CONTEXT_PRESSURE_THRESHOLD_RATIO = 0.80

PROMPT_CACHE_METRIC_ID = "prompt_cache_hit_ratio"
CONTEXT_PRESSURE_METRIC_ID = "context_pressure"
STREAM_ERROR_METRIC_ID = "stream_error_rate"
FALLBACK_RATE_METRIC_ID = "fallback_rate"


def _share_pct(part: int, whole: int) -> float | None:
    """``part`` as a percentage of ``whole`` (one decimal), ``None`` if empty."""
    if whole <= 0:
        return None
    return round(part / whole * 100.0, 1)


def _float_or_none(value: object) -> float | None:
    """Coerce *value* to a finite float (``None`` when it is not numeric)."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


@dataclass(frozen=True)
class PromptCacheStats:
    """Prompt-cache outcome of the window's local dispatches.

    ``median_cached_ratio`` medians the **measured** ratios only
    (``window_cached_ratio`` when ``window_ratio_basis=measured``, else
    ``cached_ratio`` when ``cache_ratio_basis=measured``): a prediction is not
    evidence, so a prediction-only window leaves it ``None`` (rendered ``n/a``)
    instead of a ``0.000`` that reads as "the cache stopped working"
    (LP-0MXHNAX6N000XIZ7, parent AC2/AC3). ``measured_samples`` and
    ``unmeasured_samples`` carry the provenance — ``unmeasured_reasons``
    names each reason (``predicted`` / ``unavailable`` / ``unrecorded``) and
    ``median_na_reason`` states why the median is absent, ``None`` when it is
    measured. ``samples`` stays the count of dispatches that logged a numeric
    ``cached_ratio=`` (measured or predicted), for existing readers.

    ``warm_share_pct`` / ``cold_share_pct`` are the shares of the samples that
    carried a ``cache_state=`` token, so a ``restored`` dispatch counts in
    neither. ``state_counts`` preserves every observed state (including
    ``unknown`` and future ones) so a new token is visible rather than
    silently folded into a known bucket.
    """

    metric_id: ClassVar[str] = PROMPT_CACHE_METRIC_ID

    samples: int
    median_cached_ratio: float | None
    stated_samples: int
    warm_share_pct: float | None
    cold_share_pct: float | None
    state_counts: tuple[tuple[str, int], ...] = ()
    measured_samples: int = 0
    unmeasured_samples: int = 0
    unmeasured_reasons: tuple[tuple[str, int], ...] = ()
    median_na_reason: str | None = None


#: Basis token the proxy stamps when a cache figure is a measurement
#: (``proxy/docs/routing.md``); anything else is a prediction or unavailable.
CACHE_RATIO_BASIS_MEASURED = "measured"

#: Reason recorded for a dispatch line that predates the provenance stamp: it
#: cannot be read as a measured ``0.0``, but nothing says what it was either.
CACHE_RATIO_BASIS_UNRECORDED = "unrecorded"


def _measured_cache_ratio(event: LogEvent) -> float | None:
    """The dispatch's measured prompt-cache ratio, ``None`` without one.

    The resolved window ratio wins when it is a measurement (it already folds
    in the observed prefill), else a ``cached_ratio`` explicitly stamped
    ``measured`` is used. A predicted or unavailable figure — and every line
    that predates the provenance fields — returns ``None``, never ``0.0``.
    """
    window_ratio = _float_or_none(getattr(event, "window_cached_ratio", None))
    if (
        getattr(event, "window_ratio_basis", None) == CACHE_RATIO_BASIS_MEASURED
        and window_ratio is not None
    ):
        return window_ratio
    cached_ratio = _float_or_none(getattr(event, "cached_ratio", None))
    if (
        getattr(event, "cache_ratio_basis", None) == CACHE_RATIO_BASIS_MEASURED
        and cached_ratio is not None
    ):
        return cached_ratio
    return None


def _unmeasured_cache_reason(event: LogEvent) -> str:
    """Why *event* carries no measured ratio today."""
    return str(
        getattr(event, "cache_ratio_basis", None)
        or getattr(event, "window_ratio_basis", None)
        or CACHE_RATIO_BASIS_UNRECORDED
    )


def prompt_cache_stats(events: Iterable[LogEvent]) -> PromptCacheStats | None:
    """Prompt-cache hit ratio over already-parsed local dispatch lines.

    *events* are the in-window TTFT events (``AnalysisResult.ttft_events``): the
    local ``dispatch_first_byte_ms=`` line is the only one that carries
    ``cached_ratio=`` / ``cache_state=`` / the provenance fields, and remote
    ``ttft_seconds=`` lines parse to ``None`` for all of them (they are ignored
    rather than counted as unmeasured). Returns ``None`` when the window carries
    no cache evidence at all.
    """
    ratios: list[float] = []
    measured_ratios: list[float] = []
    states: Counter = Counter()
    unmeasured_reasons: Counter = Counter()
    unmeasured = 0
    for event in events:
        ratio = _float_or_none(getattr(event, "cached_ratio", None))
        state = getattr(event, "cache_state", None)
        has_evidence = bool(
            ratio is not None
            or state
            or getattr(event, "window_cached_ratio", None) is not None
            or getattr(event, "window_ratio_basis", None)
            or getattr(event, "cache_ratio_basis", None)
        )
        if not has_evidence:
            continue
        if ratio is not None:
            ratios.append(ratio)
        if state:
            states[str(state)] += 1
        measured_ratio = _measured_cache_ratio(event)
        if measured_ratio is None:
            unmeasured += 1
            unmeasured_reasons[_unmeasured_cache_reason(event)] += 1
        else:
            measured_ratios.append(measured_ratio)
    if not ratios and not states and not unmeasured:
        return None
    stated = sum(states.values())
    median_ratio = _interpolated_percentile(sorted(measured_ratios), 50)
    reasons = tuple(sorted(unmeasured_reasons.items()))
    median_na_reason = None
    if median_ratio is None:
        stated_reasons = ", ".join(f"{reason} {count}" for reason, count in reasons)
        median_na_reason = (
            "no measured prompt-cache ratio in the window "
            f"(0 measured, {unmeasured} unmeasured"
            f"{': ' + stated_reasons if stated_reasons else ''})"
        )
    return PromptCacheStats(
        samples=len(ratios),
        # ``cached_ratio`` is logged to two decimals; three keeps the median
        # faithful instead of collapsing it onto a tenth.
        median_cached_ratio=(
            round(median_ratio, 3) if median_ratio is not None else None
        ),
        stated_samples=stated,
        warm_share_pct=_share_pct(states.get(CACHE_STATE_WARM, 0), stated),
        cold_share_pct=_share_pct(states.get(CACHE_STATE_COLD, 0), stated),
        state_counts=tuple(sorted(states.items())),
        measured_samples=len(measured_ratios),
        unmeasured_samples=unmeasured,
        unmeasured_reasons=reasons,
        median_na_reason=median_na_reason,
    )


def local_busy_pct(busy: BusyStats | None) -> float | None:
    """Log-derived local busy percentage (``dispatch → finish`` union).

    Returns ``None`` when the window has no local traffic (``busy`` is
    ``None``) — never ``0``, which would read as a measured idle window.
    """
    if busy is None or busy.window_seconds <= 0:
        return None
    return round(busy.busy_pct, 1)


def gpu_busy_pct(gpu: object | None) -> float | None:
    """Attributable GPU-computing percentage (power ≥ 90 W and a busy local slot).

    The one reported GPU-activity figure, produced only by
    ``scripts/gpu_utilisation.py`` (via :mod:`gpu_busy`): the share of the
    window's expected 15 s instants on which our local model kept the GPU
    computing. Unobserved time is neither idle nor busy and cannot inflate the
    figure. ``None`` when the Prometheus query failed or no GPU result was
    collected.
    """
    value = _float_or_none(getattr(gpu, "busy_pct", None))
    return round(value, 1) if value is not None else None


def ttft_p90_ms(
    events: Iterable[LogEvent], *, include_remote: bool = False
) -> float | None:
    """p90 time to first token in milliseconds.

    The scorecard metric is the **local** p90 (dispatch → first byte), so
    remote ``ttft_seconds=`` samples are excluded unless *include_remote* is
    set. Events without a ``ttft_ms`` (pre-field rotated logs) are skipped;
    ``None`` when no sample remains.
    """
    values = [
        float(event.ttft_ms)
        for event in events
        if getattr(event, "ttft_ms", None) is not None
        and (
            include_remote
            or getattr(event, "ttft_source", None) in (None, "local")
        )
    ]
    if not values:
        return None
    return _percentile(sorted(values), 90)


def _speed_median(speed: object | None, kind: str) -> float | None:
    """Median tok/s of a llama-server speed statistic's all-buckets row."""
    buckets = getattr(speed, kind, None)
    if not isinstance(buckets, Mapping):
        return None
    bucket = buckets.get(SPEED_TOTAL_BUCKET)
    return _float_or_none(getattr(bucket, "median", None))


def decode_median_tok_s(speed: object | None) -> float | None:
    """Median decode speed (tok/s) from the llama-server eval timings."""
    return _speed_median(speed, "decode")


def prompt_eval_median_tok_s(speed: object | None) -> float | None:
    """Median prompt-eval (prefill) speed (tok/s) from the eval timings."""
    return _speed_median(speed, "prompt_eval")


@dataclass(frozen=True)
class StreamErrorRate:
    """Share of terminal stream events that ended in error."""

    metric_id: ClassVar[str] = STREAM_ERROR_METRIC_ID

    errored: int
    completed: int
    share_pct: float | None
    by_kind: tuple[tuple[str, int], ...] = ()


def stream_error_rate(summary: AnalysisResult) -> StreamErrorRate | None:
    """Share of streams ending in error (percent).

    Numerator: terminal error events (:data:`STREAM_ERROR_KINDS`); denominator:
    those plus every completed ``Stream finished`` line in the window (with or
    without measured usage). Both counts are per **terminal log line**, so a
    stream that logged both an abort and a synthetic error terminal is counted
    twice — the pairing of those two lines is not recoverable from the log.
    Returns ``None`` when the window holds no stream outcome at all.
    """
    kinds: Counter = Counter(
        event.kind
        for event in summary.error_events
        if event.kind in STREAM_ERROR_KINDS
    )
    errored = sum(kinds.values())
    completed = summary.streams_finished + summary.streams_without_usage
    total = errored + completed
    if total <= 0:
        return None
    return StreamErrorRate(
        errored=errored,
        completed=completed,
        share_pct=_share_pct(errored, total),
        by_kind=tuple(sorted(kinds.items())),
    )


@dataclass(frozen=True)
class FallbackRate:
    """Fallback rate (percent of requests) and the dominant fallback reason."""

    metric_id: ClassVar[str] = FALLBACK_RATE_METRIC_ID

    fallbacks: int
    requests: int
    share_pct: float | None
    dominant_reason: str | None
    reason_counts: tuple[tuple[str, int], ...] = ()


def fallback_rate(summary: AnalysisResult) -> FallbackRate | None:
    """Fallback rate plus the dominant fallback reason.

    Same numerator and denominator as the report header (fallback events over
    total requests), so the scorecard and the header can never disagree. The
    dominant reason is the most frequent ``reason=`` on in-window fallback
    events; a tie is broken alphabetically for determinism. Returns ``None``
    only when the window served no requests (no denominator); a window with
    requests and no fallbacks is a measured ``0.0 %``.
    """
    requests = summary.total_requests
    if requests <= 0:
        return None
    counts = summary.fallback_reason_counts
    dominant = (
        sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]
        if counts
        else None
    )
    fallbacks = len(summary.fallback_events)
    return FallbackRate(
        fallbacks=fallbacks,
        requests=requests,
        share_pct=_share_pct(fallbacks, requests),
        dominant_reason=dominant,
        reason_counts=tuple(sorted(counts.items())),
    )


def contention_denials_per_hour(summary: AnalysisResult) -> float | None:
    """Slot-contention dispatch denials per hour over the analysis window.

    ``local_dispatch_denied`` events normalised by the window length (exactly
    the figure the contention section reports). Returns ``None`` when the
    window has no positive length — there is no rate to compute, and ``0``
    would claim a measured zero.
    """
    hours = (summary.window_end - summary.window_start).total_seconds() / 3600.0
    if hours <= 0:
        return None
    return round(summary.dispatch_denied_count / hours, 2)


def prefill_eta_pairs(
    summary: AnalysisResult,
) -> list[tuple[float, float]]:
    """Matched ``(predicted_s, observed_s)`` prefill-ETA pairs.

    Joins each local dispatch's first byte to the ETA the admission guard
    priced for that same dispatch: predicted = the guard record's
    ``eta_prefill_s`` (the own-prefill term, not ``projected_wait_s``), observed
    = that dispatch's ``dispatch_to_first_byte_ms``, joined on the ``session=``
    identifier both lines carry. The pairing rules mirror the report's matched
    accuracy figure (``reporting._matched_prefill_eta``):

    - a dispatch with no matching guard record is unmatched and never folded
      in, and a later first byte in a session whose guard *enforced* a refusal
      belongs to another request, so those guard records are not candidates;
    - guard records whose priced ETA is ``0`` are not estimates and are
      skipped;
    - each dispatch takes the guard decision at or before its timestamp,
      falling back to the earliest recorded decision for that session.
    """
    guards: dict[str, list[tuple[datetime, float]]] = {}
    for event in getattr(summary, "local_admission_events", []) or []:
        session = getattr(event, "session", None)
        eta = _float_or_none(getattr(event, "eta_prefill_s", None))
        if not session or eta is None or eta <= 0.0:
            continue
        if getattr(event, "enforced", None) == "true":
            continue
        guards.setdefault(session, []).append((event.ts, eta))
    for entries in guards.values():
        entries.sort(key=lambda item: item[0])

    pairs: list[tuple[float, float]] = []
    for event in getattr(summary, "ttft_events", []) or []:
        if getattr(event, "ttft_source", None) not in (None, "local"):
            continue
        service_ms = _float_or_none(
            getattr(event, "dispatch_to_first_byte_ms", None)
        )
        session = getattr(event, "session", None)
        if service_ms is None or service_ms <= 0.0:
            continue
        candidates = guards.get(session) if session else None
        if not candidates:
            continue
        chosen = candidates[0]
        for candidate in candidates:
            if candidate[0] <= event.ts:
                chosen = candidate
        pairs.append((chosen[1], service_ms / 1000.0))
    return pairs


def prefill_eta_accuracy(summary: AnalysisResult) -> float | None:
    """Median **absolute relative error** of the prefill ETA, in percent.

    ``median(|predicted − observed| / observed × 100)`` over the matched pairs
    of :func:`prefill_eta_pairs`, using the module's shared percentile
    convention. ``None`` when no dispatch pairs with a guard record (the guard
    is inert for uncalibrated buckets and logs nothing in inactive observe
    mode), never ``0``.

    Note for the scorecard: this figure is an *error*, so **lower is better**.
    The scorecard records it as-is (LP-0MWJOUZG9008Q4RG):
    ``performance_metrics.METRIC_REGISTRY`` declares ``prefill_eta_accuracy``
    lower-is-better and its label/detail copy present the median absolute
    relative error rather than an accuracy percentage.
    """
    errors = [abs(predicted - observed) / observed * 100.0
              for predicted, observed in prefill_eta_pairs(summary)
              if observed > 0.0]
    if not errors:
        return None
    return _percentile(sorted(errors), 50)


def prefill_eta_accuracy_p90(summary: AnalysisResult) -> float | None:
    """90th-percentile **absolute relative error** of the prefill ETA, in %.

    Companion to :func:`prefill_eta_accuracy` (LP-0MWRQ6LSV009DVP4 AC4): the
    same matched-pair error population and the module's shared percentile
    convention, so the p90 tail the report quotes is derived exactly as the
    p50 is. ``None`` when no dispatch pairs with a guard record — never ``0``.
    """
    errors = [abs(predicted - observed) / observed * 100.0
              for predicted, observed in prefill_eta_pairs(summary)
              if observed > 0.0]
    if not errors:
        return None
    return _percentile(sorted(errors), 90)


def prefill_eta_basis_share(summary: AnalysisResult) -> dict[str, object]:
    """Measured-vs-predicted basis split of ETA-priced admissions.

    LP-0MWRQ6LSV009DVP4 AC3: makes the share of ETA-priced admissions whose
    ``new_tokens`` price was backed by a **measurement** visible, so the
    2.3 %-measured baseline can be compared before and after the change
    without ad-hoc log archaeology.

    Counts every *admitted* guard record that carried a positive priced ETA
    (``eta_prefill_s > 0``) and was not an enforced refusal — the population
    ``prefill_eta_accuracy`` scores. ``unknown`` covers lines that predate the
    ``eta_pricing_basis=`` field (never re-labelled ``predicted``).
    ``measured_share_pct`` is ``measured / (measured + predicted)`` (the
    lines we can classify); ``None`` when neither basis was observed, so an
    empty window renders ``n/a`` rather than a fabricated ``0``.
    """
    counts = {"measured": 0, "predicted": 0, "credited": 0, "unknown": 0}
    for event in getattr(summary, "local_admission_events", []) or []:
        eta = _float_or_none(getattr(event, "eta_prefill_s", None))
        if eta is None or eta <= 0.0:
            continue
        if getattr(event, "enforced", None) == "true":
            continue
        # Cross-session measured-prefix credit (LP-0MWRWBPFV00339XP AC7): its
        # own bucket, distinct from measured (per-session residency) and
        # predicted. A line without the additive field never lands here.
        if getattr(event, "cache_ratio_source", None) == "measured_prefix":
            counts["credited"] += 1
            continue
        basis = getattr(event, "eta_pricing_basis", None)
        if basis not in counts:
            basis = "unknown"
        counts[basis] += 1
    total = sum(counts.values())
    classified = counts["measured"] + counts["predicted"]
    credited_denominator = classified + counts["credited"]
    return {
        "measured": counts["measured"],
        "predicted": counts["predicted"],
        "credited": counts["credited"],
        "unknown": counts["unknown"],
        "total": total,
        "measured_share_pct": (
            round(counts["measured"] / classified * 100.0, 1)
            if classified
            else None
        ),
        "credited_share_pct": (
            round(counts["credited"] / credited_denominator * 100.0, 1)
            if credited_denominator
            else None
        ),
    }


def per_slot_context_limit(
    session: SessionStats | None,
    config: Mapping | None = None,
    mode_map: bucketing.ModeScheduleMap | None = None,
) -> float | None:
    """Effective per-slot context (tokens) for a session's requests.

    The same clamp the context-size recommendation applies: the session's own
    profile context (``SessionStats.ctx_size``, or the mode profile's
    ``local_model_ctx_size`` when the schedule did not pin one, or the config's
    ``local_model_ctx_size``) divided by the session's slot count. ``None``
    when either half is unknown — an unclamped threshold would be a fabricated
    limit.
    """
    if session is None or not session.slots or session.slots <= 0:
        return None
    ctx = _float_or_none(session.ctx_size)
    if ctx is None and mode_map is not None and session.bucket:
        ctx = _float_or_none(mode_map.ctx_for(session.bucket))
    if ctx is None and config:
        ctx = _float_or_none(config.get("local_model_ctx_size"))
    if not ctx or ctx <= 0:
        return None
    return ctx / float(session.slots)


@dataclass(frozen=True)
class ContextPressureStats:
    """Share of sessions at or above the effective per-slot context threshold.

    ``thresholds`` lists the distinct per-slot limits (rounded tokens) the
    measured sessions were compared against, so a mixed-mode window makes the
    different eras visible. ``unknown_threshold_samples`` counts sessions whose
    peak context is known but whose per-slot limit (and therefore profile)
    could not be resolved: they are excluded from the share rather than
    measured against a guessed limit.
    """

    metric_id: ClassVar[str] = CONTEXT_PRESSURE_METRIC_ID

    samples: int
    at_or_above: int
    share_pct: float | None
    thresholds: tuple[int, ...] = ()
    unknown_threshold_samples: int = 0


def context_pressure(
    summary: AnalysisResult,
    config: Mapping | None = None,
    mode_map: bucketing.ModeScheduleMap | None = None,
    *,
    threshold_ratio: float = CONTEXT_PRESSURE_THRESHOLD_RATIO,
) -> ContextPressureStats | None:
    """Share of sessions at or above the effective per-slot context threshold.

    Each session's peak context (``SessionStats.max_context_size``) is compared
    with **its own** :func:`per_slot_context_limit` (scaled by
    *threshold_ratio*), because the fast and cheap profiles pin different slot
    geometries. This is the population the report's "Context sizes approaching
    per-slot limits" recommendation already measures
    (``recommendations.CONTEXT_PRESSURE_RATIO``). The served requests' own
    prompt sizes cannot show it: the large-context bypass routes oversized
    requests away, so a served local request never reaches the per-slot ceiling.

    ``performance_metrics.METRIC_REGISTRY`` names this sampled input as the
    per-session peak context against each session's effective per-slot
    context (``local_model_ctx_size / active slots``), so the metric and its
    copy describe the same population. Returns ``None`` when no session has a
    resolvable limit ("n/a", never a fabricated ``0``).
    """
    at_or_above = 0
    measured = 0
    unknown = 0
    thresholds: set[int] = set()
    for session in summary.sessions.values():
        peak = _float_or_none(getattr(session, "max_context_size", None))
        if peak is None:
            continue
        limit = per_slot_context_limit(session, config, mode_map)
        if limit is None:
            unknown += 1
            continue
        measured += 1
        thresholds.add(round(limit))
        if peak >= limit * threshold_ratio:
            at_or_above += 1
    if not measured:
        return None
    return ContextPressureStats(
        samples=measured,
        at_or_above=at_or_above,
        share_pct=_share_pct(at_or_above, measured),
        thresholds=tuple(sorted(thresholds)),
        unknown_threshold_samples=unknown,
    )


@dataclass(frozen=True)
class SessionLocalityStats:
    """Session start/end locality over sessions whose first turn was local.

    A session "started locally" when its first turn's provider is ``local``;
    it "ended locally" or "ended remote" according to its last turn's
    provider. Shares are of the started-locally sessions and are ``None``
    when no session started locally (never a fabricated ``0``).
    """

    started_local: int
    ended_local: int
    ended_remote: int
    ended_local_share_pct: float | None
    ended_remote_share_pct: float | None


def session_locality(summary: AnalysisResult) -> SessionLocalityStats:
    """Start/end locality classification over the window's sessions."""
    started_local = [
        session
        for session in summary.sessions.values()
        if session.initial_provider == LOCAL_PROVIDER
    ]
    ended_local = sum(
        1 for session in started_local if session.final_provider == LOCAL_PROVIDER
    )
    ended_remote = sum(
        1
        for session in started_local
        if session.final_provider
        and session.final_provider != LOCAL_PROVIDER
    )
    total = len(started_local)
    if total == 0:
        return SessionLocalityStats(0, 0, 0, None, None)
    return SessionLocalityStats(
        started_local=total,
        ended_local=ended_local,
        ended_remote=ended_remote,
        ended_local_share_pct=round(ended_local / total * 100.0, 1),
        ended_remote_share_pct=round(ended_remote / total * 100.0, 1),
    )


def performance_metric_inputs(
    summary: AnalysisResult,
    config: Mapping | None = None,
    mode_map: bucketing.ModeScheduleMap | None = None,
) -> dict[str, float | None]:
    """One window actual per scorecard metric, keyed by registry metric id.

    The dict has exactly the keys of
    ``performance_metrics.METRIC_REGISTRY``; ``None`` means "n/a" for that
    metric and must never be recorded as ``0``. The richer per-metric detail
    (dominant fallback reason, cache shares, threshold mix) comes from the
    individual helpers — this roll-up carries only the scalar the scorecard
    compares against its target.
    """
    cache = prompt_cache_stats(summary.ttft_events)
    pressure = context_pressure(summary, config, mode_map)
    errors = stream_error_rate(summary)
    fallbacks = fallback_rate(summary)
    local_tokens = summary.local_tokens
    locality = session_locality(summary)
    return {
        "gpu_busy": gpu_busy_pct(summary.gpu_busy),
        "fallback_rate": fallbacks.share_pct if fallbacks is not None else None,
        "decode_speed": decode_median_tok_s(summary.speed),
        "prompt_eval_speed": prompt_eval_median_tok_s(summary.speed),
        "time_to_first_token": ttft_p90_ms(summary.ttft_events),
        "stream_error_rate": errors.share_pct if errors is not None else None,
        "context_pressure": pressure.share_pct if pressure is not None else None,
        "prompt_cache_hit_ratio": (
            cache.median_cached_ratio if cache is not None else None
        ),
        "contention_denials_per_hour": contention_denials_per_hour(summary),
        "prefill_eta_accuracy": prefill_eta_accuracy(summary),
        "local_tokens_input": (
            float(local_tokens[0]) if local_tokens is not None else None
        ),
        "local_tokens_output": (
            float(local_tokens[1]) if local_tokens is not None else None
        ),
        "sessions_started_local_ended_local": locality.ended_local_share_pct,
        "sessions_started_local_ended_remote": locality.ended_remote_share_pct,
    }
