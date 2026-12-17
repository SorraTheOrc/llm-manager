#!/usr/bin/env python3
"""Attribute the residual unmeasured residency decisions to a mechanism.

LP-0MX5CMQY1005FDLM AC1/AC2. The usage report shows two large unmeasured
shares of ``routing_resident_prefix`` decisions — ``measurement=unavailable:
stale_view`` and ``measurement=unavailable:no_prior_measurement`` — that the
residency ladder cannot see and that a bare count cannot attribute. This tool
joins each observation to the log evidence that explains it and emits exactly
one class per observation from a closed vocabulary, never dropping an
unmatched observation.

The red-first contract (fixtures, vocabularies, precedence and output shape)
is pinned by ``tests/test_attribute_residency_residuals.py``
(LP-0MXBECLGL001KDJH); the classifier implementation landed in
LP-0MXBECM5500583EP, which removed the strict ``xfail`` markers there.

``stale_view`` classes
    One per ``routing_resident_prefix`` line with
    ``measurement=unavailable:stale_view``:

    ``no_snapshot``
        No successful ``/slots`` sample had been taken
        (``_last_slot_details_at <= 0``): the nearest ``status_request`` sample
        in the correlation window reports ``slots_snapshot_source=none`` /
        ``slots_snapshot_age_seconds=None`` and no earlier sample in the
        corpus reported a numeric age.
    ``child_port_fallback``
        The decision coincides (within the correlation window) with a
        ``slots_child_port_unavailable`` fallback line — the child-port
        discovery hypothesis (AC2).
    ``refresh_stalled``
        The snapshot aged far beyond one poll cycle: the age at decision time
        is in the ``10-60s`` or ``>60s`` band — consecutive failed/slow polls
        never advanced ``_last_slot_details_at``.
    ``ttl_ceiling``
        A snapshot existed and its age at decision time is in the ``5-10s``
        band: the deliberate ``RESIDENCY_SNAPSHOT_MAX_AGE_SECONDS`` (5.0 s)
        ceiling, not a refresh failure.
    ``unclassified``
        No corroborating evidence within the correlation window. Counted and
        reported, never dropped or raised.

``no_prior_measurement`` classes
    One per session that logged ``measurement=unavailable:
    no_prior_measurement``:

    ``capture_disabled``
        ``local_measured_cache_abort_enabled`` off
        (``prompt_progress_capture_skipped ... reason=capture_disabled``).
    ``cleared_by_reclaim``
        A measurement existed and was cleared after it was captured
        (``local_eviction`` — including ``tenancy_lease_expired`` — a
        different session taking the slot, session invalidation or a model
        switch).
    ``no_progress_event``
        A streaming local dispatch ran but emitted no
        ``prefill_progress_measured`` event (a fully-warm prefix emits no
        progress).
    ``never_streamed``
        Every local dispatch for the session was non-streaming, so
        ``inject_return_progress`` never armed capture.
    ``first_turn_only``
        A single such decision with no prior local dispatch for the session.
    ``unclassified``
        As above: no corroborating evidence, counted and reported.

Precedence (AC4)
    When several signals apply, the first match in the documented order wins.
    The orders are exported as :data:`STALE_VIEW_PRECEDENCE` and
    :data:`NO_PRIOR_PRECEDENCE`; ``unclassified`` is always last and a class
    with no evidence never outranks one with evidence. In particular a stalled
    refresh that also has a coinciding ``slots_child_port_unavailable`` line
    classifies as ``child_port_fallback`` (the causal mechanism outranks the
    stalled-refresh symptom), while its age band still records the magnitude.

Correlation window
    Evidence is joined to an observation inside
    :data:`CORRELATION_WINDOW_SECONDS` (60 s): the nearest preceding
    ``status_request`` sample with a numeric ``slots_snapshot_age_seconds``
    gives the age (aged by the elapsed time to the decision), and a
    ``slots_child_port_unavailable`` line within the window is a coinciding
    fallback.

Output shape (AC5)
    :func:`attribute` returns a JSON-serialisable mapping::

        {
          "stale_view": {
            "decisions": int,
            "by_class": {<class>: int},        # every STALE_VIEW_CLASSES key
            "by_age_band": {<band>: int},      # every STALE_VIEW_AGE_BANDS key
            "rows": [...]                      # only when include_rows=True
          },
          "no_prior": {
            "decisions": int,
            "sessions": int,
            "by_class": {<class>: int},        # every NO_PRIOR_CLASSES key
            "by_session": {<session>: {<class>: int}},
            "rows": [...]                      # only when include_rows=True
          },
          "unclassified_total": int
        }

    A stale_view row carries ``ts``, ``session``, ``class``, ``age_band``,
    ``snapshot_age_seconds`` and ``child_port_fallback``; a no_prior row
    carries ``ts``, ``session`` and ``class``.

CLI::

    python3 attribute_residency_residuals.py \\
        --log-dir <dir> [--start 'YYYY-MM-DD HH:MM:SS'] \\
        [--until 'YYYY-MM-DD HH:MM:SS'] [--json] [--rows]

The CLI scans ``<log-dir>/proxy.log*`` (plain and gzipped, rotation-aware)
and prints JSON with ``--json`` or a Markdown summary otherwise.
"""

from __future__ import annotations

import argparse
import bisect
import glob
import gzip
import json
import re
from collections import Counter
from datetime import datetime, timedelta

DEFAULT_LOG_DIR = "/var/log/llama-proxy"

#: Mirrors ``proxy.residency.RESIDENCY_SNAPSHOT_MAX_AGE_SECONDS``: the
#: deliberate freshness ceiling of the residency view.
RESIDENCY_SNAPSHOT_MAX_AGE_SECONDS = 5.0

#: Evidence-join window around a decision, in seconds.
CORRELATION_WINDOW_SECONDS = 60.0

UNCLASSIFIED = "unclassified"

#: Closed vocabulary for ``measurement=unavailable:stale_view`` decisions.
STALE_VIEW_CLASSES = (
    "no_snapshot",
    "ttl_ceiling",
    "refresh_stalled",
    "child_port_fallback",
    "unclassified",
)

#: Closed vocabulary for sessions logging ``no_prior_measurement``.
NO_PRIOR_CLASSES = (
    "first_turn_only",
    "never_streamed",
    "no_progress_event",
    "cleared_by_reclaim",
    "capture_disabled",
    "unclassified",
)

#: Closed vocabulary for the stale_view age-band breakdown. ``no_snapshot`` is
#: the band for a decision with no snapshot at all; ``unknown`` is the band for
#: an observation with no corroborating age sample in the correlation window.
STALE_VIEW_AGE_BANDS = (
    "no_snapshot",
    "5-10s",
    "10-60s",
    ">60s",
    "unknown",
)

#: Refresh-outcome values from the decision-line provenance field
#: (``residency_refresh_outcome=``, LP-0MXBECMTA006JU7R) plus ``unrecorded``
#: for lines that predate it.
STALE_VIEW_REFRESH_OUTCOMES = (
    "fresh",
    "aged",
    "absent",
    "poll_failed",
    "poll_timeout",
    "poll_skipped",
    "unrecorded",
)

#: Documented precedence: the first matching class wins (AC4).
STALE_VIEW_PRECEDENCE = (
    "no_snapshot",
    "child_port_fallback",
    "refresh_stalled",
    "ttl_ceiling",
    "unclassified",
)

#: Documented precedence for the per-session no_prior classes (AC4).
NO_PRIOR_PRECEDENCE = (
    "capture_disabled",
    "cleared_by_reclaim",
    "no_progress_event",
    "never_streamed",
    "first_turn_only",
    "unclassified",
)


#: Log line shape: ``%Y-%m-%d %H:%M:%S,%f - LEVEL - message``.
_LINE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+ - \w+ - (.*)$")
_STATUS_AGE_RE = re.compile(r"\bslots_snapshot_age_seconds=([\d.]+|None)\b")
_SESSION_RE = re.compile(r"\bsession=(\S+)")
_PROVIDER_RE = re.compile(r"\bprovider=(\S+)")
_REASON_RE = re.compile(r"\breason=([A-Za-z_]+)")
_OUTCOME_RE = re.compile(r"\boutcome=([A-Za-z_]+)")
_RETURN_PROGRESS_RE = re.compile(r"\breturn_progress=(true|false)")
_STREAM_RE = re.compile(r"\bstream=(true|false)")
_RESIDENCY_AGE_RE = re.compile(r"\bresidency_snapshot_age_s=([\d.]+|none)\b")
_RESIDENCY_OUTCOME_RE = re.compile(
    r"\bresidency_refresh_outcome=([A-Za-z_]+)\b"
)

_MEASUREMENT_STALE_VIEW = "measurement=unavailable:stale_view"
_MEASUREMENT_NO_PRIOR = "measurement=unavailable:no_prior_measurement"

#: Cheap substring gate applied before the timestamp regex, so a 100 MB
#: corpus is scanned with a handful of ``in`` tests per line.
_LINE_TOKENS = (
    "routing_resident_prefix",
    "status_request",
    "slots_child_port_unavailable",
    "local_dispatch_outcome",
    "prefill_progress_measured",
    "prompt_progress_capture_skipped",
    "prompt_progress_outbound",
    "local_eviction ",
    "Stream started:",
    "Mode scheduler: applied",
    "Grandfathering:",
    "Mode-switch restart spawned:",
    "restart_services: router-mode restart complete",
)

#: Global log markers that invalidate every session's captured measurement:
#: a mode switch or a proxy restart resets the in-memory measured state, so a
#: measurement captured before the marker is "cleared" for every session.
#: (No per-session ``_invalidate_session_and_slot`` marker exists in the log
#: grammar; a session invalidation that reclaims the slot is logged as a
#: ``local_eviction`` for the evicted session and is already covered.)
_CLEAR_MARKERS = (
    "Mode scheduler: applied scheduled mode",
    "Grandfathering:",
    "Mode-switch restart spawned:",
    "restart_services: router-mode restart complete",
)

#: A ``local_dispatch_outcome`` value that records an attempt at a local
#: dispatch. ``outcome=remote`` lines are remote dispatches of the same
#: request and never armed capture, so they are not local-dispatch evidence.
_LOCAL_OUTCOMES = ("local_accepted", "local_refused")


def _parse_ts(line: str) -> tuple[datetime, str] | None:
    match = _LINE_RE.match(line)
    if match is None:
        return None
    try:
        return datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S"), match.group(2)
    except ValueError:
        return None


def _session_of(msg: str) -> str:
    match = _SESSION_RE.search(msg)
    return match.group(1) if match else ""


def _iter_log_lines(log_dir: str):
    """Yield every line of ``<log_dir>/proxy.log*`` (plain and gzipped)."""
    for path in sorted(glob.glob(f"{log_dir}/proxy.log*")):
        if path.endswith(".gz"):
            handle = gzip.open(path, "rt", encoding="utf-8", errors="replace")
        else:
            handle = open(path, encoding="utf-8", errors="replace")
        try:
            yield from handle
        finally:
            handle.close()


def is_evidence_line(line: str) -> bool:
    """True when *line* is one of the lines the classifier joins on."""
    return any(token in line for token in _LINE_TOKENS)


def _extract_snapshot_age(msg: str) -> tuple[float | None, bool]:
    match = _RESIDENCY_AGE_RE.search(msg)
    if match is None:
        return None, False
    raw = match.group(1)
    if raw == "none":
        return None, True
    try:
        return float(raw), True
    except ValueError:
        return None, True


def _extract_refresh_outcome(msg: str) -> str | None:
    match = _RESIDENCY_OUTCOME_RE.search(msg)
    return match.group(1) if match else None


def stale_observation(
    ts: datetime, session: str, raw: str | None = None
) -> dict:
    """Build a ``stale_view`` observation, reading provenance from *raw*."""
    age: float | None = None
    age_present = False
    outcome: str | None = None
    if raw:
        age, age_present = _extract_snapshot_age(raw)
        outcome = _extract_refresh_outcome(raw)
    return {
        "ts": ts,
        "session": session or "",
        "snapshot_age": age,
        "snapshot_age_present": age_present,
        "refresh_outcome": outcome,
    }


def no_prior_observation(ts: datetime, session: str) -> dict:
    return {"ts": ts, "session": session or ""}


def empty_evidence() -> dict:
    """An empty evidence mapping with every key :func:`attribute_evidence` reads."""
    return {
        "status_samples": [],
        "child_port_times": [],
        "stale_observations": [],
        "no_prior_observations": [],
        "dispatches": {},
        "measured": {},
        "capture_disabled": {},
        "evictions": {},
        "streaming": {},
        "clear_markers": [],
    }


def collect_evidence(lines) -> dict:
    """Scan log *lines* and gather every evidence list the classifier joins.

    Shared by :func:`_collect` (the CLI's log-directory scan) and the report,
    which feeds the already-parsed evidence lines it retained during
    aggregation — one collection definition, never a parallel parser.
    """
    collected = empty_evidence()
    status_samples = collected["status_samples"]
    child_port_times = collected["child_port_times"]
    stale_observations = collected["stale_observations"]
    no_prior_observations = collected["no_prior_observations"]
    dispatches = collected["dispatches"]
    measured = collected["measured"]
    capture_disabled = collected["capture_disabled"]
    evictions = collected["evictions"]
    streaming = collected["streaming"]
    clear_markers = collected["clear_markers"]

    for line in lines:
        if len(line) < 24 or not line[:4].isdigit():
            continue
        if not is_evidence_line(line):
            continue
        parsed = _parse_ts(line)
        if parsed is None:
            continue
        ts, msg = parsed

        if msg.startswith("routing_resident_prefix "):
            if _MEASUREMENT_STALE_VIEW in msg:
                stale_observations.append(
                    stale_observation(ts, _session_of(msg), raw=msg)
                )
            elif _MEASUREMENT_NO_PRIOR in msg:
                no_prior_observations.append(
                    no_prior_observation(ts, _session_of(msg))
                )
        elif msg.startswith("status_request "):
            age: float | None = None
            raw_age = _STATUS_AGE_RE.search(msg)
            if raw_age is not None and raw_age.group(1) != "None":
                try:
                    age = float(raw_age.group(1))
                except ValueError:
                    age = None
            status_samples.append((ts, age))
        elif "slots_child_port_unavailable" in msg:
            child_port_times.append(ts)
        elif msg.startswith("local_dispatch_outcome "):
            outcome_match = _OUTCOME_RE.search(msg)
            outcome = outcome_match.group(1) if outcome_match else ""
            session = _session_of(msg)
            if session and outcome in _LOCAL_OUTCOMES:
                dispatches.setdefault(session, []).append(ts)
        elif msg.startswith("prefill_progress_measured "):
            session = _session_of(msg)
            if session:
                measured.setdefault(session, []).append(ts)
        elif msg.startswith("prompt_progress_capture_skipped "):
            reason = _REASON_RE.search(msg)
            session = _session_of(msg)
            if session and reason is not None and reason.group(1) == "capture_disabled":
                capture_disabled.setdefault(session, []).append(ts)
        elif msg.startswith("prompt_progress_outbound "):
            session = _session_of(msg)
            rp = _RETURN_PROGRESS_RE.search(msg)
            st = _STREAM_RE.search(msg)
            if (
                session
                and rp is not None
                and rp.group(1) == "true"
                and st is not None
                and st.group(1) == "true"
            ):
                streaming.setdefault(session, []).append(ts)
        elif msg.startswith("local_eviction "):
            session = _session_of(msg)
            if session:
                evictions.setdefault(session, []).append(ts)
        elif msg.startswith("Stream started:"):
            provider = _PROVIDER_RE.search(msg)
            session = _session_of(msg)
            if provider is not None and provider.group(1) == "local" and session:
                streaming.setdefault(session, []).append(ts)
        else:
            for marker in _CLEAR_MARKERS:
                if marker in msg:
                    clear_markers.append(ts)
                    break

    status_samples.sort(key=lambda item: item[0])
    child_port_times.sort()
    stale_observations.sort(key=lambda item: item["ts"])
    no_prior_observations.sort(key=lambda item: item["ts"])
    clear_markers.sort()
    for mapping in (dispatches, measured, capture_disabled, evictions, streaming):
        for times in mapping.values():
            times.sort()

    return collected


def _collect(log_dir: str) -> dict:
    """Scan *log_dir* and gather the evidence lists (the CLI path)."""
    return collect_evidence(_iter_log_lines(log_dir))


def _parse_bound(value) -> datetime | None:
    """Normalise a window bound (``None``, ``datetime`` or text) to naive UTC."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    text = str(value).strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(text).replace(tzinfo=None)
    except ValueError as exc:
        raise ValueError(f"unrecognised timestamp bound: {value!r}") from exc


def _age_band(age: float) -> str | None:
    """The closed-vocabulary band an age at decision time falls in.

    ``None`` means the age is inside the deliberate freshness ceiling
    (``age <= RESIDENCY_SNAPSHOT_MAX_AGE_SECONDS``), which cannot itself
    explain a ``stale_view`` decision.
    """
    if age > 60.0:
        return ">60s"
    if age > 10.0:
        return "10-60s"
    if age > RESIDENCY_SNAPSHOT_MAX_AGE_SECONDS:
        return "5-10s"
    return None


def classify_stale_view(observation, evidence) -> dict:
    """Classify one ``stale_view`` observation against its joined evidence.

    *observation* is ``{"ts": datetime, "session": str}`` plus, when the
    decision line carries the provenance fields (LP-0MXBECMTA006JU7R),
    ``snapshot_age`` / ``snapshot_age_present`` / ``refresh_outcome``;
    *evidence* is the mapping built by :func:`collect_evidence` (sorted
    status samples, child-port warning times). Returns the row mapping
    documented in the module docstring.
    """
    ts = observation["ts"]
    lower = ts - timedelta(seconds=CORRELATION_WINDOW_SECONDS)

    samples = evidence.get("status_samples", [])
    sample_times = [item[0] for item in samples]
    numeric_samples = [(t, age) for t, age in samples if age is not None]
    numeric_times = [t for t, _ in numeric_samples]
    child_port_times = evidence.get("child_port_times", [])

    # The nearest preceding sample with a numeric age inside the correlation
    # window gives the age, aged by the elapsed time to the decision.
    idx = bisect.bisect_right(numeric_times, ts) - 1
    age_at_decision = None
    if idx >= 0 and numeric_times[idx] >= lower:
        sample_ts, sample_age = numeric_samples[idx]
        age_at_decision = sample_age + max((ts - sample_ts).total_seconds(), 0.0)

    # The nearest preceding sample of any kind inside the correlation window
    # (its ``None`` age is the no-snapshot signal).
    any_idx = bisect.bisect_right(sample_times, ts) - 1
    nearest_any = samples[any_idx] if any_idx >= 0 and sample_times[any_idx] >= lower else None

    # "No earlier sample in the corpus reported a numeric age" (whole corpus,
    # not just the correlation window).
    prior_numeric_exists = bisect.bisect_right(numeric_times, ts) > 0

    # A coinciding child-port fallback: a warning inside the correlation
    # window preceding the decision.
    child_port = False
    cp_idx = bisect.bisect_right(child_port_times, ts) - 1
    if cp_idx >= 0 and child_port_times[cp_idx] >= lower:
        child_port = True

    observed_outcome = observation.get("refresh_outcome")
    provenance_present = bool(observation.get("snapshot_age_present"))

    if provenance_present:
        # Exact decision-time provenance: never guessed from unrelated status
        # polls. ``none`` on the decision line means no snapshot existed (or
        # the residency gate was disabled) — never a fabricated 0 age.
        snapshot_age = observation.get("snapshot_age")
        if snapshot_age is not None:
            age_at_decision = float(snapshot_age)
            band = _age_band(age_at_decision) or "unknown"
        elif observed_outcome in (None, "absent"):
            band = "no_snapshot"
        else:
            band = "unknown"
        if age_at_decision is None and observed_outcome in (None, "absent"):
            cls = "no_snapshot"
        elif child_port:
            cls = "child_port_fallback"
        elif observed_outcome in ("poll_failed", "poll_timeout", "poll_skipped"):
            cls = "refresh_stalled"
        elif observed_outcome == "aged":
            if age_at_decision is not None and _age_band(age_at_decision) == "5-10s":
                cls = "ttl_ceiling"
            else:
                cls = "refresh_stalled"
        elif age_at_decision is not None:
            band_value = _age_band(age_at_decision)
            if band_value == "5-10s":
                cls = "ttl_ceiling"
            elif band_value in ("10-60s", ">60s"):
                cls = "refresh_stalled"
            else:
                cls = UNCLASSIFIED
        else:
            cls = UNCLASSIFIED
    elif age_at_decision is not None:
        band = _age_band(age_at_decision)
        if band is None:
            # A snapshot younger than the ceiling cannot itself explain a
            # stale view; keep the row in a closed-vocabulary band.
            band = "unknown"
        if child_port:
            # The causal mechanism outranks the stalled-refresh symptom; the
            # age band still records the magnitude.
            cls = "child_port_fallback"
        elif band == "5-10s":
            cls = "ttl_ceiling"
        elif band in ("10-60s", ">60s"):
            cls = "refresh_stalled"
        else:
            cls = UNCLASSIFIED
    elif nearest_any is not None and nearest_any[1] is None and not prior_numeric_exists:
        cls = "no_snapshot"
        band = "no_snapshot"
    elif child_port:
        cls = "child_port_fallback"
        band = "unknown"
    else:
        cls = UNCLASSIFIED
        band = "unknown"

    return {
        "ts": ts.isoformat(sep=" "),
        "session": observation.get("session", ""),
        "class": cls,
        "age_band": band,
        "snapshot_age_seconds": age_at_decision,
        "child_port_fallback": child_port,
        "refresh_outcome": observed_outcome,
    }


def classify_no_prior(session, observations, evidence) -> list[dict]:
    """Classify one session's ``no_prior_measurement`` observations.

    Returns one row mapping per observation, documented in the module
    docstring. Each observation is classified against the session evidence
    available up to its own timestamp, so a session whose later decisions are
    explained differently is not forced into one class.
    """
    rows: list[dict] = []
    for observation in sorted(observations, key=lambda item: item["ts"]):
        ts = observation["ts"]

        def before(times: list[datetime]) -> list[datetime]:
            return [t for t in times if t <= ts]

        dispatch_times = before(evidence.get("dispatches", {}).get(session, []))
        measured_times = before(evidence.get("measured", {}).get(session, []))
        capture_disabled_times = before(evidence.get("capture_disabled", {}).get(session, []))
        eviction_times = before(evidence.get("evictions", {}).get(session, []))
        streaming_times = before(evidence.get("streaming", {}).get(session, []))
        clear_times = before(evidence.get("clear_markers", []))

        if capture_disabled_times:
            cls = "capture_disabled"
        elif measured_times and any(
            t >= measured_times[0] for t in eviction_times + clear_times
        ):
            # A measurement existed and was cleared after capture.
            cls = "cleared_by_reclaim"
        elif streaming_times and not measured_times:
            cls = "no_progress_event"
        elif dispatch_times and not streaming_times and not measured_times:
            cls = "never_streamed"
        elif not dispatch_times and not measured_times:
            cls = "first_turn_only"
        else:
            cls = UNCLASSIFIED
        rows.append(
            {"ts": ts.isoformat(sep=" "), "session": session, "class": cls}
        )
    return rows


def _normalise_stale_observation(observation) -> dict:
    if isinstance(observation, dict):
        return observation
    ts, session = observation[0], observation[1]
    return stale_observation(ts, session)


def _normalise_no_prior_observation(observation) -> dict:
    if isinstance(observation, dict):
        return observation
    ts, session = observation[0], observation[1]
    return no_prior_observation(ts, session)


def attribute_evidence(
    evidence: dict,
    window_start=None,
    window_end=None,
    include_rows: bool = False,
) -> dict:
    """Attribute the residual unmeasured decisions in *evidence*.

    *evidence* is the mapping built by :func:`collect_evidence` (or
    :func:`empty_evidence` when the caller only has the observations). The
    returned mapping is documented in the module docstring; the output shape
    is pinned by LP-0MXBECLGL001KDJH.
    """
    start = _parse_bound(window_start)
    end = _parse_bound(window_end)

    def in_window(ts: datetime) -> bool:
        if start is not None and ts < start:
            return False
        if end is not None and ts > end:
            return False
        return True

    stale_observations = [
        _normalise_stale_observation(obs)
        for obs in (evidence.get("stale_observations") or [])
        if in_window(_normalise_stale_observation(obs)["ts"])
    ]
    stale_rows = [classify_stale_view(obs, evidence) for obs in stale_observations]
    stale_by_class = Counter(row["class"] for row in stale_rows)
    stale_by_band = Counter(row["age_band"] for row in stale_rows)
    stale_by_outcome = Counter(
        row["refresh_outcome"]
        if row.get("refresh_outcome") in STALE_VIEW_REFRESH_OUTCOMES
        else "unrecorded"
        for row in stale_rows
    )

    no_prior_observations: dict[str, list[dict]] = {}
    for obs in evidence.get("no_prior_observations") or []:
        normalised = _normalise_no_prior_observation(obs)
        if not in_window(normalised["ts"]):
            continue
        session = normalised.get("session", "")
        no_prior_observations.setdefault(session, []).append(normalised)
    no_prior_rows: list[dict] = []
    for session in sorted(no_prior_observations):
        no_prior_rows.extend(
            classify_no_prior(session, no_prior_observations[session], evidence)
        )
    no_prior_rows.sort(key=lambda row: (row["ts"], row["session"]))
    no_prior_by_class = Counter(row["class"] for row in no_prior_rows)
    no_prior_by_session: dict[str, dict[str, int]] = {}
    for row in no_prior_rows:
        counts = no_prior_by_session.setdefault(row["session"], {})
        counts[row["class"]] = counts.get(row["class"], 0) + 1

    stale_summary: dict = {
        "decisions": len(stale_rows),
        "by_class": {
            cls: stale_by_class.get(cls, 0) for cls in STALE_VIEW_CLASSES
        },
        "by_age_band": {
            band: stale_by_band.get(band, 0) for band in STALE_VIEW_AGE_BANDS
        },
        "by_refresh_outcome": {
            outcome: stale_by_outcome.get(outcome, 0)
            for outcome in STALE_VIEW_REFRESH_OUTCOMES
        },
        "child_port_fallback_lines": sum(
            1
            for ts in evidence.get("child_port_times", [])
            if in_window(ts)
        ),
    }
    if include_rows:
        stale_summary["rows"] = stale_rows

    no_prior_summary: dict = {
        "decisions": len(no_prior_rows),
        "sessions": len(no_prior_observations),
        "by_class": {
            cls: no_prior_by_class.get(cls, 0) for cls in NO_PRIOR_CLASSES
        },
        "by_session": no_prior_by_session,
    }
    if include_rows:
        no_prior_summary["rows"] = no_prior_rows

    return {
        "window": {
            "start": start.isoformat(sep=" ") if start else None,
            "end": end.isoformat(sep=" ") if end else None,
        },
        "stale_view": stale_summary,
        "no_prior": no_prior_summary,
        "unclassified_total": (
            stale_summary["by_class"][UNCLASSIFIED]
            + no_prior_summary["by_class"][UNCLASSIFIED]
        ),
    }


def attribute(
    log_dir: str,
    window_start=None,
    window_end=None,
    include_rows: bool = False,
) -> dict:
    """Attribute the residual unmeasured residency decisions in *log_dir*.

    *window_start* / *window_end* (``None``, ``datetime`` or text) bound the
    observations that are attributed; the evidence corpus is the whole
    ``proxy.log*`` set so a decision near a window edge still finds its
    corroboration. The returned mapping is documented in the module docstring
    (the output shape is pinned by LP-0MXBECLGL001KDJH).
    """
    return attribute_evidence(
        _collect(log_dir),
        window_start=window_start,
        window_end=window_end,
        include_rows=include_rows,
    )


def _pct(count: int, total: int) -> str:
    if total == 0:
        return "0.0%"
    return f"{100.0 * count / total:.1f}%"


def render_markdown(summary: dict) -> str:
    """Render the operator-facing summary, including the AC2 hypothesis verdict."""
    lines: list[str] = []
    window = summary.get("window") or {}
    start, end = window.get("start"), window.get("end")
    span = (
        f"{start or 'start'} .. {end or 'end'}"
        if (start or end)
        else "whole corpus"
    )
    lines.append("# Residency residual attribution")
    lines.append("")
    lines.append(f"Window: {span}")
    lines.append("")

    stale = summary["stale_view"]
    total = stale["decisions"]
    lines.append(f"## stale_view: {total} decisions")
    lines.append("")
    lines.append("| class | decisions | share |")
    lines.append("|---|---:|---:|")
    for cls in STALE_VIEW_CLASSES:
        count = stale["by_class"].get(cls, 0)
        lines.append(f"| {cls} | {count} | {_pct(count, total)} |")
    lines.append("")
    lines.append("### Age bands")
    lines.append("")
    lines.append("| age band | decisions | share |")
    lines.append("|---|---:|---:|")
    for band in STALE_VIEW_AGE_BANDS:
        count = stale["by_age_band"].get(band, 0)
        lines.append(f"| {band} | {count} | {_pct(count, total)} |")
    lines.append("")

    cp_lines = stale.get("child_port_fallback_lines", 0)
    cp_decisions = stale["by_class"].get("child_port_fallback", 0)
    ceiling = (
        stale["by_class"].get("ttl_ceiling", 0)
        + stale["by_class"].get("refresh_stalled", 0)
    )
    lines.append("### slots_child_port_unavailable hypothesis verdict")
    lines.append("")
    lines.append(f"- `slots_child_port_unavailable` lines in window: {cp_lines}")
    lines.append(
        f"- stale_view decisions coinciding with a fallback line "
        f"(`child_port_fallback`): {cp_decisions} ({_pct(cp_decisions, total)})"
    )
    lines.append(
        f"- snapshot-age-ceiling mechanism (`ttl_ceiling` + `refresh_stalled`): "
        f"{ceiling} ({_pct(ceiling, total)})"
    )
    if cp_decisions == 0:
        verdict = (
            "NOT supported: no stale_view decision coincides with a "
            f"`slots_child_port_unavailable` fallback line within the "
            f"{int(CORRELATION_WINDOW_SECONDS)} s correlation window."
        )
        if cp_lines == 0:
            verdict += (
                " Zero fallback lines in the window is consistent with the "
                "300 s warning throttle, but it provides no positive evidence "
                "for the child-port hypothesis."
            )
        verdict += (
            " The evidence attributes the residual to the residency "
            f"snapshot-age ceiling and refresh stall ({ceiling} of {total} "
            "decisions)."
        )
    else:
        verdict = (
            f"SUPPORTED for {cp_decisions} of {total} decisions "
            f"({_pct(cp_decisions, total)}); the remaining {ceiling} are "
            "attributed to the snapshot-age ceiling / refresh stall."
        )
    lines.append(f"- **Verdict:** {verdict}")
    lines.append("")

    no_prior = summary["no_prior"]
    total_np = no_prior["decisions"]
    lines.append(
        f"## no_prior_measurement: {total_np} decisions across "
        f"{no_prior['sessions']} sessions"
    )
    lines.append("")
    lines.append("| class | decisions | share |")
    lines.append("|---|---:|---:|")
    for cls in NO_PRIOR_CLASSES:
        count = no_prior["by_class"].get(cls, 0)
        lines.append(f"| {cls} | {count} | {_pct(count, total_np)} |")
    lines.append("")
    lines.append(
        f"Unclassified total (both sides): {summary['unclassified_total']}"
    )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="attribute_residency_residuals.py",
        description=(
            "Attribute residual unmeasured residency decisions "
            "(stale_view / no_prior_measurement) to a closed-vocabulary class."
        ),
    )
    parser.add_argument("--log-dir", default=DEFAULT_LOG_DIR)
    parser.add_argument("--start", help="YYYY-MM-DD HH:MM:SS")
    parser.add_argument("--until", help="YYYY-MM-DD HH:MM:SS")
    parser.add_argument("--json", action="store_true")
    parser.add_argument(
        "--rows", action="store_true", help="include the per-observation rows"
    )
    args = parser.parse_args(argv)
    try:
        summary = attribute(
            args.log_dir,
            window_start=args.start,
            window_end=args.until,
            include_rows=args.rows,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(render_markdown(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
