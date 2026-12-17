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
(LP-0MXBECLGL001KDJH). The classifier implementation lands in
LP-0MXBECM5500583EP, which removes the strict ``xfail`` markers there.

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
import json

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


def classify_stale_view(observation, evidence) -> dict:
    """Classify one ``stale_view`` observation against its joined evidence.

    Returns the row mapping documented in the module docstring. Stub:
    implemented in LP-0MXBECM5500583EP (LP-0MXBECLGL001KDJH pins the contract).
    """
    raise NotImplementedError(
        "attribute_residency_residuals.classify_stale_view lands in "
        "LP-0MXBECM5500583EP"
    )


def classify_no_prior(session, observations, evidence) -> list[dict]:
    """Classify one session's ``no_prior_measurement`` observations.

    Returns one row mapping per observation, documented in the module
    docstring. Stub: implemented in LP-0MXBECM5500583EP.
    """
    raise NotImplementedError(
        "attribute_residency_residuals.classify_no_prior lands in "
        "LP-0MXBECM5500583EP"
    )


def attribute(
    log_dir: str,
    window_start=None,
    window_end=None,
    include_rows: bool = False,
) -> dict:
    """Attribute the residual unmeasured residency decisions in *log_dir*.

    Stub: implemented in LP-0MXBECM5500583EP (LP-0MXBECLGL001KDJH pins the
    contract and the output shape).
    """
    raise NotImplementedError(
        "attribute_residency_residuals.attribute lands in LP-0MXBECM5500583EP"
    )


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
    summary = attribute(
        args.log_dir,
        window_start=args.start,
        window_end=args.until,
        include_rows=args.rows,
    )
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
