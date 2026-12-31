"""Performance-metric registry, rolling history state and verdict engine.

Ten metrics are the scorecard the daily usage report is held to (parent
LP-0MW0FU5Z6006A4P3). This module is the single source of truth for their
definitions, for the best-3 history behind each target and for the
direction-aware verdict a window earns against that target. Rendering lives in
``reporting.py``; this module never writes outside an explicit ``save_state``
call.

Registry
--------

``METRIC_REGISTRY`` is an ordered sequence of :class:`Metric` with ``id``,
``label``, ``unit``, ``direction`` (``"higher"`` or ``"lower"`` — which way
improvement points) and ``source`` (the log/telemetry input the metric is
measured from). Registry order is the report's row and detail-section order.

Retention, target and verdict rules
-----------------------------------

- **Direction** — ``Metric.direction`` decides which way improvement points:
  ``higher`` keeps the largest values, ``lower`` the smallest. Every rule
  below is direction-aware.
- **Rolling window** — only measurements dated inside the last
  ``TARGET_WINDOW_DAYS`` (28) calendar days relative to the report window
  (``as_of``) count. Older measurements stay in the state file as evidence but
  never move a current baseline or target, so retired proxy behaviour ages
  out instead of anchoring the scorecard (LP-0MYBOOEPT004HZEA).
- **Retention** — :func:`retained` returns the best ``RETENTION_LIMIT`` (3)
  measurements, best first, at most one per window
  (:func:`_dedupe_by_window` keeps that window's better value), so recording
  the same window twice can never inflate a target.
- **Baseline** — :func:`baseline_from` is the single best value in the rolling
  window plus its measurement date. It is the report's context column, not the
  target.
- **Target** — :func:`target_from` is the mean of the measurements in the
  rolling 28-day window (one per window), or ``None`` below three. With less
  evidence there is no target, and the report says ``Insufficient history``
  rather than inventing one.
- **Trend** — :func:`target_trend` compares the current target against the
  previous calculation (the same rolling window anchored one day earlier):
  ``up``, ``down`` or ``flat`` with the numeric delta, or ``None`` when either
  target is unavailable.
- **Verdict** — :func:`derive_verdict` compares this window's actual against
  that target inside the metric's tolerance band
  (:func:`tolerance_for`, default :data:`DEFAULT_TOLERANCE_PCT` = 10 % of the
  target, direction-aware, both edges met) and returns ``Met``/``Unmet``;
  fewer than three measurements always returns ``Insufficient history``, and
  an unmeasurable actual (``None``) returns ``n/a`` and is never recorded as
  ``0``. A metric may declare an explicit zero band, which is a documented
  strict rule rather than a missing value: ``fallback_rate`` does, so it is
  ``Met`` only when the actual is at or below its target
  (LP-0MWJOUY4E002FNHP).

State schema
------------

The state is a plain mapping, YAML round-trippable::

    {"metrics": {"<metric_id>": {"measurements": [measurement, ...]}}}

    measurement = {"window": str,   # window id, e.g. "2026-11-03"
                   "value": float,  # the measured value
                   "date": str,     # the measurement date
                   "fingerprint": str}  # configuration era, see below

Every registry metric has a ``measurements`` list, ordered by first recording.
All recorded measurements are kept (they are the evidence behind the target);
the rolling window and best-three retention are *derived* per direction. A
repeat recording for a window replaces that window's measurement, so a re-run
never double-counts history.

Two files exist, with different ownership:

- ``metrics/performance_metrics.yaml`` — committed defaults: empty history plus
  the per-metric detail copy (``why``, ``calculation``, ``levers``,
  ``trade_offs``, ``data_section_anchor``). Read-only at runtime.
- ``<output-dir>/performance_metrics_state.yaml`` — the live, mutable history
  written by :func:`save_state`.

Loading never writes either file: :func:`load_state` returns a fresh mapping
that starts from the defaults file's history and lets an existing state file
override it per metric.

Configuration era
-----------------

Measurements are not comparable across configuration changes, so each records
:func:`configuration_fingerprint` (slot count and per-slot context geometry).
:func:`is_cross_era` reports when a retained set spans more than one
fingerprint so callers can flag it; a measurement whose era is unknown (for
example a value backfilled from an archived report) carries an empty
fingerprint and is ignored by that check.

YAML access follows ``config_loader``'s guarded-import pattern, so PyYAML stays
optional and no new mandatory dependency is introduced.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import config_loader

HIGHER = "higher"
LOWER = "lower"

MET = "Met"
UNMET = "Unmet"
INSUFFICIENT = "Insufficient history"
NOT_AVAILABLE = "n/a"

#: Measurements retained behind a baseline / cross-era check (best 3,
#: direction-aware). Also the minimum rolling-window samples a target needs.
RETENTION_LIMIT = 3

#: Rolling window (calendar days, inclusive) whose measurements decide the
#: current baseline and target; older measurements age out.
TARGET_WINDOW_DAYS = 28

#: Default relative tolerance band around a target, as a percentage. A metric
#: may override it with ``tolerance_pct`` in the committed defaults file; an
#: explicit ``0`` is kept as a deliberate zero-width (strict) band.
DEFAULT_TOLERANCE_PCT = 10.0

#: Fingerprint recorded when the configuration era is unknown (backfill).
UNKNOWN_FINGERPRINT = ""

#: Committed defaults: registry detail copy, never written at runtime.
DEFAULTS_PATH = Path(__file__).resolve().parents[1] / "metrics" / "performance_metrics.yaml"

#: Live, mutable history file name under the report output directory.
STATE_FILENAME = "performance_metrics_state.yaml"

#: Detail-copy fields every metric may declare in the committed defaults file.
DETAIL_FIELDS = (
    "why",
    "calculation",
    "levers",
    "trade_offs",
    "data_section_anchor",
)

#: Per-metric tolerance override key in the committed defaults file.
TOLERANCE_FIELD = "tolerance_pct"


@dataclass(frozen=True)
class Metric:
    """One scorecard metric: identity, presentation and its data source."""

    id: str
    label: str
    unit: str
    direction: str
    source: str

    @property
    def higher_is_better(self) -> bool:
        return self.direction == HIGHER


#: Ordered registry: this order is the report's table and details order.
METRIC_REGISTRY: tuple[Metric, ...] = (
    Metric(
        id="gpu_busy",
        label="GPU computing — attributable (power ≥ 90 W and a busy local slot)",
        unit="%",
        direction=HIGHER,
        source="GPU telemetry power and busy-slot samples (gpu:computing_workload:bool, via scripts/gpu_utilisation.py)",
    ),
    Metric(
        id="fallback_rate",
        label="Fallback rate",
        unit="% of requests",
        direction=LOWER,
        source="Fallback triggered log events",
    ),
    Metric(
        id="decode_speed",
        label="Decode speed",
        unit="tok/s",
        direction=HIGHER,
        source="Stream finished token counts",
    ),
    Metric(
        id="prompt_eval_speed",
        label="Prompt eval speed",
        unit="tok/s",
        direction=HIGHER,
        source="llama-server prompt eval timing",
    ),
    Metric(
        id="time_to_first_token",
        label="Time to first token",
        unit="ms",
        direction=LOWER,
        source="dispatch_first_byte_ms and ttft_seconds log lines",
    ),
    Metric(
        id="stream_error_rate",
        label="Stream error rate",
        unit="%",
        direction=LOWER,
        source="Stream error and Stream finished reason=error lines",
    ),
    Metric(
        id="context_pressure",
        label="Context-size pressure",
        unit="%",
        direction=LOWER,
        source=(
            "Per-session peak context (max_context_size) versus the "
            "effective per-slot context (local_model_ctx_size / active slots)"
        ),
    ),
    Metric(
        id="prompt_cache_hit_ratio",
        label="Prompt cache hit ratio",
        unit="ratio",
        direction=HIGHER,
        source=(
            "measured cached_ratio / window_cached_ratio and cache_state "
            "log fields"
        ),
    ),
    Metric(
        id="contention_denials_per_hour",
        label="Contention denials per hour",
        unit="denials/h",
        direction=LOWER,
        source="local_dispatch_denied log events",
    ),
    Metric(
        id="prefill_eta_accuracy",
        label="Prefill ETA error",
        unit="%",
        direction=LOWER,
        source=(
            "median absolute relative error between the admission guard's "
            "priced prefill ETA and the dispatch's observed first byte "
            "(local_admission_guard and dispatch first-byte pairs)"
        ),
    ),
    Metric(
        id="local_tokens_input",
        label="Local tokens input",
        unit="tokens",
        direction=HIGHER,
        source="Local Stream finished prompt token counts (tokens=prompt)",
    ),
    Metric(
        id="local_tokens_output",
        label="Local tokens output",
        unit="tokens",
        direction=HIGHER,
        source="Local Stream finished completion token counts (tokens=completion)",
    ),
    Metric(
        id="sessions_started_local_ended_local",
        label="Sessions started and ended locally",
        unit="%",
        direction=HIGHER,
        source=(
            "Per-session first-turn and last-turn provider locality "
            "(local start, local end)"
        ),
    ),
    Metric(
        id="sessions_started_local_ended_remote",
        label="Sessions started locally, ended remote",
        unit="%",
        direction=LOWER,
        source=(
            "Per-session first-turn and last-turn provider locality "
            "(local start, remote end)"
        ),
    ),
)

_METRICS_BY_ID = {metric.id: metric for metric in METRIC_REGISTRY}


def metric(metric_id: str) -> Metric | None:
    """Return the registered :class:`Metric` for *metric_id* (``None`` if unknown)."""
    return _METRICS_BY_ID.get(metric_id)


# ---------------------------------------------------------------------------
# Direction-aware retention and derived values
# ---------------------------------------------------------------------------


def _validate_direction(direction: str) -> str:
    if direction not in (HIGHER, LOWER):
        raise ValueError(f"direction must be {HIGHER!r} or {LOWER!r}, got {direction!r}")
    return direction


def _measurement_value(measurement: Mapping) -> float:
    return float(measurement.get("value"))


def _is_better(candidate: Mapping, current: Mapping, direction: str) -> bool:
    if direction == HIGHER:
        return _measurement_value(candidate) > _measurement_value(current)
    return _measurement_value(candidate) < _measurement_value(current)


def _dedupe_by_window(measurements: Iterable[Mapping], direction: str) -> list[Mapping]:
    """Keep one (the best) measurement per window, preserving first-seen order."""
    best: dict[str, Mapping] = {}
    order: list[str] = []
    for measurement in measurements:
        window = str(measurement.get("window"))
        if window not in best:
            best[window] = measurement
            order.append(window)
        elif _is_better(measurement, best[window], direction):
            best[window] = measurement
    return [best[window] for window in order]


def retained(
    measurements: Iterable[Mapping], direction: str, limit: int = RETENTION_LIMIT
) -> list[dict]:
    """Return the ``limit`` best measurements, best first, one per window.

    Direction-aware: ``higher`` keeps the largest values, ``lower`` the
    smallest. A window is never retained twice, so a repeated recording cannot
    inflate the target.
    """
    _validate_direction(direction)
    unique = _dedupe_by_window(measurements, direction)
    reverse = direction == HIGHER
    ordered = sorted(unique, key=_measurement_value, reverse=reverse)
    return [dict(measurement) for measurement in ordered[: max(limit, 0)]]


def _parse_date(value: object) -> date | None:
    """Parse a ``YYYY-MM-DD`` date (or datetime string) to a :class:`date`."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def _measurement_date(measurement: Mapping) -> date | None:
    return _parse_date(measurement.get("date") or measurement.get("window"))


def _window_anchor(measurements: Sequence[Mapping], as_of: object = None) -> date | None:
    """The date a rolling window ends at: *as_of*, else the latest measurement."""
    explicit = _parse_date(as_of)
    if explicit is not None:
        return explicit
    dates = [d for d in (_measurement_date(m) for m in measurements) if d is not None]
    return max(dates) if dates else None


def recent_measurements(
    measurements: Iterable[Mapping],
    *,
    as_of: object = None,
    days: int = TARGET_WINDOW_DAYS,
) -> list[Mapping]:
    """Measurements dated inside the rolling ``days``-day window ending *as_of*.

    The window is inclusive of both edges: ``[as_of - (days - 1), as_of]``.
    When *as_of* is omitted the latest measurement date anchors the window, so
    the same history always yields the same target. Measurements with no
    parseable date are excluded once an anchor exists (they cannot prove
    recency); when no anchor exists at all the input is returned unchanged.
    """
    items = list(measurements)
    anchor = _window_anchor(items, as_of)
    if anchor is None:
        return items
    start = anchor - timedelta(days=max(int(days), 1) - 1)
    recent: list[Mapping] = []
    for measurement in items:
        measured_on = _measurement_date(measurement)
        if measured_on is not None and start <= measured_on <= anchor:
            recent.append(measurement)
    return recent


def target_from(
    measurements: Iterable[Mapping], direction: str, *, as_of: object = None
) -> float | None:
    """Mean of the rolling-window measurements, or ``None`` below three.

    The window is anchored at *as_of* (the report window date) spanning the
    last :data:`TARGET_WINDOW_DAYS` days, one measurement per window. Older
    measurements never move the target.
    """
    _validate_direction(direction)
    recent = recent_measurements(measurements, as_of=as_of)
    unique = _dedupe_by_window(recent, direction)
    if len(unique) < RETENTION_LIMIT:
        return None
    return sum(_measurement_value(measurement) for measurement in unique) / len(
        unique
    )


def baseline_from(
    measurements: Iterable[Mapping], direction: str, *, as_of: object = None
) -> dict | None:
    """The single best rolling-window value with its date (``None`` when empty)."""
    _validate_direction(direction)
    recent = recent_measurements(measurements, as_of=as_of)
    best = retained(recent, direction, limit=1)
    if not best:
        return None
    measurement = best[0]
    return {"value": _measurement_value(measurement), "date": measurement.get("date")}


def target_trend(
    measurements: Iterable[Mapping], direction: str, *, as_of: object = None
) -> dict | None:
    """Direction of the target move versus the previous day's calculation.

    The previous calculation is the same rolling window anchored one day
    earlier (``as_of - 1 day``). Returns ``{"direction": "up"|"down"|"flat",
    "delta": float, "previous_target": float}`` or ``None`` when either the
    current or previous target is unavailable.
    """
    _validate_direction(direction)
    items = list(measurements)
    anchor = _window_anchor(items, as_of)
    if anchor is None:
        return None
    current = target_from(items, direction, as_of=anchor)
    previous = target_from(items, direction, as_of=anchor - timedelta(days=1))
    if current is None or previous is None:
        return None
    delta = current - previous
    if abs(delta) < 1e-9:
        label = "flat"
        delta = 0.0
    elif delta > 0:
        label = "up"
    else:
        label = "down"
    return {"direction": label, "delta": delta, "previous_target": previous}


def derive_verdict(
    actual: float | None,
    measurements: Iterable[Mapping],
    direction: str,
    tolerance_pct: float = DEFAULT_TOLERANCE_PCT,
    *,
    as_of: object = None,
) -> str:
    """Direction-aware verdict of *actual* against the rolling-window target.

    The target is met when the actual lies **inside the tolerance band**
    around it, not only when it beats the target exactly, so run-to-run
    measurement noise is not reported as a regression:

    - higher-is-better: ``actual >= target * (1 - tolerance)``
    - lower-is-better:  ``actual <= target * (1 + tolerance)``

    Both band edges count as met, and any actual better than the target is
    met. A zero target therefore has a zero-width band (10 % of zero is
    zero): only an actual of zero qualifies, which the documentation states
    rather than substituting an invented absolute epsilon.

    A tolerance of ``0`` is also the strict rule for a metric that declares
    it (``fallback_rate``, LP-0MWJOUY4E002FNHP): the band collapses onto the
    target, so the comparison becomes one-sided — lower-is-better needs
    ``actual <= target`` and higher-is-better ``actual >= target``, with no
    allowance above/below it. This is the same path the scorecard uses, not a
    second comparison surface.

    Returns ``"n/a"`` when the window has no actual value, ``"Insufficient
    history"`` when fewer than three measurements fall inside the rolling
    window (never a misleading Met/Unmet), and otherwise ``"Met"``/
    ``"Unmet"``. *as_of* anchors the rolling window (default: the latest
    measurement date).

    *tolerance_pct* is the metric's relative band width (see
    :func:`tolerance_for`); an absent, non-numeric or negative value falls
    back to :data:`DEFAULT_TOLERANCE_PCT` and never raises. An explicit ``0``
    is preserved as the strict one-sided band rather than read as absent.
    """
    if actual is None:
        return NOT_AVAILABLE
    _validate_direction(direction)
    target = target_from(measurements, direction, as_of=as_of)
    if target is None:
        return INSUFFICIENT
    shift = _normalise_tolerance(tolerance_pct) / 100.0
    actual_value = float(actual)
    if direction == HIGHER:
        met = actual_value >= target * (1.0 - shift)
    else:
        met = actual_value <= target * (1.0 + shift)
    return MET if met else UNMET


# ---------------------------------------------------------------------------
# Configuration fingerprint
# ---------------------------------------------------------------------------


def configuration_fingerprint(slot_count: int, per_slot_context: int) -> str:
    """Stable descriptor of the slot geometry a measurement was taken under."""
    return f"slots={int(slot_count)},ctx={int(per_slot_context)}"


def is_cross_era(measurements: Iterable[Mapping]) -> bool:
    """True when *measurements* span more than one known configuration era.

    Callers pass the retained best-3 set. Measurements with an unknown era
    (empty fingerprint, e.g. backfilled from archived reports) are ignored so a
    missing era never manufactures a false cross-era warning.
    """
    fingerprints = {str(measurement.get("fingerprint") or "") for measurement in measurements}
    fingerprints.discard(UNKNOWN_FINGERPRINT)
    return len(fingerprints) > 1


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


def new_state() -> dict:
    """An empty state covering every registered metric.

    ``notes`` records deliberate discontinuity events (a metric's definition
    changed and its history was reset), so a future reader can tell a reset
    from a data loss.
    """
    return {
        "metrics": {metric.id: {"measurements": []} for metric in METRIC_REGISTRY},
        "notes": {},
    }


def _normalise_measurement(raw: Mapping) -> dict:
    """Validate and normalise one stored measurement (raises on malformed input)."""
    window = raw.get("window")
    if window is None:
        raise ValueError(f"measurement is missing its window: {raw!r}")
    try:
        value = float(raw.get("value"))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"measurement has a non-numeric value: {raw!r}") from exc
    return {
        "window": str(window),
        "value": value,
        "date": str(raw.get("date") or window),
        "fingerprint": str(raw.get("fingerprint") or UNKNOWN_FINGERPRINT),
    }


def _history_entries(data: Mapping) -> dict[str, list[dict]]:
    """Return normalised ``{metric_id: measurements}`` for registered metrics."""
    metrics = data.get("metrics") if isinstance(data, Mapping) else None
    if not isinstance(metrics, Mapping):
        return {}
    entries: dict[str, list[dict]] = {}
    for metric_id, entry in metrics.items():
        if metric_id not in _METRICS_BY_ID or not isinstance(entry, Mapping):
            continue
        measurements = entry.get("measurements")
        if not isinstance(measurements, list):
            continue
        entries[metric_id] = [
            _normalise_measurement(measurement)
            for measurement in measurements
            if isinstance(measurement, Mapping)
        ]
    return entries


def load_state(path: str | Path | None, *, defaults_path: str | Path | None = None) -> dict:
    """Load the rolling history, never writing either file.

    History starts from *defaults_path* (the committed defaults) and is then
    overridden per metric by an existing *path* state file, so the live file
    always wins where it has something to say. Missing files simply leave the
    corresponding metrics empty.
    """
    state = new_state()
    if defaults_path is not None:
        defaults = config_loader.load_yaml_mapping(defaults_path)
        _merge_history(state, defaults)
    if path is not None and Path(path).is_file():
        _merge_history(state, config_loader.load_yaml_mapping(path))
    return state


def _merge_history(state: dict, data: Mapping) -> None:
    """Merge one loaded mapping's measurements and definition-change notes."""
    for metric_id, measurements in _history_entries(data).items():
        state["metrics"][metric_id]["measurements"] = measurements
    notes = data.get("notes") if isinstance(data, Mapping) else None
    if isinstance(notes, Mapping):
        for metric_id, events in notes.items():
            if metric_id in _METRICS_BY_ID and isinstance(events, list):
                state["notes"][metric_id] = [dict(event) for event in events]


def save_state(state: Mapping, path: str | Path) -> None:
    """Write the history to *path* (the only function that writes state)."""
    payload: dict = {"metrics": {}}
    metrics = state.get("metrics") if isinstance(state, Mapping) else None
    for registered in METRIC_REGISTRY:
        entry = metrics.get(registered.id) if isinstance(metrics, Mapping) else None
        raw = entry.get("measurements") if isinstance(entry, Mapping) else None
        measurements = [
            _normalise_measurement(measurement)
            for measurement in (raw or [])
            if isinstance(measurement, Mapping)
        ]
        payload["metrics"][registered.id] = {"measurements": measurements}
    notes = state.get("notes") if isinstance(state, Mapping) else None
    if isinstance(notes, Mapping) and notes:
        payload["notes"] = {
            metric_id: [dict(event) for event in events]
            for metric_id, events in notes.items()
            if metric_id in _METRICS_BY_ID and events
        }
    config_loader.dump_yaml_mapping(payload, path)


def reset_metric_history(
    state: dict,
    metric_id: str,
    *,
    note: str,
    reset_at: str | None = None,
) -> int:
    """Clear a metric's recorded measurements, documenting *why*.

    A metric whose definition changed must not be compared across the two
    definitions, so its history is reset rather than silently continued; the
    ``note`` (a definition-change note) is stored alongside the empty history so
    the reset is a recorded discontinuity, not an apparent data loss. Returns
    the number of measurements removed.
    """
    if metric_id not in _METRICS_BY_ID:
        raise ValueError(f"unknown metric id {metric_id!r}")
    previous = state["metrics"][metric_id]["measurements"]
    removed = len(previous)
    state["metrics"][metric_id]["measurements"] = []
    events = state.setdefault("notes", {}).setdefault(metric_id, [])
    events.append(
        {
            "event": "definition_change",
            "note": str(note),
            "at": str(reset_at or ""),
        }
    )
    return removed


def metric_notes(state: Mapping, metric_id: str) -> list[dict]:
    """Definition-change notes recorded for *metric_id* (empty when none)."""
    notes = state.get("notes") if isinstance(state, Mapping) else None
    events = notes.get(metric_id) if isinstance(notes, Mapping) else None
    return [dict(event) for event in events] if isinstance(events, list) else []


def record_measurement(
    state: dict,
    metric_id: str,
    *,
    window: str,
    value: float,
    date: str | None = None,
    fingerprint: str | None = None,
) -> None:
    """Record one window's measurement in place (replacing that window's entry)."""
    if metric_id not in _METRICS_BY_ID:
        raise ValueError(f"unknown metric id {metric_id!r}")
    measurements = state["metrics"][metric_id]["measurements"]
    measurement = _normalise_measurement(
        {
            "window": window,
            "value": value,
            "date": date,
            "fingerprint": fingerprint,
        }
    )
    for index, existing in enumerate(measurements):
        if str(existing.get("window")) == measurement["window"]:
            measurements[index] = measurement
            return
    measurements.append(measurement)


def _has_window(state: Mapping, metric_id: str, window: str) -> bool:
    metrics = state.get("metrics") if isinstance(state, Mapping) else None
    entry = metrics.get(metric_id) if isinstance(metrics, Mapping) else None
    measurements = entry.get("measurements") if isinstance(entry, Mapping) else None
    return any(str(measurement.get("window")) == window for measurement in (measurements or []))


# ---------------------------------------------------------------------------
# Committed defaults and detail copy
# ---------------------------------------------------------------------------


def load_defaults(path: str | Path | None = None) -> dict:
    """Load the committed metric defaults (copy + optional seeded history)."""
    return config_loader.load_yaml_mapping(DEFAULTS_PATH if path is None else path)


def detail_copy(metric_id: str, defaults: Mapping | None = None) -> dict:
    """Return the per-metric detail copy declared in the committed defaults.

    Only the fields actually present are returned, so a renderer can render
    what the defaults provide without hard-coding prose. An unregistered metric
    id raises, matching :func:`record_measurement`.
    """
    if metric_id not in _METRICS_BY_ID:
        raise ValueError(f"unknown metric id {metric_id!r}")
    data = load_defaults() if defaults is None else defaults
    metrics = data.get("metrics") if isinstance(data, Mapping) else None
    entry = metrics.get(metric_id) if isinstance(metrics, Mapping) else None
    if not isinstance(entry, Mapping):
        return {}
    return {
        field: str(entry[field])
        for field in DETAIL_FIELDS
        if entry.get(field) is not None
    }


def _normalise_tolerance(value: object) -> float:
    """A usable tolerance percentage, falling back to the default.

    ``10 %`` is the default band, so a missing, non-numeric, boolean, NaN or
    negative value is the default rather than a failure: the scorecard must
    never stop a reporting run because one hand-edited number is wrong.

    An explicit ``0`` is **not** one of those values: it is a deliberate
    zero-width band and is returned as ``0.0``, so a metric can ask for the
    strict one-sided rule (``Met`` only when the actual is at least as good as
    the target — the committed ``fallback_rate`` default does). Reading a
    falsy ``0`` as "absent → 10 %" would silently restore the lax band this
    override exists to remove (LP-0MWJOUY4E002FNHP).
    """
    if isinstance(value, bool):
        return DEFAULT_TOLERANCE_PCT
    try:
        tolerance = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return DEFAULT_TOLERANCE_PCT
    if tolerance != tolerance or tolerance < 0:  # NaN or negative
        return DEFAULT_TOLERANCE_PCT
    return tolerance


def tolerance_for(metric_id: str, defaults: Mapping | None = None) -> float:
    """The relative tolerance band (percentage) for *metric_id*.

    Read from the committed defaults file's ``metrics.<id>.tolerance_pct`` when
    present and valid, otherwise :data:`DEFAULT_TOLERANCE_PCT`. A valid
    explicit ``0`` is returned as is — a deliberate strict zero-width band, not
    a missing value (see :func:`_normalise_tolerance`). The file is read-only
    at runtime, so this never writes. An unregistered metric id raises,
    matching :func:`record_measurement` and :func:`detail_copy`.
    """
    if metric_id not in _METRICS_BY_ID:
        raise ValueError(f"unknown metric id {metric_id!r}")
    data = load_defaults() if defaults is None else defaults
    metrics = data.get("metrics") if isinstance(data, Mapping) else None
    entry = metrics.get(metric_id) if isinstance(metrics, Mapping) else None
    raw = entry.get(TOLERANCE_FIELD) if isinstance(entry, Mapping) else None
    return _normalise_tolerance(raw)


# ---------------------------------------------------------------------------
# Archived-report parsing and backfill
# ---------------------------------------------------------------------------

_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
_DURATION_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*([A-Za-z]+)?\s*$")
#: Duration suffix -> milliseconds multiplier. A bare number is milliseconds,
#: matching the earliest milliseconds-era archived reports.
_DURATION_TO_MS = {
    "": 1.0,
    "ms": 1.0,
    "s": 1000.0,
    "sec": 1000.0,
}
_GENERATED_DATE_RE = re.compile(r"(?m)^-\s*Generated:\s*(\d{4}-\d{2}-\d{2})")
_FALLBACK_RATE_RE = re.compile(
    r"Fallback events:\s*\*\*[\d,]+\*\*\s*\(([\d.]+)% of requests\)"
)
_PERCENT_IN_TEXT_RE = re.compile(r"\(([\d.]+)%\)")


def _number(text: object) -> float | None:
    """First numeric token in *text* as a float (``None`` when there is none)."""
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        return float(text)
    match = _NUMBER_RE.search(str(text).replace(",", ""))
    return float(match.group(0)) if match else None


def _duration_ms(text: object, *, bare_unit: str = "ms") -> float | None:
    """A rendered duration cell as milliseconds, or ``None`` when not understood.

    Archived reports render duration percentiles with a per-cell unit — the
    middle-era ``## Time to first token`` rows say ``43.7s`` while later ones
    say ``670ms`` — so a unit-blind read of ``43.7s`` would be ``43.7`` ms, a
    sub-second value that then won the lower-is-better best-3 forever
    (LP-0MW20RKLE006TG4M). The suffix is therefore converted to the registry's
    ``ms`` unit here, and an unrecognised suffix is refused rather than guessed.

    *bare_unit* is what a cell **without** a suffix means, because each table
    declares its unit in the header: the ``## Time to first token`` table is in
    milliseconds (the earliest reports leave the suffix off a ``670``), while
    ``## Prefill vs decode`` declares its percentile columns in seconds (a bare
    ``33.5`` is 33.5 s). It defaults to the milliseconds reading.
    """
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        return float(text)
    match = _DURATION_RE.match(str(text).replace(",", ""))
    if not match:
        return None
    suffix = (match.group(2) or "").lower()
    multiplier = _DURATION_TO_MS.get(suffix if suffix else bare_unit)
    if multiplier is None:
        return None
    return float(match.group(1)) * multiplier


def _section(report_text: str, title: str) -> str | None:
    """Body of ``## <title>`` up to the next ``## `` heading (``None`` if absent)."""
    marker = f"## {title}"
    start = report_text.find(marker)
    if start < 0:
        return None
    body = report_text[start + len(marker) :]
    end = body.find("\n## ")
    return body if end < 0 else body[:end]


def _table_rows(section: str) -> list[list[str]]:
    rows = []
    for line in section.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        rows.append([cell.strip() for cell in stripped.strip("|").split("|")])
    return rows


def _column_index(header: Sequence[str], needle: str) -> int | None:
    for index, cell in enumerate(header):
        if needle in cell.lower():
            return index
    return None


def _row_for_bucket(rows: Sequence[Sequence[str]], bucket: str) -> Sequence[str] | None:
    """The table's all-buckets row, located by header rather than position."""
    if not rows:
        return None
    header = rows[0]
    bucket_column = _column_index(header, "bucket")
    if bucket_column is None:
        bucket_column = 0
    for row in rows[1:]:
        if bucket_column < len(row) and row[bucket_column].strip().lower() == bucket:
            return row
    return None


def _parse_fallback_rate(report_text: str) -> float | None:
    match = _FALLBACK_RATE_RE.search(report_text)
    return float(match.group(1)) if match else None


def _parse_speed(report_text: str, section_title: str) -> float | None:
    section = _section(report_text, section_title)
    if section is None:
        return None
    rows = _table_rows(section)
    if not rows:
        return None
    median_column = _column_index(rows[0], "median")
    row = _row_for_bucket(rows, "total")
    if median_column is None or row is None or median_column >= len(row):
        return None
    return _number(row[median_column])


def _parse_time_to_first_token(report_text: str) -> float | None:
    """Local-only p90 time to first token (ms) from ``## Prefill vs decode``.

    The archived report renders **two** first-token p90s over different
    populations: the ``## Time to first token`` ``| Total |`` row is the
    **combined local + remote** population (remote ``ttft_seconds=`` samples
    dominate its sample count and drag the p90 down to single-digit seconds),
    while the scorecard metric is the **local-only** p90
    (``aggregation.ttft_p90_ms(..., include_remote=False)``). Only the
    ``## Prefill vs decode`` ``Prefill (dispatch → first byte)`` ``p90 (s)``
    column is local-only — one sample per local stream, percentile in the
    column's declared seconds — so the seed derives the value from it and
    **never** falls back to the combined row: a combined value must not be
    seeded as if it were local-only, because it would install a
    lower-is-better best-3 target an order of magnitude below every actual
    (LP-0MWBLZ8HP005F6KO).

    A report without that row (earlier eras render no such section) or whose
    prefill row has no samples contributes nothing, so the caller reports the
    metric as skipped instead of guessing.
    """
    section = _section(report_text, "Prefill vs decode")
    if section is None:
        return None
    rows = _table_rows(section)
    if not rows:
        return None
    p90_column = _column_index(rows[0], "p90")
    if p90_column is None:
        return None
    for row in rows[1:]:
        if not row or not row[0].strip().lower().startswith("prefill"):
            continue
        if p90_column >= len(row):
            return None
        return _duration_ms(row[p90_column], bare_unit="s")
    return None


def _parse_gpu_busy(report_text: str) -> float | None:
    """Read the attributable GPU row of ``## Local model utilization``.

    Only the row whose label names the **attributable** scope is read, so an
    archived report rendering the retired power-only figure seeds **nothing**:
    the two definitions are never compared across the reset
    (LP-0MWG7KQVZ008DBZM Q4).
    """
    section = _section(report_text, "Local model utilization")
    if section is None:
        return None
    for row in _table_rows(section):
        if not row:
            continue
        label = row[0].strip().lower()
        if not label.startswith("gpu") or "attributable" not in label:
            continue
        for cell in row[1:]:
            percent = _PERCENT_IN_TEXT_RE.search(cell)
            if percent:
                return float(percent.group(1))
        return None
    return None


def _parse_denials_per_hour(report_text: str) -> float | None:
    section = _section(report_text, "Local contention prediction vs reality")
    if section is None:
        return None
    for row in _table_rows(section):
        if row and row[0].strip().lower() == "denials per hour" and len(row) > 1:
            return _number(row[1])
    return None


def _parse_local_tokens_by_column(report_text: str, column: str) -> float | None:
    """Sum a local-provider token column from ``## Tokens — by model``.

    Every row whose Provider cell is ``local`` contributes to the sum (a host
    can serve more than one local model); a report without that section or
    without a ``local`` row seeds nothing rather than reporting zero.
    """
    section = _section(report_text, "Tokens — by model")
    if section is None:
        return None
    rows = _table_rows(section)
    if not rows:
        return None
    header = rows[0]
    provider_column = _column_index(header, "provider")
    if provider_column is None:
        provider_column = 0
    value_column = _column_index(header, column)
    if value_column is None:
        return None
    total = 0.0
    found = False
    for row in rows[1:]:
        if provider_column >= len(row):
            continue
        if row[provider_column].strip().lower() != "local":
            continue
        if value_column >= len(row):
            continue
        value = _number(row[value_column])
        if value is not None:
            total += value
            found = True
    return total if found else None


#: Metric id -> archived-report parser. Only metrics whose value is rendered
#: directly in the archived report are parsed; a metric whose rendering is
#: absent (or changed era) is skipped rather than guessed.
_ARCHIVE_PARSERS = (
    ("fallback_rate", _parse_fallback_rate),
    ("decode_speed", lambda text: _parse_speed(text, "Decode speed")),
    ("prompt_eval_speed", lambda text: _parse_speed(text, "Prompt eval speed")),
    ("time_to_first_token", _parse_time_to_first_token),
    ("gpu_busy", _parse_gpu_busy),
    ("contention_denials_per_hour", _parse_denials_per_hour),
    (
        "local_tokens_input",
        lambda text: _parse_local_tokens_by_column(text, "input"),
    ),
    (
        "local_tokens_output",
        lambda text: _parse_local_tokens_by_column(text, "output"),
    ),
)


def archived_window_id(report_text: str, fallback: str) -> str:
    """Window id for an archived report: its ``Generated`` date, else *fallback*.

    The archived daily report's header records when it was generated; its date
    names the window the report covers, so run-to-run directory suffixes
    (``2026-08-07_2``) collapse onto one window and a re-run can never record
    the same day twice. A report whose ``Generated`` line is missing or
    unparseable falls back to *fallback* (the archive directory name) rather
    than guessing a date.
    """
    if isinstance(report_text, str):
        match = _GENERATED_DATE_RE.search(report_text)
        if match:
            return match.group(1)
    return str(fallback)


def parse_archived_report(report_text: str) -> dict[str, float]:
    """Extract the metric values an archived ``report.md`` renders reliably.

    Metrics whose figure is missing from that report era are omitted, never
    estimated: the caller seeds only what was actually rendered.
    """
    if not isinstance(report_text, str) or not report_text.strip():
        return {}
    parsed: dict[str, float] = {}
    for metric_id, parser in _ARCHIVE_PARSERS:
        value = parser(report_text)
        if value is not None:
            parsed[metric_id] = float(value)
    return parsed


def seed_history(state: dict, reports: Iterable[tuple[str, str]]) -> dict:
    """Seed the rolling history from archived reports (idempotent per window).

    *reports* is an iterable of ``(window_id, report_text)``. A metric already
    recorded for a window is left untouched, so re-running the backfill never
    duplicates history. Backfilled measurements carry the unknown-era
    fingerprint because an archived report does not record its configuration.
    Returns ``{"seeded", "already_present", "skipped_metrics"}`` where
    ``skipped_metrics`` maps each metric that no report could provide to the
    reason it was skipped.
    """
    seeded = 0
    already_present = 0
    reasons: dict[str, str] = {}
    provided: set[str] = set()
    for window_id, report_text in reports:
        window = str(window_id)
        parsed = parse_archived_report(report_text)
        for registered in METRIC_REGISTRY:
            if registered.id not in parsed:
                reasons.setdefault(
                    registered.id, "not rendered in the archived report"
                )
                continue
            provided.add(registered.id)
            if _has_window(state, registered.id, window):
                already_present += 1
                continue
            record_measurement(
                state,
                registered.id,
                window=window,
                value=parsed[registered.id],
                date=window,
                fingerprint=UNKNOWN_FINGERPRINT,
            )
            seeded += 1
    skipped = {
        registered.id: reasons[registered.id]
        for registered in METRIC_REGISTRY
        if registered.id not in provided and registered.id in reasons
    }
    return {
        "seeded": seeded,
        "already_present": already_present,
        "skipped_metrics": skipped,
    }
