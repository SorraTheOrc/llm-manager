"""Slot-attribution contract for ``local_eviction_after_acceptance`` (LP-0MXAZM3J30035WTY).

Parent epic: ``LP-0MX92P9SU004RBO7`` — slot attribution on the eviction line,
so the never-started fix (``LP-0MX91FB4U003EV5J``) can be *measured*, not
just enforced. W4 recorded **68 of 78** never-started aborts (87.2 %) with
``slot_id=unknown``: the eviction line emits ``slot_id=unknown`` unconditionally
whenever the dispatch record carries no slot, even though by release time the
proxy already knows the slot (the live session→slot registry
``proxy.session._slot_owners``) or can resolve it unambiguously from the cached
``/slots`` snapshot (``proxy.observability._last_slot_details_cache``).

Test-first note
---------------

The resolution slices are the sibling items

- ``LP-0MXAZM61U009P655`` — "Resolve the evicted session's slot from the live
  registry" (registry resolution), and
- ``LP-0MXAZM94X00507Z2`` — "Countable slot-unavailable reason and snapshot
  fallback" (snapshot fallback + ``slot_id_unavailable_reason=``),

which are blocked on this item by design. Until they land, every test here
that asserts a *resolution behaviour* skips with an explicit reason naming the
sibling item, so the suite stays green while the contract is pinned
(convention: ``LP-0MX3VKZPC005Z2AK``). The skip guards are **probes**: they
exercise the real eviction path and skip only when the pinned behaviour is
absent, so once a resolution slice lands these tests assert the contract
strictly and a mismatch fails loudly. The invariance tests (no upstream call,
decision unchanged) run unconditionally — they are green today and must stay
green after the resolution slices land.

Contract pinned here
--------------------

Resolution cascade at *release* time, for a record whose ``slot_id`` is
``None`` (the record-creation pin ``_pin_dispatch_slot`` runs before the
request reaches llama-server and is usually a no-op — the fix belongs here):

1. **Live registry.** The session holds a live ``(endpoint, slot_id)``
   assignment in ``proxy.session._slot_owners`` → emit that integer
   ``slot_id=`` (never ``unknown``).
2. **Snapshot fallback.** No registry assignment and **exactly one**
   ``is_processing`` slot in the cached ``/slots`` snapshot → emit that
   slot's id. Idle slots (stale ``id_task`` fossils) never resolve.
3. **Countable absence.** Nothing resolves →
   ``slot_id=unknown slot_id_unavailable_reason=<value>`` with ``<value>``
   from the closed vocabulary pinned below; the new key is appended
   **after every pre-existing key**.

Invariants that must hold with *and* without resolution:

- **No upstream call.** The eviction path issues no ``/slots`` HTTP request —
  the cache is the only source (llama-server holds ``/slots`` for >15 s
  during a prefill). A spy on the httpx transports records zero calls.
- **Attribution cascade.** Once a slot resolves, the llama task id is
  re-resolved for it, so the line carries ``task_started=yes`` or
  ``llama_task_id_reason=`` (existing AC10 contract) — a bare
  ``unknown/unknown`` cannot appear on a record with a resolvable slot.
- **No decision change.** The eviction ``reason``, the emitted/counted
  outcome and the boolean return are identical with and without resolution.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager

import httpx
import pytest

from proxy import admission_events, observability
from proxy import session as session_mod

pytestmark = pytest.mark.refactor_parity

#: Sibling item delivering registry resolution (this item blocks it).
REGISTRY_IMPL_ITEM = "LP-0MXAZM61U009P655"
#: Sibling item delivering the snapshot fallback and the countable reason.
REASON_IMPL_ITEM = "LP-0MXAZM94X00507Z2"

#: The closed vocabulary of ``slot_id_unavailable_reason=`` values, pinned by
#: this item (parent LP-0MX92P9SU004RBO7 plan: registry → snapshot → stated
#: reason). The implementation must publish exactly these four values.
PINNED_SLOT_UNAVAILABLE_REASONS = (
    "session_not_registered",
    "snapshot_unavailable",
    "no_processing_slot",
    "ambiguous_processing_slots",
)

#: A cached-snapshot fixture: one processing slot (3) among idle slots whose
#: ``id_task`` values are fossils of past tasks and must never resolve.
_SNAPSHOT_ONE_PROCESSING = [
    {"slot_id": 0, "is_processing": False, "id_task": 111, "n_decoded": 0},
    {"slot_id": 3, "is_processing": True, "id_task": 555, "n_decoded": 12},
    {"slot_id": 5, "is_processing": False, "id_task": -1, "n_decoded": 0},
]
_SNAPSHOT_TWO_PROCESSING = [
    {"slot_id": 1, "is_processing": True, "id_task": 222, "n_decoded": 3},
    {"slot_id": 2, "is_processing": True, "id_task": 333, "n_decoded": 7},
]
_SNAPSHOT_ALL_IDLE = [
    {"slot_id": 0, "is_processing": False, "id_task": 111, "n_decoded": 0},
    {"slot_id": 1, "is_processing": False, "id_task": -1, "n_decoded": 0},
]


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------


class _Srv:
    """Minimal server stub: no ``logger`` attribute, so the eviction sink
    falls back to the shared ``llama-proxy`` logger the collector attaches to."""


def _record(**overrides) -> dict:
    """An accepted, unserved dispatch record whose slot pin never landed
    (``slot_id=None``) — the W4 never-started population."""
    record = {
        "backend": "local",
        "endpoint": "local",
        "started_at": 1_000.0,
        "active": True,
        "model_name": "Qwen3",
        "estimated_tokens": 40_000,
        "new_tokens": 40_000,
        "eta_prefill_s": None,
        "slot_id": None,
        "llama_task_id": None,
        "first_byte_seen": False,
    }
    record.update(overrides)
    return record


@contextmanager
def _environment(*, slot_owners: dict | None = None, snapshot: list | None = None):
    """Install a registry/snapshot state and restore both afterwards.

    The contract reads the two module-level sources at call time, so the
    resolution slices must consult exactly these attributes.
    """
    owners_saved = dict(session_mod._slot_owners)
    cache_saved = list(observability._last_slot_details_cache)
    try:
        session_mod._slot_owners.clear()
        session_mod._slot_owners.update(slot_owners or {})
        observability._last_slot_details_cache.clear()
        observability._last_slot_details_cache.extend(snapshot or [])
        yield
    finally:
        session_mod._slot_owners.clear()
        session_mod._slot_owners.update(owners_saved)
        observability._last_slot_details_cache.clear()
        observability._last_slot_details_cache.extend(cache_saved)


def _emit(session_id: str, reason: str, record: dict, **kwargs):
    """Run the eviction sink once; return ``(emitted, line_or_None)``."""
    logger = logging.getLogger("llama-proxy")
    messages: list[str] = []

    class _Collector(logging.Handler):
        def emit(self, log_record: logging.LogRecord):
            messages.append(log_record.getMessage())

    handler = _Collector(level=logging.DEBUG)
    level_saved = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        emitted = admission_events.record_eviction_after_acceptance(_Srv(), session_id, reason, record, **kwargs)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level_saved)
    lines = [m for m in messages if "local_eviction_after_acceptance " in m]
    return emitted, (lines[-1] if lines else None)


def _field(line: str, key: str) -> str:
    """Extract the value of ``key=`` from an eviction line."""
    for token in line.split():
        if token.startswith(f"{key}="):
            return token[len(key) + 1 :]
    raise AssertionError(f"key {key!r} not found in {line!r}")


# ---------------------------------------------------------------------------
# Skip probes — skip until the resolution slices land, naming the sibling
# ---------------------------------------------------------------------------


def _probe_registry_resolution() -> bool:
    """True when the eviction path resolves the slot from the live registry."""
    with _environment(slot_owners={("local", 7): "session-probe"}):
        _, line = _emit("session-probe", "prefill_deadline", _record())
    return line is not None and "slot_id=7" in line and "slot_id=unknown" not in line


def _probe_snapshot_fallback() -> bool:
    """True when the single processing slot in the cache resolves."""
    with _environment(slot_owners={}, snapshot=_SNAPSHOT_ONE_PROCESSING):
        _, line = _emit("session-snap", "prefill_deadline", _record())
    return line is not None and "slot_id=3" in line


def _probe_unavailable_reason() -> bool:
    """True when an unresolvable slot states a countable reason."""
    with _environment(slot_owners={}, snapshot=[]):
        _, line = _emit("session-none", "prefill_deadline", _record())
    return line is not None and "slot_id_unavailable_reason=" in line


@pytest.fixture(scope="module")
def registry_resolution():
    """Skip guard for the registry-resolution contract (C2)."""
    admission_events.reset_eviction_after_acceptance_counters()
    resolved = _probe_registry_resolution()
    admission_events.reset_eviction_after_acceptance_counters()
    if not resolved:
        pytest.skip(f"eviction path does not resolve slot_id from the live registry yet ({REGISTRY_IMPL_ITEM})")
    return True


@pytest.fixture(scope="module")
def snapshot_fallback():
    """Skip guard for the snapshot-fallback contract (C3)."""
    admission_events.reset_eviction_after_acceptance_counters()
    resolved = _probe_snapshot_fallback()
    admission_events.reset_eviction_after_acceptance_counters()
    if not resolved:
        pytest.skip(
            f"eviction path does not resolve the single processing slot from "
            f"the cached snapshot yet ({REASON_IMPL_ITEM})"
        )
    return True


@pytest.fixture(scope="module")
def unavailable_reason():
    """Skip guard for the countable-absence contract (C3)."""
    admission_events.reset_eviction_after_acceptance_counters()
    stated = _probe_unavailable_reason()
    admission_events.reset_eviction_after_acceptance_counters()
    if not stated:
        pytest.skip(f"eviction path does not state a slot_id_unavailable_reason yet ({REASON_IMPL_ITEM})")
    return True


# ---------------------------------------------------------------------------
# AC1 — live registry resolution
# ---------------------------------------------------------------------------


def test_registry_assignment_resolves_slot_id(registry_resolution):
    """A record with ``slot_id=None`` and a live registry assignment emits an
    integer ``slot_id=`` — never ``unknown``."""
    with _environment(slot_owners={("local", 7): "session-reg"}):
        emitted, line = _emit("session-reg", "prefill_stalled", _record(), endpoint="local")

    assert emitted is True
    assert line is not None
    assert "slot_id=unknown" not in line
    assert _field(line, "slot_id") == "7"


def test_registry_assignment_is_scoped_to_the_evicted_session(registry_resolution):
    """Another session's registry binding must never be attributed."""
    with _environment(slot_owners={("local", 7): "other-session"}, snapshot=[]):
        _, line = _emit("session-mine", "prefill_stalled", _record())

    assert line is not None
    assert "slot_id=7" not in line
    assert "slot_id=unknown" in line


# ---------------------------------------------------------------------------
# AC2 — snapshot fallback
# ---------------------------------------------------------------------------


def test_snapshot_single_processing_slot_resolves(snapshot_fallback):
    """No registry assignment + exactly one ``is_processing`` slot in the
    cached snapshot → that slot's id is emitted."""
    with _environment(slot_owners={}, snapshot=_SNAPSHOT_ONE_PROCESSING):
        emitted, line = _emit("session-snap", "prefill_stalled", _record())

    assert emitted is True
    assert line is not None
    assert "slot_id=unknown" not in line
    assert _field(line, "slot_id") == "3"


def test_idle_snapshot_slots_never_resolve(snapshot_fallback):
    """Idle slots carry ``id_task`` fossils of past tasks: an all-idle
    snapshot is *not* a resolution."""
    with _environment(slot_owners={}, snapshot=_SNAPSHOT_ALL_IDLE):
        _, line = _emit("session-idle", "prefill_stalled", _record())

    assert line is not None
    assert "slot_id=unknown" in line


# ---------------------------------------------------------------------------
# AC3 — countable absence and key position
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "scenario,slot_owners,snapshot",
    [
        ("no snapshot at all", {}, []),
        ("no processing slot", {}, _SNAPSHOT_ALL_IDLE),
        ("ambiguous processing slots", {}, _SNAPSHOT_TWO_PROCESSING),
    ],
)
def test_unresolvable_slot_states_a_closed_vocab_reason(unavailable_reason, scenario, slot_owners, snapshot):
    """When nothing resolves the line emits ``slot_id=unknown
    slot_id_unavailable_reason=<value>`` with ``<value>`` from the closed
    vocabulary."""
    with _environment(slot_owners=slot_owners, snapshot=snapshot):
        emitted, line = _emit("session-none", "prefill_stalled", _record())

    assert emitted is True, f"scenario {scenario!r}: event still emitted"
    assert line is not None
    assert "slot_id=unknown" in line
    reason = _field(line, "slot_id_unavailable_reason")
    assert reason in PINNED_SLOT_UNAVAILABLE_REASONS, (
        f"scenario {scenario!r}: reason {reason!r} outside the closed vocabulary {PINNED_SLOT_UNAVAILABLE_REASONS}"
    )


def test_unavailable_reason_key_is_appended_after_all_pre_existing_keys(
    unavailable_reason,
):
    """The new key never moves a pre-existing key: with no caller evidence it
    is the last ``key=value`` token on the line."""
    with _environment(slot_owners={}, snapshot=[]):
        _, line = _emit("session-pos", "prefill_stalled", _record())

    assert line is not None
    tokens = line.split()
    assert tokens[-1].startswith("slot_id_unavailable_reason="), (
        f"slot_id_unavailable_reason must be appended after every pre-existing key, got trailing token {tokens[-1]!r}"
    )


def test_closed_vocabulary_is_published():
    """The implementation publishes exactly the four pinned reason values as
    a closed vocabulary (placement: the eviction sink, falling back to the
    observability module where ``SLOT_TASK_UNAVAILABLE_REASONS`` lives)."""
    vocabulary = getattr(admission_events, "SLOT_ID_UNAVAILABLE_REASONS", None) or getattr(
        observability, "SLOT_ID_UNAVAILABLE_REASONS", None
    )
    if vocabulary is None:
        pytest.skip(f"slot_id_unavailable_reason vocabulary not published yet ({REASON_IMPL_ITEM})")
    assert set(vocabulary) == set(PINNED_SLOT_UNAVAILABLE_REASONS)


# ---------------------------------------------------------------------------
# AC4 — no upstream call (invariance: green today, must stay green)
# ---------------------------------------------------------------------------


def test_eviction_path_issues_no_upstream_slots_request(monkeypatch):
    """The eviction path issues no ``/slots`` HTTP request: an httpx spy
    records zero calls on both the resolvable and the unresolvable paths —
    the cache is the only source (llama-server holds ``/slots`` for >15 s
    during a prefill)."""
    calls: list[str] = []

    def _spy_sync(self, request, *args, **kwargs):
        calls.append(f"sync {request.method} {request.url.path}")
        return httpx.Response(200, json=[], request=request)

    async def _spy_async(self, request, *args, **kwargs):
        calls.append(f"async {request.method} {request.url.path}")
        return httpx.Response(200, json=[], request=request)

    monkeypatch.setattr(httpx.Client, "send", _spy_sync)
    monkeypatch.setattr(httpx.AsyncClient, "send", _spy_async)

    # Registry-resolvable scenario (resolution must come from the registry).
    with _environment(slot_owners={("local", 7): "session-spy"}, snapshot=[]):
        _emit("session-spy", "prefill_deadline", _record())
    # Snapshot-fallback scenario (resolution must come from the cache).
    with _environment(slot_owners={}, snapshot=_SNAPSHOT_ONE_PROCESSING):
        _emit("session-spy", "prefill_deadline", _record())
    # Unresolvable scenario (the stated reason must also be cache-only).
    with _environment(slot_owners={}, snapshot=[]):
        _emit("session-spy", "prefill_deadline", _record())

    assert calls == [], f"eviction path made upstream call(s): {calls}"


# ---------------------------------------------------------------------------
# AC5 — attribution cascade (invariant of the existing AC10 contract)
# ---------------------------------------------------------------------------


def test_resolved_slot_reresolves_a_started_task_id(registry_resolution):
    """A resolved slot re-resolves the llama task id: a processing slot with
    a live ``id_task`` yields ``task_started=yes`` and the id on the line."""
    snapshot = [{"slot_id": 7, "is_processing": True, "id_task": 999, "n_decoded": 5}]
    with _environment(slot_owners={("local", 7): "session-cascade"}, snapshot=snapshot):
        _, line = _emit("session-cascade", "prefill_deadline", _record())

    assert line is not None
    assert "slot_id=7" in line
    assert _field(line, "task_started") == "yes"
    assert _field(line, "llama_task_id") == "999"


def test_resolved_slot_without_started_task_never_reports_bare_unknown(
    registry_resolution,
):
    """A resolved slot whose task has not started carries
    ``llama_task_id_reason=`` — a bare ``unknown/unknown`` cannot appear on a
    record with a resolvable slot."""
    snapshot = [{"slot_id": 7, "is_processing": False, "id_task": 42, "n_decoded": 0}]
    with _environment(slot_owners={("local", 7): "session-cascade"}, snapshot=snapshot):
        _, line = _emit("session-cascade", "prefill_deadline", _record())

    assert line is not None
    assert "slot_id=7" in line
    if "llama_task_id=unknown" in line:
        assert "llama_task_id_reason=" in line, f"bare unknown/unknown on a resolvable slot: {line!r}"
    # The slot is resolved but idle: the existing AC10 contract reports the
    # task as not started rather than the stale fossil id (42).
    assert _field(line, "task_started") == "no"
    assert _field(line, "llama_task_id_reason") == "task_id_not_started"


# ---------------------------------------------------------------------------
# AC6 — no decision change (invariance: green today, must stay green)
# ---------------------------------------------------------------------------


def test_decision_unchanged_without_resolution():
    """With nothing resolvable the event is still emitted once, counted under
    its reason, and returns ``True``."""
    admission_events.reset_eviction_after_acceptance_counters()
    try:
        with _environment(slot_owners={}, snapshot=[]):
            emitted, line = _emit("session-a", "prefill_deadline", _record())

        assert emitted is True
        assert line is not None
        assert _field(line, "reason") == "prefill_deadline"
        counters = admission_events.eviction_after_acceptance_counters()
        assert counters["by_reason"].get("prefill_deadline") == 1
        assert counters["total"] == 1
    finally:
        admission_events.reset_eviction_after_acceptance_counters()


def test_decision_unchanged_with_resolution(registry_resolution):
    """With a resolvable slot the reason, the counter increment and the
    boolean return are identical to the unresolvable case."""
    admission_events.reset_eviction_after_acceptance_counters()
    try:
        with _environment(slot_owners={("local", 7): "session-b"}):
            emitted, line = _emit("session-b", "prefill_deadline", _record())

        assert emitted is True
        assert line is not None
        assert _field(line, "reason") == "prefill_deadline"
        counters = admission_events.eviction_after_acceptance_counters()
        assert counters["by_reason"].get("prefill_deadline") == 1
        assert counters["total"] == 1
    finally:
        admission_events.reset_eviction_after_acceptance_counters()


def test_suppression_paths_are_unchanged_by_resolution(registry_resolution):
    """A served dispatch and a duplicate release stay suppressed even when
    the slot resolves."""
    admission_events.reset_eviction_after_acceptance_counters()
    try:
        with _environment(slot_owners={("local", 7): "session-c"}):
            served = _emit("session-c", "prefill_deadline", _record(first_byte_seen=True))
            assert served[0] is False

            record = _record()
            first = _emit("session-c", "prefill_deadline", record)
            second = _emit("session-c", "prefill_deadline", record)
            assert first[0] is True
            assert second[0] is False

        counters = admission_events.eviction_after_acceptance_counters()
        assert counters["by_reason"].get("prefill_deadline") == 1
    finally:
        admission_events.reset_eviction_after_acceptance_counters()


# ---------------------------------------------------------------------------
# LP-0MXAZM61U009P655 — resolver unit tests (registry resolution, slice C2)
# ---------------------------------------------------------------------------


def test_resolve_eviction_slot_registry_hit():
    """The live registry's assignment for the session resolves to its slot id."""
    with _environment(slot_owners={("local", 7): "s-hit"}):
        slot_id, reason = observability.resolve_eviction_slot("s-hit", "local")
    assert slot_id == 7
    assert reason is None


def test_resolve_eviction_slot_prefers_exact_endpoint_over_legacy_label():
    """With assignments under several endpoint labels the evicted request's
    own endpoint wins over the legacy empty label."""
    with _environment(slot_owners={("", 4): "s-both", ("remote", 9): "s-both"}):
        slot_id, _reason = observability.resolve_eviction_slot("s-both", "remote")
    assert slot_id == 9


def test_resolve_eviction_slot_normalises_the_local_endpoint_literal():
    """The registry stores the empty label for the legacy single pool; the
    ``"local"`` literal resolves against it (the same normalisation
    ``router_helpers._abandoned_slot_lookup`` applies)."""
    with _environment(slot_owners={("", 4): "s-legacy"}):
        slot_id, _reason = observability.resolve_eviction_slot("s-legacy", "local")
    assert slot_id == 4


def test_resolve_eviction_slot_registry_miss():
    """Another session's binding is not this session's slot: a miss returns
    ``(None, <reason>)`` rather than an id."""
    with _environment(slot_owners={("local", 7): "other-session"}):
        slot_id, reason = observability.resolve_eviction_slot("s-miss", "local")
    assert slot_id is None
    assert reason == observability.EVICTION_SLOT_REASON_NOT_REGISTERED


def test_resolve_eviction_slot_malformed_registry_never_raises():
    """Non-integer / negative / boolean slot ids and malformed key components
    are skipped, never propagated: the resolver reads them as a miss."""
    malformed = {
        ("local", "seven"): "s-bad",  # non-integer slot id
        ("local", -1): "s-bad",  # negative slot id
        ("local", True): "s-bad",  # bool is not a slot id
        (None, 1): "s-bad",  # malformed endpoint component
    }
    with _environment(slot_owners=malformed):
        slot_id, reason = observability.resolve_eviction_slot("s-bad", "local")
    assert slot_id is None
    assert reason is not None


def test_resolve_eviction_slot_unreadable_registry_never_raises():
    """A registry that explodes while being read reads as a miss: the
    resolver never raises into the eviction path."""

    class _Boom:
        def items(self):
            raise RuntimeError("registry exploded")

    slot_id, reason = observability.resolve_eviction_slot(
        "s-boom", "local", snapshot=_Boom()
    )
    assert slot_id is None
    assert reason is not None


def test_resolved_slot_is_written_back_to_the_record(registry_resolution):
    """The resolved id persists on the dispatch record (``record["slot_id"]``)
    so a later reader of the record sees the same attribution."""
    record = _record()
    with _environment(slot_owners={("local", 7): "session-wb"}):
        emitted, line = _emit("session-wb", "prefill_deadline", record, endpoint="local")

    assert emitted is True
    assert line is not None
    assert _field(line, "slot_id") == "7"
    assert record["slot_id"] == 7


def test_existing_real_slot_id_is_never_overwritten(registry_resolution):
    """Resolution only fills a record whose slot is not a real id: a record
    that already carries one keeps it even when the registry names another."""
    with _environment(slot_owners={("local", 9): "session-keep"}):
        _, line = _emit("session-keep", "prefill_deadline", _record(slot_id=3), endpoint="local")

    assert line is not None
    assert _field(line, "slot_id") == "3"
    assert "slot_id_unavailable_reason=" not in line


# ---------------------------------------------------------------------------
# LP-0MXAZM94X00507Z2 — snapshot fallback + countable absence (slice C3)
# ---------------------------------------------------------------------------


def test_resolve_snapshot_single_processing_slot_resolves():
    """Exactly one ``is_processing`` slot in the cached snapshot resolves."""
    with _environment(snapshot=_SNAPSHOT_ONE_PROCESSING):
        slot_id, reason = observability.resolve_eviction_slot_from_snapshot("s-snap")
    assert slot_id == 3
    assert reason is None


def test_resolve_snapshot_zero_processing_slots():
    """An all-idle snapshot names ``no_processing_slot`` — idle fossils never
    resolve."""
    with _environment(snapshot=_SNAPSHOT_ALL_IDLE):
        slot_id, reason = observability.resolve_eviction_slot_from_snapshot("s-snap")
    assert slot_id is None
    assert reason == "no_processing_slot"


def test_resolve_snapshot_ambiguous_processing_slots():
    """More than one processing slot names ``ambiguous_processing_slots``
    instead of guessing."""
    with _environment(snapshot=_SNAPSHOT_TWO_PROCESSING):
        slot_id, reason = observability.resolve_eviction_slot_from_snapshot("s-snap")
    assert slot_id is None
    assert reason == "ambiguous_processing_slots"


def test_resolve_snapshot_unavailable_when_cache_empty():
    """An empty cached snapshot names ``snapshot_unavailable``."""
    with _environment(snapshot=[]):
        slot_id, reason = observability.resolve_eviction_slot_from_snapshot("s-snap")
    assert slot_id is None
    assert reason == "snapshot_unavailable"


def test_resolve_snapshot_not_registered_without_session():
    """With no session to attribute there is nothing to look up:
    ``session_not_registered``."""
    with _environment(snapshot=_SNAPSHOT_ONE_PROCESSING):
        slot_id, reason = observability.resolve_eviction_slot_from_snapshot("")
    assert slot_id is None
    assert reason == "session_not_registered"


def test_resolve_snapshot_malformed_snapshot_never_raises():
    """Malformed snapshot entries are skipped without raising: entries with a
    non-real slot id or non-dict items never resolve."""
    malformed = [
        "not-a-dict",
        {"slot_id": "seven", "is_processing": True},
        {"slot_id": -1, "is_processing": True},
        {"slot_id": True, "is_processing": True},
    ]
    with _environment(snapshot=malformed):
        slot_id, reason = observability.resolve_eviction_slot_from_snapshot("s-bad")
    assert slot_id is None
    assert reason == "no_processing_slot"


def test_closed_vocabulary_values_are_the_pinned_four():
    """``SLOT_ID_UNAVAILABLE_REASONS`` is a closed tuple exported from the
    observability module."""
    vocab = observability.SLOT_ID_UNAVAILABLE_REASONS
    assert isinstance(vocab, tuple)
    assert set(vocab) == set(PINNED_SLOT_UNAVAILABLE_REASONS)


def test_line_emits_no_processing_slot_reason(unavailable_reason):
    with _environment(slot_owners={}, snapshot=_SNAPSHOT_ALL_IDLE):
        _, line = _emit("session-zero", "prefill_stalled", _record())
    assert line is not None
    assert _field(line, "slot_id") == "unknown"
    assert _field(line, "slot_id_unavailable_reason") == "no_processing_slot"


def test_line_emits_ambiguous_processing_slots_reason(unavailable_reason):
    with _environment(slot_owners={}, snapshot=_SNAPSHOT_TWO_PROCESSING):
        _, line = _emit("session-amb", "prefill_stalled", _record())
    assert line is not None
    assert _field(line, "slot_id") == "unknown"
    assert _field(line, "slot_id_unavailable_reason") == "ambiguous_processing_slots"


def test_line_emits_snapshot_unavailable_reason(unavailable_reason):
    with _environment(slot_owners={}, snapshot=[]):
        _, line = _emit("session-empty", "prefill_stalled", _record())
    assert line is not None
    assert _field(line, "slot_id") == "unknown"
    assert _field(line, "slot_id_unavailable_reason") == "snapshot_unavailable"


def test_line_emits_session_not_registered_reason(unavailable_reason):
    """No registry assignment and no session to look up: the line names
    ``session_not_registered``."""
    with _environment(slot_owners={}, snapshot=_SNAPSHOT_ONE_PROCESSING):
        _, line = _emit("", "prefill_stalled", _record())
    assert line is not None
    assert _field(line, "slot_id") == "unknown"
    assert _field(line, "slot_id_unavailable_reason") == "session_not_registered"


def test_unavailable_reason_is_appended_after_caller_evidence(unavailable_reason):
    """The new key follows caller ``extra_fields`` too: nothing pre-existing
    moves and the reason stays the trailing token."""
    with _environment(slot_owners={}, snapshot=[]):
        _, line = _emit(
            "session-extra",
            "prefill_stalled",
            _record(),
            extra_fields={"measured_cache_deficit": 12},
        )
    assert line is not None
    assert "measured_cache_deficit=12" in line
    tokens = line.split()
    assert tokens[-1].startswith("slot_id_unavailable_reason=")


def test_resolved_fallback_emits_no_unavailable_reason(unavailable_reason):
    """When the snapshot fallback resolves, the line carries no
    ``slot_id_unavailable_reason`` key."""
    with _environment(slot_owners={}, snapshot=_SNAPSHOT_ONE_PROCESSING):
        _, line = _emit("session-resolved", "prefill_stalled", _record())
    assert line is not None
    assert _field(line, "slot_id") == "3"
    assert "slot_id_unavailable_reason=" not in line


def test_every_emitted_reason_is_in_the_closed_vocabulary(unavailable_reason):
    """Every emitted ``slot_id_unavailable_reason`` is a member of the
    closed vocabulary."""
    scenarios = [
        ("session-vocab", [], []),
        ("session-vocab", [], _SNAPSHOT_ALL_IDLE),
        ("session-vocab", [], _SNAPSHOT_TWO_PROCESSING),
        ("", [], _SNAPSHOT_ONE_PROCESSING),
    ]
    vocab = observability.SLOT_ID_UNAVAILABLE_REASONS
    for session_id, slot_owners, snapshot in scenarios:
        with _environment(slot_owners=slot_owners, snapshot=snapshot):
            _, line = _emit(session_id, "prefill_stalled", _record())
        assert line is not None
        reason = _field(line, "slot_id_unavailable_reason")
        assert reason in vocab, f"emitted reason {reason!r} outside {vocab}"
