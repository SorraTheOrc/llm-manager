"""Pin the starved-vs-genuine abandoned-drain rule (red-first, hermetic).

Parent: ``LP-0MWNEUJOH000KMG9`` AC1, AC2, AC3, AC4 and AC7.

The defect this module pins: ``abandoned_slot_drain`` arms a session-level
deferral for **every** post-acceptance eviction, including a dispatch that never
produced a byte of measured prefill progress because another session held the
only prefill slot (the 2026-11-18 22:39Z incident,
``cooldown_remaining=843s``). Nothing was draining in that case — the victim's
work never started upstream — so the victim was charged for another session's
prefill with a ~14-minute remote-only stretch. The same deferral also reports
the registry's 900 s memory TTL as its retry-after, although the documented
bound is one measured batch tail (p90 6.6 s).

The fixed contract (parent ACs):

- **starved** (``last_progress == 0`` and no resolved ``llama_task_id``): the
  abandonment is still recorded for capacity/annotation, but it creates no
  session-level drain deferral;
- **genuine** (measured progress recorded before the eviction): the session's
  immediate retry is still deferred, attributably, with a positive remaining
  window;
- the deferral window is the configured measured drain bound
  (``local_abandoned_drain_bound_seconds``, default one measured batch tail),
  never the 900 s registry TTL — which keeps governing only the annotation
  lifetime;
- no slot assignment, prefill-serialisation default or admission-guard verdict
  moves.

Red-first provenance: the fix-pinning assertions were marked
``xfail(strict=True)`` until the implementation children landed and removed
them:

- ``LP-0MXAZW503008YHN2`` — classify the abandonment as starved/genuine and
  carry ``progress_observed`` / ``class`` onto the registry entry;
- ``LP-0MXAZW7JM009NOX2`` — skip ``starved`` entries in the gate, cap the
  ``genuine`` deferral by ``local_abandoned_drain_bound_seconds`` and remove
  the remaining markers.

The genuine-abandonment regression guard and the AC7 invariant rows were never
xfail: they held before the fix and must keep holding after it.

Hermetic: injected monotonic clock, stub server, patched observability snapshot,
no live ``llama-server``, no network and no wall-clock sleeps.
"""

from __future__ import annotations

import asyncio
import copy
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

#: The implementation item that classifies the abandonment and removes the
#: ``xfail`` marker from the starved-class row.
IMPL_CLASSIFY_ITEM = "LP-0MXAZW503008YHN2"

#: The implementation item that skips starved entries, caps the genuine
#: deferral and removes the ``xfail`` markers from the bound rows.
IMPL_GATE_ITEM = "LP-0MXAZW7JM009NOX2"

#: The gate reason this module pins by token (parent AC1/AC2).
DRAIN_REASON = "abandoned_slot_drain"

#: The measured drain bound knob the gate item adds (plan, 2026-12-05): the
#: retry-after is capped by it instead of the 900 s registry memory TTL.
DRAIN_BOUND_CONFIG_KEY = "local_abandoned_drain_bound_seconds"

#: The starved class label (the registry's own constant, restated here so the
#: rendering assertions cannot drift from the value the code writes).
ABANDONMENT_CLASS_STARVED = "starved"
ABANDONMENT_CLASS_GENUINE = "genuine"

#: The documented measured bound: one batch tail at the measured rate, p90
#: 6.6 s (the figure the ``_abandoned_drain_remaining_for_session`` docstring
#: has always claimed). The default must be this, not ``ttl_seconds``.
DEFAULT_MEASURED_DRAIN_BOUND_S = 6.6


class _InjectedClock:
    """Monotonic clock that only advances when the test drives it."""

    def __init__(self) -> None:
        self._now = 0.0

    @property
    def now(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += seconds


class _TimeShim:
    """Replace ``router_helpers.time`` so only ``monotonic`` is injected."""

    def __init__(self, clock: _InjectedClock) -> None:
        self._clock = clock

    def monotonic(self) -> float:
        return self._clock.now

    def __getattr__(self, name: str):
        return getattr(__import__("time"), name)


def _config(**server_overrides) -> dict:
    server_cfg = {
        "session_slot_pool_size": 2,
        "local_dispatch_lease_timeout_seconds": 60,
        "local_dispatch_no_progress_timeout_seconds": 180,
        "local_dispatch_max_prefill_seconds": 900,
        # The backend-start gate is disabled so the release is decided by the
        # no-progress clock alone, exactly as the incident's watchdog was.
        "local_dispatch_queue_wait_budget_seconds": 0,
        "local_prefill_deadline_seconds": 120,
        "local_prefill_eta_factor": 1.5,
        # Prefills stay serialised by default (parent AC7 surface 2).
        "local_max_concurrent_prefills": 1,
        DRAIN_BOUND_CONFIG_KEY: DEFAULT_MEASURED_DRAIN_BOUND_S,
    }
    server_cfg.update(server_overrides)
    return {"server": server_cfg}


def _server_stub(records: dict | None = None, config: dict | None = None):
    """Minimal server stub with the dispatch-record state the sweep touches."""
    return SimpleNamespace(
        config=config or _config(),
        local_active_queries=0,
        local_active_queries_lock=asyncio.Lock(),
        local_dispatch_records=records if records is not None else {},
        local_dispatch_records_lock=asyncio.Lock(),
        local_prefill_in_flight={},
        local_prefill_in_flight_lock=asyncio.Lock(),
        logger=MagicMock(),
    )


def _dispatch_record(
    session_id: str,
    slot_id: int,
    *,
    last_progress: int,
    llama_task_id: int | None,
    started_at: float = 0.0,
) -> dict:
    """A production-shaped accepted dispatch record for *session_id*.

    ``last_progress == 0`` and ``llama_task_id is None`` is the **starved**
    shape (the dispatch never started upstream); ``last_progress > 0`` with a
    resolved task id is the **genuine** shape.
    """
    return {
        "backend": "local",
        "started_at": started_at,
        "last_progress_ts": started_at,
        "last_progress": last_progress,
        "active": True,
        "first_byte_seen": False,
        "expires_at": started_at + 600.0,
        "model_name": "Qwen3",
        "endpoint": None,
        "slot_id": slot_id,
        "llama_task_id": llama_task_id,
        "llama_task_id_reason": (
            None if llama_task_id is not None else "task_id_not_started"
        ),
        "estimated_tokens": 18581,
        "new_tokens": 2461,
        "eta_prefill_s": None,
        "prompt_fp": f"fp-{session_id}",
    }


def _record_drain(slot_id: int, session_id: str, reason: str, clock) -> dict:
    """Record a live abandonment entry directly (harness fixture only)."""
    from proxy.router_helpers import _record_abandoned_slot

    return _record_abandoned_slot(
        slot_id,
        session_id=session_id,
        reason=reason,
        now=clock.now,
    )


def _gate_refuses(
    srv,
    session_key: str,
    config: dict | None = None,
) -> tuple[bool, str, float]:
    """Run the real dispatch-gate introduction and return its verdict."""
    from proxy.router_helpers import _local_dispatch_gate

    return _local_dispatch_gate(
        srv,
        session_key,
        config=config if config is not None else srv.config,
        entry="lease_acquire",
    )


def _rendered_log_calls(mock, needle: str) -> list[str]:
    """Render the ``%``-formatted calls a mocked logger received."""
    rendered: list[str] = []
    for logged in getattr(mock, "call_args_list", []):
        args = logged.args
        if not args or not isinstance(args[0], str) or needle not in args[0]:
            continue
        try:
            rendered.append(args[0] % tuple(args[1:]))
        except (TypeError, ValueError):  # pragma: no cover - defensive
            rendered.append(args[0])
    return rendered


def _evict_via_production_watchdog(srv, clock: _InjectedClock, session_id: str):
    """Drive the real post-acceptance sink + registry recording path.

    Advances the injected clock past the no-progress window, runs the real
    stale-dispatch sweep (which emits ``local_eviction_after_acceptance`` and
    records the abandoned slot through ``_record_abandoned_identity``), and
    returns the recorded registry entry for the session.

    The classification must be produced by this real path, never by a test
    helper: that is what makes a starved victim indistinguishable from the
    incident's on ``dev``.
    """
    from proxy.router_helpers import (
        _abandoned_slot_for,
        _abandoned_slots,
        _cleanup_stale_local_dispatch,
    )

    clock.advance(181.0)
    asyncio.run(_cleanup_stale_local_dispatch(srv))

    entries = [
        entry
        for entry in _abandoned_slots.values()
        if entry.get("session_id") == session_id
    ]
    assert entries, (
        "the abandonment must still be recorded for capacity/annotation "
        "(parent AC1) — the fix only removes the session-level deferral"
    )
    entry = entries[-1]
    entry_slot = entry.get("slot_id")
    assert _abandoned_slot_for(entry_slot, now=clock.now) is entry, (
        "the recorded abandonment must be readable through the published "
        "annotation lookup"
    )
    return entry


@pytest.fixture
def clock() -> _InjectedClock:
    return _InjectedClock()


@pytest.fixture(autouse=True)
def _isolate_abandoned_state(monkeypatch, clock: _InjectedClock):
    """Isolate the registry, the clock and the cached ``/slots`` snapshot."""
    from proxy import observability
    from proxy import router_helpers as helpers

    monkeypatch.setattr(helpers, "time", _TimeShim(clock))
    # No cached ``/slots`` snapshot: the starved record must resolve no task
    # id, and the genuine one carries its own resolved id.
    monkeypatch.setattr(observability, "_last_slot_details_cache", {}, raising=False)
    helpers._reset_abandoned_slots()
    yield
    helpers._reset_abandoned_slots()


# ---------------------------------------------------------------------------
# AC1 / parent AC1+AC3 — a starved eviction must not defer the victim
# ---------------------------------------------------------------------------


def test_starved_eviction_records_abandonment_but_does_not_defer(clock):
    """AC1: the incident sequence — admit, zero-progress dispatch, watchdog
    eviction, next dispatch — must not refuse the victim.

    ``last_progress == 0`` and no resolved task id is exactly the starved
    shape: the victim's work never started upstream, so nothing is draining.
    The slot is still recorded for the status annotation (capacity), but the
    session's next dispatch is admitted — no ``abandoned_slot_drain`` refusal
    and no deferral log line.
    """
    from proxy.router_helpers import _try_acquire_local_dispatch
    from proxy.session import _slot_registry_key

    record = _dispatch_record(
        "sess-victim", 0, last_progress=0, llama_task_id=None
    )
    srv = _server_stub(records={"sess-victim": record})
    with patch.dict(
        "proxy.session._slot_owners",
        {_slot_registry_key(None, 0): "sess-victim"},
        clear=True,
    ):
        entry = _evict_via_production_watchdog(srv, clock, "sess-victim")

        # The eviction evidence must show the starved class on the line.
        eviction_lines = _rendered_log_calls(
            srv.logger.error, "local_eviction_after_acceptance"
        )
        assert eviction_lines, "the accepted dispatch eviction must be reported"
        assert "progress_observed=no" in eviction_lines[-1], (
            "fixture: a zero-progress eviction must render progress_observed=no: "
            f"{eviction_lines[-1]!r}"
        )
        assert entry.get("slot_id") == 0, (
            "the abandonment must still name the victim's slot"
        )

        refused, reason, remaining = _gate_refuses(srv, "sess-victim")
        assert refused is False, (
            "a starved (zero-progress) eviction must not defer the victim's "
            f"retry: refused={refused} reason={reason!r} "
            f"remaining={remaining!r}"
        )
        assert reason != DRAIN_REASON
        assert remaining == 0.0

        acquired, _owner, _count, _retry_after = asyncio.run(
            _try_acquire_local_dispatch(
                srv, max_local=2, session_key="sess-victim", backend="local"
            )
        )
        assert acquired is True, (
            "the next dispatch for the starved victim must be admitted locally"
        )

    drain_lines = _rendered_drain_lines(srv)
    refusals = [line for line in drain_lines if "refusing local dispatch" in line]
    assert not refusals, (
        "a starved eviction must emit no abandoned_slot_drain refusal: "
        f"{refusals}"
    )
    # Observed at the gate: the starved skip is admitted, and the skip itself
    # is logged so it stays countable (LP-0MXAZWA50007O7SI AC2).
    skips = [
        line
        for line in drain_lines
        if f"class={ABANDONMENT_CLASS_STARVED}" in line and "deferral=no" in line
    ]
    assert skips, f"the starved skip must be observable: {drain_lines}"


# ---------------------------------------------------------------------------
# AC2 / parent AC2 — a genuine abandonment still defers (regression guard)
# ---------------------------------------------------------------------------


def test_genuine_abandonment_still_defers_with_attributable_reason(clock):
    """AC2: measured progress before the eviction means real work may still be
    draining upstream — the protection must not regress.

    Not xfail: this holds on ``dev`` and must keep holding after the fix.
    """
    record = _dispatch_record(
        "sess-genuine", 1, last_progress=2461, llama_task_id=4242
    )
    srv = _server_stub(records={"sess-genuine": record})
    entry = _evict_via_production_watchdog(srv, clock, "sess-genuine")
    assert entry.get("slot_id") == 1

    eviction_lines = _rendered_log_calls(
        srv.logger.error, "local_eviction_after_acceptance"
    )
    assert eviction_lines and "progress_observed=yes" in eviction_lines[-1], (
        "fixture: a progressing dispatch must render progress_observed=yes: "
        f"{eviction_lines[-1:]!r}"
    )

    refused, reason, remaining = _gate_refuses(srv, "sess-genuine")
    assert refused is True, (
        "a genuine (measured-progress) abandonment must still defer the retry"
    )
    assert reason == DRAIN_REASON, "the deferral must stay attributable"
    assert remaining > 0.0, (
        "the deferral must carry the remaining measured drain window"
    )


# ---------------------------------------------------------------------------
# AC3 / parent AC3 — the window is the measured bound, not the registry TTL
# ---------------------------------------------------------------------------


def test_deferral_is_capped_by_the_configured_measured_drain_bound(clock):
    """AC3: an entry with ``ttl_seconds=900`` yields a ``cooldown_remaining``
    no greater than the configured measured bound.

    The bound is configured to a distinctive value (4.2 s) so a revert to the
    registry TTL — or a hard-coded default substitute — cannot pass. Once the
    measured bound elapses the victim is retried even though the registry
    entry is still live for its annotation lifetime.
    """
    from proxy.router_helpers import _abandoned_slot_for, _try_acquire_local_dispatch

    bound = 4.2
    assert bound != DEFAULT_MEASURED_DRAIN_BOUND_S
    srv = _server_stub(
        records={
            "sess-genuine": _dispatch_record(
                "sess-genuine", 1, last_progress=2461, llama_task_id=4242
            )
        },
        config=_config(**{DRAIN_BOUND_CONFIG_KEY: bound}),
    )
    entry = _evict_via_production_watchdog(srv, clock, "sess-genuine")
    assert entry.get("ttl_seconds") == 900.0, (
        "fixture: the registry entry must keep its 900 s annotation TTL — only "
        f"the session deferral is capped: {entry!r}"
    )

    refused, reason, remaining = _gate_refuses(srv, "sess-genuine")
    assert refused is True
    assert reason == DRAIN_REASON
    assert 0.0 < remaining <= bound, (
        "the deferral's retry-after is the configured measured drain bound "
        f"({bound}s), not the registry TTL (900 s): remaining={remaining!r}"
    )

    # The measured bound — not the registry TTL — ends the deferral. The
    # entry is still live as an annotation, so a TTL-governed window would
    # keep refusing here.
    clock.advance(bound + 0.1)
    assert _abandoned_slot_for(1, now=clock.now) is not None, (
        "fixture: the 900 s registry entry must still be live after the "
        "measured drain bound elapses"
    )
    acquired, _owner, _count, _retry_after = asyncio.run(
        _try_acquire_local_dispatch(
            srv, max_local=2, session_key="sess-genuine", backend="local"
        )
    )
    assert acquired is True, (
        "the bounded deferral must end at the measured drain bound, not at the "
        "registry TTL — a bound, not a quarantine"
    )


# ---------------------------------------------------------------------------
# AC7 / parent AC7 — adjacent surfaces are read-only and unchanged
# ---------------------------------------------------------------------------


def _slot_owner_snapshot() -> dict:
    from proxy import session as session_mod

    return copy.deepcopy(session_mod._slot_owners)


def test_starved_gate_read_changes_no_slot_assignment_or_prefill_state(clock):
    """AC7: the classification/gate read grants no capacity and writes nothing.

    A starved entry is present (the fix will skip it). Reading the gate must
    not rebind, clear or reassign the session's slot, must not write the
    prefill-in-flight registry, and the serialised-prefill default must stay
    ``1``.
    """
    from proxy.router_helpers import (
        DEFAULT_MAX_CONCURRENT_PREFILLS,
        _effective_prefill_cap,
        _max_concurrent_prefills,
    )
    from proxy.session import _slot_registry_key

    srv = _server_stub()
    slot_owners = {_slot_registry_key(None, 0): "sess-victim"}
    with patch.dict("proxy.session._slot_owners", slot_owners, clear=True):
        _record_drain(0, "sess-victim", "no_progress_watchdog", clock)
        owners_before = _slot_owner_snapshot()
        prefill_before = copy.deepcopy(srv.local_prefill_in_flight)

        _gate_refuses(srv, "sess-victim")

        assert _slot_owner_snapshot() == owners_before, (
            "the starved gate read wrote the slot assignment registry"
        )
        assert srv.local_prefill_in_flight == prefill_before, (
            "the starved gate read wrote the prefill-in-flight registry"
        )

    assert DEFAULT_MAX_CONCURRENT_PREFILLS == 1
    assert _max_concurrent_prefills({}) == 1
    assert _max_concurrent_prefills(None) == 1
    assert _effective_prefill_cap(_config()["server"], 2) == 1, (
        "prefills must stay serialised by default"
    )


@pytest.mark.asyncio
async def test_admission_guard_verdicts_are_unchanged_by_the_starved_class(
    monkeypatch, clock
):
    """AC7: the admission guard prices today's occupancy unchanged.

    The starved/genuine distinction is a routing-gate refinement: the guard's
    anonymous occupancy read must not see it. The (free slot, no free slot)
    verdicts are pinned through the real ``_prefill_admission_guard`` with a
    live starved registry entry present.
    """
    import proxy.provider as provider
    import proxy.server as server

    from proxy import prefill_eta

    endpoint = "http://localhost:8080"
    me = "sess-victim"
    other = "sess-other"

    def _record(session: str, token: int, *, active: bool = True) -> dict:
        import time as _time

        now = _time.monotonic()
        return {
            "backend": "local",
            "started_at": now,
            "active": active,
            "expires_at": now + 600.0,
            "model_name": "Qwen3",
            "endpoint": endpoint,
            "session": session,
            "dispatch_token": token,
            "dispatch_credits": [token],
            "streaming_dispatch_tokens": [token] if active else [],
        }

    def _install(monkeypatch, records: dict) -> None:
        active = sum(
            1 for rec in records.values() if rec.get("active")
        )
        for name, value in (
            ("local_dispatch_records", records),
            ("local_dispatch_records_lock", asyncio.Lock()),
            ("local_generating_queries", 0),
            ("local_generating_queries_lock", asyncio.Lock()),
            ("local_active_queries", active),
            ("local_active_queries_lock", asyncio.Lock()),
            ("local_prefill_in_flight", {}),
            ("local_prefill_in_flight_lock", asyncio.Lock()),
            ("active_queries", 0),
            ("config", _config()),
        ):
            monkeypatch.setattr(server, name, value, raising=False)

    def _decision_verdict(decision) -> str:
        if decision is None:
            return "inert"
        if not decision.active:
            return "admit"
        return "reject" if not decision.admit else "admit"

    for _ in range(6):
        prefill_eta.record_dispatch_sample("Qwen3", 6_000, 0.0, 23_400.0)
        prefill_eta.record_cold_measured_sample(
            "Qwen3", 6_000, 0.0, 6_000, 23_400.0
        )
    try:
        monkeypatch.setattr(
            provider, "expected_cached_ratio", lambda *a, **k: 0.0
        )
        monkeypatch.setattr(
            provider, "_local_occupant_prefill_seconds", lambda *a, **k: 0.0
        )

        # A live starved entry is present for the whole matrix.
        entry = _record_drain(0, me, "no_progress_watchdog", clock)
        assert entry["slot_id"] == 0

        verdicts = {}
        for scenario, records in (
            ("free_slot", {}),
            (
                "no_free_slot",
                {(endpoint, other): _record(other, 9111)},
            ),
        ):
            _install(monkeypatch, records)
            occupancy_before = provider._local_gate_occupancy(
                _config()["server"], 2, endpoint=endpoint
            )
            decision = await provider._prefill_admission_guard(
                _config(),
                {"llama_model": "Qwen3"},
                6_000,
                me,
                "medium",
                messages=[{"role": "user", "content": "hi"}],
                max_local=2,
                endpoint=endpoint,
            )
            occupancy_after = provider._local_gate_occupancy(
                _config()["server"], 2, endpoint=endpoint
            )
            assert occupancy_after == occupancy_before, (
                f"[{scenario}] the guard's occupancy read moved"
            )
            verdicts[scenario] = _decision_verdict(decision)
    finally:
        prefill_eta.reset()

    assert verdicts == {"free_slot": "admit", "no_free_slot": "reject"}, (
        "the admission-guard verdicts must be unchanged by the starved class: "
        f"{verdicts!r}"
    )


# ---------------------------------------------------------------------------
# AC3 — the configured knob, the disabled rollback and the prose/constant tie
# ---------------------------------------------------------------------------


def test_configured_drain_bound_reader_falls_back_on_missing_or_malformed():
    """AC3: a missing/malformed/non-numeric knob keeps the 6.6 s default, a
    negative value clamps to 0 (deferral disabled), and an explicit value is
    honoured — a config typo cannot silently disable the protection."""
    from proxy.router_helpers import (
        DEFAULT_ABANDONED_DRAIN_BOUND_SECONDS,
        _get_abandoned_drain_bound_seconds,
    )

    assert DEFAULT_ABANDONED_DRAIN_BOUND_SECONDS == DEFAULT_MEASURED_DRAIN_BOUND_S
    for config in (
        {},
        {"server": {}},
        _config(**{DRAIN_BOUND_CONFIG_KEY: "not-a-number"}),
        _config(**{DRAIN_BOUND_CONFIG_KEY: None}),
    ):
        assert (
            _get_abandoned_drain_bound_seconds(config)
            == DEFAULT_MEASURED_DRAIN_BOUND_S
        ), f"a missing/malformed knob must fall back to the default: {config!r}"
    assert _get_abandoned_drain_bound_seconds(
        _config(**{DRAIN_BOUND_CONFIG_KEY: -1})
    ) == 0.0
    assert _get_abandoned_drain_bound_seconds(
        _config(**{DRAIN_BOUND_CONFIG_KEY: 3.25})
    ) == 3.25


def test_zero_bound_disables_the_deferral(clock):
    """AC3 rollback: ``local_abandoned_drain_bound_seconds: 0`` admits a
    genuinely-abandoned session while the annotation stays live."""
    from proxy.router_helpers import _abandoned_slot_for

    record = _dispatch_record(
        "sess-genuine", 1, last_progress=2461, llama_task_id=4242
    )
    srv = _server_stub(
        records={"sess-genuine": record},
        config=_config(**{DRAIN_BOUND_CONFIG_KEY: 0}),
    )
    entry = _evict_via_production_watchdog(srv, clock, "sess-genuine")
    assert entry.get("ttl_seconds") == 900.0, (
        "the 900 s annotation TTL must be untouched by the deferral rollback"
    )

    refused, reason, remaining = _gate_refuses(srv, "sess-genuine")
    assert (refused, reason, remaining) == (False, "", 0.0)
    assert _abandoned_slot_for(1, now=clock.now) is not None, (
        "disabling the deferral must not drop the annotation"
    )


def test_legacy_entry_without_a_class_keeps_deferring(clock):
    """AC2 conservative default: an entry written without a ``class`` (a
    legacy/evidence-absent caller) is treated as ``genuine`` and still defers."""
    from proxy import router_helpers as helpers

    _record_drain(0, "sess-legacy", "no_progress_watchdog", clock)
    for entry in helpers._abandoned_slots.values():
        entry.pop("class", None)
    srv = _server_stub()
    refused, reason, remaining = _gate_refuses(srv, "sess-legacy")
    assert refused is True
    assert reason == DRAIN_REASON
    assert 0.0 < remaining <= DEFAULT_MEASURED_DRAIN_BOUND_S


def test_documented_bound_agrees_with_the_implemented_constant():
    """AC3: the prose cannot silently drift from the constant again.

    The docstring/comment have always claimed one measured batch tail (p90
    6.6 s) while the code returned the 900 s registry TTL. This parses the
    documented ``p90 <n> s`` figure out of the gate's docstrings/source and
    asserts it agrees with :data:`DEFAULT_ABANDONED_DRAIN_BOUND_SECONDS` — which
    must not be the registry TTL.
    """
    import inspect
    import re

    from proxy import router_helpers as helpers

    bound = helpers.DEFAULT_ABANDONED_DRAIN_BOUND_SECONDS
    assert bound == DEFAULT_MEASURED_DRAIN_BOUND_S
    assert bound != helpers.DEFAULT_ABANDONED_SLOT_TTL_SECONDS, (
        "the deferral bound must not be the registry annotation TTL"
    )

    for label, source in (
        (
            "_abandoned_drain_remaining_for_session",
            inspect.getdoc(helpers._abandoned_drain_remaining_for_session) or "",
        ),
        (
            "_record_abandoned_slot",
            inspect.getdoc(helpers._record_abandoned_slot) or "",
        ),
        ("_local_dispatch_gate", inspect.getsource(helpers._local_dispatch_gate)),
    ):
        numbers = {
            float(match)
            for match in re.findall(r"p90\s+([0-9]+(?:\.[0-9]+)?)\s*s", source)
        }
        assert numbers, (
            f"{label} must document the measured p90 drain bound: {source!r}"
        )
        for number in numbers:
            assert abs(number - bound) <= 0.05, (
                f"{label} documents p90 {number} s but the implemented bound is "
                f"{bound} s — the prose and the constant must agree"
            )


# ---------------------------------------------------------------------------
# Observability — the class and the deferral decision are readable from one
# line of the log (LP-0MXAZWA50007O7SI, parent AC5)
#
# Append-only by construction: both lines below keep every pre-existing key in
# its existing position and only *append* the new evidence, so a deployed
# positional parser is unaffected (item AC1, AC2, AC6).
# ---------------------------------------------------------------------------

def _rendered_drain_lines(srv) -> list[str]:
    """Render the ``reason=abandoned_slot_drain`` gate lines a stub emitted.

    The reason is a *positional* argument to the logger, so the format string
    never contains the token: match the rendered line, not the template.
    """
    return [
        line
        for line in _rendered_log_calls(srv.logger.info, "routing_skip_local")
        if f"reason={DRAIN_REASON}" in line
    ]


#: Keys every ``abandoned_slot_recorded`` line carried before this item.
RECORDED_LEGACY_KEYS = (
    "session",
    "endpoint",
    "slot",
    "slot_source",
    "reason",
    "ttl_s",
)

#: The evidence this item appends — strictly after ``ttl_s``.
RECORDED_APPENDED_KEYS = ("progress_observed", "class")

#: Keys every ``routing_skip_local`` line carried before this item.
SKIP_LEGACY_KEYS = ("session", "reason", "cooldown_remaining", "entry")


def _field_keys(rendered: str) -> list[str]:
    """Return the ``key=value`` field names of a rendered line, in order.

    Only the key block is read (the text after ``→`` is prose), so the
    assertion is about field order, which is what a positional parser sees.
    """
    head = rendered.split("→", 1)[0]
    return [token.split("=", 1)[0] for token in head.split() if "=" in token]


def _field_value(rendered: str, key: str) -> str | None:
    """Return the rendered value of *key* on a field-ordered line."""
    head = rendered.split("→", 1)[0]
    for token in head.split():
        name, _, value = token.partition("=")
        if name == key and _:
            return value
    return None


@pytest.mark.parametrize(
    ("session_id", "slot_id", "progress", "task_id", "observed", "klass"),
    (
        ("sess-starved", 0, 0, None, "no", ABANDONMENT_CLASS_STARVED),
        ("sess-genuine", 1, 2461, 4242, "yes", ABANDONMENT_CLASS_GENUINE),
    ),
)
def test_abandoned_slot_recorded_appends_progress_and_class_after_ttl_s(
    clock, session_id, slot_id, progress, task_id, observed, klass
):
    """AC1: ``progress_observed=`` and ``class=`` are appended **after** every
    pre-existing key, so ``ttl_s=`` keeps its position and a deployed
    positional parser is unaffected; the class label is pinned per case."""
    srv = _server_stub(
        records={
            session_id: _dispatch_record(
                session_id,
                slot_id,
                last_progress=progress,
                llama_task_id=task_id,
            )
        }
    )
    _evict_via_production_watchdog(srv, clock, session_id)

    lines = _rendered_log_calls(srv.logger.info, "abandoned_slot_recorded")
    assert len(lines) == 1, lines
    line = lines[0]

    assert _field_keys(line) == list(RECORDED_LEGACY_KEYS) + list(
        RECORDED_APPENDED_KEYS
    ), f"the new evidence must be appended after ttl_s: {line!r}"
    assert _field_value(line, "progress_observed") == observed, line
    assert _field_value(line, "class") == klass, line

    # Byte-for-byte: the new line starts with exactly the pre-change line, so
    # no pre-existing key was renamed, removed or reordered (AC6).
    assert line.split(" progress_observed=")[0] == (
        f"abandoned_slot_recorded session={session_id} endpoint=default "
        f"slot={slot_id} slot_source=assignment "
        f"reason=no_progress_watchdog ttl_s=900"
    ), line


@pytest.mark.parametrize(
    (
        "session_id",
        "progress",
        "task_id",
        "expected_keys",
        "expected_class",
        "refused",
    ),
    (
        (
            "sess-genuine",
            2461,
            4242,
            list(SKIP_LEGACY_KEYS) + ["class", "bound_s"],
            ABANDONMENT_CLASS_GENUINE,
            True,
        ),
        (
            "sess-starved",
            0,
            None,
            list(SKIP_LEGACY_KEYS) + ["class", "deferral"],
            ABANDONMENT_CLASS_STARVED,
            False,
        ),
    ),
)
def test_drain_gate_line_appends_the_class_and_the_applied_bound(
    clock,
    session_id,
    progress,
    task_id,
    expected_keys,
    expected_class,
    refused,
):
    """AC2: the ``routing_skip_local reason=abandoned_slot_drain`` line carries
    the decision — ``class=`` + ``bound_s=`` for a genuine deferral capped by
    the measured bound, ``class=starved deferral=no`` for a skipped starved
    entry — appended after ``entry=`` and nothing reordered."""
    bound = 4.2
    srv = _server_stub(
        records={
            session_id: _dispatch_record(
                session_id, 1, last_progress=progress, llama_task_id=task_id
            )
        },
        config=_config(**{DRAIN_BOUND_CONFIG_KEY: bound}),
    )
    _evict_via_production_watchdog(srv, clock, session_id)

    verdict, reason, remaining = _gate_refuses(srv, session_id)
    assert verdict is refused, (verdict, reason, remaining)

    lines = _rendered_drain_lines(srv)
    assert len(lines) == 1, lines
    line = lines[0]

    assert _field_keys(line) == expected_keys, line
    assert _field_value(line, "class") == expected_class, line
    # The decision is appended after every pre-existing key.
    assert line.split("entry=")[1].startswith("lease_acquire class="), line

    if refused:
        assert _field_value(line, "bound_s") == f"{bound:.1f}", (
            f"a genuine deferral must name the bound it was capped by: {line!r}"
        )
        assert "refusing local dispatch" in line, line
        assert "deferral=no" not in line, line
    else:
        assert _field_value(line, "deferral") == "no", line
        # A skip is not a refusal: the retry is admitted locally, so the line
        # must not claim the chain fell through.
        assert "refusing local dispatch" not in line, line


def test_warm_path_without_an_own_entry_logs_no_drain_line(clock):
    """AC2: the no-entry warm path stays silent, so every logged
    ``abandoned_slot_drain`` line is a countable decision (a capped genuine
    deferral or a skipped starved entry) and never a warm-path artefact."""
    srv = _server_stub()
    refused, reason, remaining = _gate_refuses(srv, "sess-warm")
    assert (refused, reason, remaining) == (False, "", 0.0)
    assert _rendered_drain_lines(srv) == []


def test_non_drain_gate_refusals_render_the_legacy_line_unchanged():
    """AC6: the appended decision belongs to the drain reason only — the other
    gate refusals render byte-identically to before this item."""
    from proxy.router_helpers import _log_local_dispatch_gate_skip

    srv = _server_stub()
    _log_local_dispatch_gate_skip(
        srv, "sess-x", "prefill_thrash_cooldown", 42.4, "router_dispatch"
    )
    assert _rendered_log_calls(srv.logger.info, "routing_skip_local") == [
        "routing_skip_local session=sess-x "
        "reason=prefill_thrash_cooldown cooldown_remaining=42s "
        "entry=router_dispatch "
        "→ refusing local dispatch, chain falls to next provider"
    ]


def test_recorded_line_defaults_an_evidence_absent_entry_to_genuine():
    """AC1: a hand-built (evidence-absent) entry still renders both fields with
    the conservative defaults, so the appended keys never render as ``None``."""
    from proxy.router_helpers import _log_abandoned_slot_recorded

    srv = _server_stub()
    _log_abandoned_slot_recorded(
        srv.logger,
        {"slot_id": 2, "reason": "orphan_cleanup", "ttl_seconds": 900.0},
        "assignment",
        "sess-x",
        None,
    )
    line = _rendered_log_calls(srv.logger.info, "abandoned_slot_recorded")[0]
    assert line.endswith(
        f"ttl_s=900 progress_observed=no class={ABANDONMENT_CLASS_GENUINE}"
    ), line
