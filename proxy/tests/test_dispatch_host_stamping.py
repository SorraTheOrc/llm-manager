"""Dispatch-record host stamping and slot-second accumulation (LP-0MX3VUPJB001L95A).

The parent epic (``LP-0MX3LRGWF008CTK0``) gives every local dispatch lease the
client host it came from, so ``GET /llama/local/status`` can attribute local GPU
slot-seconds per host. ``proxy/lease_hosts.py`` (``LP-0MX3VLSBB004VPNR``) owns
the bounded counters; this module pins the **integration seam** in
``proxy/proxy/router_helpers.py``:

* acquisition (``_try_acquire_local_dispatch``) stamps the resolved
  ``client_ip`` / ``client_ip_source`` on the ``local_dispatch_records`` entry
  and opens the host's live lease;
* every release / reap / teardown path accumulates that host's slot-seconds
  (the lease wall-clock duration, acquisition → release) and closes the lease;
* a lease with no resolvable ``Request`` (background cleanup) is attributed to
  the explicit ``unknown`` bucket and never raises.

Test-first note
---------------

The stamping and accumulation are delivered by the sibling implementation item
``LP-0MX3VMF7Z0024SOK`` ("Implement: stamp client_ip on local dispatch
records"), which was blocked on this item by design (parent
``LP-0MX3LRGWF008CTK0``), mirroring the ``proxy/tests/test_lease_hosts.py``
precedent. That contract has now landed, so the temporary ``_stamping_landed()``
skip-guard was deleted with the implementing commit: from then on these tests
assert the contract strictly and a mismatch (or a removed
stamp/accumulation) fails loudly.

Contract pinned here
--------------------

``local_dispatch_records`` entry, after a local acquisition with a ``Request``
in scope::

    "client_ip":         str   # _resolve_client_ip(request)[0]
    "client_ip_source":  str   # "header" (X-Forwarded-For / X-Real-IP) or "direct"

Accumulation (via ``proxy.lease_hosts``)::

    observe_start(host)                    # at acquisition (live +1)
    observe_release(host, slot_seconds)    # at release / reap / teardown

``slot_seconds`` is the lease wall-clock duration measured from the record's
``started_at`` to the release. Each released lease is counted **exactly once**
across all release paths (an idempotent re-release and a reap of an
already-released record must not accumulate again), and an unresolvable host
lands in ``lease_hosts.UNKNOWN_HOST`` (``"unknown"``), never raising.

Acceptance-criterion map
------------------------

- **AC1** — ``test_acquire_stamps_forwarded_client_identity`` and
  ``test_acquire_stamps_direct_client_identity``.
- **AC2** — ``test_release_accumulates_slot_seconds_for_the_host`` and
  ``test_release_is_idempotent_and_never_double_counts``.
- **AC3** — ``test_reaper_accumulates_slot_seconds_for_an_abandoned_lease`` and
  ``test_client_disconnect_teardown_accumulates_slot_seconds``.
- **AC4** — ``test_note_local_dispatch_release_accumulates_slot_seconds``.
- **AC5** — ``test_acquire_and_release_without_a_request_use_the_unknown_bucket``,
  ``test_note_local_dispatch_release_without_a_record_never_raises`` and
  ``test_acquire_without_a_request_fabricates_no_identity``.
- **AC6 (red-green)** — measured on the test-first item before the guard was
  removed: deleting the stamp (record keys) or the accumulation
  (``observe_release`` call) fails these tests.

Gauge leak red tests (LP-0MX6OTUL0008528M, parent LP-0MX6NKOX0009YKU8)
--------------------------------------------------------------------

The per-host registry's arithmetic is correct (``live = opened - closed``); the
defect is *when* the integration calls it. A successful turn's end-of-request
credit claim (``_claim_local_dispatch_credit``, reached through
``_decrement_local_active_queries``) marks the record inactive but never calls
``observe_release``, so a completed turn leaves its host lease open and
``live_local_leases`` becomes a cumulative total instead of a gauge. These
tests drive the dispatch *records* + release paths (never the registry alone):

- ``test_live_local_leases_returns_to_zero_after_completed_turns`` — the leak
  cycle (250 completed turns on one session key); it was pinned red with
  ``xfail(strict=True)`` on the test-first item and its marker was removed by
  the fix item ``LP-0MX6OTV8W002LW1D`` (``Close each lease once at
  retirement``), the commit that made it pass.
- ``test_live_local_leases_gauges_overlapping_dispatches`` — ``live`` measures
  in-flight leases (K overlapping dispatches read K).
- ``test_live_local_leases_returns_to_zero_after_overlapping_completions`` —
  the same gauge returns to 0 once every overlapping turn completes (marker
  removed by the same fix item).

Retirement exactly-once (LP-0MX6OTV8W002LW1D)
---------------------------------------------

The lease unit is the **record**, not the credit: an overlapping sibling joins
the live record and takes its own credit without a second ``observe_start``.
So the close is keyed on the record's retirement (its last credit claimed, or
its pop), never on an individual credit release while ``dispatch_credits`` is
non-empty:

- ``_close_record_lease(record)`` is the single, idempotent close (it marks the
  record ``lease_closed`` inside the retiring critical section), called from
  the retirement point in ``_claim_local_dispatch_credit`` and from the
  accumulation point ``_account_local_dispatch_release`` that every other
  release / reaper / teardown path funnels through.
- ``test_completion_closes_the_lease_once_at_retirement`` — the completion
  path closes one lease, with the lease's wall-clock ``slot_seconds``, and a
  later reap of the retired record cannot close it again (the session-eviction
  double close, and every "reap after release" shape).
- ``test_second_completion_cannot_close_the_lease_again`` — a duplicate /
  racing completion cleanup is a no-op for the lease.
- ``test_overlapping_credits_close_only_on_the_last_retirement`` — an
  in-flight sibling keeps the lease live until the last credit retires it.
- ``test_shared_close_helper_is_idempotent_per_record`` — the helper itself is
  the exactly-once guard (retirement then accumulation = one close).
- ``test_session_eviction_closes_one_lease_only`` — eviction closes the lease
  once even though it both retires (claim) and releases (pop + note).

Anonymous acquisition pair (LP-0MX6OTVYO0004U15)
------------------------------------------------

The **anonymous** / non-explicit dispatch path
(``_increment_local_active_queries``) is a second acquisition path: it creates
a dispatch record like the explicit one, but it historically never called
``observe_start`` while its release did call ``observe_release``, so an
unattributable ``unknown`` bucket reported ``leases_opened=0,
leases_closed>0``. It now opens one lease for the record it creates, attributed
to the record's ``client_ip`` when one is threaded and to
``lease_hosts.UNKNOWN_HOST`` otherwise (this path stamps no ``client_ip``, so in
practice ``unknown``), which keeps the ``unknown`` bucket a truthful view of
unattributable work:

- ``test_anonymous_acquisition_opens_one_unknown_lease`` — creating the record
  opens exactly one lease in the ``unknown`` bucket.
- ``test_anonymous_completion_closes_the_same_lease_once`` — the red test for
  the phantom bucket: acquire → non-explicit completion leaves ``opened=1,
  closed=1, live=0`` and no bucket with ``closed > opened``.
- ``test_anonymous_sibling_credit_opens_no_second_lease`` — a joined sibling
  dispatch opens nothing, and the record's retirement closes the one lease.
- ``test_anonymous_release_closes_the_lease_once`` — an explicit release of the
  anonymous record closes the same lease exactly once.
- ``test_anonymous_acquisition_survives_a_broken_logger`` — fail-open: a
  raising logger cannot break request handling.
"""

from __future__ import annotations

import asyncio
import importlib
import time
from types import SimpleNamespace

import proxy.router as router
import proxy.router_helpers as helpers
import proxy.server as server
import pytest
from starlette.requests import Request

# Shared server-state harness (the same object the release-path matrix drives)
# rather than a second, drifting copy of it.
from test_local_active_queries_invariant import _install_server

#: The explicit bucket an unresolved client identity accounts to.
UNKNOWN_HOST = "unknown"

#: The session/backend the dispatch leases are acquired under. ``backend``
#: "local" keeps the legacy bare-session record key, so the record the
#: assertions inspect is the one ``_try_acquire_local_dispatch`` created.
SESSION = "sess-host-stamp"
BACKEND = "local"
MAX_LOCAL = 4

#: Forwarded client (reverse-proxy shape) and the direct peer address behind it.
FORWARDED_IP = "203.0.113.7"
DIRECT_IP = "198.51.100.9"

#: How long ago the lease under test was acquired. Stamped on the record so the
#: slot-seconds assertion is deterministic instead of wall-clock raced.
LEASE_AGE_SECONDS = 6.0

#: Upper bound on an acceptable accumulation. It only has to catch a nonsense
#: duration (an epoch-based ``time.time()`` difference, a doubled count), so it
#: is deliberately loose.
MAX_PLAUSIBLE_SLOT_SECONDS = 60.0


pytestmark = [pytest.mark.refactor_parity]


@pytest.fixture(autouse=True)
def lease_hosts():
    """Hand every test a clean per-host registry (module state is global)."""
    module = importlib.import_module("proxy.lease_hosts")
    module.reset()
    module.configure(None)
    yield module
    module.reset()
    module.configure(None)


@pytest.fixture(autouse=True)
def _reset_dispatch_gate_state():
    """Clear the module-level dispatch-gate state a previous test may arm."""
    helpers._reset_prefill_thrash_cooldowns()
    helpers._reset_abandoned_slots()
    yield
    helpers._reset_prefill_thrash_cooldowns()
    helpers._reset_abandoned_slots()


@pytest.fixture
def srv(monkeypatch):
    """The real ``proxy.server`` state the lease bookkeeping mutates."""
    _install_server(monkeypatch)
    import proxy.server as server

    return server


def _request(forwarded_for: str | None = None) -> Request:
    """A real ``Request`` whose identity ``_resolve_client_ip`` can resolve.

    ``forwarded_for`` simulates a reverse proxy (``X-Forwarded-For``); without
    it the direct peer address is the identity. A real ``Request`` is used on
    purpose: the stamping must come from the shipped identity seam, not from a
    second resolver invented for the test.
    """
    headers: list[tuple[bytes, bytes]] = []
    if forwarded_for is not None:
        headers.append((b"x-forwarded-for", f"{forwarded_for}, 10.0.0.1".encode()))
    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/chat/completions",
            "headers": headers,
            "query_string": b"",
            "client": (DIRECT_IP, 5555),
            "server": ("testserver", 80),
            "scheme": "http",
            "root_path": "",
        }
    )


async def _acquire(srv, request=None, session: str = SESSION) -> dict:
    """Acquire one local dispatch lease and return its live record."""
    acquired, owner, active, retry_after = await helpers._try_acquire_local_dispatch(
        srv,
        MAX_LOCAL,
        session,
        BACKEND,
        request=request,
    )
    assert acquired is True, (
        f"harness bug: the lease must be admitted, got "
        f"owner={owner!r} active={active!r} retry_after={retry_after!r}"
    )
    record = srv.local_dispatch_records.get(session)
    assert isinstance(record, dict), (
        f"expected a live record for {session!r}, got "
        f"{sorted(map(str, srv.local_dispatch_records))}"
    )
    return record


def _age_lease(record: dict, seconds: float = LEASE_AGE_SECONDS) -> None:
    """Backdate the record's acquisition so slot-seconds are deterministic."""
    record["started_at"] = time.monotonic() - seconds


def _entry(lease_hosts, host: str) -> dict:
    """One host's published counters, with a readable failure message."""
    snapshot = lease_hosts.snapshot()
    assert host in snapshot, f"expected a {host!r} entry, got {sorted(snapshot)}"
    return snapshot[host]


def _assert_slot_seconds(entry: dict, minimum: float) -> None:
    """Assert a plausible accumulation at least *minimum* seconds long."""
    slot_seconds = entry["slot_seconds"]
    assert minimum <= slot_seconds < MAX_PLAUSIBLE_SLOT_SECONDS, (
        "expected the lease's wall-clock duration "
        f">= {minimum:.1f}s and < {MAX_PLAUSIBLE_SLOT_SECONDS:.0f}s, "
        f"got {slot_seconds!r}"
    )


# ---------------------------------------------------------------------------
# AC1 — acquisition stamps the resolved client identity
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_acquire_stamps_forwarded_client_identity(srv):
    """AC1: a reverse-proxied client's IP and source land on the record."""
    record = await _acquire(srv, request=_request(forwarded_for=FORWARDED_IP))

    assert record.get("client_ip") == FORWARDED_IP, (
        "the dispatch record must carry the identity _resolve_client_ip "
        f"resolved, got {record.get('client_ip')!r}"
    )
    assert record.get("client_ip_source") == "header"


@pytest.mark.asyncio
async def test_acquire_stamps_direct_client_identity(srv):
    """AC1: a direct peer address is stamped with source ``direct``."""
    record = await _acquire(srv, request=_request())

    assert record.get("client_ip") == DIRECT_IP
    assert record.get("client_ip_source") == "direct"


@pytest.mark.asyncio
async def test_acquire_opens_the_host_live_count(srv, lease_hosts):
    """AC1: acquisition opens a live lease for the resolved host."""
    await _acquire(srv, request=_request(forwarded_for=FORWARDED_IP))

    entry = _entry(lease_hosts, FORWARDED_IP)
    assert entry["live_local_leases"] == 1
    assert entry["leases_opened"] == 1
    assert entry["leases_closed"] == 0


# ---------------------------------------------------------------------------
# AC2 — release decrements the live count and accumulates slot-seconds
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_release_accumulates_slot_seconds_for_the_host(srv, lease_hosts):
    """AC2: an explicit release accrues the lease duration to its host."""
    record = await _acquire(srv, request=_request(forwarded_for=FORWARDED_IP))
    _age_lease(record)

    removed = await helpers._release_local_dispatch(srv, SESSION)

    assert removed is True
    assert SESSION not in srv.local_dispatch_records
    entry = _entry(lease_hosts, FORWARDED_IP)
    assert entry["live_local_leases"] == 0, (
        "the released lease must leave the host's live count"
    )
    assert entry["leases_closed"] == 1
    _assert_slot_seconds(entry, LEASE_AGE_SECONDS * 0.9)


@pytest.mark.asyncio
async def test_release_is_idempotent_and_never_double_counts(srv, lease_hosts):
    """AC2: re-releasing a gone lease accumulates nothing a second time."""
    record = await _acquire(srv, request=_request(forwarded_for=FORWARDED_IP))
    _age_lease(record)

    assert await helpers._release_local_dispatch(srv, SESSION) is True
    first = _entry(lease_hosts, FORWARDED_IP)

    assert await helpers._release_local_dispatch(srv, SESSION) is False
    second = _entry(lease_hosts, FORWARDED_IP)

    assert second == first, (
        "an idempotent re-release must not move any counter "
        f"(first={first!r}, second={second!r})"
    )


# ---------------------------------------------------------------------------
# AC3 — reaper and teardown paths accumulate (the abandoned lease does not leak)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reaper_accumulates_slot_seconds_for_an_abandoned_lease(srv, lease_hosts):
    """AC3: a lease reaped as abandoned accrues its host's slot-seconds.

    The record is driven into the shape the cleanup loop reaps: an inactive
    lease past its expiry (the request ended without an explicit release). Its
    slot time must land on the acquiring host, not leak into ``unknown``.
    """
    record = await _acquire(srv, request=_request(forwarded_for=FORWARDED_IP))
    _age_lease(record)
    # Inactive + expired: the idle-timeout shape the sweep reaps.
    record["active"] = False
    record["expires_at"] = time.monotonic() - 1.0

    removed = await helpers._cleanup_stale_local_dispatch(srv)

    assert removed == 1
    assert SESSION not in srv.local_dispatch_records
    entry = _entry(lease_hosts, FORWARDED_IP)
    assert entry["live_local_leases"] == 0
    assert entry["leases_closed"] == 1
    _assert_slot_seconds(entry, LEASE_AGE_SECONDS * 0.9)
    assert UNKNOWN_HOST not in lease_hosts.snapshot(), (
        "a resolvable host's reap must not leak counting into the unknown bucket"
    )


@pytest.mark.asyncio
async def test_client_disconnect_teardown_accumulates_slot_seconds(srv, lease_hosts):
    """AC3: the pre-first-byte client teardown accrues the host's slot-seconds."""
    record = await _acquire(srv, request=_request(forwarded_for=FORWARDED_IP))
    _age_lease(record)

    released = helpers._release_client_disconnect_dispatch(srv, SESSION)
    # The teardown schedules its stream-close / contention-queue wake as
    # detached tasks; one loop tick lets them finish inside this test.
    await asyncio.sleep(0)

    assert released is True
    assert SESSION not in srv.local_dispatch_records
    entry = _entry(lease_hosts, FORWARDED_IP)
    assert entry["live_local_leases"] == 0
    assert entry["leases_closed"] == 1
    _assert_slot_seconds(entry, LEASE_AGE_SECONDS * 0.9)


# ---------------------------------------------------------------------------
# AC4 — _note_local_dispatch_release accumulates slot-seconds
# ---------------------------------------------------------------------------


def test_note_local_dispatch_release_accumulates_slot_seconds(srv, lease_hosts):
    """AC4: the shared release-noting helper is a slot-second accumulator.

    Every release/reap/teardown path calls ``_note_local_dispatch_release``, so
    the accumulation is asserted here directly instead of only through each
    caller's observable effect.
    """
    started_at = time.monotonic() - 8.0
    record = {
        "session": SESSION,
        "active": False,
        "started_at": started_at,
        "client_ip": FORWARDED_IP,
        "client_ip_source": "header",
    }
    lease_hosts.observe_start(FORWARDED_IP)

    helpers._note_local_dispatch_release(
        srv,
        SESSION,
        reason="explicit_release",
        record=record,
        record_key=SESSION,
    )

    entry = _entry(lease_hosts, FORWARDED_IP)
    assert entry["leases_closed"] == 1
    assert entry["live_local_leases"] == 0
    _assert_slot_seconds(entry, 7.5)


# ---------------------------------------------------------------------------
# AC5 — no resolvable Request: attributed to `unknown`, never raising
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_acquire_without_a_request_fabricates_no_identity(srv):
    """AC5: a background acquisition invents no client identity.

    The record may omit identity or report the explicit ``unknown`` value, but
    it must never fabricate a resolved host.
    """
    record = await _acquire(srv, request=None)

    assert record.get("client_ip") in (None, "", UNKNOWN_HOST), (
        f"expected no fabricated identity, got {record.get('client_ip')!r}"
    )
    assert record.get("client_ip_source") in (None, "", UNKNOWN_HOST, "direct")


@pytest.mark.asyncio
async def test_acquire_and_release_without_a_request_use_the_unknown_bucket(
    srv, lease_hosts
):
    """AC5: a Request-less lease is attributed to ``unknown`` without raising."""
    record = await _acquire(srv, request=None)
    _age_lease(record)

    removed = await helpers._release_local_dispatch(srv, SESSION)

    assert removed is True
    entry = _entry(lease_hosts, UNKNOWN_HOST)
    assert entry["live_local_leases"] == 0
    assert entry["leases_closed"] == 1
    _assert_slot_seconds(entry, LEASE_AGE_SECONDS * 0.9)


# ---------------------------------------------------------------------------
# Live gauge — acquire → complete → re-acquire must not accumulate leases
# ---------------------------------------------------------------------------

#: Completed turns the leak cycle replays on one session key (the parent AC5
#: wording's scale: 250 completed turns on a 2-slot server).
LEAK_CYCLE_TURNS = 250

#: Overlapping dispatches the mixed in-flight sampling test keeps live.
OVERLAP_K = 3


def _active_record_count(srv) -> int:
    """Number of dispatch records currently in flight (``active``)."""
    records = getattr(srv, "local_dispatch_records", None) or {}
    return sum(
        1
        for record in records.values()
        if isinstance(record, dict) and record.get("active")
    )


async def _complete_turn(
    srv, session: str = SESSION, backend: str = BACKEND
) -> None:
    """Drive one explicit session's end-of-request completion path.

    This is the pair ``router._cleanup_after_request`` runs for an explicit
    session: claim the record's credit (marking it inactive with a future
    ``expires_at`` cooldown) and release any lease that outlived the request on
    another endpoint. A successful turn is exactly this shape — no sweep, no
    eviction — which is what makes it the leak's reproduction.
    """
    await router._cleanup_after_request(
        srv,
        session,
        decrement_local=True,
        session_explicit=True,
        model_name=None,
        backend=backend,
    )


@pytest.mark.asyncio
async def test_live_local_leases_returns_to_zero_after_completed_turns(
    srv, lease_hosts
):
    """AC1/AC2: N completed turns on one session key leave no live leases.

    Replaying acquire → complete → re-acquire on a single session key is the
    exact shape the defect was measured on: each turn opens one host lease, and
    a successful completion must close it. ``live`` is a gauge (in-flight
    leases), not a cumulative, so it must return to 0 — and it must never
    exceed the number of in-flight dispatch records at any sampled point.
    """
    host = FORWARDED_IP
    for turn in range(LEAK_CYCLE_TURNS):
        await _acquire(srv, request=_request(forwarded_for=host))
        entry = _entry(lease_hosts, host)
        assert entry["live_local_leases"] <= _active_record_count(srv), (
            f"turn {turn}: live local leases ({entry['live_local_leases']}) "
            "must never exceed the in-flight dispatch records "
            f"({_active_record_count(srv)})"
        )
        assert entry["leases_opened"] == (
            entry["live_local_leases"] + entry["leases_closed"]
        ), (
            f"turn {turn}: the registry's arithmetic must hold: opened="
            f"{entry['leases_opened']}, live={entry['live_local_leases']}, "
            f"closed={entry['leases_closed']}"
        )

        await _complete_turn(srv)
        entry = _entry(lease_hosts, host)
        in_flight = _active_record_count(srv)
        assert entry["live_local_leases"] <= in_flight, (
            f"turn {turn}: a completed turn left {entry['live_local_leases']} "
            f"live lease(s) but only {in_flight} dispatch record(s) are in "
            "flight — the gauge is cumulative, not live"
        )
        assert entry["leases_opened"] == (
            entry["live_local_leases"] + entry["leases_closed"]
        )

    entry = _entry(lease_hosts, host)
    assert entry["live_local_leases"] == 0, (
        f"after {LEAK_CYCLE_TURNS} completed turns an idle proxy must report 0 "
        f"live leases, got {entry['live_local_leases']}"
    )
    assert entry["leases_closed"] == entry["leases_opened"], (
        "every opened lease must be closed once every turn has completed: "
        f"opened={entry['leases_opened']}, closed={entry['leases_closed']}"
    )


@pytest.mark.asyncio
async def test_live_local_leases_gauges_overlapping_dispatches(srv, lease_hosts):
    """AC2: ``live`` equals the in-flight lease count, not a cumulative total."""
    hosts = [f"203.0.113.{index + 10}" for index in range(OVERLAP_K)]
    for index, host in enumerate(hosts):
        await _acquire(
            srv,
            request=_request(forwarded_for=host),
            session=f"{SESSION}-overlap-{index}",
        )

    live = sum(
        entry["live_local_leases"] for entry in lease_hosts.snapshot().values()
    )
    assert live == OVERLAP_K, (
        f"with {OVERLAP_K} overlapping dispatches live, the gauge must read "
        f"{OVERLAP_K}, got {live}"
    )
    assert live == _active_record_count(srv)


@pytest.mark.asyncio
async def test_live_local_leases_returns_to_zero_after_overlapping_completions(
    srv, lease_hosts
):
    """AC1/AC2: the overlapping gauge returns to 0 once every turn completes."""
    hosts = [f"203.0.113.{index + 10}" for index in range(OVERLAP_K)]
    for index, host in enumerate(hosts):
        await _acquire(
            srv,
            request=_request(forwarded_for=host),
            session=f"{SESSION}-overlap-{index}",
        )

    for index in range(OVERLAP_K):
        await _complete_turn(srv, session=f"{SESSION}-overlap-{index}")

    live = sum(
        entry["live_local_leases"] for entry in lease_hosts.snapshot().values()
    )
    assert live == 0, (
        f"after every overlapping turn completed the gauge must read 0, got "
        f"{live} (snapshot={lease_hosts.snapshot()!r})"
    )
    assert _active_record_count(srv) == 0


def test_note_local_dispatch_release_without_a_record_never_raises(lease_hosts):
    """AC5: the background cleanup path logs without identity and survives.

    A release with no record in scope has no host and no duration to attribute;
    the contract is that it never raises, never publishes a negative counter
    and still records the release for the clamp's attribution history. A bare
    namespace keeps the assertion off the process-global server module.
    """
    srv = SimpleNamespace()
    helpers._note_local_dispatch_release(srv, SESSION, reason="idle_timeout")

    assert helpers.LOCAL_DISPATCH_RELEASE_HISTORY_ATTR in vars(srv), (
        "the release history must still record the release"
    )
    for host, entry in lease_hosts.snapshot().items():
        assert entry["live_local_leases"] >= 0, host
        assert entry["slot_seconds"] >= 0.0, host


# ---------------------------------------------------------------------------
# Retirement exactly-once (LP-0MX6OTV8W002LW1D)
# ---------------------------------------------------------------------------


def _request_token(request: Request) -> int | None:
    """The dispatch credit token the acquisition stamped on *request*."""
    return getattr(request, "_local_dispatch_token", None)


@pytest.mark.asyncio
async def test_completion_closes_the_lease_once_at_retirement(srv, lease_hosts):
    """AC1/AC5: a completed turn closes its one lease with its wall-clock time.

    The completion claim (``_claim_local_dispatch_credit`` → last credit) is
    the record's retirement point, so the host lease its acquisition opened
    closes there — measured from ``started_at``, the same wall-clock measure
    the release history uses. A later reap of the now-retired record must not
    close (or count) it a second time, which is what makes ``live`` a gauge.
    """
    record = await _acquire(srv, request=_request(forwarded_for=FORWARDED_IP))
    _age_lease(record)

    await _complete_turn(srv)

    assert record.get("lease_closed") is True, (
        "the retirement point must mark the record's lease closed"
    )
    assert record.get("active") is False
    entry = _entry(lease_hosts, FORWARDED_IP)
    assert entry["live_local_leases"] == 0
    assert entry["leases_opened"] == 1
    assert entry["leases_closed"] == 1
    _assert_slot_seconds(entry, LEASE_AGE_SECONDS * 0.9)

    # The retired record lingers for its cooldown; the reaper that reaps it
    # must not close the lease a second time.
    record["expires_at"] = time.monotonic() - 1.0
    assert await helpers._cleanup_stale_local_dispatch(srv) == 1

    entry = _entry(lease_hosts, FORWARDED_IP)
    assert entry["leases_closed"] == 1, (
        "reaping an already-retired record must not close its lease again: "
        f"{entry!r}"
    )
    assert entry["live_local_leases"] == 0
    assert entry["leases_opened"] == (
        entry["live_local_leases"] + entry["leases_closed"]
    )
    assert UNKNOWN_HOST not in lease_hosts.snapshot(), (
        "the lease must stay attributed to the host that acquired it"
    )


@pytest.mark.asyncio
async def test_second_completion_cannot_close_the_lease_again(srv, lease_hosts):
    """AC2: a duplicate / racing completion cleanup is a lease no-op."""
    await _acquire(srv, request=_request(forwarded_for=FORWARDED_IP))

    await _complete_turn(srv)
    after_first = _entry(lease_hosts, FORWARDED_IP)
    await _complete_turn(srv)
    after_second = _entry(lease_hosts, FORWARDED_IP)

    assert after_second == after_first, (
        "a second completion cleanup must not move any lease counter "
        f"(first={after_first!r}, second={after_second!r})"
    )
    assert after_second["leases_closed"] == 1


@pytest.mark.asyncio
async def test_overlapping_credits_close_only_on_the_last_retirement(
    srv, lease_hosts
):
    """AC4: the lease closes when the last credit retires the record.

    Two overlapping dispatches of one session share the record (one
    ``observe_start``); claiming the first credit must leave the lease live —
    the sibling is still in flight — and only the last credit may retire the
    record and close it.
    """
    first = _request(forwarded_for=FORWARDED_IP)
    record = await _acquire(srv, request=first)
    second = _request(forwarded_for=FORWARDED_IP)
    assert await _acquire(srv, request=second) is record, (
        "an overlapping dispatch of the same session must join the live record"
    )
    assert len(record["dispatch_credits"]) == 2
    assert _entry(lease_hosts, FORWARDED_IP)["live_local_leases"] == 1, (
        "one record is one lease, however many credits it carries"
    )

    claimed = await helpers._claim_local_dispatch_credit(
        srv, SESSION, dispatch_token=_request_token(first)
    )
    assert claimed is not None and claimed.get("active") is True, (
        "a sibling still holds the record after the first credit is claimed"
    )
    entry = _entry(lease_hosts, FORWARDED_IP)
    assert entry["live_local_leases"] == 1, (
        "the lease must stay live while a sibling dispatch is in flight"
    )
    assert entry["leases_closed"] == 0

    claimed = await helpers._claim_local_dispatch_credit(
        srv, SESSION, dispatch_token=_request_token(second)
    )
    assert claimed is not None and claimed.get("active") is False, (
        "the last credit retires the record"
    )
    entry = _entry(lease_hosts, FORWARDED_IP)
    assert entry["live_local_leases"] == 0
    assert entry["leases_closed"] == 1
    assert entry["leases_opened"] == (
        entry["live_local_leases"] + entry["leases_closed"]
    )


@pytest.mark.asyncio
async def test_shared_close_helper_is_idempotent_per_record(srv, lease_hosts):
    """AC2/AC3: the shared close helper is the exactly-once guard.

    The retirement point closes the lease and the accumulation point every
    other path funnels through runs afterwards; a second close must be a no-op
    so ``leases_closed`` can never outrun ``leases_opened``.
    """
    record = await _acquire(srv, request=_request(forwarded_for=FORWARDED_IP))
    _age_lease(record)

    assert helpers._close_record_lease(record) is True
    assert helpers._close_record_lease(record) is False, (
        "a second close of the same record must be refused by the marker"
    )
    helpers._note_local_dispatch_release(
        srv,
        SESSION,
        reason="late_release_after_retirement",
        record=record,
        record_key=SESSION,
    )

    entry = _entry(lease_hosts, FORWARDED_IP)
    assert entry["leases_opened"] == 1
    assert entry["leases_closed"] == 1, (
        "the accumulation point must honour the retirement marker: "
        f"{entry!r}"
    )
    assert entry["live_local_leases"] == 0
    _assert_slot_seconds(entry, LEASE_AGE_SECONDS * 0.9)


@pytest.mark.asyncio
async def test_session_eviction_closes_one_lease_only(srv, lease_hosts):
    """AC3: eviction retires *and* releases, and still closes exactly once.

    ``_release_lease_on_session_eviction`` claims the record's credits (which
    retires it) and then releases the record through
    ``_release_local_dispatch`` + ``_note_local_dispatch_release``. Before the
    retirement marker that reported two closes for one acquisition; the
    marker makes the later ones no-ops.
    """
    record = await _acquire(srv, request=_request(forwarded_for=FORWARDED_IP))
    _age_lease(record)

    await server._release_lease_on_session_eviction(SESSION)

    assert SESSION not in srv.local_dispatch_records
    entry = _entry(lease_hosts, FORWARDED_IP)
    assert entry["leases_opened"] == 1, (
        "eviction must not open a lease: the acquisition is the only opener"
    )
    assert entry["leases_closed"] == 1, (
        "one acquisition must close exactly one lease across the eviction's "
        f"retire + release pair, got {entry!r}"
    )
    assert entry["live_local_leases"] == 0
    assert entry["leases_opened"] == (
        entry["live_local_leases"] + entry["leases_closed"]
    )
    _assert_slot_seconds(entry, LEASE_AGE_SECONDS * 0.9)
    assert UNKNOWN_HOST not in lease_hosts.snapshot(), (
        "the evicted lease must stay attributed to its acquiring host"
    )


@pytest.mark.asyncio
async def test_retirement_close_never_raises_into_request_handling(
    srv, lease_hosts
):
    """Constraint: the retirement close is fail-open, like the registry it uses.

    A record whose ``started_at`` cannot be measured (or an observation that
    raises) must not surface into the request path; the accounting module
    substitutes the fallback duration / swallows the failure instead.
    """
    record = await _acquire(srv, request=_request(forwarded_for=FORWARDED_IP))
    record["started_at"] = "not-a-monotonic-clock"

    assert helpers._close_record_lease(record) is True, (
        "an unusable started_at must still close the lease (fallback duration)"
    )
    entry = _entry(lease_hosts, FORWARDED_IP)
    assert entry["leases_closed"] == 1
    assert entry["live_local_leases"] == 0
    assert entry["slot_seconds"] >= 0.0


# ---------------------------------------------------------------------------
# Anonymous acquisition pair (LP-0MX6OTVYO0004U15)
# ---------------------------------------------------------------------------

#: The (non-explicit) session the anonymous acquisition path leases under.
ANON_SESSION = "sess-anon-lease-pair"


def _assert_no_over_closed_bucket(lease_hosts) -> None:
    """No bucket may report more closes than opens (the phantom-bucket shape)."""
    for host, entry in lease_hosts.snapshot().items():
        assert entry["leases_closed"] <= entry["leases_opened"], (
            f"bucket {host!r} reports closed > opened: {entry!r}"
        )


async def _anonymous_acquire(srv, session: str = ANON_SESSION) -> dict:
    """Acquire a dispatch through the anonymous / non-explicit path.

    This is the path a non-explicit session takes in ``proxy.router`` — no
    ``Request`` in scope here, so nothing can be attributed but ``unknown``.
    """
    await helpers._increment_local_active_queries(
        srv, session_key=session, backend=BACKEND
    )
    record = srv.local_dispatch_records.get(session)
    assert isinstance(record, dict), (
        f"expected an anonymous dispatch record for {session!r}, got "
        f"{sorted(map(str, srv.local_dispatch_records))}"
    )
    return record


@pytest.mark.asyncio
async def test_anonymous_acquisition_opens_one_unknown_lease(srv, lease_hosts):
    """AC1/AC5: the anonymous record opens one lease in the ``unknown`` bucket."""
    record = await _anonymous_acquire(srv)

    assert record.get("active") is True
    entry = _entry(lease_hosts, UNKNOWN_HOST)
    assert entry["leases_opened"] == 1, (
        "creating the anonymous record must open exactly one lease, got "
        f"{entry!r}"
    )
    assert entry["live_local_leases"] == 1
    assert entry["leases_closed"] == 0
    _assert_no_over_closed_bucket(lease_hosts)


@pytest.mark.asyncio
async def test_anonymous_completion_closes_the_same_lease_once(srv, lease_hosts):
    """AC2/AC4: acquire → non-explicit completion leaves no phantom bucket.

    The pre-fix tree reports ``opened=0, closed=1`` for ``unknown``: the
    completion released a lease the acquisition never opened. The pair must be
    1:1 and land in the same bucket.
    """
    record = await _anonymous_acquire(srv)
    _age_lease(record)

    await router._cleanup_after_request(
        srv,
        ANON_SESSION,
        decrement_local=True,
        session_explicit=False,
        model_name=None,
        backend=BACKEND,
    )

    assert ANON_SESSION not in srv.local_dispatch_records, (
        "a non-explicit session's record is dropped at completion"
    )
    entry = _entry(lease_hosts, UNKNOWN_HOST)
    assert entry["leases_opened"] == 1, (
        "the anonymous acquisition must open the lease its release closes: "
        f"got {entry!r}"
    )
    assert entry["leases_closed"] == 1
    assert entry["live_local_leases"] == 0, (
        f"an idle proxy must report 0 live leases, got {entry!r}"
    )
    _assert_slot_seconds(entry, LEASE_AGE_SECONDS * 0.9)
    _assert_no_over_closed_bucket(lease_hosts)


@pytest.mark.asyncio
async def test_anonymous_sibling_credit_opens_no_second_lease(srv, lease_hosts):
    """AC1: the lease unit is the record — a joined sibling opens nothing.

    Two overlapping anonymous dispatches on one session share one record (the
    second appends a credit), so they share one lease; retiring the last credit
    closes it exactly once.
    """
    record = await _anonymous_acquire(srv)
    _age_lease(record)
    await helpers._increment_local_active_queries(
        srv, session_key=ANON_SESSION, backend=BACKEND
    )

    entry = _entry(lease_hosts, UNKNOWN_HOST)
    assert entry["leases_opened"] == 1, (
        f"a sibling credit must not open a second lease, got {entry!r}"
    )
    assert entry["live_local_leases"] == 1

    await helpers._decrement_local_active_queries(
        srv, session_key=ANON_SESSION, backend=BACKEND
    )
    entry = _entry(lease_hosts, UNKNOWN_HOST)
    assert entry["leases_closed"] == 0, (
        "the lease must stay live while a sibling still holds the record"
    )
    assert entry["live_local_leases"] == 1

    await helpers._decrement_local_active_queries(
        srv, session_key=ANON_SESSION, backend=BACKEND
    )
    entry = _entry(lease_hosts, UNKNOWN_HOST)
    assert entry["leases_closed"] == 1
    assert entry["live_local_leases"] == 0
    _assert_slot_seconds(entry, LEASE_AGE_SECONDS * 0.9)
    _assert_no_over_closed_bucket(lease_hosts)


@pytest.mark.asyncio
async def test_anonymous_release_closes_the_lease_once(srv, lease_hosts):
    """AC1: an explicit release of the anonymous record closes its one lease."""
    record = await _anonymous_acquire(srv)
    _age_lease(record)

    removed = await helpers._release_local_dispatch(srv, ANON_SESSION)

    assert removed is True
    entry = _entry(lease_hosts, UNKNOWN_HOST)
    assert entry["leases_opened"] == 1
    assert entry["leases_closed"] == 1
    assert entry["live_local_leases"] == 0
    _assert_slot_seconds(entry, LEASE_AGE_SECONDS * 0.9)
    _assert_no_over_closed_bucket(lease_hosts)


@pytest.mark.asyncio
async def test_anonymous_acquisition_survives_a_broken_logger(srv, lease_hosts):
    """AC5: the acquisition log is fail-open, never raising into the request."""

    class _BrokenLogger:
        def info(self, *args, **kwargs):
            raise RuntimeError("logger exploded")

        def warning(self, *args, **kwargs):  # pragma: no cover - not reached
            raise RuntimeError("logger exploded")

        def debug(self, *args, **kwargs):  # pragma: no cover - not reached
            raise RuntimeError("logger exploded")

    srv.logger = _BrokenLogger()

    record = await _anonymous_acquire(srv)

    assert record.get("active") is True
    entry = _entry(lease_hosts, UNKNOWN_HOST)
    assert entry["leases_opened"] == 1
    assert entry["live_local_leases"] == 1
