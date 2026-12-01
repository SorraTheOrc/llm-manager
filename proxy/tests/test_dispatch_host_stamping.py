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
records"), which is blocked on this item by design (parent
``LP-0MX3LRGWF008CTK0``), mirroring the ``proxy/tests/test_lease_hosts.py``
precedent. Until that item lands, the whole module skips with a reason naming
it so the suite stays green while the contract is pinned; the implementer
**must delete the ``_stamping_landed()`` skip-guard** together with the
implementing commit — from then on these tests assert the contract strictly and
a mismatch (or a removed stamp/accumulation) fails loudly.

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
- **AC6 (red-green)** — the skip-guard names the implementing item; once it is
  removed, deleting the stamp (record keys) or the accumulation
  (``observe_release`` call) fails these tests.
"""

from __future__ import annotations

import asyncio
import importlib
import inspect
import time
from types import SimpleNamespace

import proxy.router_helpers as helpers
import pytest
from starlette.requests import Request

# Shared server-state harness (the same object the release-path matrix drives)
# rather than a second, drifting copy of it.
from test_local_active_queries_invariant import _install_server

#: The sibling item delivering the stamping/accumulation this module pins.
IMPL_ITEM = "LP-0MX3VMF7Z0024SOK"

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


def _stamping_landed() -> bool:
    """Whether the stamping/accumulation seam has landed (see IMPL_ITEM).

    Temporary test-first guard: probes the two markers the implementing commit
    adds, so this module skips as a *contract* rather than failing on the
    pre-implementation tree. Delete with the implementing commit.
    """
    try:
        source = inspect.getsource(helpers)
        acquire_source = inspect.getsource(helpers._try_acquire_local_dispatch)
    except (OSError, TypeError):  # pragma: no cover - source always available
        return False
    return "lease_hosts" in source and "client_ip" in acquire_source


pytestmark = [
    pytest.mark.refactor_parity,
    pytest.mark.skipif(
        not _stamping_landed(),
        reason=(
            "dispatch-record host stamping and slot-second accumulation are "
            f"delivered by {IMPL_ITEM} (blocked on this test item by design); "
            "delete this guard with the implementing commit"
        ),
    ),
]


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
