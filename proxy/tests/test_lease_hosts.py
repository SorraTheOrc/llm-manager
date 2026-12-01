"""Unit tests for the bounded per-host lease registry (LP-0MX3VKZPC005Z2AK).

``proxy/lease_hosts.py`` owns the per-host lease accounting that
``GET /llama/local/status`` publishes (parent epic LP-0MX3LRGWF008CTK0): how
many local dispatch leases each client host holds *right now*, how many that
host has opened and closed over the process lifetime, and the cumulative local
``slot_seconds`` attributed to it — the lease wall-clock duration
(acquisition → release / reap / teardown), the proxy's own occupancy
accounting.

Test-first note
---------------

The module is delivered by the sibling implementation item
``LP-0MX3VLSBB004VPNR`` ("Implement: bounded per-host lease accounting
module"), which is blocked on this item by design (parent
``LP-0MX3LRGWF008CTK0``). Until the module exists every test here skips with
an explicit reason naming that item, so the suite stays green while the
contract is pinned; the implementer **must delete the ``_lease_hosts()``
skip-guard** once ``proxy/lease_hosts.py`` lands — from then on these tests
assert the contract strictly and a mismatch fails loudly.

Contract pinned here (the implementation must match these names)
---------------------------------------------------------------

Module-level::

    DEFAULT_MAX_HOSTS: int        # modest cardinality cap, 0 < value <= 1024
    UNKNOWN_HOST: str             # "unknown"  (the explicit overflow bucket)
                                  # asserted as the wire value, not the name

    configure(max_hosts=None) -> int   # effective cap; None restores default
    reset() -> None                    # clear state (test helper, no side effects)
    observe_start(host) -> None        # live+1, leases_opened+1
    observe_release(host, slot_seconds) -> None
                                       # slot_seconds += value, live-1, closed+1
    snapshot() -> dict[str, dict]      # per-host entries, keys sorted

``snapshot()`` entry keys (per host)::

    live_local_leases  int     # live local dispatch leases
    leases_opened      int     # cumulative leases opened
    leases_closed      int     # cumulative leases closed
    slot_seconds       float   # cumulative local slot-seconds (lease wall clock)

Semantics pinned:

- counts are process-lifetime cumulatives; ``snapshot()`` never resets them;
- a lease whose client identity does not resolve (``None`` / empty / blank) is
  attributed to the ``UNKNOWN_HOST`` bucket — legitimate output, not an error;
- the registry is cardinality-bounded: once ``max_hosts`` distinct hosts are
  tracked, a *new* host rolls into ``unknown`` (an already-tracked host is
  never evicted and keeps being counted);
- ``snapshot()`` is empty on a fresh registry (no phantom ``unknown`` entry)
  and returns a *copy* — mutating the result never changes the registry;
- every entry point is fail-open: no exception propagates to the caller, and a
  nonsense ``slot_seconds`` (negative, NaN, ``None``) can never make the
  published cumulative negative or non-finite.

The status-endpoint test at the bottom (`status_schema_version` bump, and the
additive ``local_lease_hosts`` map) skips until LP-0MX3VNP2G0011N3Z publishes
the field; the key name ``local_lease_hosts`` is the contract this item pins
for that item.
"""

from __future__ import annotations

import importlib
import math

import httpx
import pytest

pytestmark = pytest.mark.refactor_parity

#: The sibling item delivering ``proxy/lease_hosts.py`` (this item blocks it).
IMPL_ITEM = "LP-0MX3VLSBB004VPNR"
#: The sibling item publishing the map on the status endpoint.
STATUS_IMPL_ITEM = "LP-0MX3VNP2G0011N3Z"
#: The additive status field carrying the per-host map (pinned by this item).
STATUS_FIELD = "local_lease_hosts"
#: The schema version that must introduce the per-host map (9 was current when
#: this item was written; the map is the next additive bump).
MIN_SCHEMA_VERSION_WITH_HOST_MAP = 10


def _lease_hosts():
    """Import ``proxy.lease_hosts``, or skip while the module is absent.

    A missing *dependency* of the module is re-raised (a broken module must not
    masquerade as "not implemented yet"); only the module itself being absent
    skips, naming the item that delivers it.
    """
    try:
        return importlib.import_module("proxy.lease_hosts")
    except ModuleNotFoundError as exc:
        if exc.name not in ("proxy.lease_hosts", "proxy"):
            raise
        pytest.skip(f"proxy.lease_hosts does not exist yet ({IMPL_ITEM})")


class _ExplodingHost:
    """A host value that breaks any naive ``str()``/``hash()`` coercion."""

    def __str__(self) -> str:  # pragma: no cover - raised on demand
        raise RuntimeError("host coercion exploded")

    __repr__ = __str__

    def __hash__(self) -> int:  # pragma: no cover - raised on demand
        raise RuntimeError("host hashing exploded")


@pytest.fixture(name="lease_hosts", autouse=True)
def _fresh_registry():
    """Hand every test a clean registry (module state is process-global)."""
    module = _lease_hosts()
    module.reset()
    module.configure(None)
    yield module
    module.reset()
    module.configure(None)


def _entry(snapshot: dict, host: str) -> dict:
    """One host's entry from a snapshot, with a readable failure message."""
    assert host in snapshot, f"expected a {host!r} entry, got {sorted(snapshot)}"
    return snapshot[host]


# ---------------------------------------------------------------------------
# AC1 — observe_start: live count and cumulative leases-opened
# ---------------------------------------------------------------------------


def test_start_increments_live_count_and_leases_opened(lease_hosts):
    """AC1: a start bumps the host's live count and cumulative opened count."""
    lease_hosts.observe_start("10.0.0.1")

    entry = _entry(lease_hosts.snapshot(), "10.0.0.1")

    assert entry["live_local_leases"] == 1
    assert entry["leases_opened"] == 1
    assert entry["leases_closed"] == 0
    assert entry["slot_seconds"] == 0


def test_repeated_starts_count_each_live_lease(lease_hosts):
    """AC1: concurrent leases from one host are counted, not collapsed."""
    lease_hosts.observe_start("10.0.0.1")
    lease_hosts.observe_start("10.0.0.1")

    entry = _entry(lease_hosts.snapshot(), "10.0.0.1")

    assert entry["live_local_leases"] == 2
    assert entry["leases_opened"] == 2


def test_hosts_are_counted_independently(lease_hosts):
    """AC1: two hosts never share a counter."""
    lease_hosts.observe_start("10.0.0.1")
    lease_hosts.observe_start("10.0.0.2")
    lease_hosts.observe_start("10.0.0.2")

    snapshot = lease_hosts.snapshot()

    assert _entry(snapshot, "10.0.0.1")["live_local_leases"] == 1
    assert _entry(snapshot, "10.0.0.1")["leases_opened"] == 1
    assert _entry(snapshot, "10.0.0.2")["live_local_leases"] == 2
    assert _entry(snapshot, "10.0.0.2")["leases_opened"] == 2


# ---------------------------------------------------------------------------
# AC2 — observe_release: slot-seconds and live-count decrement
# ---------------------------------------------------------------------------


def test_release_accumulates_slot_seconds_and_decrements_live(lease_hosts):
    """AC2: a release adds its wall-clock slot-seconds and drops one live lease."""
    lease_hosts.observe_start("10.0.0.1")

    lease_hosts.observe_release("10.0.0.1", 12.5)

    entry = _entry(lease_hosts.snapshot(), "10.0.0.1")

    assert entry["live_local_leases"] == 0
    assert entry["leases_closed"] == 1
    assert entry["leases_opened"] == 1
    assert entry["slot_seconds"] == pytest.approx(12.5)


def test_slot_seconds_accumulate_across_releases(lease_hosts):
    """AC2: slot-seconds are cumulative per host (12.5 + 7.25 = 19.75)."""
    lease_hosts.observe_start("10.0.0.1")
    lease_hosts.observe_release("10.0.0.1", 12.5)
    lease_hosts.observe_start("10.0.0.1")
    lease_hosts.observe_release("10.0.0.1", 7.25)

    entry = _entry(lease_hosts.snapshot(), "10.0.0.1")

    assert entry["slot_seconds"] == pytest.approx(19.75)
    assert entry["leases_closed"] == 2
    assert entry["leases_opened"] == 2
    assert entry["live_local_leases"] == 0


def test_slot_seconds_are_attributed_per_host(lease_hosts):
    """AC2: one host's released duration never lands on another host."""
    lease_hosts.observe_start("10.0.0.1")
    lease_hosts.observe_start("10.0.0.2")
    lease_hosts.observe_release("10.0.0.2", 30.0)

    snapshot = lease_hosts.snapshot()

    assert _entry(snapshot, "10.0.0.1")["slot_seconds"] == 0
    assert _entry(snapshot, "10.0.0.2")["slot_seconds"] == pytest.approx(30.0)


def test_release_of_an_unknown_started_lease_cannot_go_negative(lease_hosts):
    """AC2: a teardown with no matching start is counted, never below zero."""
    lease_hosts.observe_start("10.0.0.1")
    lease_hosts.observe_release("10.0.0.1", 4.0)
    lease_hosts.observe_release("10.0.0.1", 6.0)

    entry = _entry(lease_hosts.snapshot(), "10.0.0.1")

    assert entry["live_local_leases"] == 0
    assert entry["slot_seconds"] == pytest.approx(10.0)


# ---------------------------------------------------------------------------
# AC3 — cardinality cap: new hosts roll into the unknown bucket
# ---------------------------------------------------------------------------


def test_default_cap_is_a_modest_positive_integer(lease_hosts):
    """AC3: the default cardinality cap is bounded and present."""
    default_cap = getattr(lease_hosts, "DEFAULT_MAX_HOSTS", None)

    assert isinstance(default_cap, int) and not isinstance(default_cap, bool)
    assert 0 < default_cap <= 1024, default_cap


def test_configure_returns_the_effective_cap(lease_hosts):
    """AC3: the cap is configurable and reports the value it applied."""
    assert lease_hosts.configure(max_hosts=2) == 2


def test_new_host_beyond_the_cap_rolls_into_unknown(lease_hosts):
    """AC3: hosts past the cap are attributed to ``unknown``, not a new key."""
    lease_hosts.configure(max_hosts=2)
    lease_hosts.observe_start("10.0.0.1")
    lease_hosts.observe_start("10.0.0.2")

    lease_hosts.observe_start("10.0.0.3")

    snapshot = lease_hosts.snapshot()
    assert set(snapshot) == {"10.0.0.1", "10.0.0.2", "unknown"}, sorted(snapshot)
    assert "10.0.0.3" not in snapshot
    overflow = _entry(snapshot, "unknown")
    assert overflow["live_local_leases"] == 1
    assert overflow["leases_opened"] == 1


def test_cap_never_evicts_an_already_tracked_host(lease_hosts):
    """AC3: the cap bounds *new* hosts; tracked hosts keep counting."""
    lease_hosts.configure(max_hosts=2)
    lease_hosts.observe_start("10.0.0.1")
    lease_hosts.observe_start("10.0.0.2")
    lease_hosts.observe_start("10.0.0.3")  # rolls into ``unknown``

    lease_hosts.observe_start("10.0.0.1")

    snapshot = lease_hosts.snapshot()
    assert _entry(snapshot, "10.0.0.1")["live_local_leases"] == 2
    assert _entry(snapshot, "10.0.0.1")["leases_opened"] == 2
    assert "10.0.0.3" not in snapshot


def test_unknown_bucket_always_absorbs_overflow(lease_hosts):
    """AC3/AC4: once tracked, ``unknown`` keeps absorbing further new hosts."""
    lease_hosts.configure(max_hosts=1)
    lease_hosts.observe_start("10.0.0.1")
    lease_hosts.observe_start("10.0.0.2")
    lease_hosts.observe_start("10.0.0.3")

    snapshot = lease_hosts.snapshot()

    assert set(snapshot) == {"10.0.0.1", "unknown"}, sorted(snapshot)
    assert _entry(snapshot, "unknown")["live_local_leases"] == 2
    assert _entry(snapshot, "unknown")["leases_opened"] == 2


def test_configure_none_restores_the_default_cap(lease_hosts):
    """AC3: the cap is restorable to the default (no leaked test config)."""
    lease_hosts.configure(max_hosts=1)

    assert lease_hosts.configure(None) == lease_hosts.DEFAULT_MAX_HOSTS


# ---------------------------------------------------------------------------
# AC4 — the unknown bucket for unresolvable client identity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("unresolved", [None, "", "   "])
def test_unresolvable_identity_is_attributed_to_unknown(lease_hosts, unresolved):
    """AC4: no resolvable client IP is host ``unknown``, never omitted."""
    lease_hosts.observe_start(unresolved)

    snapshot = lease_hosts.snapshot()

    assert list(snapshot) == ["unknown"], sorted(snapshot)
    assert _entry(snapshot, "unknown")["live_local_leases"] == 1
    assert _entry(snapshot, "unknown")["leases_opened"] == 1


def test_unknown_bucket_coexists_with_resolved_hosts(lease_hosts):
    """AC4: the unknown bucket is additive to the resolved hosts."""
    lease_hosts.observe_start("10.0.0.1")
    lease_hosts.observe_start(None)
    lease_hosts.observe_release(None, 3.0)

    snapshot = lease_hosts.snapshot()

    assert set(snapshot) == {"10.0.0.1", "unknown"}, sorted(snapshot)
    unknown = _entry(snapshot, "unknown")
    assert unknown["live_local_leases"] == 0
    assert unknown["leases_opened"] == 1
    assert unknown["leases_closed"] == 1
    assert unknown["slot_seconds"] == pytest.approx(3.0)


# ---------------------------------------------------------------------------
# AC5 — snapshot(): deterministic, documented shape, cumulative
# ---------------------------------------------------------------------------


def test_snapshot_is_empty_on_a_fresh_registry(lease_hosts):
    """AC5: nothing observed ⇒ an empty map (no phantom ``unknown`` entry)."""
    assert lease_hosts.snapshot() == {}


def test_snapshot_entry_shape(lease_hosts):
    """AC5: every entry carries the four published counters with sane types."""
    lease_hosts.observe_start("10.0.0.1")
    lease_hosts.observe_release("10.0.0.1", 2.0)

    entry = _entry(lease_hosts.snapshot(), "10.0.0.1")

    assert entry["live_local_leases"] == 0
    assert entry["leases_opened"] == 1
    assert entry["leases_closed"] == 1
    assert isinstance(entry["live_local_leases"], int)
    assert isinstance(entry["leases_opened"], int)
    assert isinstance(entry["leases_closed"], int)
    assert isinstance(entry["slot_seconds"], (int, float))
    assert entry["slot_seconds"] == pytest.approx(2.0)


def test_snapshot_keys_are_deterministically_ordered(lease_hosts):
    """AC5: keys are sorted, so the published payload is stable poll to poll."""
    for host in ("10.0.0.3", "10.0.0.1", "10.0.0.2", None):
        lease_hosts.observe_start(host)

    keys = list(lease_hosts.snapshot())

    assert keys == sorted(keys), keys
    assert keys == ["10.0.0.1", "10.0.0.2", "10.0.0.3", "unknown"]


def test_snapshot_is_a_copy_not_the_live_registry(lease_hosts):
    """AC5: a caller mutating the payload cannot corrupt the accounting."""
    lease_hosts.observe_start("10.0.0.1")

    payload = lease_hosts.snapshot()
    payload.clear()
    payload["10.0.0.1"] = {"live_local_leases": 999}

    assert _entry(lease_hosts.snapshot(), "10.0.0.1")["live_local_leases"] == 1


def test_snapshot_never_resets_the_cumulative_counters(lease_hosts):
    """AC5: counters are process-lifetime — polling must not clear them."""
    lease_hosts.observe_start("10.0.0.1")
    lease_hosts.observe_release("10.0.0.1", 5.0)

    first = _entry(lease_hosts.snapshot(), "10.0.0.1")
    second = _entry(lease_hosts.snapshot(), "10.0.0.1")

    assert first == second
    assert second["leases_opened"] == 1
    assert second["leases_closed"] == 1
    assert second["slot_seconds"] == pytest.approx(5.0)


def test_reset_clears_state(lease_hosts):
    """AC5: ``reset()`` is the documented test helper — it clears everything."""
    lease_hosts.observe_start("10.0.0.1")
    lease_hosts.observe_release("10.0.0.1", 1.0)

    lease_hosts.reset()

    assert lease_hosts.snapshot() == {}


# ---------------------------------------------------------------------------
# AC6 — fail-open entry points (no exception ever propagates)
# ---------------------------------------------------------------------------


def test_observe_start_swallows_a_host_that_cannot_be_coerced(lease_hosts):
    """AC6: a pathological host value is attributed to ``unknown``, not raised."""
    lease_hosts.observe_start(_ExplodingHost())

    assert _entry(lease_hosts.snapshot(), "unknown")["live_local_leases"] == 1


def test_observe_release_swallows_a_host_that_cannot_be_coerced(lease_hosts):
    """AC6: the release path is equally fail-open."""
    lease_hosts.observe_release(_ExplodingHost(), 1.0)

    assert isinstance(lease_hosts.snapshot(), dict)


@pytest.mark.parametrize("slot_seconds", [-5.0, float("nan"), float("inf"), None])
def test_release_with_a_nonsense_duration_cannot_corrupt_the_payload(
    lease_hosts, slot_seconds
):
    """AC6: a bad duration never publishes a negative or non-finite total.

    Whether the release still decrements the live count is the
    implementation's call (it may reject the whole observation), but the
    published payload must stay JSON-safe: finite and never negative.
    """
    lease_hosts.observe_start("10.0.0.1")

    lease_hosts.observe_release("10.0.0.1", slot_seconds)

    entry = _entry(lease_hosts.snapshot(), "10.0.0.1")
    assert math.isfinite(entry["slot_seconds"]), entry
    assert entry["slot_seconds"] >= 0, entry


def test_configure_with_a_nonsense_cap_falls_back_to_the_default(lease_hosts):
    """AC6: a garbage cap never raises and never disables the bound."""
    assert lease_hosts.configure(max_hosts="not-a-number") == (
        lease_hosts.DEFAULT_MAX_HOSTS
    )


def test_fail_open_entry_points_never_raise(lease_hosts):
    """AC6: the full entry-point surface is non-raising, in any order."""
    lease_hosts.observe_start(None)
    lease_hosts.observe_release(None, 0.0)
    lease_hosts.observe_release("never-started", 2.0)
    assert isinstance(lease_hosts.snapshot(), dict)


# ---------------------------------------------------------------------------
# AC7 — the status endpoint publishes the map and bumps its schema version
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_status_endpoint_publishes_host_map_and_schema_bump(lease_hosts):
    """AC7: ``/llama/local/status`` carries the map under a bumped schema.

    Skips until the status item publishes the additive field; the pinned key
    name is ``local_lease_hosts`` and the entry shape is this module's
    ``snapshot()`` contract.
    """
    from unittest.mock import patch

    from proxy.server import app

    async def fake_query():
        return {"llama_server_running": True}

    lease_hosts.observe_start("10.0.0.9")
    lease_hosts.observe_release("10.0.0.9", 1.5)
    lease_hosts.observe_start("10.0.0.9")

    transport = httpx.ASGITransport(app=app)
    with patch("proxy.server.query_llama_status", side_effect=fake_query):
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            response = await client.get("/llama/local/status")

    assert response.status_code == 200
    payload = response.json()

    if STATUS_FIELD not in payload:
        pytest.skip(f"{STATUS_FIELD} not published yet ({STATUS_IMPL_ITEM})")

    assert payload["status_schema_version"] >= MIN_SCHEMA_VERSION_WITH_HOST_MAP, (
        "the per-host lease map must bump status_schema_version"
    )
    entry = _entry(payload[STATUS_FIELD], "10.0.0.9")
    assert entry["live_local_leases"] == 1
    assert entry["leases_opened"] == 2
    assert entry["leases_closed"] == 1
    assert entry["slot_seconds"] == pytest.approx(1.5)
