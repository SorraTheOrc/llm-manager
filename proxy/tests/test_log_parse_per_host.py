"""Log-parse proof of per-host slot-seconds from the proxy log (LP-0MX3VODO9005OX1G).

The parent epic (``LP-0MX3LRGWF008CTK0``) gives every local dispatch lease the
client host it came from, so local GPU slot-seconds can be attributed per host.
The in-process half (``proxy.lease_hosts``) is published by
``GET /llama/local/status``; this module proves the *log* half: a consumer that
has only ``proxy.log`` — no status endpoint, no restart-surviving state — can
reconstruct the same per-host slot-second totals from the structured lines.

What "from the log alone" means here
------------------------------------

Every asserted fact is read back from the **rendered** production log line (the
``KeyValueFormatter`` text, exactly what lands in ``proxy.log``), never from an
in-process object taken alongside it. The parser
(:func:`parse_per_host_slot_seconds`) therefore consumes the same text an
operator or the usage-analysis skill would consume:

* ``lease_acquired session=… endpoint=… client_ip=… client_ip_source=…`` opens a
  lease at a wall-clock timestamp;
* ``lease_released session=… reason=… endpoint=… [client_ip=… client_ip_source=…]``
  closes it at a later timestamp;
* the start/finish timestamp pair yields that lease's wall-clock duration, summed
  per host. The total is then compared against the in-process cumulative
  counters (``lease_hosts.snapshot()["<host>"]["slot_seconds"]``) within a
  tolerance — the two must be the *same* quantity measured two ways, because
  slot-seconds is the lease wall-clock duration (acquisition → release).

A background cleanup release carries no ``client_ip`` (no ``Request`` is in
scope). When the reaped lease was **acquired** with a resolvable identity, the
parser attributes the duration using the acquisition line's host; when there is
no acquisition line at all (a lease that predates the log window) the duration
degrades to the explicit ``unknown`` bucket and is still counted in the
aggregate — never dropped and never raised.

Test-first note
---------------

The ``lease_acquired`` line and the client identity on
``local_dispatch_outcome`` are delivered by the sibling implementation item
``LP-0MX3VMQHB000DQJ4`` ("Implement: pass client identity into
local_dispatch_outcome"), which the parent deliberately made blocked on this
test item so the contract is pinned first — mirroring the
``proxy/tests/test_dispatch_host_stamping.py`` precedent. Until that commit
lands, a source-probe guard skips this module as a *contract*, not as a failure;
the guard is deleted with the implementing commit and a regression then fails
loudly.

Acceptance-criterion map
------------------------

- **AC1** — ``test_lease_sequence_is_parsed_per_host`` drives acquisitions and
  releases for distinct client IPs.
- **AC2** — ``test_local_dispatch_outcome_carries_client_identity`` and
  ``test_local_dispatch_outcome_carries_direct_identity``.
- **AC3** — ``test_lease_acquired_and_released_carry_client_identity``.
- **AC4** — ``test_log_derived_per_host_slot_seconds_match_counters`` (the
  parser derives durations from the start/finish pair and they equal the
  in-process counters within tolerance).
- **AC5** — ``test_background_cleanup_without_identity_is_logged_and_counted``.
"""

from __future__ import annotations

import importlib
import inspect
import logging
import re
import time
from collections import defaultdict
from datetime import datetime
from types import SimpleNamespace

import proxy.proxy_remote as proxy_remote
import proxy.retry_outcome as retry_outcome
import proxy.router as router
import proxy.router_helpers as helpers
import pytest
from proxy.utils import KeyValueFormatter
from starlette.requests import Request

# Shared server-state harness (the same object the release-path matrix drives)
# rather than a second, drifting copy of it.
from test_local_active_queries_invariant import _install_server

#: The sibling item delivering the ``lease_acquired`` line and the client
#: identity on ``local_dispatch_outcome`` this module pins.
IMPL_ITEM = "LP-0MX3VMQHB000DQJ4"

#: The explicit bucket an unresolved client identity accounts to.
UNKNOWN_HOST = "unknown"

#: The session/backend the simulated leases are acquired under. ``backend``
#: "local" keeps the legacy bare-session record key the release paths use.
BACKEND = "local"
MAX_LOCAL = 4

#: Distinct client IPs, one per simulated host (and their identity sources).
HOST_A = "203.0.113.7"
HOST_A_DIRECT = "198.51.100.9"
HOST_B = "203.0.113.8"
HOST_C = "203.0.113.9"

SESSION_A = "sess-lp-a"
SESSION_B = "sess-lp-b"
SESSION_C = "sess-lp-c"
SESSION_OUTCOME = "sess-lp-outcome"

#: Real lease ages, so the log-derived wall-clock duration and the in-process
#: ``time.monotonic()`` duration measure the same interval instead of two
#: different fabricated ones. The values differ per host so a mis-attribution
#: (every lease landing on one host) cannot pass by coincidence.
AGE_A_SECONDS = 0.15
AGE_B_SECONDS = 0.35
AGE_C_SECONDS = 0.20

#: Acceptable gap between the wall-clock log duration and the monotonic
#: in-process duration for one lease. They cover the identical interval, so the
#: only divergence is the sub-millisecond offset between the record's
#: ``started_at`` and the log line's ``created`` timestamp.
SLOT_SECONDS_TOLERANCE = 0.05

#: The production line prefix ``KeyValueFormatter`` renders, so the parser reads
#: exactly the text that lands in ``proxy.log`` (``%(asctime)s - %(levelname)s -
#: %(message)s``).
_LINE_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"

_TIMESTAMP_RE = re.compile(r"^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}) - ")

#: A plain ``key=value`` field. The negative lookbehind on the event names keeps
#: an ``audit_lease_acquired`` line from being mistaken for a local lease.
_FIELD_RE = re.compile(r"(?<!\S)(?P<key>[A-Za-z_][A-Za-z0-9_]*)=(?P<value>\S+)")
_ACQUIRED_RE = re.compile(r"(?<![\w-])lease_acquired(?=\s|$)")
_RELEASED_RE = re.compile(r"(?<![\w-])lease_released(?=\s|$)")


def _log_contract_landed() -> bool:
    """Whether the emitted-log contract this module pins has landed.

    Temporary test-first guard: probes the two artefacts ``IMPL_ITEM`` adds —
    the ``lease_acquired`` line in ``router_helpers`` and client identity in the
    ``local_dispatch_outcome`` renderer (or at its router call site). Delete with
    the implementing commit so a regression fails loudly instead of skipping.
    """
    try:
        helpers_source = inspect.getsource(helpers)
        outcome_source = inspect.getsource(retry_outcome)
        note_source = inspect.getsource(router._note_dispatch_outcome)
    except (OSError, TypeError):  # pragma: no cover - source always available
        return False
    outcome_identity = (
        "client_ip" in outcome_source or "_client_identity_extra" in note_source
    )
    return "lease_acquired" in helpers_source and outcome_identity


pytestmark = [
    pytest.mark.refactor_parity,
    pytest.mark.skipif(
        not _log_contract_landed(),
        reason=(
            "the lease_acquired line and client identity on "
            f"local_dispatch_outcome are delivered by {IMPL_ITEM} (blocked on "
            "this test item by design); delete this guard with the "
            "implementing commit"
        ),
    ),
]


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------


class _LineCapture(logging.Handler):
    """A logging handler that keeps the rendered production log lines.

    Using the real :class:`KeyValueFormatter` is the point: the test must read
    the ``key=value`` pairs an operator sees in ``proxy.log``, not a record's
    private attributes.
    """

    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.lines: list[str] = []
        self._formatter = KeyValueFormatter(_LINE_FORMAT)

    def emit(self, record: logging.LogRecord) -> None:  # pragma: no cover - trivial
        try:
            self.lines.append(self._formatter.format(record))
        except Exception:
            self.handleError(record)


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
    """The real ``proxy.server`` state, with a *real* logger for log capture."""
    _install_server(monkeypatch)
    import proxy.server as server

    monkeypatch.setattr(server, "logger", logging.getLogger("llama-proxy"))
    return server


@pytest.fixture
def capture():
    """Capture the rendered ``llama-proxy`` lines emitted during the test."""
    logger = logging.getLogger("llama-proxy")
    handler = _LineCapture()
    previous_level = logger.level
    previous_propagate = logger.propagate
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    # Keep the capture self-contained: the assertions read this handler's
    # buffer, not the root capture, so duplicate propagation is irrelevant.
    logger.propagate = False
    try:
        yield handler
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)
        logger.propagate = previous_propagate


def _request(forwarded_for: str | None = None, direct_ip: str = "10.0.0.1") -> Request:
    """A real ``Request`` whose identity ``_resolve_client_ip`` can resolve.

    ``forwarded_for`` simulates a reverse proxy (``X-Forwarded-For``); without
    it the direct peer address is the identity. A real ``Request`` is used on
    purpose: the identity must come from the shipped resolver, not a second one
    invented for the test.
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
            "client": (direct_ip, 5555),
            "server": ("testserver", 80),
            "scheme": "http",
            "root_path": "",
        }
    )


async def _acquire(srv, *, session: str, request: Request | None = None) -> dict:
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


def _fields(line: str) -> dict[str, str]:
    """Extract ``key=value`` pairs from one rendered log line."""
    return {m.group("key"): m.group("value") for m in _FIELD_RE.finditer(line)}


def _events(capture: _LineCapture, pattern: re.Pattern[str]) -> list[str]:
    """The captured rendered lines matching one structured event name."""
    return [line for line in capture.lines if pattern.search(line)]


def parse_per_host_slot_seconds(lines: list[str]) -> dict[str, float]:
    """Derive per-host local slot-seconds from rendered proxy-log lines alone.

    Each ``lease_acquired`` opens a lease for its ``session`` at the line's
    timestamp; the matching ``lease_released`` closes it and contributes
    ``finish - start`` to the acquiring host. The host is the acquisition line's
    ``client_ip`` — the authoritative attribution — falling back to the release
    line's identity, then to :data:`UNKNOWN_HOST`. This mirrors the in-process
    accounting (which stamps ``client_ip`` on the record at acquisition) while
    remaining a genuinely log-only parser.
    """
    open_leases: dict[str, tuple[datetime, str]] = {}
    totals: dict[str, float] = defaultdict(float)

    for line in lines:
        timestamp = _TIMESTAMP_RE.match(line)
        if not timestamp:
            continue
        when = datetime.strptime(timestamp.group("ts"), "%Y-%m-%d %H:%M:%S,%f")

        if _ACQUIRED_RE.search(line):
            fields = _fields(line)
            open_leases[fields.get("session", UNKNOWN_HOST)] = (
                when,
                fields.get("client_ip", UNKNOWN_HOST),
            )
        elif _RELEASED_RE.search(line):
            fields = _fields(line)
            started = open_leases.pop(fields.get("session", UNKNOWN_HOST), None)
            if started is None:
                # No acquisition line in this window: nothing to pair, so the
                # duration is unattributable from the log alone (the in-process
                # counter still records it under ``unknown``).
                continue
            acquired_at, acquired_host = started
            host = acquired_host
            if host == UNKNOWN_HOST and "client_ip" in fields:
                host = fields["client_ip"]
            seconds = (when - acquired_at).total_seconds()
            if seconds >= 0:
                totals[host] += seconds

    return dict(totals)


def _snapshot_slot_seconds(lease_hosts) -> dict[str, float]:
    return {
        host: entry["slot_seconds"] for host, entry in lease_hosts.snapshot().items()
    }


# ---------------------------------------------------------------------------
# AC2 — local_dispatch_outcome lines carry client identity
# ---------------------------------------------------------------------------


def test_local_dispatch_outcome_carries_client_identity(srv, capture):
    """AC2: an admitted dispatch's outcome line names the reverse-proxied host."""
    router._note_dispatch_outcome(
        _request(forwarded_for=HOST_A),
        SESSION_OUTCOME,
        "accepted",
        endpoint="local",
    )

    outcomes = _events(capture, re.compile(r"(?<![\w-])local_dispatch_outcome(?=\s|$)"))
    assert outcomes, "expected a local_dispatch_outcome line"
    fields = _fields(outcomes[-1])
    assert fields.get("client_ip") == HOST_A, (
        f"local_dispatch_outcome must carry the resolved client IP; got {fields!r}"
    )
    assert fields.get("client_ip_source") == "header"


def test_local_dispatch_outcome_carries_direct_identity(srv, capture):
    """AC2: a direct peer address is attributed with source ``direct``."""
    router._note_dispatch_outcome(
        _request(direct_ip=HOST_A_DIRECT),
        SESSION_OUTCOME,
        "accepted",
        endpoint="local",
    )

    outcomes = _events(capture, re.compile(r"(?<![\w-])local_dispatch_outcome(?=\s|$)"))
    assert outcomes, "expected a local_dispatch_outcome line"
    fields = _fields(outcomes[-1])
    assert fields.get("client_ip") == HOST_A_DIRECT
    assert fields.get("client_ip_source") == "direct"


# ---------------------------------------------------------------------------
# AC3 — lease_acquired and lease_released lines carry client identity
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_lease_acquired_and_released_carry_client_identity(srv, capture):
    """AC3: both ends of a lease carry the request-scoped host identity."""
    await _acquire(srv, session=SESSION_A, request=_request(forwarded_for=HOST_A))
    await helpers._release_local_dispatch(
        srv, SESSION_A, request=_request(forwarded_for=HOST_A)
    )

    acquired = _events(capture, _ACQUIRED_RE)
    released = _events(capture, _RELEASED_RE)
    assert acquired, "expected a lease_acquired line"
    assert released, "expected a lease_released line"

    acquired_fields = _fields(acquired[-1])
    assert acquired_fields.get("client_ip") == HOST_A
    assert acquired_fields.get("client_ip_source") == "header"

    released_fields = _fields(released[-1])
    assert released_fields.get("client_ip") == HOST_A
    assert released_fields.get("client_ip_source") == "header"


# ---------------------------------------------------------------------------
# AC1 — a sequence of acquisitions/releases across hosts is parseable
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_lease_sequence_is_parsed_per_host(srv, capture):
    """AC1: distinct client IPs produce distinct, parseable lease pairs."""
    for session, host in ((SESSION_A, HOST_A), (SESSION_B, HOST_B)):
        await _acquire(srv, session=session, request=_request(forwarded_for=host))
        time.sleep(AGE_A_SECONDS)
        await helpers._release_local_dispatch(
            srv, session, request=_request(forwarded_for=host)
        )

    parsed = parse_per_host_slot_seconds(capture.lines)

    assert set(parsed) == {HOST_A, HOST_B}, (
        f"expected one entry per simulated host, got {parsed!r}"
    )
    for host in (HOST_A, HOST_B):
        assert parsed[host] > 0.0


# ---------------------------------------------------------------------------
# AC4 — log-derived per-host slot-seconds match the in-process counters
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_log_derived_per_host_slot_seconds_match_counters(srv, capture, lease_hosts):
    """AC4: the log's start/finish pairs reproduce the in-process totals.

    Three leases run for distinguishable wall-clock durations: two explicitly
    released with a ``Request`` in scope, one reaped by the background cleanup
    (no identity on its release line). The parser pairs each acquisition with
    its release by session, so the background lease is still attributed to the
    host that acquired it — the same host the in-process counter attributes it
    to.
    """
    for session, host, age in (
        (SESSION_A, HOST_A, AGE_A_SECONDS),
        (SESSION_B, HOST_B, AGE_B_SECONDS),
    ):
        await _acquire(srv, session=session, request=_request(forwarded_for=host))
        time.sleep(age)
        await helpers._release_local_dispatch(
            srv, session, request=_request(forwarded_for=host)
        )

    # A third lease that ends through the background reaper (no Request).
    record = await _acquire(srv, session=SESSION_C, request=_request(forwarded_for=HOST_C))
    time.sleep(AGE_C_SECONDS)
    record["active"] = False
    record["expires_at"] = time.monotonic() - 1.0
    reaped = await helpers._cleanup_stale_local_dispatch(srv)
    assert reaped == 1, f"expected the background reaper to release one lease, got {reaped}"

    parsed = parse_per_host_slot_seconds(capture.lines)
    snapshot = _snapshot_slot_seconds(lease_hosts)

    for host in (HOST_A, HOST_B, HOST_C):
        assert host in parsed, f"log parser lost host {host!r}: {parsed!r}"
        assert host in snapshot, f"in-process snapshot lost host {host!r}: {snapshot!r}"
        assert abs(parsed[host] - snapshot[host]) <= SLOT_SECONDS_TOLERANCE, (
            f"{host!r}: log-derived {parsed[host]:.3f}s vs in-process "
            f"{snapshot[host]:.3f}s exceed {SLOT_SECONDS_TOLERANCE}s tolerance"
        )

    assert abs(sum(parsed.values()) - sum(snapshot.values())) <= SLOT_SECONDS_TOLERANCE


# ---------------------------------------------------------------------------
# AC5 — background cleanup without identity is graceful and still counted
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_background_cleanup_without_identity_is_logged_and_counted(
    srv, capture, lease_hosts
):
    """AC5: a no-identity reap logs no identity, raises nothing, still counts.

    A lease with no acquisition record in the window (no ``client_ip`` on the
    record) is reaped by the idle-timeout path. Its release line carries no
    ``client_ip`` / ``client_ip_source``, the reaper does not raise, and the
    slot-seconds land in the explicit ``unknown`` bucket so the aggregate still
    accounts for the GPU time.
    """
    srv.local_dispatch_records["sess-bg-noident"] = {
        "backend": "local",
        "started_at": time.monotonic() - 2.0,
        "active": False,
        "expires_at": time.monotonic() - 1.0,
    }

    reaped = await helpers._cleanup_stale_local_dispatch(srv)

    assert reaped == 1
    released = _events(capture, _RELEASED_RE)
    assert released, "the background cleanup must still log the release"
    fields = _fields(released[-1])
    assert "client_ip" not in fields, (
        f"background cleanup has no Request and must omit identity; got {fields!r}"
    )
    assert "client_ip_source" not in fields

    snapshot = lease_hosts.snapshot()
    assert UNKNOWN_HOST in snapshot, (
        f"an unattributable lease must count in the unknown bucket; got {snapshot!r}"
    )
    assert snapshot[UNKNOWN_HOST]["leases_closed"] == 1
    assert snapshot[UNKNOWN_HOST]["slot_seconds"] >= 1.0, (
        "the reaped lease's slot-seconds must still be counted in the aggregate"
    )

    # The parser has no acquisition line to pair, so it cannot attribute the
    # release — but the aggregate is not silently lost: the in-process snapshot
    # still accounts for it, which is what the endpoint reports.
    parsed = parse_per_host_slot_seconds(capture.lines)
    assert UNKNOWN_HOST not in parsed, (
        "a release without an in-window acquisition line is unpaired; the parser "
        f"must not invent a duration, got {parsed!r}"
    )
