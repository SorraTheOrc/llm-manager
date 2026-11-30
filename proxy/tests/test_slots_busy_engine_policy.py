
"""Busy-engine ``/slots`` regression harness for ``/llama/local/status``.

LP-0MW3ED3XN003TPXI (child of LP-0MW10EZXX004M7BI).

Why this module exists
----------------------
The intake measured the defect on a live engine: while a local generation ran,
the model child's ``/slots`` endpoint did not answer inside either proxy poll
budget, so essentially every status poll degraded to a fossil snapshot
(``slots_stale=true``, ``slots_detail_stale=true``, ``null`` ETAs). Without a
deterministic reproduction every later fix is unverifiable and the "< 5 % of
polls stale" target cannot be measured in CI.

This module is the **single reusable busy-engine harness** for the whole
``/slots`` policy family. Later features (fossil-``generating`` reproduction,
ETA availability, authoritative-occupancy policy, documentation) assert against
these helpers instead of inventing a second stub mechanism:

- :class:`BusySlotsStub` — one configurable fake ``/slots`` upstream
  (``delay``, ``status``, ``payload``) patched onto the coalesced fetch choke
  point ``proxy.observability._do_slots_fetch``. It faithfully emulates
  ``asyncio.wait_for(client.get(url), timeout)``: it waits at most the caller's
  budget and raises :class:`TimeoutError` when the simulated latency exceeds it,
  so the *real* degradation path (timeout → last-known cache) is exercised.
- :func:`call_local_status` — drives ``GET /llama/local/status`` through the
  same FastAPI ``ASGITransport`` pattern the existing slots tests use, under a
  stub, with optional seeded last-known caches.

Reuse from a sibling test module (``proxy/tests`` is on ``sys.path`` via
``proxy/conftest.py``)::

    from test_slots_busy_engine_policy import BusySlotsStub, call_local_status

The status poll's ``/slots`` budget is ``STATUS_QUERY_TIMEOUT``
(:data:`DEFAULT_DETAIL_BUDGET_SECONDS`, 1.0 s): since LP-0MVVXGLTM008ROJ9 one
bounded shared fetch serves both the counts pair and the per-slot detail, so a
stub slower than that budget reproduces the busy-engine degradation with a
single upstream attempt (the legacy 2.0 s counts budget,
:data:`COUNTS_BUDGET_SECONDS`, is kept as a stub-delay margin).
"""

import asyncio
import contextlib
import os
import time
from unittest.mock import AsyncMock, patch

import httpx
import proxy.metrics as metrics
import pytest

# Documented proxy poll budgets. The stub latency must exceed BOTH to
# reproduce the measured busy-engine degradation.
COUNTS_BUDGET_SECONDS = 2.0
"""Legacy counts-phase ``/slots`` budget (pre-LP-0MVVXGLTM008ROJ9).

The status path now performs ONE bounded fetch per poll at
``STATUS_QUERY_TIMEOUT``; tests keep this constant only as a stub-delay margin
that is comfortably above the real budget.
"""

DEFAULT_DETAIL_BUDGET_SECONDS = 1.0
"""Detail-phase ``/slots`` budget (``STATUS_QUERY_TIMEOUT`` default)."""

# Extra headroom granted to the wall-clock assertion so ordinary CI scheduling
# jitter cannot make a correctly-bounded poll look unbounded.
_BUDGET_SLACK_SECONDS = 1.0

_DEFAULT_SEED_SLOTS = [
    {"slot_id": 0, "is_processing": False, "n_decoded": None},
    {"slot_id": 1, "is_processing": True, "n_decoded": 42},
]
"""Last-known per-slot detail seeded so the detail fallback has something to
serve (a cache-served list is what makes ``slots_detail_stale`` observable)."""

_DEFAULT_SEED_COUNTS = (1, 2)
"""Last-known ``(available, total)`` counts seeded so ``slot_counts_stale`` has
a last-known pair to serve after the fresh counts query fails."""


class BusySlotsStub:
    """A configurable fake ``/slots`` upstream shared by every policy test.

    Parameters
    ----------
    delay:
        Simulated upstream latency in seconds. Use a value greater than
        :data:`COUNTS_BUDGET_SECONDS` / :data:`DEFAULT_DETAIL_BUDGET_SECONDS` to
        reproduce the busy-engine timeout path; ``0.0`` for a healthy engine.
    status:
        HTTP status the request would carry if it returned before timing out.
        ``200`` with a ``payload`` models a healthy-but-slow engine; ``500``
        models the measured ``proxying request … 500`` shape.
    payload:
        Parsed JSON body returned when ``status == 200``. Entries use
        llama.cpp's raw ``/slots`` shape (``id``, ``is_processing``,
        ``next_token``).

    ``calls`` records every fetch as ``{url, timeout, delay}`` so a test can
    assert which budget each phase applied.
    """

    def __init__(self, *, delay: float = 0.0, status: int = 200, payload=None):
        self.delay = float(delay)
        self.status = int(status)
        self.payload = list(payload) if payload is not None else []
        self.calls: list[dict] = []

    async def fetch(self, url, timeout, client=None):
        """Stand-in for ``proxy.observability._do_slots_fetch``.

        Faithfully mirrors the real helper's ``asyncio.wait_for`` semantics:
        waits at most ``timeout`` seconds and only raises ``TimeoutError`` when
        the simulated latency exceeds that budget.
        """
        budget = float(timeout)
        self.calls.append({"url": url, "timeout": budget, "delay": self.delay})
        await asyncio.sleep(min(self.delay, budget))
        if self.delay > budget:
            raise TimeoutError(
                f"busy /slots latency {self.delay}s exceeded {budget}s budget"
            )
        if self.status != 200:
            return self.status, None
        return self.status, self.payload

    def patch(self):
        """Patch the coalesced fetch choke point used by both query helpers."""
        return patch("proxy.observability._do_slots_fetch", self.fetch)

    def budget_exceeding_calls(self) -> list[dict]:
        """Fetches whose simulated latency exceeded the budget applied to them."""
        return [c for c in self.calls if c["delay"] > c["timeout"]]


class _FakeLock:
    """Non-blocking async lock stand-in for the server's asyncio locks."""

    def locked(self):
        return False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        pass


@contextlib.contextmanager
def _status_endpoint(
    stub: BusySlotsStub,
    *,
    seed_counts,
    seed_slots,
    config,
    counts_query=None,
    slot_owners=None,
    dispatch_records=None,
):
    """Context manager installing every patch a status poll needs.

    Mirrors the established slots tests' patch set (server state + the
    last-known caches) and adds the busy-engine stub at the fetch choke point.

    ``counts_query`` optionally replaces the counts phase (``_query_slots``) so
    a feature can isolate the *detail* phase (e.g. LP-0MW3ED73W007JYGI, which
    must prove the failure it records is the detail phase's, not the counts').

    ``slot_owners`` / ``dispatch_records`` seed the two registries the per-slot
    ``owner_session_id`` / ``lease_state`` annotation reads: the persistence
    slot registry (``proxy.session._slot_owners``) and the dispatch leases
    (``srv.local_dispatch_records``). The fossil-reproduction feature
    (LP-0MW3ED4GL00886TO) needs both to build the shape where a *stale* owner
    binding keeps ``owner_session_id`` non-null after the proxy released the
    dispatch.
    """
    from proxy.server import app

    from proxy import server as srv

    async def fake_query():
        return {"llama_server_running": True}

    # A stale coalesced entry from an earlier test on the same URL would serve
    # the next poll from cache and bypass the stub; start each poll clean.
    from proxy.observability import reset_slots_poll_cache

    reset_slots_poll_cache()

    counts_cache = None
    if seed_counts is not None:
        counts_cache = (seed_counts[0], seed_counts[1], time.monotonic())

    with contextlib.ExitStack() as stack:
        stack.enter_context(
            patch("proxy.server.query_llama_status", side_effect=fake_query)
        )
        stack.enter_context(patch.object(srv, "current_model", "test-model"))
        stack.enter_context(patch.object(srv, "model_switch_refcount", 0))
        stack.enter_context(patch.object(srv, "model_switch_lock", _FakeLock()))
        stack.enter_context(patch.object(srv, "background_loads", {}))
        stack.enter_context(
            patch.object(
                srv,
                "local_dispatch_records",
                dict(dispatch_records) if dispatch_records else {},
            )
        )
        stack.enter_context(
            patch.object(srv, "local_dispatch_records_lock", _FakeLock())
        )
        stack.enter_context(
            patch.dict(
                "proxy.session._slot_owners",
                dict(slot_owners) if slot_owners else {},
                clear=True,
            )
        )
        stack.enter_context(
            patch.object(
                srv,
                "config",
                config
                if config is not None
                else {"server": {"llama_server_port": 8080}},
            )
        )
        stack.enter_context(
            patch("proxy.observability._last_slot_counts_cache", counts_cache)
        )
        stack.enter_context(
            patch(
                "proxy.observability._last_slot_details_cache",
                list(seed_slots) if seed_slots is not None else [],
            )
        )
        # A fresh-but-not-zero stamp so a degraded poll that serves the detail
        # cache publishes a real ``slots_snapshot_age_seconds`` (LP-0MW3ED73W007JYGI
        # asserts the provenance is visible), while staying inside the ceiling.
        stack.enter_context(
            patch("proxy.observability._last_slot_details_at", time.monotonic() - 2.0)
        )
        stack.enter_context(stub.patch())
        if counts_query is not None:
            stack.enter_context(
                patch("proxy.observability._query_slots", counts_query)
            )
        yield app


async def call_local_status(
    *,
    stub: BusySlotsStub | None = None,
    seed_counts=_DEFAULT_SEED_COUNTS,
    seed_slots=None,
    detail_timeout: float | None = None,
    config: dict | None = None,
    counts_query=None,
    slot_owners=None,
    dispatch_records=None,
):
    """Drive ``GET /llama/local/status`` under a :class:`BusySlotsStub`.

    Args:
        stub: The fake ``/slots`` upstream. Defaults to a healthy, instant,
            empty-payload stub.
        seed_counts: Last-known ``(available, total)`` pair, or ``None`` to
            leave the counts cache empty.
        seed_slots: Last-known per-slot detail list, or ``None`` for the
            module default (:data:`_DEFAULT_SEED_SLOTS`).
        detail_timeout: Override ``STATUS_QUERY_TIMEOUT`` for the detail phase.
        config: Server config override.
        counts_query: Optional awaitable replacing the counts phase (a mock
            returning ``(available, total)``), used to isolate the detail phase.
        slot_owners: Persistence slot registry to install
            (``proxy.session._slot_owners``); default empty.
        dispatch_records: Dispatch leases to install
            (``srv.local_dispatch_records``); default empty.

    Returns:
        ``(payload, elapsed_seconds)`` where *payload* is the parsed JSON body.
    """
    stub = stub if stub is not None else BusySlotsStub(delay=0.0, payload=[])
    seed_slots = _DEFAULT_SEED_SLOTS if seed_slots is None else seed_slots

    with _status_endpoint(
        stub,
        seed_counts=seed_counts,
        seed_slots=seed_slots,
        config=config,
        counts_query=counts_query,
        slot_owners=slot_owners,
        dispatch_records=dispatch_records,
    ) as app:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as ac:
            env = (
                {"STATUS_QUERY_TIMEOUT": str(detail_timeout)}
                if detail_timeout is not None
                else {}
            )
            with patch.dict(os.environ, env):
                started = time.monotonic()
                resp = await ac.get("/llama/local/status")
                elapsed = time.monotonic() - started

    assert resp.status_code == 200, (
        f"/llama/local/status returned {resp.status_code} under a busy-engine "
        f"stub; a degraded poll must stay 200 (graceful degradation)"
    )
    return resp.json(), elapsed


# ======================================================================
# Baseline: the harness provably reproduces the measured degradation
# ======================================================================


class TestBusyEngineBaseline:
    """A slow ``/slots`` reproduces the intake's degraded status payload."""

    @pytest.mark.asyncio
    async def test_slow_slots_exceeding_budgets_reproduces_degradation(self):
        """AC1: latency beyond both poll budgets → the three stale flags.

        The stub's latency exceeds both documented budgets, so *both* the counts
        phase (2.0 s) and the detail phase (``STATUS_QUERY_TIMEOUT``, 1.0 s)
        time out. Each phase then serves its last-known cache, which is exactly
        the shape the intake measured on the live engine.
        """
        stub = BusySlotsStub(
            delay=COUNTS_BUDGET_SECONDS + 0.5,
            status=200,
            payload=[
                {"id": 0, "is_processing": False, "next_token": {"n_decoded": None}},
                {"id": 1, "is_processing": True, "next_token": {"n_decoded": 7}},
            ],
        )
        # Recorded baseline: the harness only reproduces the defect while the
        # stub's latency exceeds the real budgets. If either budget grows past
        # the stub delay, this test fails *here* naming the invariant instead
        # of silently passing on a poll that never timed out.
        assert stub.delay > COUNTS_BUDGET_SECONDS, (
            "busy-engine harness must exceed the counts budget "
            f"({COUNTS_BUDGET_SECONDS}s) or the counts phase cannot time out"
        )
        assert stub.delay > DEFAULT_DETAIL_BUDGET_SECONDS, (
            "busy-engine harness must exceed the detail budget "
            f"({DEFAULT_DETAIL_BUDGET_SECONDS}s) or the detail phase cannot time out"
        )

        payload, elapsed = await call_local_status(stub=stub)

        assert payload["slot_counts_stale"] is True, (
            "a timed-out counts phase with a fresh last-known cache must report "
            "slot_counts_stale=true"
        )
        assert payload["slots_detail_stale"] is True, (
            "a timed-out detail phase with a cached detail list must report "
            "slots_detail_stale=true"
        )
        # The per-phase flags above are the degradation evidence. ``slots_stale``
        # is age-derived (LP-0MVVXGM54009TOXD): the served snapshot is 2 s old,
        # inside the freshness ceiling, so serving a cache entry is NOT
        # staleness — that conflation is exactly what the derivation change
        # removes.
        assert payload["slots_stale"] is False, (
            "a cache-served snapshot inside the freshness ceiling is not stale"
        )
        assert payload["slots_snapshot_age_seconds"] is not None
        assert payload["slots_snapshot_age_seconds"] <= payload[
            "slots_max_snapshot_age_seconds"
        ]
        # LP-0MVVXGLTM008ROJ9: exactly ONE bounded upstream fetch serves both
        # phases (the detail phase reuses the counts phase's shared snapshot),
        # so the busy-engine degradation costs one attempt at the
        # STATUS_QUERY_TIMEOUT budget — not two serialised attempts.
        assert len(stub.calls) == 1, (
            "the counts and detail phases must share one upstream fetch; "
            f"observed calls: {stub.calls}"
        )
        assert stub.calls[0]["timeout"] == DEFAULT_DETAIL_BUDGET_SECONDS, (
            "the shared fetch must be bounded by STATUS_QUERY_TIMEOUT; "
            f"observed budgets: {[c['timeout'] for c in stub.calls]}"
        )
        assert len(stub.budget_exceeding_calls()) == 1

    @pytest.mark.asyncio
    async def test_degraded_poll_returns_well_formed_payload_within_budget(self):
        """The degraded poll is well-formed and bounded by counts + detail."""
        stub = BusySlotsStub(delay=COUNTS_BUDGET_SECONDS + 0.5)
        payload, elapsed = await call_local_status(stub=stub)

        # Well-formed: the documented fields are present with their types.
        assert isinstance(payload["slots"], list), "slots must always be a list"
        assert isinstance(payload["slot_counts_stale"], bool)
        assert isinstance(payload["slots_detail_stale"], bool)
        assert isinstance(payload["slots_stale"], bool)
        assert isinstance(payload["status_schema_version"], int)
        assert payload["status_schema_version"] >= 1
        # The cached detail is still served so slot identity survives (the
        # capability the fossil-serving path deliberately preserves).
        assert len(payload["slots"]) == len(_DEFAULT_SEED_SLOTS)
        for slot in payload["slots"]:
            assert "slot_id" in slot
            assert "is_processing" in slot

        # Bounded wall clock: the endpoint may wait for counts + detail
        # serially, but never beyond that documented budget (+ CI slack).
        budget = COUNTS_BUDGET_SECONDS + DEFAULT_DETAIL_BUDGET_SECONDS
        assert elapsed < budget + _BUDGET_SLACK_SECONDS, (
            f"degraded poll took {elapsed:.2f}s, beyond the documented "
            f"{budget:.1f}s budget (+{_BUDGET_SLACK_SECONDS:.1f}s slack)"
        )

    @pytest.mark.asyncio
    async def test_healthy_fast_slots_does_not_degrade(self):
        """Control: a fast, healthy ``/slots`` must NOT report degraded.

        This proves the harness actually controls latency — the stale flags in
        the baseline test come from the slow stub, not from the fixture setup.
        """
        stub = BusySlotsStub(
            delay=0.0,
            status=200,
            payload=[
                {"id": 0, "is_processing": False, "next_token": {"n_decoded": None}},
                {"id": 1, "is_processing": True, "next_token": {"n_decoded": 5}},
            ],
        )
        payload, elapsed = await call_local_status(stub=stub)

        assert payload["slot_counts_stale"] is False
        assert payload["slots_detail_stale"] is False
        assert payload["slots_stale"] is False
        assert len(payload["slots"]) == 2
        # A healthy poll is not held for either poll budget.
        assert elapsed < DEFAULT_DETAIL_BUDGET_SECONDS, (
            f"a healthy poll should answer promptly, took {elapsed:.2f}s"
        )


# ======================================================================
# HTTP 500 variant: the measured `proxying request … 500` shape
# ======================================================================


class TestBusyEngineHttp500:
    """An immediate HTTP 500 degrades gracefully (the measured 36 % shape)."""

    @pytest.mark.asyncio
    async def test_http_500_serves_last_known_counts_and_detail(self):
        """A 500 on ``/slots`` still serves the last-known snapshot."""
        stub = BusySlotsStub(delay=0.0, status=500)
        payload, _ = await call_local_status(stub=stub)

        # Age-derived ``slots_stale`` (LP-0MVVXGM54009TOXD): the seeded snapshot
        # is inside the ceiling, so the surface is fresh even though both
        # phases were served from cache. The degradation is still disclosed by
        # ``slot_counts_stale`` / ``slots_detail_stale``.
        assert payload["slots_stale"] is False
        assert payload["slot_counts_stale"] is True
        assert payload["slots_detail_stale"] is True
        # Last-known pool size survives the failure; availability is withheld
        # because a stale list cannot prove capacity.
        assert payload["total_slots"] == _DEFAULT_SEED_COUNTS[1]
        assert payload["available_slots"] == 0
        assert payload["availability_unknown"] is True
        assert len(payload["slots"]) == len(_DEFAULT_SEED_SLOTS)


# ======================================================================
# Harness reusability: budgets are threaded through, not hard-coded in tests
# ======================================================================


class TestHarnessReuse:
    """The harness exposes one configurable stub for every later feature."""

    @pytest.mark.asyncio
    async def test_detail_budget_override_is_applied(self):
        """``detail_timeout`` is threaded into the shared ``/slots`` fetch."""
        stub = BusySlotsStub(delay=COUNTS_BUDGET_SECONDS + 0.5)
        _, _ = await call_local_status(stub=stub, detail_timeout=0.25)

        observed_budgets = [c["timeout"] for c in stub.calls]
        assert 0.25 in observed_budgets, (
            "the detail phase must have applied the overridden "
            f"STATUS_QUERY_TIMEOUT=0.25; observed budgets: {observed_budgets}"
        )


# ======================================================================
# Detail-phase failure reason observability (LP-0MW3ED73W007JYGI)
#
# The status detail path used to swallow a /slots failure into a debug log, so
# the measured ~36 % failure rate was invisible in the metrics surface and a
# timeout could not be told from an HTTP 500. These tests reuse the single
# busy-engine harness above (`BusySlotsStub`) rather than adding a second stub.
# ======================================================================


def _failure_count(reason: str) -> float:
    """Current value of ``llama_slots_query_failures_total{reason}``."""
    return metrics.llama_slots_query_failures_total.labels(reason=reason)._value.get()


class TestDetailPhaseFailureReason:
    """A status detail failure records a labelled ``timeout`` / ``http_<code>``."""

    @pytest.mark.asyncio
    async def test_http_500_detail_failure_records_http_500(self):
        """A 500 on the detail read records ``http_500`` and degrades gracefully."""
        # Counts succeeds (mocked) so the recorded failure is provably the
        # DETAIL phase's — otherwise the counts phase would record too and the
        # increment could not be attributed to the detail path.
        counts_query = AsyncMock(return_value=(1, 2))
        before = _failure_count("http_500")
        stub = BusySlotsStub(delay=0.0, status=500)
        payload, _ = await call_local_status(stub=stub, counts_query=counts_query)
        after = _failure_count("http_500")

        assert after > before, "a detail-phase HTTP 500 must increment http_500"
        # AC1: the graceful-degradation contract is unchanged.
        assert payload["slots_detail_stale"] is True
        assert payload["slots_stale"] is False  # age-derived: cache ≠ stale
        assert len(payload["slots"]) == len(_DEFAULT_SEED_SLOTS)
        # AC3: provenance names the served snapshot and its age.
        assert payload["slots_snapshot_source"] == "snapshot"
        assert payload["slots_snapshot_age_seconds"] is not None

    @pytest.mark.asyncio
    async def test_detail_timeout_records_timeout_not_http_500(self):
        """A detail timeout records ``timeout`` (distinct from ``http_500``)."""
        counts_query = AsyncMock(return_value=(1, 2))
        before_timeout = _failure_count("timeout")
        before_500 = _failure_count("http_500")
        stub = BusySlotsStub(delay=COUNTS_BUDGET_SECONDS + 0.5)  # > detail budget
        payload, _ = await call_local_status(
            stub=stub, counts_query=counts_query, detail_timeout=0.2
        )
        after_timeout = _failure_count("timeout")
        after_500 = _failure_count("http_500")

        assert after_timeout > before_timeout, "a detail timeout must increment timeout"
        assert after_500 == before_500, "a timeout must NOT be labelled http_500"
        # Same graceful-degradation payload shape as the 500 case.
        assert payload["slots_detail_stale"] is True
        assert payload["slots_stale"] is False  # age-derived: cache ≠ stale
        assert payload["slots_snapshot_source"] == "snapshot"

    @pytest.mark.asyncio
    async def test_query_slots_detail_fills_status_out_but_never_records(self):
        """The query helper publishes the outcome only via ``status_out``.

        Pins the *scope*: recording lives at the status call site (the handler),
        so a bare ``_query_slots_detail`` call never touches the metric — the
        general caller-tagged call-site instrumentation remains
        LP-0MVTDMXXH005D5D5's.
        """
        from proxy.observability import _query_slots_detail, reset_slots_poll_cache

        # 500 → http_500 surfaced through status_out.
        before_500 = _failure_count("http_500")
        out: dict = {}
        stub = BusySlotsStub(delay=0.0, status=500)
        with stub.patch():
            result = await _query_slots_detail(
                8080, timeout=1.0, model="Qwen3", status_out=out
            )
        assert result == []
        assert out.get("reason") == "http_500", out
        assert _failure_count("http_500") == before_500, (
            "_query_slots_detail must not record — only the status handler does"
        )

        # Timeout → timeout surfaced through status_out, still no recording.
        # A failed fetch is cached for the failure-backoff window, so clear the
        # coalesced cache or this call would replay the cached 500.
        reset_slots_poll_cache()
        before_timeout = _failure_count("timeout")
        out2: dict = {}
        stub2 = BusySlotsStub(delay=5.0)
        with stub2.patch():
            result2 = await _query_slots_detail(
                8080, timeout=0.1, model="Qwen3", status_out=out2
            )
        assert result2 == []
        assert out2.get("reason") == "timeout", out2
        assert _failure_count("timeout") == before_timeout


# ======================================================================
# ETA availability contract (LP-0MW3ED4Z30036L4E)
#
# Routing reads ``prefill_eta_seconds`` / ``queue_eta_seconds``, but the status
# builder nulls both whenever the detail phase is stale — so they are ``null``
# for the whole of a busy-engine generation. These tests pin the intended
# contract so LP-0MW3ED6K5000RT5R implements it without guessing:
#
#   * available (a live/derived estimate) when the detail is fresh;
#   * otherwise the **last measured** value with an explicit ``<field>_stale``
#     marker and ``<field>_age_seconds`` — never a silent ``null``;
#   * with no measurement ever, both stay ``null`` (never a fabricated ``0``);
#   * the markers/ages are additive; existing fields keep their names/meaning.
#
# The repo runs a green suite, so the not-yet-satisfied case is pinned with
# ``xfail(strict=True)``: it fails today (the ETA is silently nulled on stale
# detail) and turns into an unexpected pass — forcing the xfail mark off — once
# the contract lands.
# ======================================================================

#: A ``status_estimate``-shaped result with a live ETA available.
_ETA_AVAILABLE = {
    "prefill_eta_seconds": 12.5,
    "queue_eta_seconds": 25.0,
    "queue_eta_occupancy_seconds": 13.0,
    "queue_eta_busy_slots": 1,
    "prefill_eta_kind": "reference_cold_bound",
    "prefill_eta_assumed_cached_ratio": 0.0,
    "prefill_eta_reference_tokens": 32000,
    "prefill_eta_samples": 5,
    "prefill_eta_calibrated": True,
    "prefill_eta_rate_bucket": "solitary",
    "prefill_eta_contended_samples": 2,
    "prefill_budget_seconds": 60.0,
}

#: A ``status_estimate``-shaped result where no measurement exists at all.
_ETA_UNAVAILABLE = {
    "prefill_eta_seconds": None,
    "queue_eta_seconds": None,
    "queue_eta_occupancy_seconds": None,
    "queue_eta_busy_slots": None,
    "prefill_eta_kind": "reference_cold_bound",
    "prefill_eta_assumed_cached_ratio": 0.0,
    "prefill_eta_reference_tokens": None,
    "prefill_eta_samples": 0,
    "prefill_eta_calibrated": False,
    "prefill_eta_rate_bucket": "solitary",
    "prefill_eta_contended_samples": 0,
    "prefill_budget_seconds": None,
}


def _eta_patch(estimate):
    return patch("proxy.prefill_eta.status_estimate", return_value=estimate)


def _stale_detail_kwargs():
    """Drive a poll whose detail read times out (stale detail served)."""
    return dict(
        stub=BusySlotsStub(delay=5.0),
        counts_query=AsyncMock(return_value=(1, 2)),
        detail_timeout=0.2,
    )


class TestEtaAvailabilityContract:
    """The ETA is available, or last-measured with a stale marker — never null."""

    @pytest.mark.asyncio
    async def test_fresh_detail_publishes_live_eta(self):
        """A fresh detail poll publishes the live/derived ETA and its labelling."""
        stub = BusySlotsStub(
            delay=0.0,
            status=200,
            payload=[
                {"id": 0, "is_processing": False, "next_token": {"n_decoded": None}},
                {"id": 1, "is_processing": True, "next_token": {"n_decoded": 5}},
            ],
        )
        with _eta_patch(_ETA_AVAILABLE):
            payload, _ = await call_local_status(stub=stub)

        assert payload["prefill_eta_seconds"] == 12.5
        assert payload["queue_eta_seconds"] == 25.0
        # Additive labelling is untouched and present.
        assert payload["prefill_eta_kind"] == "reference_cold_bound"
        assert payload["prefill_eta_assumed_cached_ratio"] == 0.0
        # No stale marker on a fresh poll (additive, so ``not True`` is enough).
        assert payload.get("prefill_eta_stale") is not True
        assert payload.get("queue_eta_stale") is not True

    @pytest.mark.asyncio
    @pytest.mark.xfail(
        strict=True,
        reason=(
            "LP-0MW3ED4Z30036L4E red-first (AC1/AC2): today the handler nulls "
            "prefill_eta_seconds and queue_eta_seconds unconditionally when the "
            "detail is stale, so the last measured ETA vanishes for the whole "
            "generation. LP-0MW3ED6K5000RT5R must publish the last measured "
            "value with a stale marker + age — remove the xfail when it lands."
        ),
    )
    async def test_stale_detail_publishes_last_measured_eta_with_marker(self):
        """After a measurement, a stale poll republishes it with a marker + age."""
        # Poll 1: fresh detail → a live measurement is recorded.
        fresh_stub = BusySlotsStub(
            delay=0.0,
            status=200,
            payload=[
                {"id": 0, "is_processing": False, "next_token": {"n_decoded": None}},
                {"id": 1, "is_processing": True, "next_token": {"n_decoded": 5}},
            ],
        )
        with _eta_patch(_ETA_AVAILABLE):
            fresh, _ = await call_local_status(stub=fresh_stub)
            assert fresh["prefill_eta_seconds"] == 12.5  # measurement recorded
            # Poll 2: detail times out → a stale snapshot is served.
            stale, _ = await call_local_status(**_stale_detail_kwargs())

        assert stale["slots_detail_stale"] is True
        # The last measured value survives, with an explicit marker and age.
        assert stale["prefill_eta_seconds"] == 12.5, (
            "the last measured prefill ETA must not be silently nulled on a "
            "stale poll"
        )
        assert stale.get("prefill_eta_stale") is True
        age = stale.get("prefill_eta_age_seconds")
        assert isinstance(age, (int, float)) and age >= 0, age
        # Same contract for the queue ETA.
        assert stale["queue_eta_seconds"] == 25.0, (
            "the last measured queue ETA must not be silently nulled on a "
            "stale poll"
        )
        assert stale.get("queue_eta_stale") is True
        assert stale.get("queue_eta_age_seconds") is not None

    @pytest.mark.asyncio
    async def test_no_measurement_ever_stays_null(self):
        """With no measurement recorded, both ETAs stay null (never a 0)."""
        with _eta_patch(_ETA_UNAVAILABLE):
            payload, _ = await call_local_status(**_stale_detail_kwargs())

        assert payload["slots_detail_stale"] is True
        assert payload["prefill_eta_seconds"] is None
        assert payload["queue_eta_seconds"] is None
        # Never a fabricated zero.
        assert payload["prefill_eta_seconds"] != 0
        assert payload["queue_eta_seconds"] != 0


# ======================================================================
# Fossil `generating` for a released dispatch (LP-0MW3ED4GL00886TO)
#
# The intake's fossil case (parent LP-0MW10EZXX004M7BI, AC2): a stale
# ``/slots`` detail snapshot keeps reporting ``is_processing=true`` /
# ``phase=decode`` for a dispatch the proxy already released
# (``lease_released … reason=prefill_deadline`` + ``local_eviction …
# reason=lease_evicted``), while ``local_abandoned_slots=0``. Measured
# 2026-11-03: session ``herdr-1793728463-802569-7395`` cancelled at 18:09:52
# and still reported as ``decode``/``generating`` ~6 minutes later, because the
# busy engine could not answer ``/slots`` and the poll served a >300 s-old
# detail snapshot.
#
# These tests reuse the single busy-engine harness above (``BusySlotsStub`` +
# ``call_local_status``) rather than adding a second stub: the fossil is
# reproduced by timing the detail read out and seeding the last-known detail
# cache with the released slot.
#
# Reading of the acceptance criteria (parent AC2, child AC1-AC5):
#   * The ``abandoned`` vocabulary *annotates* a draining ghost; it does not
#     rewrite llama-server's state. A slot the backend has not released yet is
#     still ``is_processing=true`` with ``phase="decode"``, and the truthful
#     encoding of "busy, not ours" is the annotation itself. So "no slot
#     carries ``phase=decode`` for that session" is asserted as **no slot
#     carries it as live work** — a slot owned by the released session and
#     reported ``decode`` without ``abandoned=true`` (see
#     :func:`_live_fossil_readings`).
#   * ``capacity_hint`` is deliberately not asserted to be ``abandoned_busy``
#     here: a detail-stale poll with no live local request is reconciled to
#     ``unknown`` by ``downgrade_stale_capacity_hint`` (LP-0MW1VDZIX0011D8M),
#     which is the correct fail-closed verdict for a stale snapshot. The
#     assertion made is that a fossil is never summarised as ``saturated``.
#   * The TTL boundary pins the documented bound: an entry younger than
#     ``DEFAULT_ABANDONED_SLOT_TTL_SECONDS`` still annotates, while an expired
#     entry must not resurrect a fossil — with no registry evidence left the
#     stale citation is dropped from the payload (never relabelled live).
#
# Red-first encoding: the assertions the two open defect shapes fail today are
# marked ``xfail(strict=True)`` so this test-only item can land on ``dev`` with
# a green suite (the repository's established red-first convention). The paired
# implementation item LP-0MW3ED60P009GXR9 removes each marker as it turns the
# assertion green; ``strict`` means a forgotten marker fails the suite. The
# control and shape-1 tests run unmarked: they hold today and must keep holding.
# ======================================================================

#: The released dispatch from the measured fossil (2026-11-03 18:09:52).
_RELEASED_SESSION = "herdr-1793728463-802569-7395"

#: A genuinely live, proxy-owned local dispatch (truthfulness control).
_LIVE_SESSION = "herdr-live-decode"

#: The slot the stale snapshot still reports decoding for the released session.
_FOSSIL_SLOT_ID = 1

#: Endpoint label the abandonment registry is written with. The status path
#: resolves entries written under an explicit label from its unlabelled lookup
#: (``_abandoned_slot_for`` / ``_abandoned_slot_endpoint_wide`` endpoint
#: tolerance), so this also exercises that a write/read spelling difference
#: cannot silently drop the annotation.
_LOCAL_ENDPOINT = "local-llama"


def _fossil_seed_slots():
    """The measured fossil in one slot: still processing, decoding.

    A single-slot pool so the ``capacity_hint`` summary has no free slot to
    fold the fossil into (the intake's pool read ``prefill_bound``/``idle``
    for the *same* pool within seconds).
    """
    return [
        {
            "slot_id": _FOSSIL_SLOT_ID,
            "is_processing": True,
            "n_decoded": 42,
        }
    ]


def _released_dispatch_records():
    """The lease the release path leaves behind for a released dispatch.

    ``active=False`` is a dispatch the proxy has released; ``expires_at`` is
    still in the future because the post-stream cooldown lease remains. Both
    ``_build_status_slot_owners`` and ``_build_slot_to_lease_map`` therefore
    keep resolving it, so the slot reads *owned* even though nobody is waiting
    for its output (the fossil's "owned by that session" shape).
    """
    return {
        _RELEASED_SESSION: {
            "active": False,
            "started_at": time.time() - 420.0,
            "expires_at": time.monotonic() + 60.0,
        }
    }


def _live_dispatch_records():
    """An active, proxy-owned dispatch lease (the live control)."""
    return {
        _LIVE_SESSION: {
            "active": True,
            "started_at": time.time() - 5.0,
            "expires_at": time.monotonic() + 120.0,
        }
    }


def _slot_owners(session_id: str, slot_id: int = _FOSSIL_SLOT_ID):
    """Persistence slot binding (``proxy.session._slot_owners``).

    The release paths never free this registry entry: it is the *persistence*
    binding (session state save/restore), not the dispatch lease. That is what
    keeps ``owner_session_id`` non-null after a release.
    """
    return {(_LOCAL_ENDPOINT, slot_id): session_id}


def _stale_poll_kwargs(**overrides):
    """``call_local_status`` kwargs for the busy-engine fossil poll.

    The stub's latency exceeds the ``/slots`` budget, so the detail read times
    out and the last-known cache is served with ``slots_detail_stale=true`` —
    the exact shape the intake measured. ``annotate_slots_for_status`` runs
    with ``stale=True``, so a stale snapshot still *annotates* abandoned work
    but never *clears* registry entries.
    """
    kwargs = dict(
        stub=BusySlotsStub(
            delay=COUNTS_BUDGET_SECONDS + 0.5,
            status=200,
            payload=[],
        ),
        seed_slots=_fossil_seed_slots(),
        slot_owners=_slot_owners(_RELEASED_SESSION),
        dispatch_records=_released_dispatch_records(),
    )
    kwargs.update(overrides)
    return kwargs


def _live_fossil_readings(payload: dict, session_id: str) -> list[dict]:
    """Slots that still read as *live* decode work for ``session_id``.

    A drained ghost the backend has not released yet is truthfully still
    ``is_processing`` with ``phase="decode"``; the annotation is what says
    nobody is waiting for it. A reading without that annotation is the fossil
    the intake measured — ``generating`` for a dispatch the proxy already
    released.
    """
    return [
        slot
        for slot in payload.get("slots") or []
        if slot.get("owner_session_id") == session_id
        and slot.get("phase") == "decode"
        and slot.get("abandoned") is not True
    ]


def _fossil_slot(payload: dict) -> dict | None:
    """The payload entry for the fossil slot id, when it is still published."""
    for slot in payload.get("slots") or []:
        if slot.get("slot_id") == _FOSSIL_SLOT_ID:
            return slot
    return None


def _assert_fossil_annotated(payload: dict, *, reason: str, scope: str) -> None:
    """AC1/AC2/AC3: the fossil is published as abandoned, never as live work."""
    assert _live_fossil_readings(payload, _RELEASED_SESSION) == [], (
        "a dispatch the proxy released must never read as live decode work: "
        f"payload slots were {payload.get('slots')}"
    )
    slot = _fossil_slot(payload)
    assert slot is not None, (
        "the annotated shape keeps the slot so the draining ghost stays "
        "visible (the dropped shape is only for the expired-entry case)"
    )
    assert slot["abandoned"] is True
    assert slot["abandonment_reason"] == reason
    assert slot["abandoned_session_id"] == _RELEASED_SESSION
    assert slot["abandoned_scope"] == scope
    age = slot["abandoned_at_seconds_ago"]
    assert isinstance(age, (int, float)) and age >= 0.0, age
    # AC2: the top-level counter accounts for the annotated slot.
    assert payload["local_abandoned_slots"] == 1
    # A fossil must never be summarised as live, proxy-owned saturation.
    assert payload["capacity_hint"] != "saturated"


@pytest.fixture
def isolated_abandonment_registry():
    """Isolate every piece of state the fossil scenario reads or writes."""
    from proxy.observability import (
        _processing_slot_assignments,
        _slot_progress_cache,
        _slot_stable_tracker,
        reset_slots_poll_cache,
    )
    from proxy.router_helpers import _reset_abandoned_slots

    def _clear():
        _reset_abandoned_slots()
        _processing_slot_assignments.clear()
        _slot_progress_cache.clear()
        _slot_stable_tracker.clear()
        reset_slots_poll_cache()

    _clear()
    try:
        yield
    finally:
        _clear()


class TestReleasedDispatchFossil:
    """The stale snapshot must never publish a released dispatch as live work."""

    def test_stale_owner_binding_keeps_owner_session_id_non_null(
        self, isolated_abandonment_registry
    ):
        """AC3's third shape, proven at the source.

        The persistence registry still binds the released session to the slot
        and the release path's post-stream cooldown lease still resolves, so
        ``_build_status_slot_owners`` reports a **non-null** owner for a
        dispatch that is no longer active. That non-null owner is what blocks
        the endpoint-wide annotation guard (``owner_session_id is None``) —
        root-cause candidate 4 in the work item. ``_assert_fossil_annotated``'s
        shapes below are built on exactly this premise.
        """
        from proxy.observability import _build_status_slot_owners

        from proxy import server as srv

        with patch.object(
            srv, "local_dispatch_records", _released_dispatch_records()
        ):
            with patch.dict(
                "proxy.session._slot_owners",
                _slot_owners(_RELEASED_SESSION),
                clear=True,
            ):
                owners = _build_status_slot_owners(srv)

        lease = owners[_FOSSIL_SLOT_ID]
        assert lease["session_id"] == _RELEASED_SESSION
        assert lease["active"] is False, "the dispatch itself is released"
        assert lease["remaining_seconds"] > 0, (
            "the post-stream cooldown keeps the binding resolvable"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("reason", ["prefill_deadline", "lease_evicted"])
    async def test_exact_entry_inside_ttl_annotates_the_fossil(
        self, isolated_abandonment_registry, reason
    ):
        """AC3 shape 1 + AC4 upper boundary, unmarked (holds today).

        The exact ``(endpoint, slot)`` registry entry written by the release
        path annotates the fossil — and, recorded one minute inside
        ``DEFAULT_ABANDONED_SLOT_TTL_SECONDS``, it still does, so the bound
        cannot be hit on a fossil the intake measured at ~360 s.
        """
        from proxy.router_helpers import (
            DEFAULT_ABANDONED_SLOT_TTL_SECONDS,
            _record_abandoned_slot,
        )

        _record_abandoned_slot(
            _FOSSIL_SLOT_ID,
            endpoint=_LOCAL_ENDPOINT,
            session_id=_RELEASED_SESSION,
            reason=reason,
            now=time.monotonic() - (DEFAULT_ABANDONED_SLOT_TTL_SECONDS - 60.0),
        )

        payload, _ = await call_local_status(**_stale_poll_kwargs())

        assert payload["slots_detail_stale"] is True
        _assert_fossil_annotated(payload, reason=reason, scope="slot")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("reason", ["prefill_deadline", "lease_evicted"])
    @pytest.mark.xfail(
        strict=True,
        reason=(
            "LP-0MW3ED60P009GXR9 red-first (AC3 shape 2 / candidate 4): the "
            "endpoint-wide annotation is gated on `owner_session_id is None`, "
            "so a stale persistence binding (owner non-null, dispatch already "
            "released) blocks it and the fossil reads live decode with "
            "local_abandoned_slots=0 — the measured 2026-11-03 shape. Remove "
            "this marker when the fix lands."
        ),
    )
    async def test_endpoint_wide_entry_annotates_the_fossil(
        self, isolated_abandonment_registry, reason
    ):
        """AC3 shape 2: an endpoint-wide entry must reach a stale-bound slot.

        A release that could not resolve a slot identity records the
        endpoint-wide entry (``_record_abandoned_slot(None, …)``). The stale
        owner binding keeps ``owner_session_id`` non-null, so today the
        "no lease owner" guard refuses to apply it — the fossil.
        """
        from proxy.router_helpers import _record_abandoned_slot

        _record_abandoned_slot(
            None,
            endpoint=_LOCAL_ENDPOINT,
            session_id=_RELEASED_SESSION,
            reason=reason,
        )

        payload, _ = await call_local_status(**_stale_poll_kwargs())

        assert payload["slots_detail_stale"] is True
        _assert_fossil_annotated(payload, reason=reason, scope="endpoint")

    @pytest.mark.asyncio
    @pytest.mark.xfail(
        strict=True,
        reason=(
            "LP-0MW3ED60P009GXR9 red-first (AC4 lower boundary): once the "
            "abandonment entry has expired the stale citation is still "
            "published as live decode for the released session. With no "
            "registry evidence left it must be dropped from the payload, "
            "never relabelled live. Remove this marker when the fix lands."
        ),
    )
    async def test_expired_entry_does_not_resurrect_the_fossil(
        self, isolated_abandonment_registry
    ):
        """AC4: past the TTL the fossil is dropped, never relabelled live."""
        from proxy.router_helpers import (
            DEFAULT_ABANDONED_SLOT_TTL_SECONDS,
            _record_abandoned_slot,
        )

        _record_abandoned_slot(
            _FOSSIL_SLOT_ID,
            endpoint=_LOCAL_ENDPOINT,
            session_id=_RELEASED_SESSION,
            reason="prefill_deadline",
            now=time.monotonic() - (DEFAULT_ABANDONED_SLOT_TTL_SECONDS + 1.0),
        )

        payload, _ = await call_local_status(**_stale_poll_kwargs())

        assert payload["slots_detail_stale"] is True
        assert _live_fossil_readings(payload, _RELEASED_SESSION) == []
        assert _fossil_slot(payload) is None, (
            "an expired abandonment entry must not keep a fossil in the "
            "payload: the stale citation is dropped, never relabelled live"
        )

    @pytest.mark.asyncio
    async def test_live_proxy_owned_decode_slot_is_never_annotated(
        self, isolated_abandonment_registry
    ):
        """AC5: the fresh path is unchanged for genuine, proxy-owned work.

        A live decode slot with an active dispatch lease is never annotated
        abandoned, never dropped, and still reads ``generating``/``decode`` —
        this is the control that stops a fossil fix from over-reaching.
        """
        live_payload = [
            {
                "id": _FOSSIL_SLOT_ID,
                "is_processing": True,
                "next_token": {"n_decoded": 42},
            }
        ]
        payload, _ = await call_local_status(
            stub=BusySlotsStub(delay=0.0, status=200, payload=live_payload),
            seed_slots=_fossil_seed_slots(),
            slot_owners=_slot_owners(_LIVE_SESSION),
            dispatch_records=_live_dispatch_records(),
        )

        assert payload["slots_detail_stale"] is False
        slot = _fossil_slot(payload)
        assert slot is not None
        assert slot["is_processing"] is True
        assert slot["phase"] == "decode"
        assert slot["lease_state"] == "generating"
        assert slot["owner_session_id"] == _LIVE_SESSION
        assert slot["abandoned"] is False
        assert slot["abandonment_reason"] is None
        assert slot["abandoned_scope"] is None
        assert payload["local_abandoned_slots"] == 0
        # Fresh detail is authoritative: live decode work is saturation.
        assert payload["capacity_hint"] == "saturated"

    @pytest.mark.asyncio
    async def test_live_owned_slot_is_not_annotated_from_an_endpoint_wide_entry(
        self, isolated_abandonment_registry
    ):
        """AC5 truthfulness control on the *stale* path.

        The endpoint-wide entry is present, but the slot is owned by an
        **active** dispatch lease, so it is live work: the guard that the fix
        relaxes must not be dropped wholesale. This holds before and after the
        fix.
        """
        from proxy.router_helpers import _record_abandoned_slot

        _record_abandoned_slot(
            None,
            endpoint=_LOCAL_ENDPOINT,
            session_id=_RELEASED_SESSION,
            reason="prefill_deadline",
        )

        payload, _ = await call_local_status(
            **_stale_poll_kwargs(
                slot_owners=_slot_owners(_LIVE_SESSION),
                dispatch_records=_live_dispatch_records(),
            )
        )

        assert payload["slots_detail_stale"] is True
        slot = _fossil_slot(payload)
        assert slot is not None, "live work is never dropped from the payload"
        assert slot["owner_session_id"] == _LIVE_SESSION
        assert slot["phase"] == "decode"
        assert slot["abandoned"] is False
        assert slot["abandonment_reason"] is None
        assert payload["local_abandoned_slots"] == 0
        # Live in-flight work keeps a busy verdict (rule 3/4 of the stale
        # reconciliation), never the "no evidence" unknown.
        assert payload["capacity_hint"] != "unknown"
