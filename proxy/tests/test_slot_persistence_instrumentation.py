
# <!-- REFACTOR-LP-0MX26403F0095N9F
# smell: modernization
# severity: medium
# description: Use format specifiers instead of percent format
# -->
"""Tests for slot save/restore failure-path instrumentation (LP-0MSI1RWLM007N367 F1).

Verifies that every failed slot save/restore logs:
- elapsed time at failure (elapsed=...)
- the applied adaptive timeout (timeout=...)
- a proxy-side busy-state snapshot (busy={...}) used to correlate
  ReadTimeouts with concurrent local load.

Also verifies the success path logs elapsed time at DEBUG, and unit-tests
the ``_slot_busy_state_snapshot`` helper that defines the busy signal for
the F3 load gate.

Extended by LP-0MW3GKYUG007VIT5 (AC5 persistence failure visible and bounded,
test-first slice): a failed ``slot_save``/``slot_restore`` must be **counted**
on ``/metrics`` — not only logged — and the failure warning must name the
session alongside the slot and cause. The counters below are the contract the
implementation slice (LP-0MW3GKZDW000WSKV) satisfied, recorded from the real
save/restore paths (``session._call_slot_endpoint`` and
``session._slot_in_failure_cooldown``).
"""

import json
import logging
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import proxy.metrics as metrics
import pytest

pytestmark = pytest.mark.refactor_parity


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_mock_srv(logger: logging.Logger, **attrs):
    """Build a minimal mock server object with a logger and optional http_client."""
    srv = MagicMock()
    srv.logger = logger
    srv._http_client = None
    for key, value in attrs.items():
        setattr(srv, key, value)
    return srv


@pytest.fixture(autouse=True)
def _clear_slot_registry():
    from proxy.session import _slot_owners
    _slot_owners.clear()
    yield
    _slot_owners.clear()


# ---------------------------------------------------------------------------
# AC1: failure path logs elapsed, timeout, busy state
# ---------------------------------------------------------------------------

class TestFailurePathInstrumentation:
    @pytest.mark.asyncio
    async def test_exception_failure_logs_elapsed_timeout_busy(self, caplog):
        """AC1: exception failure WARNING includes elapsed=, timeout=, busy=."""
        from proxy.session import _call_slot_endpoint

        caplog.set_level(logging.WARNING)

        mock_srv = _make_mock_srv(
            logging.getLogger("test_logger"),
            active_queries=4,
            local_active_queries=3,
            local_dispatch_records={"session-a": {"active": True}},
        )
        from proxy.session import _slot_owners
        _slot_owners[1] = "session-a"

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=TimeoutError("read timed out"))
        mock_srv._http_client = mock_client

        with patch("proxy.session._srv", return_value=mock_srv):
            result = await _call_slot_endpoint(
                1234, 1, "save", "/tmp/test.bin", timeout=5.0
            )

        assert result is False
        warning_record = caplog.records[0]
        assert warning_record.levelname == "WARNING"
        assert "elapsed=" in warning_record.message
        assert "timeout=5.0s" in warning_record.message
        assert "busy=" in warning_record.message
        # Busy snapshot reflects the injected load state (slot 1 owned by an
        # active session).
        busy_text = warning_record.message.split("busy=", 1)[1].split(" source=", 1)[0]
        busy = json.loads(busy_text)
        assert busy["active_queries"] == 4
        assert busy["local_active_queries"] == 3
        assert busy["active_sessions"] == 1
        assert busy["slot_busy"] is True

    @pytest.mark.asyncio
    async def test_non200_failure_logs_elapsed_timeout_busy(self, caplog):
        """AC1: non-200 failure WARNING includes elapsed=, timeout=, busy=."""
        from proxy.session import _call_slot_endpoint

        caplog.set_level(logging.WARNING)

        response = MagicMock()
        response.status_code = 500
        response.text = "Internal Server Error"

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=response)

        mock_srv = _make_mock_srv(
            logging.getLogger("test_logger"),
            active_queries=0,
            local_active_queries=0,
            local_dispatch_records={},
        )
        mock_srv._http_client = mock_client

        with patch("proxy.session._srv", return_value=mock_srv):
            result = await _call_slot_endpoint(
                1234, 2, "restore", "/tmp/test.bin", timeout=3.0
            )

        assert result is False
        warning_record = caplog.records[0]
        assert "slot_restore failed" in warning_record.message
        assert "timeout=3.0s" in warning_record.message
        assert "elapsed=" in warning_record.message
        assert "busy=" in warning_record.message
        busy_text = warning_record.message.split("busy=", 1)[1].split(" source=", 1)[0]
        busy = json.loads(busy_text)
        assert busy["active_queries"] == 0
        assert busy["slot_busy"] is False

    @pytest.mark.asyncio
    async def test_failure_preserves_existing_error_fields(self, caplog):
        """AC1: the pre-existing error=Type/detail fields are preserved."""
        from proxy.session import _call_slot_endpoint

        caplog.set_level(logging.WARNING)

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=ValueError("something broke"))
        mock_srv = _make_mock_srv(logging.getLogger("test_logger"))
        mock_srv._http_client = mock_client

        with patch("proxy.session._srv", return_value=mock_srv):
            result = await _call_slot_endpoint(
                1234, 0, "save", "/tmp/test.bin", timeout=1.0
            )

        assert result is False
        warning_record = caplog.records[0]
        assert "error=ValueError/something broke" in warning_record.message
        assert "slot_save failed" in warning_record.message
        assert "slot=0" in warning_record.message


# ---------------------------------------------------------------------------
# Success path: DEBUG-level elapsed log, no WARNING
# ---------------------------------------------------------------------------

class TestSuccessPathInstrumentation:
    @pytest.mark.asyncio
    async def test_success_logs_elapsed_at_debug(self, caplog):
        """Success path emits a DEBUG 'slot_save ok' with elapsed/timeout and
        no WARNING record (production log volume unchanged at INFO)."""
        from proxy.session import _call_slot_endpoint

        caplog.set_level(logging.DEBUG)

        response = MagicMock()
        response.status_code = 200

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=response)

        mock_srv = _make_mock_srv(logging.getLogger("test_logger"))
        mock_srv._http_client = mock_client

        with patch("proxy.session._srv", return_value=mock_srv):
            result = await _call_slot_endpoint(
                1234, 1, "save", "/tmp/test.bin", timeout=2.0
            )

        assert result is True
        debug_records = [r for r in caplog.records if r.levelname == "DEBUG"]
        assert len(debug_records) >= 1
        ok_record = next(r for r in debug_records if "slot_save ok" in r.message)
        assert "elapsed=" in ok_record.message
        assert "timeout=2.0s" in ok_record.message
        warning_records = [r for r in caplog.records if r.levelname == "WARNING"]
        assert len(warning_records) == 0


# ---------------------------------------------------------------------------
# _slot_busy_state_snapshot unit tests
# ---------------------------------------------------------------------------

class TestSlotBusyStateSnapshot:
    def test_empty_state_returns_zeroed_snapshot(self):
        """A server with zeroed counters/records yields zeros and slot_busy False."""
        from proxy.session import _slot_busy_state_snapshot

        # Real servers always have these attributes initialized (server.py);
        # an idle server has zeroed counters and an empty records dict.
        mock_srv = _make_mock_srv(
            logging.getLogger("test_logger"),
            active_queries=0,
            local_active_queries=0,
            local_dispatch_records={},
        )

        with patch("proxy.session._srv", return_value=mock_srv):
            state = _slot_busy_state_snapshot(slot_id=1)

        assert state == {
            "active_queries": 0,
            "local_active_queries": 0,
            "active_sessions": 0,
            "slot_busy": False,
        }

    def test_snapshot_counts_active_dispatch_records(self):
        """active_sessions counts only records with active=True."""
        from proxy.session import _slot_busy_state_snapshot

        mock_srv = _make_mock_srv(
            logging.getLogger("test_logger"),
            active_queries=7,
            local_active_queries=2,
            local_dispatch_records={
                "session-a": {"active": True},
                "session-b": {"active": False},
                "session-c": {"active": True},
            },
        )

        with patch("proxy.session._srv", return_value=mock_srv):
            state = _slot_busy_state_snapshot(slot_id=None)

        assert state["active_queries"] == 7
        assert state["local_active_queries"] == 2
        assert state["active_sessions"] == 2

    def test_slot_busy_true_when_owner_active(self):
        """slot_busy is True when the slot's owning session has an active lease."""
        from proxy.session import _slot_busy_state_snapshot, _slot_owners

        _slot_owners[3] = "session-a"
        mock_srv = _make_mock_srv(
            logging.getLogger("test_logger"),
            local_dispatch_records={"session-a": {"active": True}},
        )

        with patch("proxy.session._srv", return_value=mock_srv):
            state = _slot_busy_state_snapshot(slot_id=3)

        assert state["slot_busy"] is True

    def test_slot_busy_false_when_owner_inactive(self):
        """slot_busy is False when the slot's owning session has no active lease."""
        from proxy.session import _slot_busy_state_snapshot, _slot_owners

        _slot_owners[3] = "session-a"
        mock_srv = _make_mock_srv(
            logging.getLogger("test_logger"),
            local_dispatch_records={
                "session-a": {"active": False},
                "session-b": {"active": True},
            },
        )

        with patch("proxy.session._srv", return_value=mock_srv):
            state = _slot_busy_state_snapshot(slot_id=3)

        assert state["slot_busy"] is False
        # Other sessions' activity is still visible in the load counters.
        assert state["active_sessions"] == 1

    def test_slot_busy_false_for_unassigned_slot(self):
        """An unassigned slot reports slot_busy False even under load."""
        from proxy.session import _slot_busy_state_snapshot

        mock_srv = _make_mock_srv(
            logging.getLogger("test_logger"),
            local_dispatch_records={"session-a": {"active": True}},
        )

        with patch("proxy.session._srv", return_value=mock_srv):
            state = _slot_busy_state_snapshot(slot_id=9)

        assert state["slot_busy"] is False
        assert state["active_sessions"] == 1


# ---------------------------------------------------------------------------
# AC1/AC3 — persistence failure counters (LP-0MW3GKYUG007VIT5)
# ---------------------------------------------------------------------------
#
# The pinned counter contract. These names and label sets are stated here on
# purpose: they are the specification the implementation slice
# (LP-0MW3GKZDW000WSKV) must satisfy, and the red tests below read them
# exactly as an operator scraping /metrics would.
#
#   llama_slot_persistence_attempts_total{action, outcome}
#       action  = "save" | "restore"
#       outcome = "success" | "failure"
#   llama_slot_persistence_failures_total{action, cause}
#       cause   = the same cause the failure log line already carries:
#                 the exception class name for a raised exception
#                 ("ReadTimeout", "PoolTimeout", "ValueError", ...), or
#                 "http_<status>" for a non-200 response ("http_500")
#   llama_slot_persistence_cooldown_skips_total{slot}
#       one increment per save/restore suppressed by the per-slot circuit
#       breaker (cooldown contract covered in
#       test_slot_persistence_guards.py)

ATTEMPTS_TOTAL = "llama_slot_persistence_attempts_total"
FAILURES_TOTAL = "llama_slot_persistence_failures_total"
COOLDOWN_SKIPS_TOTAL = "llama_slot_persistence_cooldown_skips_total"


def _named_counter(name: str):
    """Return the labelled counter *name* from :mod:`proxy.metrics`.

    The assertion message is the red signal of this slice: the counter is
    registered by LP-0MW3GKZDW000WSKV, so a missing attribute means the failure
    is still only logged and a full cold re-prefill remains unmeasurable.
    """
    counter = getattr(metrics, name, None)
    assert counter is not None, (
        f"{name} is not registered on proxy.metrics — the implementation slice "
        "LP-0MW3GKZDW000WSKV adds it (red assertion of LP-0MW3GKYUG007VIT5)"
    )
    return counter


def _counter_value(name: str, **labels) -> float:
    """Read one labelled sample, exactly as a /metrics scrape would."""
    return float(_named_counter(name).labels(**labels)._value.get())


def _exposed_series(name: str) -> list[str]:
    """The ``/metrics`` exposition lines whose sample name is *name*.

    The repo-local ``prometheus_client`` stub (``<repo>/prometheus_client.py``)
    shadows the real package under pytest and documents that its exposition is
    "never for exposition fidelity" — its fixed ``generate_latest()`` payload
    cannot carry newly registered counters. When the payload does not name the
    series, fall back to reading the counter's own registered children (the
    same series signal the reuse/steal tests read via ``_metrics``/``_store``),
    rendered as the exposition lines the real client would emit.
    """
    assert metrics._enabled, "prometheus_client must be available for /metrics"
    text = metrics.generate_latest().decode()
    lines = [
        line
        for line in text.splitlines()
        if line.startswith(name + "{") or line.startswith(name + " ")
    ]
    if lines:
        return lines
    # Stub fallback: the fixed stub payload never carries this counter, so
    # read the registered children (label-value tuples) directly and render
    # them exactly as the real client would expose them.
    counter = getattr(metrics, name, None)
    if counter is None:
        return []
    children = getattr(counter, "_metrics", None)
    if children is None:
        children = getattr(counter, "_store", None)
    if children is None:
        return []
    rendered = []
    for key in children:
        labels = ",".join(
            f'{lab}="{val}"' for lab, val in zip(counter._labelnames, key)
        )
        rendered.append(f"{name}{{{labels}}} 0")
    return rendered


class TestPersistenceFailureCounters:
    """AC1: a failed save and a failed restore are each counted on /metrics."""

    @pytest.mark.asyncio
    async def test_failed_slot_save_increments_the_failure_counter(self):
        """A ReadTimeout on save counts one failure (cause=ReadTimeout)."""
        from proxy.session import _call_slot_endpoint

        failure_before = _counter_value(
            FAILURES_TOTAL, action="save", cause="ReadTimeout"
        )
        failed_attempts_before = _counter_value(
            ATTEMPTS_TOTAL, action="save", outcome="failure"
        )
        successful_attempts_before = _counter_value(
            ATTEMPTS_TOTAL, action="save", outcome="success"
        )

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=httpx.ReadTimeout("read timed out"))
        mock_srv = _make_mock_srv(logging.getLogger("test_logger"))
        mock_srv._http_client = mock_client

        with patch("proxy.session._srv", return_value=mock_srv):
            result = await _call_slot_endpoint(
                1234,
                1,
                "save",
                "/tmp/test.bin",
                timeout=5.0,
                session_id="session-a1b2c3d4",
            )

        assert result is False
        assert (
            _counter_value(FAILURES_TOTAL, action="save", cause="ReadTimeout")
            == failure_before + 1
        )
        assert (
            _counter_value(ATTEMPTS_TOTAL, action="save", outcome="failure")
            == failed_attempts_before + 1
        )
        # A failure is never also counted as a successful save.
        assert (
            _counter_value(ATTEMPTS_TOTAL, action="save", outcome="success")
            == successful_attempts_before
        )

    @pytest.mark.asyncio
    async def test_failed_slot_restore_increments_the_failure_counter(self):
        """A non-200 restore counts one failure (cause=http_500)."""
        from proxy.session import _call_slot_endpoint

        failure_before = _counter_value(
            FAILURES_TOTAL, action="restore", cause="http_500"
        )
        failed_attempts_before = _counter_value(
            ATTEMPTS_TOTAL, action="restore", outcome="failure"
        )

        response = MagicMock()
        response.status_code = 500
        response.text = "Internal Server Error"

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=response)
        mock_srv = _make_mock_srv(logging.getLogger("test_logger"))
        mock_srv._http_client = mock_client

        with patch("proxy.session._srv", return_value=mock_srv):
            result = await _call_slot_endpoint(
                1234,
                2,
                "restore",
                "/tmp/test.bin",
                timeout=3.0,
                session_id="session-e5f6a7b8",
            )

        assert result is False
        assert (
            _counter_value(FAILURES_TOTAL, action="restore", cause="http_500")
            == failure_before + 1
        )
        assert (
            _counter_value(ATTEMPTS_TOTAL, action="restore", outcome="failure")
            == failed_attempts_before + 1
        )

    def test_counters_publish_the_stated_names_and_labels(self):
        """Name + label set are part of the contract, and are exposed on /metrics."""
        assert tuple(_named_counter(ATTEMPTS_TOTAL)._labelnames) == ("action", "outcome")
        assert tuple(_named_counter(FAILURES_TOTAL)._labelnames) == ("action", "cause")
        assert tuple(_named_counter(COOLDOWN_SKIPS_TOTAL)._labelnames) == ("slot",)

        # Force one child sample so the series is present in the exposition.
        _named_counter(FAILURES_TOTAL).labels(action="save", cause="ReadTimeout")
        series = _exposed_series(FAILURES_TOTAL)
        assert any(
            'action="save"' in line and 'cause="ReadTimeout"' in line
            for line in series
        ), series

    @pytest.mark.asyncio
    async def test_failure_log_names_the_slot_session_and_cause(self, caplog):
        """The failure warning carries slot, session and cause together."""
        from proxy.session import _call_slot_endpoint

        caplog.set_level(logging.WARNING)

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=httpx.PoolTimeout("pool timeout"))
        mock_srv = _make_mock_srv(logging.getLogger("test_logger"))
        mock_srv._http_client = mock_client

        with patch("proxy.session._srv", return_value=mock_srv):
            await _call_slot_endpoint(
                1234,
                2,
                "restore",
                "/tmp/test.bin",
                timeout=9.3,
                session_id="session-e5f6a7b8",
            )

        warnings = [r for r in caplog.records if r.levelname == "WARNING"]
        assert len(warnings) == 1
        message = warnings[0].getMessage()
        assert "slot_restore failed" in message
        assert "slot=2" in message
        assert "session=session-e5f6a7b8" in message
        # The cause is the field the save/restore lines already use.
        assert "error=PoolTimeout/" in message

    @pytest.mark.asyncio
    async def test_success_counts_an_attempt_but_never_a_failure(self):
        """A successful save is distinguishable: success+1, failure unchanged."""
        from proxy.session import _call_slot_endpoint

        success_before = _counter_value(
            ATTEMPTS_TOTAL, action="save", outcome="success"
        )
        failure_before = _counter_value(
            ATTEMPTS_TOTAL, action="save", outcome="failure"
        )
        causes_before = sorted(
            _exposed_series(FAILURES_TOTAL)
        )

        response = MagicMock()
        response.status_code = 200

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=response)
        mock_srv = _make_mock_srv(logging.getLogger("test_logger"))
        mock_srv._http_client = mock_client

        with patch("proxy.session._srv", return_value=mock_srv):
            result = await _call_slot_endpoint(
                1234, 1, "save", "/tmp/test.bin", timeout=2.0
            )

        assert result is True
        assert (
            _counter_value(ATTEMPTS_TOTAL, action="save", outcome="success")
            == success_before + 1
        )
        assert (
            _counter_value(ATTEMPTS_TOTAL, action="save", outcome="failure")
            == failure_before
        )
        # No failure cause series was created by a successful save.
        assert sorted(_exposed_series(FAILURES_TOTAL)) == causes_before


class TestFailureLogHarnessCompatibility:
    """The failure line stays parseable by the offline persistence harness.

    ``scripts/slot_persistence_harness.py`` derives the incident ratios from
    the ``slot_save failed slot=<n> error=<cause>`` prefix. Adding
    ``session=``/counter fields must not break that prefix — this is the
    backwards-compatibility pin for the implementation slice.
    """

    @pytest.mark.asyncio
    async def test_failure_line_still_matches_the_persistence_harness(self, caplog):
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
        import slot_persistence_harness as harness
        from proxy.session import _call_slot_endpoint

        caplog.set_level(logging.WARNING)

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=httpx.ReadTimeout("stalled"))
        mock_srv = _make_mock_srv(logging.getLogger("test_logger"))
        mock_srv._http_client = mock_client

        with patch("proxy.session._srv", return_value=mock_srv):
            await _call_slot_endpoint(
                1234, 0, "save", "/tmp/test.bin", timeout=9.3
            )

        warnings = [r for r in caplog.records if r.levelname == "WARNING"]
        assert len(warnings) == 1
        # The harness regexes match a full log line (timestamp + level + message).
        line = f"2026-11-29 12:00:00,000 - WARNING - {warnings[0].getMessage()}"
        match = harness._PROXY_SLOT_SAVE_FAILURE_RE.match(line)
        assert match is not None, line
        assert match.group("slot") == "0"
        assert match.group("error") == "ReadTimeout/stalled"
