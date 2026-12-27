"""Watchdog prefill-abort attribution seam (LP-0MXBBYHQJ004P07H).

The watchdog releases an accepted local dispatch and closes its pinned
upstream stream; llama-server then drops the connection and the next read in
the router's stream loop raises. The stream error handler must tell that death
apart from a llama-server fault: a prefill abort (``prefill_eta_exceeded`` /
``prefill_stalled`` / ``prefill_max_exceeded``) is a proxy policy decision.

The end-to-end rows live in
``test_local_dispatch_stream_finished_marking.py`` (pre-content detour +
post-content accurate error) and ``test_stream_error_fallback.py`` (the chain
serves the request remotely). These unit rows pin the attribution helper and
the distinct-reason recording they rely on.
"""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import proxy.router_helpers as helpers
import pytest

from proxy import local_abort_reason

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _reset_state():
    helpers._reset_abandoned_slots()
    local_abort_reason.clear_local_aborts()
    yield
    helpers._reset_abandoned_slots()
    local_abort_reason.clear_local_aborts()


def _srv_with_history(*entries) -> SimpleNamespace:
    srv = SimpleNamespace(logger=MagicMock())
    setattr(srv, helpers.LOCAL_DISPATCH_RELEASE_HISTORY_ATTR, list(entries))
    return srv


def _release(session: str, reason: str, *, age: float = 0.0, now: float | None = None):
    current = time.monotonic() if now is None else now
    return {
        "session": session,
        "turn": "unknown",
        "record": f"http://localhost:8080|{session}",
        "reason": reason,
        "released_at": current - age,
    }


@pytest.mark.parametrize(
    "reason",
    ["prefill_eta_exceeded", "prefill_stalled", "prefill_max_exceeded"],
)
def test_a_recent_watchdog_prefill_release_is_reported(reason):
    srv = _srv_with_history(_release("s1", reason))

    assert helpers._watchdog_prefill_abort_reason(srv, "s1") == reason


def test_a_non_watchdog_release_is_not_a_prefill_abort():
    srv = _srv_with_history(_release("s1", "tenancy_lease_expired"))

    assert helpers._watchdog_prefill_abort_reason(srv, "s1") is None


def test_a_decode_clock_watchdog_release_is_not_a_prefill_abort():
    """A served dispatch is on the decode clock: never re-routed as prefill."""
    srv = _srv_with_history(_release("s1", "decode_stalled"))

    assert helpers._watchdog_prefill_abort_reason(srv, "s1") is None


def test_another_sessions_watchdog_release_never_matches():
    srv = _srv_with_history(_release("other", "prefill_eta_exceeded"))

    assert helpers._watchdog_prefill_abort_reason(srv, "s1") is None


def test_the_newest_matching_release_wins():
    now = time.monotonic()
    srv = _srv_with_history(
        _release("s1", "prefill_eta_exceeded", age=0.2, now=now),
        _release("s1", "tenancy_lease_expired", age=0.05, now=now),
    )

    assert helpers._watchdog_prefill_abort_reason(srv, "s1", now=now) is None


def test_a_stale_release_is_not_borrowed():
    srv = _srv_with_history(_release("s1", "prefill_eta_exceeded", age=600.0))

    assert helpers._watchdog_prefill_abort_reason(srv, "s1") is None


def test_the_abandoned_slot_seam_covers_a_scrolled_out_history_entry():
    """If the bounded history no longer names the session, the slot proves it.

    The abandoned-slot entry proves a watchdog abandonment; the per-session
    abort registry written at the same chokepoint names the distinct verdict.
    """
    srv = _srv_with_history(_release("another", "tenancy_lease_expired"))
    helpers._record_abandoned_slot(
        7,
        session_id="s1",
        endpoint="http://localhost:8080",
        reason="no_progress_watchdog",
    )
    local_abort_reason.note_local_abort("s1", "prefill_eta_exceeded")

    assert (
        helpers._watchdog_prefill_abort_reason(
            srv, "s1", endpoint="http://localhost:8080", slot_id=7
        )
        == "prefill_eta_exceeded"
    )


def test_the_abandoned_slot_seam_requires_the_same_session():
    srv = _srv_with_history()
    helpers._record_abandoned_slot(
        7,
        session_id="other",
        endpoint="http://localhost:8080",
        reason="no_progress_watchdog",
    )
    local_abort_reason.note_local_abort("s1", "prefill_eta_exceeded")

    assert (
        helpers._watchdog_prefill_abort_reason(
            srv, "s1", endpoint="http://localhost:8080", slot_id=7
        )
        is None
    )


def test_missing_history_and_registry_returns_none():
    srv = SimpleNamespace(logger=MagicMock())

    assert helpers._watchdog_prefill_abort_reason(srv, "s1") is None
    assert helpers._watchdog_prefill_abort_reason(None, "s1") is None


def test_malformed_history_entries_never_raise():
    srv = SimpleNamespace(
        logger=MagicMock(),
        local_dispatch_release_history=[
            None,
            "garbage",
            {"session": "s1", "reason": "prefill_eta_exceeded", "released_at": "bad"},
        ],
    )

    assert helpers._watchdog_prefill_abort_reason(srv, "s1") is None


def test_the_watchdog_branch_records_the_distinct_abort_reason():
    """The post-content error message reads this registry (AC2)."""
    src = (REPO_ROOT / "proxy" / "proxy" / "router_helpers.py").read_text(
        encoding="utf-8"
    )
    assert "note_local_abort(session_key, _watchdog_reason)" in src, (
        "the watchdog release must record its distinct verdict for the "
        "stream-error message"
    )


def test_record_local_eviction_keeps_the_umbrella_grammar_but_names_the_abort():
    """``local_eviction reason=`` stays ``tenancy_lease_expired`` (AC4).

    Only the abort registry carries the distinct watchdog verdict.
    """
    srv = SimpleNamespace(
        logger=MagicMock(),
        config={"server": {}},
        local_dispatch_records={},
    )
    helpers._record_local_eviction(
        srv,
        "s1",
        endpoint="http://localhost:8080",
        reason="tenancy_lease_expired",
        abort_reason="prefill_eta_exceeded",
    )

    assert local_abort_reason.last_local_abort("s1") == "prefill_eta_exceeded"
    eviction_calls = [
        call
        for call in srv.logger.log.call_args_list
        if call.args and str(call.args[1]).startswith("local_eviction")
    ]
    assert eviction_calls, srv.logger.log.call_args_list
    reason_arg = eviction_calls[0].args[3]
    assert reason_arg == "tenancy_lease_expired", (
        "the eviction event grammar must keep the umbrella reason unchanged"
    )
