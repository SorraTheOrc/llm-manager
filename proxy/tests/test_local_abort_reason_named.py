"""A stream death caused by the proxy must not blame llama-server.

LP-0MX5CN15F003KJUR AC2. Measured 2026-12-15: 18 of 18 local `ReadError`s followed
a proxy-side lease release within 0 ms, yet the client was told
"llama-server may be unhealthy".
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "proxy"))

from proxy import local_abort_reason as lar  # noqa: E402


@pytest.fixture(autouse=True)
def _clean():
    lar.clear_local_aborts()
    yield
    lar.clear_local_aborts()


def test_a_recorded_abort_is_returned():
    lar.note_local_abort("s1", "prefill_eta_exceeded", now=1_000.0)

    assert lar.last_local_abort("s1", now=1_000.5) == "prefill_eta_exceeded"


def test_an_old_abort_is_not_borrowed():
    """A late ReadError must not inherit an unrelated turn's abort."""
    lar.note_local_abort("s2", "tenancy_lease_expired", now=1_000.0)

    assert lar.last_local_abort("s2", now=1_000.0 + 60) is None


def test_another_sessions_abort_never_matches():
    lar.note_local_abort("other", "prefill_eta_exceeded", now=1_000.0)

    assert lar.last_local_abort("s3", now=1_000.1) is None


def test_nothing_recorded_is_none():
    assert lar.last_local_abort("s4") is None
    assert lar.last_local_abort(None) is None
    lar.note_local_abort(None, "x")
    lar.note_local_abort("s5", None)


def test_the_eviction_chokepoint_records_the_reason():
    """The reclaim path is the single writer — assert the wiring exists."""
    src = (REPO_ROOT / "proxy" / "proxy" / "router_helpers.py").read_text()
    assert "note_local_abort(" in src


def test_the_stream_error_message_uses_it():
    src = (REPO_ROOT / "proxy" / "proxy" / "router.py").read_text()
    assert "last_local_abort(" in src
    assert "proxy-side" in src, (
        "the stream error message must name the proxy-side cause when known"
    )


def test_a_dead_connection_before_the_first_byte_detours_not_errors():
    """LP-0MX5CN15F003KJUR AC2: a pre-first-byte ReadError must be re-raised.

    The peek's fail-open used to swallow it, so the stream loop hit the same dead
    socket and the client got `finish_reason=error` with no tokens. Re-raising
    hands it to the outer handler, which releases the dispatch and returns the
    retryable 503 the provider chain detours on.
    """
    src = (REPO_ROOT / "proxy" / "proxy" / "router.py").read_text()
    assert "_PEEK_CONNECTION_ERRORS = (" in src
    assert "except _PEEK_CONNECTION_ERRORS as _peek_conn_exc:" in src
    # and the re-raise must come before the catch-all fail-open
    conn_at = src.index("except _PEEK_CONNECTION_ERRORS as _peek_conn_exc:")
    failopen_at = src.index("_prefetch_error = None", conn_at)
    assert "raise" in src[conn_at:failopen_at]


def test_the_connection_error_tuple_is_connection_level_only():
    import httpx

    from proxy import router as r

    assert httpx.ReadError in r._PEEK_CONNECTION_ERRORS
    assert httpx.ConnectError in r._PEEK_CONNECTION_ERRORS
    # A programming error must still fail open, never become a client 503.
    assert ValueError not in r._PEEK_CONNECTION_ERRORS
    assert TimeoutError not in r._PEEK_CONNECTION_ERRORS


def test_a_captured_peek_connection_error_detours_when_nothing_is_buffered():
    """LP-0MXP2NSSP004ELU0: the peek captured the ReadError and replayed it.

    Measured 2026-12-15 18:51:54: `Stream started` then `ReadError` 1 ms later and
    `tokens=missing`. With no buffered chunk, the error must detour (503) now.
    """
    import httpx

    from proxy import router as r

    assert r._peek_failure_is_detour(httpx.ReadError("dead"), []) is True
    assert r._peek_failure_is_detour(httpx.ConnectError("dead"), []) is True
    assert r._peek_failure_is_detour(httpx.RemoteProtocolError("dead"), []) is True


def test_buffered_bytes_keep_the_stream_path():
    """If a chunk was already read it is replayed — never detour over it."""
    import httpx

    from proxy import router as r

    assert r._peek_failure_is_detour(httpx.ReadError("dead"), [b"data: x"]) is False


def test_non_connection_errors_never_become_a_detour():
    from proxy import router as r

    assert r._peek_failure_is_detour(ValueError("bug"), []) is False
    assert r._peek_failure_is_detour(TimeoutError(), []) is False
    assert r._peek_failure_is_detour(None, []) is False


def test_the_router_raises_the_captured_peek_error_when_it_should_detour():
    src = (REPO_ROOT / "proxy" / "proxy" / "router.py").read_text()
    assert "if _peek_failure_is_detour(" in src
