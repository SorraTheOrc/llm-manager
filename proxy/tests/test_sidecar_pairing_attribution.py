"""An unpaired snapshot must always be attributable (LP-0MXIXXGIU001MEBY).

27 % of slot snapshots on disk carried no ratio sidecar while only two
``slot_sidecar_write_skipped`` events were logged, so the unpaired population had
**no attributable cause**: a swallowed exception, a ``False`` return and a path
that never pairs at all were indistinguishable.

These tests pin the two ways a pairing can fail silently, so each one names
itself in the log from now on.
"""

from __future__ import annotations

import logging

import pytest

from proxy import session as session_mod
from proxy import slot_cache_ratio

SESSION = "audit-MS-0MXIXXGIU-child_abc123"


LOGGER = "llama-proxy.session"


@pytest.fixture()
def captured(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    return caplog


def test_write_returning_false_is_logged(captured, monkeypatch, tmp_path):
    """A trustworthy count that still fails to write must name the cause."""
    monkeypatch.setattr(
        session_mod,
        "_eviction_sidecar_source",
        lambda *a, **k: (1234, ["fp1", "fp2"]),
        raising=False,
    )
    monkeypatch.setattr(
        slot_cache_ratio, "write_slot_ratio_sidecar", lambda *a, **k: False
    )

    session_mod._write_eviction_sidecar(
        SESSION, "Qwen", str(tmp_path / "slot.bin"), 0, {}
    )

    text = captured.text
    assert "slot_sidecar_write_failed" in text
    assert "reason=write_returned_false" in text
    assert "source=eviction" in text
    assert "pairing=no_sidecar" in text


def test_exception_is_logged_at_info(captured, monkeypatch, tmp_path):
    """A swallowed exception must not be DEBUG-only.

    The old code logged this at DEBUG with ``exc_info=True``, which is
    invisible at the shipped log level — the failure mode this item exists for.
    """
    monkeypatch.setattr(
        session_mod,
        "_eviction_sidecar_source",
        lambda *a, **k: (1234, ["fp1"]),
        raising=False,
    )

    def _boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(slot_cache_ratio, "write_slot_ratio_sidecar", _boom)

    session_mod._write_eviction_sidecar(
        SESSION, "Qwen", str(tmp_path / "slot.bin"), 1, {}
    )

    text = captured.text
    assert "slot_sidecar_write_failed" in text
    assert "reason=exception" in text
    assert "error=OSError" in text


def test_a_successful_write_logs_no_failure(captured, monkeypatch, tmp_path):
    """The negative control: a healthy pairing writes the sidecar and says so.

    AC4: the test must assert the sidecar write actually happened with the
    trustworthy token count, not only that no failure line was logged.
    """
    calls = []

    def _write(*a, **k):
        calls.append((a, k))
        return True

    monkeypatch.setattr(
        session_mod,
        "_eviction_sidecar_source",
        lambda *a, **k: (1234, ["fp1"]),
        raising=False,
    )
    monkeypatch.setattr(slot_cache_ratio, "write_slot_ratio_sidecar", _write)

    session_mod._write_eviction_sidecar(
        SESSION, "Qwen", str(tmp_path / "slot.bin"), 0, {}
    )

    assert len(calls) == 1
    _args, kwargs = calls[0]
    assert kwargs.get("cached_tokens") == 1234
    assert "slot_sidecar_write_failed" not in captured.text
    # AC1: the eviction path now logs its success line so the equation
    # saves = skips + writes closes per save.
    assert "slot_sidecar_written" in captured.text
    assert "source=eviction" in captured.text


@pytest.mark.asyncio
async def test_a_cancelled_slot_save_is_logged_not_silent(caplog, monkeypatch):
    """AC1: a CancelledError during the save HTTP call is logged, never silent.

    CancelledError is a BaseException, so ``except Exception`` never saw it; the
    cancelled path left an unpaired snapshot with no log line at all.
    """
    import asyncio

    from proxy import session as session_mod_local

    caplog.set_level(logging.INFO, logger="llama-proxy.session")
    mock_srv = type(
        "S",
        (),
        {
            "logger": logging.getLogger("llama-proxy.session"),
            "_http_client": None,
        },
    )()

    class _Client:
        async def post(self, *a, **k):
            raise asyncio.CancelledError()

        async def aclose(self):
            pass

    mock_srv._http_client = _Client()

    monkeypatch.setattr(session_mod_local, "_srv", lambda: mock_srv)
    with pytest.raises(asyncio.CancelledError):
        await session_mod_local._call_slot_endpoint(
            1234, 0, "save", "/tmp/slot.bin", timeout=1.0, source="router",
            session_id=SESSION,
        )

    assert "slot_save cancelled" in caplog.text
    assert "source=router" in caplog.text


def test_no_trustworthy_count_keeps_its_existing_skip_line(captured, monkeypatch, tmp_path):
    """The already-logged skip path is unchanged (no regression, no duplicate)."""
    monkeypatch.setattr(
        session_mod,
        "_eviction_sidecar_source",
        lambda *a, **k: None,
        raising=False,
    )

    session_mod._write_eviction_sidecar(
        SESSION, "Qwen", str(tmp_path / "slot.bin"), 0, {}
    )

    text = captured.text
    assert "slot_sidecar_write_skipped" in text
    assert "reason=no_trustworthy_count" in text
    assert "slot_sidecar_write_failed" not in text
