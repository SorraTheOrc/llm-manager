"""Measured prefill progress must reach the dispatch record's progress clock.

LP-0MWNRBUUX0015S4A. `_projected_prefill_completion_s` turns `last_progress` into
a projected completion time so the runaway-ETA cut only fires when the *measured*
rate says the prefill cannot finish; but nothing populated it on this build —
107 of 111 abandoned-slot records were `progress_observed=no` (2026-12-15), so the
blind `elapsed > 2 x ETA` bound still cut progressing dispatches.

The `prompt_progress` events carry `processed`; this feeds the maximum seen into
the record.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "proxy"))

from proxy.router_helpers import _dispatch_lease_key  # noqa: E402

from proxy import router  # noqa: E402


class _Lock:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False


def _srv(record: dict | None = None):
    key = _dispatch_lease_key(None, "sess-p")
    return SimpleNamespace(
        local_dispatch_records_lock=_Lock(),
        local_dispatch_records={key: record} if record is not None else {},
    )


def _run(coro):
    return asyncio.run(coro)


def test_progress_is_recorded_on_the_dispatch_record():
    srv = _srv({"last_progress": 0})

    _run(router._record_prefill_progress(srv, None, "sess-p", 12_000))

    key = _dispatch_lease_key(None, "sess-p")
    assert srv.local_dispatch_records[key]["last_progress"] == 12_000


def test_a_smaller_reading_never_moves_progress_backwards():
    srv = _srv({"last_progress": 12_000})

    _run(router._record_prefill_progress(srv, None, "sess-p", 3_000))

    key = _dispatch_lease_key(None, "sess-p")
    assert srv.local_dispatch_records[key]["last_progress"] == 12_000


def test_zero_or_missing_progress_is_not_recorded():
    srv = _srv({"last_progress": 0})

    _run(router._record_prefill_progress(srv, None, "sess-p", 0))
    _run(router._record_prefill_progress(srv, None, "sess-p", None))

    key = _dispatch_lease_key(None, "sess-p")
    assert srv.local_dispatch_records[key]["last_progress"] == 0


def test_it_never_raises_without_a_record_or_lock():
    _run(router._record_prefill_progress(SimpleNamespace(), None, "sess-p", 100))
    _run(router._record_prefill_progress(_srv(None), None, "sess-p", 100))


def test_the_projection_now_engages_for_a_measured_record():
    """With progress populated, the projection is computable (not None)."""
    from proxy import router_helpers as rh

    record = {
        "last_progress": 10_000,
        "estimated_tokens": 20_000,
        "started_at": 1_000.0,
        "last_progress_ts": 1_000.0,
    }
    assert rh._projected_prefill_completion_s(record, 1_010.0) is not None


def test_the_observer_feeds_it():
    src = (REPO_ROOT / "proxy" / "proxy" / "router.py").read_text()
    assert "_record_prefill_progress(" in src
    assert 'getattr(_progress, "processed", None)' in src
