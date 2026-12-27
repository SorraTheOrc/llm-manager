"""A recorded prefix is evidence about the past; charge only what it can deliver.

LP-0MXNCZJF3004O8VE. `recorded_prefix` proved the session *recorded* a prefix that
still matches the incoming conversation's head, and the guard priced it as though
the snapshot were certainly restorable. Measured 2026-12-14: 6 of 18
`measured_cache_abort` events followed such a credit, with deficits 0.40-0.86.

Two bounds make the credit about the present:

1. **message coverage** — a snapshot holding 9 of 66 messages serves at most
   9/66 of the prompt (the same bound the sidecar credit uses);
2. **restorability** — no snapshot file, or one past its TTL, earns nothing.
   Fail *open* when the slot path is unconfigured (the bound is never invented
   from absent data); fail *closed* only on a determined absence.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "proxy"))

from proxy import provider  # noqa: E402

MODEL = "Qwen"
SESSION = "recorded-prefix-test"


def _messages(n: int) -> list[dict]:
    return [{"role": "user", "content": f"m{i}"} for i in range(n)]


def _record(stored: int, tokens: int, session: str = SESSION) -> None:
    provider.record_prompt_prefix(MODEL, session, tokens, _messages(stored))


def _snapshot(tmp_path: Path, session: str = SESSION, age_s: float = 0.0) -> Path:
    from proxy.session import _slot_filename_for_session

    path = Path(_slot_filename_for_session(session, tmp_path))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * 16)
    if age_s:
        old = time.time() - age_s
        os.utime(path, (old, old))
    return path


@pytest.fixture(autouse=True)
def _clean():
    provider._last_prompt_prefix.clear()
    yield
    provider._last_prompt_prefix.clear()


# ---------------------------------------------------------------------------
# Coverage
# ---------------------------------------------------------------------------


def test_a_partial_snapshot_is_capped_at_its_coverage():
    """9 recorded messages cannot credit a 66-message prompt in full."""
    _record(stored=9, tokens=60_000)

    credit = provider._recorded_prompt_prefix_facts(
        MODEL, SESSION, _messages(66), 66_000
    )

    assert credit is not None
    assert credit == pytest.approx(round(9 / 66 * 66_000), abs=1)


def test_a_fully_covering_record_keeps_its_token_count():
    _record(stored=20, tokens=30_000)

    credit = provider._recorded_prompt_prefix_facts(
        MODEL, SESSION, _messages(20), 30_000
    )

    assert credit == 30_000


def test_the_cap_never_raises_the_credit():
    """min() is symmetric: a small record is not lifted to its coverage."""
    _record(stored=20, tokens=1_000)

    credit = provider._recorded_prompt_prefix_facts(
        MODEL, SESSION, _messages(20), 30_000
    )

    assert credit == 1_000


# ---------------------------------------------------------------------------
# Restorability
# ---------------------------------------------------------------------------


def test_no_snapshot_means_no_credit(tmp_path):
    """A record whose file is gone restores nothing, so it credits nothing."""
    _record(stored=20, tokens=30_000)
    config = {"session_slot_save_path": str(tmp_path)}

    assert (
        provider._recorded_prompt_prefix_facts(
            MODEL, SESSION, _messages(20), 30_000, server_config=config
        )
        is None
    )


def test_an_expired_snapshot_means_no_credit(tmp_path):
    _record(stored=20, tokens=30_000)
    _snapshot(tmp_path, age_s=10_000)
    config = {"session_slot_save_path": str(tmp_path), "session_slot_ratio_ttl_seconds": 60}

    assert (
        provider._recorded_prompt_prefix_facts(
            MODEL, SESSION, _messages(20), 30_000, server_config=config
        )
        is None
    )


def test_a_fresh_snapshot_keeps_the_credit(tmp_path):
    _record(stored=20, tokens=30_000)
    _snapshot(tmp_path)
    config = {"session_slot_save_path": str(tmp_path), "session_slot_ratio_ttl_seconds": 86_400}

    credit = provider._recorded_prompt_prefix_facts(
        MODEL, SESSION, _messages(20), 30_000, server_config=config
    )

    assert credit == 30_000


def test_an_unconfigured_slot_path_fails_open():
    """No path configured is not evidence of absence — keep today's behaviour."""
    _record(stored=20, tokens=30_000)

    credit = provider._recorded_prompt_prefix_facts(
        MODEL, SESSION, _messages(20), 30_000, server_config={}
    )

    assert credit == 30_000


# ---------------------------------------------------------------------------
# The existing guards still hold
# ---------------------------------------------------------------------------


def test_a_changed_head_earns_nothing():
    _record(stored=20, tokens=30_000)
    changed = [{"role": "system", "content": "different"}] + _messages(20)

    assert provider._recorded_prompt_prefix_facts(MODEL, SESSION, changed, 30_000) is None


def test_no_record_earns_nothing():
    assert (
        provider._recorded_prompt_prefix_facts(MODEL, SESSION, _messages(5), 5_000)
        is None
    )
