"""A restored slot may not promise more reuse than its snapshot can serve.

LP-0MXN6C33G006WO59. Measured 2026-12-14: the sidecar predicted a reuse ratio p50
of **0.76** against a message coverage p50 of **0.62**, with **739 of 1 199 seeds
(62 %)** promising more than their stored messages could possibly deliver. A
snapshot holding 9 of 66 messages cannot serve 90 % of the prompt, whatever its
token count says — the KV it restores stops where the stored conversation stops.

The cap is applied where the ratio is **produced**, so every consumer inherits it.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "proxy"))

from proxy.slot_cache_ratio import (  # noqa: E402
    message_coverage_cap,
    ratio_from_sidecar,
)


def _meta(stored: int, cached_tokens: int = 60_000) -> dict:
    return {
        "cached_tokens": cached_tokens,
        "stored_messages": stored,
        "messages": [f"m{i}" for i in range(stored)],
    }


# ---------------------------------------------------------------------------
# The bound itself
# ---------------------------------------------------------------------------


def test_a_partial_snapshot_cannot_promise_full_reuse():
    """9 of 66 messages is 13.6 % coverage, not the 60 % the token count implies."""
    ratio = ratio_from_sidecar(_meta(9), 100_000, margin=1.0, incoming_messages=66)

    assert ratio == pytest.approx(9 / 66, abs=1e-4)
    assert ratio < 0.14


def test_a_fully_covered_snapshot_is_unchanged():
    """The cap may only lower a ratio: full coverage leaves the measurement alone."""
    meta = _meta(40)
    uncapped = ratio_from_sidecar(meta, 100_000, margin=1.0)
    capped = ratio_from_sidecar(meta, 100_000, margin=1.0, incoming_messages=40)

    assert capped == pytest.approx(uncapped)
    assert capped == pytest.approx(0.6)


def test_the_cap_never_raises_a_low_ratio():
    """min() is symmetric: a poor measurement is not lifted to its coverage."""
    ratio = ratio_from_sidecar(_meta(60, cached_tokens=1_000), 100_000, margin=1.0,
                               incoming_messages=60)

    assert ratio == pytest.approx(0.01)


def test_an_unknown_coverage_leaves_the_ratio_alone():
    """No count on either side is not a cap — the caller's ratio stands."""
    meta = _meta(9)
    assert message_coverage_cap(meta, None) is None
    assert ratio_from_sidecar(meta, 100_000, margin=1.0, incoming_messages=None) == pytest.approx(0.6)


def test_the_coverage_cap_is_bounded_by_one():
    """More stored messages than incoming (a truncated history) cannot exceed 1.0."""
    assert message_coverage_cap(_meta(50), 10) == 1.0


@pytest.mark.parametrize("incoming", [0, -1, None])
def test_a_degenerate_incoming_count_is_not_a_cap(incoming):
    assert message_coverage_cap(_meta(9), incoming) is None


def test_the_stored_count_falls_back_to_the_fingerprint_list():
    """A sidecar written without ``stored_messages`` still carries its list."""
    meta = {"cached_tokens": 60_000, "messages": [f"m{i}" for i in range(9)]}

    assert message_coverage_cap(meta, 66) == pytest.approx(9 / 66)


def test_a_non_dict_meta_is_never_a_cap():
    assert message_coverage_cap(None, 66) is None
    assert ratio_from_sidecar(None, 100_000, incoming_messages=66) == 0.0


# ---------------------------------------------------------------------------
# End to end through the real seed path
# ---------------------------------------------------------------------------


def _seedable(tmp_path, *, stored: int, incoming: int, cached_tokens: int = 60_000):
    """Write a real sidecar for a partial snapshot and build the incoming body."""
    from proxy.session import _slot_filename_for_session
    from proxy.slot_cache_ratio import write_slot_ratio_sidecar

    slot = _slot_filename_for_session("sess-cap", tmp_path)
    Path(slot).parent.mkdir(parents=True, exist_ok=True)
    Path(slot).write_bytes(b"x" * 16)
    stored_messages = [{"role": "user", "content": f"stored {i}"} for i in range(stored)]
    write_slot_ratio_sidecar(
        slot,
        session_id="sess-cap",
        model="Qwen",
        cached_tokens=cached_tokens,
        prompt_tokens=cached_tokens,
        messages=stored_messages,
    )
    body = {
        "messages": stored_messages
        + [{"role": "user", "content": f"new {i}"} for i in range(incoming - stored)]
    }
    return slot, body


def test_the_seed_path_applies_the_cap_and_says_so(tmp_path, caplog):
    """AC1/AC2/AC4: the produced ratio is capped, and the correction is logged."""
    from proxy.slot_cache_ratio import seed_cached_ratio

    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    slot, body = _seedable(tmp_path, stored=9, incoming=66)
    cfg = {"session_slot_save_path": str(tmp_path), "session_slot_ratio_ttl_seconds": 86_400}

    result = seed_cached_ratio(cfg, body, "Qwen", "sess-cap", 100_000)

    assert result == "restored"
    text = caplog.text
    assert "slot_ratio_seed_capped" in text
    assert "stored_messages=9" in text and "incoming_messages=66" in text
    # The uncapped prediction is recorded beside the capped one: the measurement
    # says 0.60, the default safety margin takes it to 0.54, the coverage bound
    # takes it to 0.1364.
    assert "uncapped_ratio=0.5400" in text
    assert "cached_ratio=0.1364" in text


def test_a_fully_covered_seed_is_not_corrected(tmp_path, caplog):
    """No correction line when the snapshot covers the prompt."""
    from proxy.slot_cache_ratio import seed_cached_ratio

    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    slot, body = _seedable(tmp_path, stored=12, incoming=12)
    cfg = {"session_slot_save_path": str(tmp_path), "session_slot_ratio_ttl_seconds": 86_400}

    assert seed_cached_ratio(cfg, body, "Qwen", "sess-cap", 100_000) == "restored"
    assert "slot_ratio_seed_capped" not in caplog.text
