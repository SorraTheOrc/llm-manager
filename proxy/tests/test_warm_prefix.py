"""Cross-session warm-prefix index (LP-0MWRWBPFV00339XP).

llama-server's prompt cache is global; the proxy prices per session. This index
lets admission credit warmth another session measured — with the new failure mode
being **over-crediting**, so every guard below is part of the contract.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "proxy"))

from proxy import warm_prefix  # noqa: E402

MODEL = "Qwen"
CONVERSATION = [
    {"role": "system", "content": "You are a careful assistant."},
    {"role": "user", "content": "first question"},
]
EXTENDED = CONVERSATION + [{"role": "assistant", "content": "answer"}]


@pytest.fixture(autouse=True)
def _clean():
    warm_prefix.reset()
    yield
    warm_prefix.reset()


def test_a_measured_warmth_is_indexed_for_any_session():
    assert warm_prefix.record(MODEL, CONVERSATION, total=10_000, cache=9_500) is True
    assert warm_prefix.entry_count() == 1


def test_a_cold_measurement_is_not_indexed():
    """No reuse means no warmth to offer — indexing it would credit nothing."""
    assert warm_prefix.record(MODEL, CONVERSATION, total=10_000, cache=0) is False
    assert warm_prefix.entry_count() == 0


def test_a_matching_prefix_is_credited():
    warm_prefix.record(MODEL, CONVERSATION, total=10_000, cache=9_500)

    credit = warm_prefix.lookup(MODEL, CONVERSATION, 10_000, server_config={})

    # 0.95 measured reuse, discounted by the configured safety margin (default
    # 0.9): the credit can never exceed what the measurement observed.
    assert credit == pytest.approx(0.95 * 0.9, abs=1e-6)


def test_an_unrelated_prompt_gets_nothing():
    warm_prefix.record(MODEL, CONVERSATION, total=10_000, cache=9_500)
    other = [{"role": "system", "content": "A completely different system prompt."}]

    assert warm_prefix.lookup(MODEL, other, 10_000, server_config={}) is None


def test_a_different_model_gets_nothing():
    warm_prefix.record(MODEL, CONVERSATION, total=10_000, cache=9_500)

    assert warm_prefix.lookup("OtherModel", CONVERSATION, 10_000, server_config={}) is None


def test_a_stale_entry_is_not_used():
    warm_prefix.record(MODEL, CONVERSATION, total=10_000, cache=9_500, now=0.0)

    credit = warm_prefix.lookup(
        MODEL, CONVERSATION, 10_000, server_config={}, now=warm_prefix.MAX_AGE_S + 1
    )

    assert credit is None


def test_the_credit_never_exceeds_the_measurement():
    """The cap is the whole point: over-crediting is the new failure mode."""
    warm_prefix.record(MODEL, CONVERSATION, total=10_000, cache=10_000)

    credit = warm_prefix.lookup(MODEL, CONVERSATION, 10_000, server_config={})

    assert credit is not None and credit <= 1.0


def test_a_partially_covered_prompt_is_credited_proportionally():
    """A prefix that covers half the conversation cannot credit all of it."""
    warm_prefix.record(MODEL, CONVERSATION, total=10_000, cache=10_000)
    longer = CONVERSATION + [
        {"role": "user", "content": "second"},
        {"role": "assistant", "content": "second answer"},
    ]

    credit = warm_prefix.lookup(MODEL, longer, 20_000, server_config={})

    assert credit is not None and credit <= 0.5 + 1e-6


def test_the_index_is_bounded():
    for i in range(warm_prefix.MAX_ENTRIES + 25):
        warm_prefix.record(
            MODEL, [{"role": "user", "content": f"prompt {i}"}], total=1000, cache=900
        )

    assert warm_prefix.entry_count() <= warm_prefix.MAX_ENTRIES


def test_the_rollback_key_disables_the_read_path():
    warm_prefix.record(MODEL, CONVERSATION, total=10_000, cache=9_500)
    # ``enabled`` is what the call sites consult; 0 must switch it off.
    assert warm_prefix.enabled({"server": {"local_cross_session_warmth_enabled": 0}}) is False
    assert warm_prefix.enabled({"server": {"local_cross_session_warmth_enabled": 1}}) is True
    assert warm_prefix.enabled({}) is True


def test_a_malformed_rollback_value_keeps_the_target_behaviour():
    assert warm_prefix.enabled({"server": {"local_cross_session_warmth_enabled": "typo"}}) is True


def test_no_messages_means_no_credit():
    warm_prefix.record(MODEL, CONVERSATION, total=10_000, cache=9_500)

    assert warm_prefix.lookup(MODEL, None, 10_000, server_config={}) is None
    assert warm_prefix.lookup(MODEL, [], 10_000, server_config={}) is None


def test_an_unknown_estimate_means_no_credit():
    warm_prefix.record(MODEL, CONVERSATION, total=10_000, cache=9_500)

    assert warm_prefix.lookup(MODEL, CONVERSATION, 0, server_config={}) is None
