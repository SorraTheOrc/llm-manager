"""An abort must name the credit the guard priced, not the router's verdict.

LP-0MXNW7LT6006YC2Q. The chain validator's abort join read the session's last
residency source — what the *router* saw. After `recorded_prefix` left the guard's
evidence set the two disagree, so the join still blamed a rung the guard could no
longer use. The abort line now carries `priced_basis=` and `priced_cached_ratio=`.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "proxy"))

from proxy import router  # noqa: E402


def _measured(total):
    return SimpleNamespace(total=total, cache=0)


def _decision(priced):
    return SimpleNamespace(priced_new_tokens=priced)


def test_a_credited_price_is_named_measured():
    out = router._abort_priced_basis(_measured(30_000), _decision(3_000))

    assert "priced_basis=measured" in out
    assert "priced_cached_ratio=0.9000" in out


def test_a_whole_prompt_price_is_named_cold():
    out = router._abort_priced_basis(_measured(30_000), _decision(30_000))

    assert "priced_basis=cold" in out
    assert "priced_cached_ratio=0.0000" in out


def test_unknown_inputs_are_named_unknown_not_guessed():
    assert "priced_basis=unknown" in router._abort_priced_basis(None, _decision(1))
    assert "priced_basis=unknown" in router._abort_priced_basis(_measured(0), _decision(1))


def test_the_abort_line_carries_the_basis():
    """The field must be on the line, not only computable from it."""
    src = (REPO_ROOT / "proxy" / "proxy" / "router.py").read_text()
    assert "_abort_priced_basis(" in src
    assert src.count("_abort_priced_basis(") >= 2, "the call site is missing"


def test_every_abort_emitter_carries_the_priced_basis():
    """Both emitters — continuing and cancelling — must name the priced basis.

    LP-0MXNZCOIU007W873: only the cancelling variant carried the field, and every
    abort in the window came from the continuing one. This enumerates the emitters
    so a third cannot repeat it.
    """
    import re

    src = (REPO_ROOT / "proxy" / "proxy" / "router.py").read_text()
    # Every measured_cache_abort emitter is a log call whose format string starts
    # with the event name; each must be followed by a call to _abort_priced_basis
    # within its argument list.
    emitters = [m.start() for m in re.finditer(r'"measured_cache_abort ', src)]
    assert len(emitters) >= 2, f"expected both emitters, found {len(emitters)}"
    for pos in emitters:
        # the closing paren of the log call is the next `)\n` after the final
        # string; scan a bounded window for the helper call
        window = src[pos : pos + 4000]
        assert "_abort_priced_basis(" in window, (
            "a measured_cache_abort emitter does not carry priced_basis "
            f"(near offset {pos})"
        )
