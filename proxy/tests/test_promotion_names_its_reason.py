"""A promotion must name its reason, not say ``none``.

LP-0MXMHWQ77004W6LY. `scripts/explain_remote_routing.py` measured the largest
lost-local class as ``local-preferred | promoted | reason=none`` — 27–72 events
per half hour. The outcome was stamped at the capacity-strip decision point while
the *reason* was never recorded, so the biggest bucket in the remote-routing
breakdown was unattributable from the log.

The fix is one canonical token on the decision that causes it, so the header, the
outcome line and the refusal body cannot disagree.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "proxy"))

from proxy import admission_reserve, provider  # noqa: E402


def test_the_too_large_token_is_canonical():
    """The header/outcome/body contract needs the token in the canonical table."""
    assert admission_reserve.LOCAL_FALLBACK_TOO_LARGE in admission_reserve.LOCAL_FALLBACK_REASON_TOKENS
    assert (
        admission_reserve.canonical_local_fallback_reason(
            admission_reserve.LOCAL_FALLBACK_TOO_LARGE
        )
        == "too_large"
    )


def test_the_token_is_distinct_from_the_deferral_token():
    """'cannot fit' and 'stop waiting' must stay different readings."""
    assert admission_reserve.LOCAL_FALLBACK_TOO_LARGE != admission_reserve.LOCAL_FALLBACK_DEFERRAL_EXHAUSTED


def test_the_too_large_promotion_stamps_its_reason():
    """The capacity-strip promotion must record the reason beside the outcome."""
    src = (REPO_ROOT / "proxy" / "proxy" / "provider.py").read_text()

    # Find the block that stamps the promoted outcome for a too-large verdict.
    marker = 'setattr(request, "_local_routing_outcome", LOCAL_ROUTING_OUTCOME_PROMOTED)'
    sites = [i for i in range(len(src)) if src.startswith(marker, i)]
    assert sites, "the promotion stamp moved — update this test"
    # The too-large stamp is followed by a `_note_local_fallback_reason` call
    # for the canonical token within the next few hundred characters.
    note = "_note_local_fallback_reason(request, LOCAL_FALLBACK_TOO_LARGE)"
    assert any(note in src[pos:pos + 1200] for pos in sites), (
        "a promoted outcome is stamped without naming its reason: the outcome "
        "line would read reason=none (LP-0MXMHWQ77004W6LY)"
    )


def test_a_reasonless_promotion_is_no_longer_what_this_emit_produces():
    """Guards the reading: `promoted` + `none` was the defect, not a case."""
    src = (REPO_ROOT / "proxy" / "proxy" / "provider.py").read_text()
    assert "LOCAL_FALLBACK_TOO_LARGE" in src
