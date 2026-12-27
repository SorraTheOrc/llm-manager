"""Bounded-deferral escalation policy for work sessions (LP-0MXNUGB970046L8P).

The bounded-deferral feature (LP-0MVUH9PL0005PW90) bounds a *retry loop*: after
``local_deferral_max_refusals`` consecutive retryable refusals the next request
from the session is served remotely. The policy review for work sessions found
that the shipped behaviour did not stop there: the spent counter was never
restored, so one transient burst of refusals promoted the *session* to remote
for the rest of the counter's 1 h TTL (measured 2026-12-14 → 2026-12-15: 333 of
395 escalation promotions, 84 %, were such repeats, up to 19 in a row).

The policy this module pins, server-side:

* **An escalation ends the retry loop.** The face of an escalation (the
  promoted request) restores the session's deferral budget, so the next request
  from the session re-enters the normal pin path with a fresh budget — transient
  local contention can promote a request, never lock a session off local.
* **Sustained contention stays bounded.** Every budget of ``threshold``
  refusals is followed by exactly one promoted request, still visibly
  (``X-Local-Route: remote``, ``X-Local-Fallback-Reason:
  deferral_refusals_exhausted``) and with no queue wait on the escalated
  request.
* **``high`` priority keeps its never-queue semantics.** The deferral policy
  never puts a high-priority request into the contention queue; its escalation
  is decided without a queue wait, exactly as before.
* **The policy is documented with its rollout/rollback knobs**, so an operator
  can turn the escalation off (``local_deferral_max_refusals: 0``), tune it, or
  roll back the queue side (``contention_queue_policy`` +
  ``contention_queue_max_wait_seconds`` / ``contention_queue_max_depth``).
"""

from __future__ import annotations

import local_preference_v2_support as support
import pytest
from local_preference_v2_support import (
    BODY_REFUSALS,
    BODY_REFUSALS_REMAINING,
    DEFAULT_DEFERRAL_MAX_REFUSALS,
    ESCALATION_TOKEN,
    LOCAL_PREFERRED,
)

#: A deterministic *deferrable* refusal (the row the budget contract uses).
_DEFERRAL_ROW = support.matrix._row("admission_guard_free_slot")
#: A busy local slot with the contention queue enabled — what queues for `low`
#: and `medium`, and what `high` must never queue for.
_BUSY_QUEUE_ROW = support.matrix._row("queue_wait_expiry")

SESSION = "contract-escalation-policy-session"

DOCS_DEV = support.PROXY_DIR.parent / "docs" / "dev"
ROLLOUT_DOC = DOCS_DEV / "local-preferred-rollout.md"


@pytest.fixture(autouse=True)
def _clean_state():
    support.reset_state()
    yield
    support.reset_state()


# ---------------------------------------------------------------------------
# Escalation ends the retry loop: the next request gets a fresh budget
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_escalation_promotion_restores_the_session_budget():
    """The request after an escalation is pinned again, with a fresh budget.

    A spent budget must not lock the session remote for the counter's TTL: the
    promotion answers *this* retry loop, and the next request starts over at
    refusal 1 (a retryable 429, not another promotion).
    """
    for count in range(1, DEFAULT_DEFERRAL_MAX_REFUSALS + 1):
        result, calls, _request = await support.issue(
            _DEFERRAL_ROW, preference=LOCAL_PREFERRED, session_id=SESSION
        )
        assert result.status_code == 429, (
            f"refusal {count} must stay a retryable 429, got {result.status_code}"
        )
        assert support.body_of(result).get(BODY_REFUSALS) == count
        assert calls == []

    escalated, calls, _request = await support.issue(
        _DEFERRAL_ROW, preference=LOCAL_PREFERRED, session_id=SESSION
    )
    assert support.route_of(escalated) == "remote"
    assert support.fallback_reason_of(escalated) == ESCALATION_TOKEN
    assert calls == ["remote"]

    after, calls, _request = await support.issue(
        _DEFERRAL_ROW, preference=LOCAL_PREFERRED, session_id=SESSION
    )
    assert after.status_code == 429, (
        "the request after an escalation must be pinned to local again (a "
        f"fresh budget refusal), got {after.status_code}"
    )
    assert support.route_of(after) == "refused"
    assert calls == [], (
        "the fresh-budget request is refused before any upstream dispatch "
        f"(dispatched={calls})"
    )
    body = support.body_of(after)
    assert body.get(BODY_REFUSALS) == 1, (
        "the restored budget must restart at refusal 1, got "
        f"{body.get(BODY_REFUSALS)!r}"
    )
    assert body.get(BODY_REFUSALS_REMAINING) == DEFAULT_DEFERRAL_MAX_REFUSALS - 1, (
        "the restored budget must advertise its full countdown again, got "
        f"{body.get(BODY_REFUSALS_REMAINING)!r}"
    )


@pytest.mark.asyncio
async def test_sustained_contention_escalates_one_request_per_budget(caplog):
    """Under sustained contention every budget is still bounded.

    Two full budgets: refusals 1..N then one promoted request, twice. The
    escalation stays visible on each promoted request and never spends a queue
    wait.
    """
    support.set_debug_logging(caplog)
    statuses: list[int] = []
    routes: list[str | None] = []
    waived: list[float] = []
    for _round in range(2):
        for _attempt in range(DEFAULT_DEFERRAL_MAX_REFUSALS):
            result, calls, _request = await support.issue(
                _DEFERRAL_ROW, preference=LOCAL_PREFERRED, session_id=SESSION
            )
            statuses.append(result.status_code)
            routes.append(support.route_of(result))
            assert calls == [], "a refusal inside the budget reaches no provider"
        result, calls, request = await support.issue(
            _DEFERRAL_ROW, preference=LOCAL_PREFERRED, session_id=SESSION
        )
        statuses.append(result.status_code)
        routes.append(support.route_of(result))
        waived.append(support.queue_wait_of(request))
        assert result.status_code == 200
        assert support.fallback_reason_of(result) == ESCALATION_TOKEN
        assert calls == ["remote"]

    per_round = DEFAULT_DEFERRAL_MAX_REFUSALS + 1
    assert statuses[:per_round] == [429] * DEFAULT_DEFERRAL_MAX_REFUSALS + [200], (
        "first budget must be N refusals then one promoted request, got "
        f"{statuses[:per_round]}"
    )
    assert statuses == ([429] * DEFAULT_DEFERRAL_MAX_REFUSALS + [200]) * 2, (
        "sustained contention must bound every retry loop identically, got "
        f"{statuses}"
    )
    assert routes == (["refused"] * DEFAULT_DEFERRAL_MAX_REFUSALS + ["remote"]) * 2
    assert all(w == 0.0 for w in waived), (
        f"an escalated request must never spend a queue wait, got {waived}"
    )
    lines = support.escalation_lines(caplog)
    warning_lines = [line for line in lines if "local_deferral_escalated" in line]
    assert len(warning_lines) == 2, (
        "one escalation log line per promoted request, got "
        f"{len(warning_lines)}"
    )


# ---------------------------------------------------------------------------
# high priority keeps its never-queue semantics under local-preferred
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_high_priority_local_preferred_never_queues(caplog):
    """``high`` priority never enters the contention queue, even pinning local.

    The local slot is busy and the queue is enabled (the row queues for ``low``
    and ``medium``). A ``high`` priority ``local-preferred`` request must not
    enqueue: no queue wait is spent and the queue stays empty while it is
    refused or escalated.
    """
    support.set_debug_logging(caplog)
    result, calls, request = await support.issue(
        _BUSY_QUEUE_ROW,
        preference=LOCAL_PREFERRED,
        session_id=SESSION,
        priority="high",
    )
    assert support.queue_wait_of(request) == 0.0, (
        "high priority must never spend a contention-queue wait, spent "
        f"{support.queue_wait_of(request)}s"
    )
    assert result.status_code == 429, (
        "a pinned high-priority request whose slot is busy is refused, not "
        f"queued, got {result.status_code}"
    )
    assert support.route_of(result) == "refused"
    assert calls == [], "a refusal inside the budget reaches no provider"
    messages = " ".join(support.log_messages(caplog))
    assert "contention_queue_wait" not in messages, (
        "high priority must never log a contention-queue wait"
    )
    assert "contention_queue_dispatch" not in messages


# ---------------------------------------------------------------------------
# The policy and its rollout/rollback knobs are documented
# ---------------------------------------------------------------------------


def test_routing_doc_documents_the_escalation_reset_and_rollback_knobs():
    """The policy an operator reads matches the behaviour the tests pin."""
    whole = support.collapsed(support.ROUTING_DOC)
    for knob in (
        "local_deferral_max_refusals",
        "contention_queue_policy",
        "contention_queue_max_wait_seconds",
        "contention_queue_max_depth",
        "X-Local-Preference",
    ):
        assert knob in whole, f"routing.md must document the {knob!r} knob"
    assert "Rollout and rollback" in whole, (
        "routing.md must carry the rollout/rollback section for the deferral "
        "policy"
    )
    assert "budget is restored" in whole or "restores the session" in whole, (
        "routing.md must state that an escalation restores the session's "
        "deferral budget"
    )
    assert "`high` priority keeps its \"never queue\" semantics under every preference" in whole or (
        "high priority keeps its" in whole
    ), "routing.md must state high priority's never-queue semantics"


def test_rollout_doc_records_the_policy_review_and_comparison():
    """The review record exists and carries the before/after comparison."""
    assert ROLLOUT_DOC.is_file(), (
        f"the policy review record {ROLLOUT_DOC} must exist"
    )
    whole = support.collapsed(ROLLOUT_DOC)
    assert "local_deferral_max_refusals" in whole
    assert "baseline" in whole.lower()
    assert "queue-wait" in whole.lower() or "queue wait" in whole.lower()
    assert "remote" in whole.lower()
    assert "rollback" in whole.lower()
