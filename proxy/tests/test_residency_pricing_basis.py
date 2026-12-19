"""Residency admission prices the dispatched body, not the client conversation.

LP-0MXI6I6WP007C1XD. A returning session does not resend its conversation:
``router_helpers._handle_session`` forwards only the delta once the stored
history matches. The residency ladder, however, priced the *client*
conversation, so it asked "is this 49 821-token prefix warm?" of a 7 922-token
body that was never going to be sent.

## The measured shape this pins

From the deployed fix's verification window (2026-12-10 20:59:41 → 23:04), one
minute of one session::

    routing_resident_prefix ... estimated_tokens=49821 n_past_actual=0 ...
        measurement=measured ... decision=resident_prefix_insufficient
    dispatch_to_first_byte_ms=107.2 ... estimated_tokens=7922 cached_ratio=0.000
    routing_check provider=local-qwen ... estimated_tokens=8394 new_tokens=839
        cached_ratio=0.90 cache_state=restored

Three bases priced one turn: the conversation (49 821), the dispatched body
(7 922) and the restored-snapshot prediction (8 394 at 0.90). Only the second
is what llama-server processes, so only the second can be answered by the
slot's measured cache state.

The discriminating case is a slot that holds the session's head but less than
the whole conversation — the ordinary state of a warm slot serving a delta.
Pricing the delta admits it; pricing the conversation refuses it. A slot that
measures *nothing* is covered too: the fix must not turn a genuine refusal into
an admission.
"""

from __future__ import annotations

from types import SimpleNamespace

from proxy.session_manager import SessionManager

from proxy import provider

SESSION_ID = "01a26213-4bd3-701c-a70d-ae7f1240e094"

#: Deployed thresholds (proxy/config.yaml): cold 38 000, warm 300 000.
COLD = 38_000
WARM = 300_000

#: The real measurements from the evidence line above.
CONVERSATION_TOKENS = 49_821
DISPATCH_TOKENS = 7_922

#: A slot holding the session's head — more than the delta, less than the whole
#: conversation. This is the state that the two bases price differently.
SLOT_CONTEXT_TOKENS = 10_000


class _Slot:
    def __init__(self, session_id: str, context_tokens: int | None):
        self.owner_session = session_id
        self.context_tokens = context_tokens
        # LP-0MXUAJQS60060IO4: the fixture value is the resident prefix.
        self.cached_prefix_tokens = context_tokens
        self.is_processing = False


class _View:
    """The residency view shape ``resolve_resident_prefix`` reads."""

    known = True

    def __init__(self, slot: _Slot | None):
        self._slot = slot

    def slot_for_session(self, session_id, endpoint=None):
        return self._slot


def _verdict(**kwargs):
    """Call the real ladder with the evidence's thresholds."""
    params = dict(
        model_name="Qwen",
        session_id=SESSION_ID,
        body_json={"messages": [{"role": "user", "content": "next turn"}]},
        cold_cache_threshold=COLD,
        estimated_tokens=CONVERSATION_TOKENS,
        warm_cache_threshold=WARM,
        resident_prefix_min_ratio=0.5,
        residency_view=_View(_Slot(SESSION_ID, SLOT_CONTEXT_TOKENS)),
    )
    params.update(kwargs)
    return provider._should_skip_local_verdict(**params)


def test_admission_is_priced_on_the_dispatched_delta():
    """The slot holds 10 k of a 49.8 k conversation and 10 k > the 7.9 k delta.

    Priced on the delta this is a cache hit — the engine reuses the head it
    holds and processes 7.9 k tokens — so the prompt is admitted.
    """
    skip, reason = _verdict(dispatch_estimated_tokens=DISPATCH_TOKENS)

    assert (skip, reason) == (False, None)


def test_full_prompt_pricing_refuses_the_same_measurement():
    """The pre-change basis refuses the identical measurement.

    This is the regression pin: without the projection (``None``), the ladder
    prices the conversation, the slot's 10 k is only 20 % of it, and the
    prompt is refused as ``resident_prefix_insufficient``. The two tests
    together prove the change is what moves the verdict, not the fixture.
    """
    skip, reason = _verdict()

    assert (skip, reason) == (True, "resident_prefix_insufficient")


def test_genuinely_cold_delta_still_refuses():
    """AC4: a slot measuring nothing still refuses, on the delta basis too."""
    skip, reason = _verdict(
        dispatch_estimated_tokens=DISPATCH_TOKENS,
        residency_view=_View(_Slot(SESSION_ID, 0)),
    )

    assert (skip, reason) == (True, "resident_prefix_insufficient")


def test_projection_prices_the_delta_the_dispatcher_would_send(monkeypatch):
    """``_projected_dispatch_tokens`` reads the store and prices the delta."""
    manager = SessionManager()
    _seed(manager, _history(2))
    _install_server(monkeypatch, manager)

    projected = _project(manager, _conversation(3))

    assert projected is not None
    assert projected < provider._estimate_prompt_tokens_for_routing(
        {"messages": _conversation(3)}
    )


def test_projection_is_none_without_a_matched_history(monkeypatch):
    """A history mismatch dispatches the full prompt, so nothing is projected."""
    manager = SessionManager()
    _seed(manager, _history(2))
    _install_server(monkeypatch, manager)

    # A different opening message: the stored history is not a prefix, so the
    # dispatcher will send the whole conversation and the basis stays "full".
    edited = _conversation(3)
    edited[0] = {"role": "system", "content": "A different system prompt."}

    assert _project(manager, edited) is None


# ── fixtures ────────────────────────────────────────────────────────────────


def _history(turns: int) -> list[dict]:
    messages = [{"role": "system", "content": "You are a careful assistant."}]
    for i in range(turns):
        messages.append({"role": "user", "content": f"question {i} " + "x" * 400})
        messages.append({"role": "assistant", "content": f"answer {i}"})
    return messages


def _conversation(extra_user_turns: int) -> list[dict]:
    messages = _history(2)
    for i in range(extra_user_turns):
        messages.append({"role": "user", "content": f"follow-up {i}"})
    return messages


def _seed(manager, messages) -> None:
    import asyncio

    async def run():
        await manager.get_or_create(SESSION_ID)
        await manager.update_messages(SESSION_ID, list(messages))

    asyncio.run(run())


def _install_server(monkeypatch, manager) -> None:
    """Point the running proxy's session store at *manager*.

    ``import proxy.server as _srv`` inside the projection resolves the **real**
    module (importing ``proxy.session`` re-registers it), so the store must be
    patched on that module rather than injected into ``sys.modules``.
    """
    import proxy.server as real_server

    monkeypatch.setattr(real_server, "session_manager", manager, raising=False)


def _project(manager, messages):
    import asyncio

    request = SimpleNamespace(headers={"x-session-id": SESSION_ID})
    body_json = {"messages": messages}
    estimated = provider._estimate_prompt_tokens_for_routing(body_json)
    return asyncio.run(
        provider._projected_dispatch_tokens(request, body_json, estimated)
    )
