"""Every local dispatch says why it has (or lacks) a measured cache ratio.

LP-0MXKIYBXN005VV1B: 94 of 123 local dispatches captured no `prompt_progress`
and the logs could not distinguish "the proxy never asked", "the client had
already asked", "capture is switched off" or "the events never arrived".

The vocabulary is closed on purpose — a free-text reason would recreate the
ambiguity these lines exist to remove.
"""

from __future__ import annotations

import pytest

from proxy import measured_prefill


def test_returns_none_for_a_non_streaming_body():
    """A non-streaming body cannot carry SSE progress — a legitimate skip."""
    assert measured_prefill.inject_return_progress({"stream": False}) is None
    assert measured_prefill.inject_return_progress({"messages": []}) is None


def test_returns_none_when_the_client_already_asked():
    """The proxy must not rewrite a client's own ``return_progress``."""
    assert (
        measured_prefill.inject_return_progress(
            {"stream": True, "return_progress": False}
        )
        is None
    )


def test_injects_for_a_plain_streaming_body():
    body = measured_prefill.inject_return_progress({"stream": True})

    assert body is not None
    assert b'"return_progress": true' in body


def test_injection_never_mutates_the_caller_body():
    original = {"stream": True, "messages": [{"role": "user", "content": "hi"}]}
    measured_prefill.inject_return_progress(original)

    assert "return_progress" not in original


@pytest.mark.parametrize("body", ["not-a-mapping", None, 42])
def test_non_mapping_bodies_are_left_alone(body):
    assert measured_prefill.inject_return_progress(body) is None


def test_the_key_constant_is_the_one_injected():
    """The log line and the payload must agree on the key name."""
    body = measured_prefill.inject_return_progress({"stream": True})

    assert measured_prefill.RETURN_PROGRESS_KEY.encode() in body


def test_router_logs_both_branches_of_the_vocabulary():
    """The attribution lines exist for injection AND for the skip path."""
    from pathlib import Path

    source = (
        Path(__file__).resolve().parents[1] / "proxy" / "router.py"
    ).read_text()

    assert "prompt_progress_injection" in source
    assert "prompt_progress_capture_skipped" in source
    assert "not_streaming" in source
    assert "capture_disabled" in source
