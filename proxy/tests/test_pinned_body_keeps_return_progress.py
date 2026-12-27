"""The slot pin must not drop the injected progress flag.

LP-0MXL3FSED004775W. `plan_pin` rebuilds the outbound body from `body_json` (the
client-visible payload) so the pin key never leaks into the recorded request. That
is correct for the pin — but it also discarded the `return_progress` the proxy had
injected into the *upstream* body, so every pinned dispatch silently stopped
asking the engine for progress and measured cache capture fell to zero.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "proxy"))

from proxy import measured_prefill, slot_pin  # noqa: E402


def _client_body():
    return {"model": "Qwen", "stream": True, "messages": [{"role": "user", "content": "hi"}]}


def test_pinning_a_plain_body_is_unchanged():
    """No injected key: the pin behaves exactly as before."""
    body_json = _client_body()
    pinned = slot_pin.pin_body(body_json, 0)

    assert pinned is not None
    assert "id_slot" in json.loads(pinned)


def test_a_carried_progress_key_survives_pinning():
    """The fix: the pinned base carries whatever the upstream body asked for."""
    body_json = {
        **_client_body(),
        measured_prefill.RETURN_PROGRESS_KEY: True,
    }
    pinned = slot_pin.pin_body(body_json, 0)

    assert pinned is not None
    decoded = json.loads(pinned)
    assert decoded["id_slot"] == 0
    assert decoded[measured_prefill.RETURN_PROGRESS_KEY] is True


def test_the_client_body_is_not_mutated():
    body_json = {**_client_body(), measured_prefill.RETURN_PROGRESS_KEY: True}
    before = json.dumps(body_json, sort_keys=True)
    slot_pin.pin_body(body_json, 0)

    assert json.dumps(body_json, sort_keys=True) == before


def test_the_router_carries_the_key_into_the_pin_base():
    """Pins the call-site construction, which is where the bug lived."""
    source = (REPO_ROOT / "proxy" / "proxy" / "router.py").read_text()

    assert "_pin_body_json" in source
    assert "_measured_prefill.RETURN_PROGRESS_KEY" in source
    assert "prompt_progress_outbound" in source


def test_the_outbound_line_names_both_facts():
    """AC1: 'we never asked' and 'the engine emitted nothing' must be separable."""
    source = (REPO_ROOT / "proxy" / "proxy" / "router.py").read_text()
    line = source[source.index("prompt_progress_outbound") :][:260]

    assert "return_progress=%s" in line
    assert "pinned=%s" in line
