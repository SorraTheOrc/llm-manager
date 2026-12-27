"""The canonical client header value resolves to ``local-preferred`` (epic AC3).

The canonical work-client fragment (``config/pi-agent/local-preferred-client.json``)
tells pi and opencode to send ``X-Local-Preference: local-preferred``. This
module drives that exact header value through the proxy fixture and asserts the
one ``local_preference_resolved preference=local-preferred`` log line the epic
AC asks to see in ``proxy.log``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import local_preference_v2_support as support
import pytest
import test_routing_preference_logging as routing_logs

REPO_ROOT = Path(__file__).resolve().parents[2]
CANONICAL_CLIENT_CONFIG = (
    REPO_ROOT / "config" / "pi-agent" / "local-preferred-client.json"
)


def _canonical_header_value() -> str:
    data = json.loads(CANONICAL_CLIENT_CONFIG.read_text(encoding="utf-8"))
    headers = data["pi_models"]["providers"]["Local Proxy"]["headers"]
    for key, value in headers.items():
        if str(key).lower() == support.HEADER_PREFERENCE.lower():
            return value
    raise AssertionError(
        "canonical client config does not send X-Local-Preference"
    )


def _messages(caplog) -> list[str]:
    return [record.getMessage() for record in caplog.records]


@pytest.fixture(autouse=True)
def _capture_provider_info(caplog):
    caplog.set_level(logging.INFO, logger="llama-proxy.provider")


@pytest.fixture(autouse=True)
def _clean_state():
    support.reset_state()
    yield
    support.reset_state()


@pytest.mark.asyncio
async def test_canonical_client_header_logs_local_preferred_resolution(caplog):
    preference = _canonical_header_value()
    assert preference == support.LOCAL_PREFERRED

    result = await routing_logs._issue(routing_logs._row("clean"), preference)

    assert result.status_code == 200
    resolved = [
        message
        for message in _messages(caplog)
        if message.startswith("local_preference_resolved ")
        and f"preference={support.LOCAL_PREFERRED}" in message
    ]
    assert len(resolved) == 1, (
        "expected exactly one local_preference_resolved line naming "
        f"preference={support.LOCAL_PREFERRED}, got {resolved!r}"
    )
    assert "outcome=local" in resolved[0]
