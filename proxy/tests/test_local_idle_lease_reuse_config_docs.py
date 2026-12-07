"""Documentation-drift and rollback guards for verified-idle lease reuse.

Work item LP-0MXB3EO7T0073POF (parent LP-0MX4UR1ET006Q4XF AC3/AC6/AC7). The
behaviour is unit/integration tested in
``test_local_concurrency_foreign_idle_lease_reuse.py``; this module covers the
*shipped-config* axis the parent's measurement window and one-key rollback
depend on:

- ``proxy/config.yaml`` carries ``local_idle_lease_reuse_enabled`` as a bool and
  ships it **on** (the intended post-rollout behaviour);
- the reader resolves the shipped value exactly and accepts the documented
  rollback spellings (``false`` / ``0`` / ``off`` / ``no``) without a code
  revert, while a missing or malformed value keeps the default (a typo never
  silently disables the reuse);
- the config block documents the one-value rollback, and
  ``proxy/docs/routing.md`` names the key together with the additive
  ``routing_idle_lease_reuse`` attribution event, so the runbook and the code
  cannot drift apart.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from proxy.provider import (
    IDLE_LEASE_REUSE_CONFIG_KEY,
    IDLE_LEASE_REUSE_EVENT,
    _local_idle_lease_reuse_enabled,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "proxy" / "config.yaml"
ROUTING_DOC_PATH = REPO_ROOT / "proxy" / "docs" / "routing.md"


def _server_config() -> dict:
    with open(CONFIG_PATH) as handle:
        config = yaml.safe_load(handle) or {}
    return config["server"]


def test_shipped_config_enables_idle_lease_reuse():
    server = _server_config()
    assert IDLE_LEASE_REUSE_CONFIG_KEY == "local_idle_lease_reuse_enabled"
    assert server[IDLE_LEASE_REUSE_CONFIG_KEY] is True
    assert _local_idle_lease_reuse_enabled({"server": server}) is True


def test_shipped_config_documents_the_one_value_rollback():
    text = CONFIG_PATH.read_text()
    # The *shipped* value line (two-space indent), not the key named inside the
    # rollback comment above it.
    shipped_index = text.index(f"\n  {IDLE_LEASE_REUSE_CONFIG_KEY}: true")
    # The rollback block precedes the shipped value and names the one-value
    # switch explicitly (parent AC6).
    preamble = text[:shipped_index][-3000:]
    assert "ROLLBACK — one value" in preamble
    assert f"{IDLE_LEASE_REUSE_CONFIG_KEY}: false" in preamble


def test_reader_accepts_rollback_spellings_and_keeps_the_default():
    for value in (False, 0, "false", "0", "off", "no", "OFF", " No "):
        assert _local_idle_lease_reuse_enabled(
            {"server": {IDLE_LEASE_REUSE_CONFIG_KEY: value}}
        ) is False, value
    for value in (True, 1, "true", "on", "yes"):
        assert _local_idle_lease_reuse_enabled(
            {"server": {IDLE_LEASE_REUSE_CONFIG_KEY: value}}
        ) is True, value
    # Missing or malformed keeps the shipped default (true).
    assert _local_idle_lease_reuse_enabled({"server": {}}) is True
    assert _local_idle_lease_reuse_enabled({}) is True
    assert _local_idle_lease_reuse_enabled(None) is True


def test_routing_doc_names_the_key_and_the_attribution_event():
    text = ROUTING_DOC_PATH.read_text()
    assert IDLE_LEASE_REUSE_CONFIG_KEY in text
    assert IDLE_LEASE_REUSE_EVENT in text
    # The additive contract the parent's denominators rely on.
    assert "local_concurrency_limit" in text
