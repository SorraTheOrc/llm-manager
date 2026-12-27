"""Documentation-drift guards for the two parent rollback keys.

Work item LP-0MXB3EQ3000972DL (parent LP-0MX4UR1ET006Q4XF AC6/AC8) requires
both mechanisms of the parent feature to be individually disableable by *one
configuration value* — no code revert — with the keys named in the parent item
and exercised once. The behaviour is unit/integration tested in
``test_slot_cache_ratio_restore.py`` and
``test_local_concurrency_foreign_idle_lease_reuse.py``; this module covers the
*shipped-config and documentation* axis an operator rolls back from:

- ``proxy/config.yaml`` carries both keys as booleans and ships them **on**;
- each key is preceded by a ``ROLLBACK — one value`` block naming its own
  ``<key>: false`` switch (the ``local_unmeasured_residency_cold_enabled``
  convention), so an operator never has to read code to deactivate a
  mechanism;
- the readers resolve the shipped values exactly and accept the documented
  rollback spellings (``false`` / ``0`` / ``off`` / ``no``) while a missing or
  malformed value keeps the default (a typo never silently disables the
  rollback);
- every operator-facing document names both keys — ``proxy/README.md``,
  ``proxy/docs/routing.md`` and ``docs/dev/slot-management-design.md`` — so
  the runbook and the shipped config cannot drift apart.

These assertions describe the *shipped* configuration, not a temporary
experiment, so they stay valid after the rollout: rolling a mechanism back
flips the shipped value and updates the same block, and the test keeps
enforcing that the block is there.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import yaml
from proxy.provider import (
    IDLE_LEASE_REUSE_CONFIG_KEY,
    _local_idle_lease_reuse_enabled,
)
from proxy.slot_cache_ratio import FULL_COVERAGE_KEY, full_coverage_enabled

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "proxy" / "config.yaml"
README_PATH = REPO_ROOT / "proxy" / "README.md"
ROUTING_DOC_PATH = REPO_ROOT / "proxy" / "docs" / "routing.md"
DESIGN_DOC_PATH = REPO_ROOT / "docs" / "dev" / "slot-management-design.md"
EXERCISE_SCRIPT = REPO_ROOT / "scripts" / "exercise_rollback_keys.py"

#: The two independent rollback switches (parent AC6).
SIDECAR_FULL_COVERAGE_KEY = "local_residency_sidecar_full_coverage_enabled"
IDLE_LEASE_REUSE_KEY = "local_idle_lease_reuse_enabled"
ROLLBACK_KEYS = (SIDECAR_FULL_COVERAGE_KEY, IDLE_LEASE_REUSE_KEY)

#: The documented rollback spellings both readers accept.
ROLLBACK_SPELLINGS = (False, 0, "false", "0", "off", "no", "OFF", " No ")

#: Documents that must name both keys (parent AC8).
DOC_PATHS = (README_PATH, ROUTING_DOC_PATH, DESIGN_DOC_PATH)


def _server_config() -> dict:
    with open(CONFIG_PATH) as handle:
        config = yaml.safe_load(handle) or {}
    return config["server"]


def test_shipped_config_declares_both_rollback_keys_as_booleans():
    server = _server_config()
    assert SIDECAR_FULL_COVERAGE_KEY == FULL_COVERAGE_KEY
    assert IDLE_LEASE_REUSE_KEY == IDLE_LEASE_REUSE_CONFIG_KEY
    for key in ROLLBACK_KEYS:
        assert isinstance(server[key], bool), key
        assert server[key] is True, f"{key} must ship on (the intended behaviour)"


def test_readers_resolve_the_shipped_values_exactly():
    server = _server_config()
    assert full_coverage_enabled(server) is True
    assert _local_idle_lease_reuse_enabled({"server": server}) is True


def test_each_key_ships_with_a_rollback_block_naming_its_own_switch():
    """A ``ROLLBACK — one value`` block precedes each shipped ``true`` line."""
    text = CONFIG_PATH.read_text()
    for key in ROLLBACK_KEYS:
        shipped_index = text.index(f"\n  {key}: true")
        preamble = text[:shipped_index][-4000:]
        assert "ROLLBACK — one value" in preamble, key
        assert f"{key}: false" in preamble, key


def test_each_reader_accepts_the_documented_rollback_spellings():
    for value in ROLLBACK_SPELLINGS:
        assert full_coverage_enabled({FULL_COVERAGE_KEY: value}) is False, value
        assert (
            _local_idle_lease_reuse_enabled(
                {"server": {IDLE_LEASE_REUSE_CONFIG_KEY: value}}
            )
            is False
        ), value


def test_missing_or_malformed_value_keeps_each_default():
    for key in ROLLBACK_KEYS:
        assert full_coverage_enabled({}) is True
        assert full_coverage_enabled(None) is True
        assert _local_idle_lease_reuse_enabled({}) is True
        assert _local_idle_lease_reuse_enabled(None) is True
        # A typo is not a rollback: both readers keep the shipped default.
        assert full_coverage_enabled({FULL_COVERAGE_KEY: "maybe"}) is True
        assert (
            _local_idle_lease_reuse_enabled(
                {"server": {IDLE_LEASE_REUSE_CONFIG_KEY: "maybe"}}
            )
            is True
        ), key


def test_operator_documents_name_both_keys():
    for path in DOC_PATHS:
        text = path.read_text()
        for key in ROLLBACK_KEYS:
            assert key in text, f"{key} missing from {path.relative_to(REPO_ROOT)}"


def test_design_doc_states_the_idle_lease_rollback_semantics():
    """The design doc explains what ``false`` restores, not just the key name."""
    text = DESIGN_DOC_PATH.read_text()
    # The pre-change behaviour the rollback restores at the concurrency gate.
    assert "foreign idle lease counts as occupancy" in text
    assert "streaming_dispatch_tokens" in text
    # Generating slots are never reusable candidates (the safety constraint).
    assert "non-preemptible" in text


def test_deactivation_exercise_reproduces_both_rollbacks():
    """Run the recorded exercise: each key alone, ``false`` then restored ``true``.

    Parent AC6 asks for the rollback to be *exercised*, not just documented.
    The exercise runs the shipped seams in a fresh process per state (the
    restart that reloads configuration), so this test pins the observed
    behaviour the exercise log records: with the key off the pre-change
    behaviour returns, and with it restored the post-change behaviour returns.
    """
    completed = subprocess.run(
        [sys.executable, str(EXERCISE_SCRIPT), "--json"],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=str(REPO_ROOT),
    )
    assert completed.returncode == 0, completed.stderr
    records = json.loads(completed.stdout)["records"]
    assert [(r["mechanism"], r["key_value"]) for r in records] == [
        ("sidecar-coverage", False),
        ("sidecar-coverage", True),
        ("idle-lease-reuse", False),
        ("idle-lease-reuse", True),
    ]

    sidecar_off, sidecar_on, idle_off, idle_on = records

    # Mechanism 1: ``false`` restores the pre-change writer exactly.
    assert sidecar_off["reader_enabled"] is False
    assert sidecar_off["sidecar_written"] is False
    assert any(
        "slot_sidecar_write_skipped reason=no_trustworthy_count" in line
        for line in sidecar_off["log_lines"]
    )
    # ... and restoring ``true`` pairs the snapshot with the measurement.
    assert sidecar_on["reader_enabled"] is True
    assert sidecar_on["sidecar_written"] is True
    assert sidecar_on["sidecar_cached_tokens"] == 18_142

    # Mechanism 2: ``false`` makes a foreign idle lease count as occupancy.
    assert idle_off["reader_enabled"] is False
    assert idle_off["free_slots_at_gate"] == 0
    assert idle_off["free_slots_when_reuse_admitted"] == 0
    # ... and restoring ``true`` reuses them once the ETA guard admits.
    assert idle_on["reader_enabled"] is True
    assert idle_on["free_slots_when_reuse_admitted"] == idle_on["pool"]
    assert idle_on["pool"] == int(_server_config()["session_slot_pool_size"])
