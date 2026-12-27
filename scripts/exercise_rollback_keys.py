#!/usr/bin/env python3
"""Deactivation exercise for the two parent rollback keys.

Work item LP-0MXB3EQ3000972DL (parent LP-0MX4UR1ET006Q4XF AC6/AC8) requires each
of the parent feature's two mechanisms to be individually disableable by **one
config value** — no code revert — and *exercised once*, one key at a time, with
a restart between states.

This script performs that exercise against the shipped code. For each key it
runs the mechanism's real seam twice, **in a fresh interpreter each time** (the
restart that reloads configuration), reading the shipped ``proxy/config.yaml``
and overriding only that one key:

- ``local_residency_sidecar_full_coverage_enabled`` (mechanism 1, sidecar writer
  coverage): an eviction save after a divergence-corrected turn. ``true`` pairs
  the snapshot with the uncapped measurement (18142 tokens); ``false`` restores
  the pre-change writer — no sidecar plus
  ``slot_sidecar_write_skipped reason=no_trustworthy_count``.
- ``local_idle_lease_reuse_enabled`` (mechanism 2, verified-idle foreign-lease
  reuse): two foreign idle leases at the routing concurrency gate. ``true`` (the
  ETA guard having admitted) recounts the whole pool as free slots; ``false`` makes
  the idle leases occupancy again — 0 free, i.e. the pre-change
  ``local_concurrency_limit`` fall-through.

It does not start, restart or talk to the live proxy: the production restart is
the group's single operator restart (see the design doc §12), so the exercise
runs the shipped modules in isolated processes instead of disturbing the live
service. Every observation is printed as a record; ``--json`` emits the whole
run.

Usage::

    python3 scripts/exercise_rollback_keys.py
    python3 scripts/exercise_rollback_keys.py --json
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "proxy" / "config.yaml"
PROXY_DIR = REPO_ROOT / "proxy"

SIDECAR_KEY = "local_residency_sidecar_full_coverage_enabled"
IDLE_LEASE_KEY = "local_idle_lease_reuse_enabled"

SIDECAR_MECHANISM = "sidecar-coverage"
IDLE_LEASE_MECHANISM = "idle-lease-reuse"

#: Exercise order per key, exactly as the acceptance criteria state it:
#: ``false`` first (observe the restored pre-change behaviour), then ``true``
#: (confirm the post-change behaviour returns).
STATES = (False, True)

ENDPOINT = "http://localhost:8080"
POOL = 2
MODEL = "Qwen"
SESSION = "rollback-exercise"
MESSAGES = [
    {"role": "system", "content": "you are a helpful assistant"},
    {"role": "user", "content": "summarise the slot management design"},
]
MEASURED_PROMPT_TOKENS = 18_142


def _load_server_config() -> dict:
    """Return the shipped ``server:`` block (the config the proxy loads)."""
    import yaml

    with open(CONFIG_PATH) as handle:
        config = yaml.safe_load(handle) or {}
    return config["server"]


class _Capture(logging.Handler):
    """Collect the ``llama-proxy`` lines a mechanism emits during the exercise."""

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = record.getMessage()
        except Exception:  # pragma: no cover - defensive, a log must never fail
            return
        if any(
            token in message
            for token in (
                "slot_sidecar_write_skipped",
                "routing_divergence_feedback",
                "routing_idle_lease_reuse",
            )
        ):
            self.lines.append(message)


def _exercise_sidecar_coverage(enabled: bool) -> dict:
    """Eviction save after a divergence-corrected turn, key on/off."""
    import proxy.provider as provider
    import proxy.session as session_mod
    from proxy.slot_cache_ratio import full_coverage_enabled, sidecar_path

    server_config = _load_server_config()
    server_config[SIDECAR_KEY] = enabled

    tmp_dir = Path(tempfile.mkdtemp(prefix="rollback-exercise-sidecar-"))
    snapshot = tmp_dir / "slot_rollback-exercise.bin"
    snapshot.write_bytes(b"KV")

    capture = _Capture()
    logger = logging.getLogger("llama-proxy")
    logger.addHandler(capture)
    previous_level = logger.level
    logger.setLevel(logging.INFO)
    try:
        # The measured turn proved the previous prefix was not reused: routing
        # credit is corrected to 0, while the snapshot still holds the whole
        # measured prompt.
        provider.record_measured_divergence(
            MODEL,
            SESSION,
            total=MEASURED_PROMPT_TOKENS,
            cache=0,
            server_config=server_config,
        )
        provider.record_prompt_prefix(
            MODEL, SESSION, MEASURED_PROMPT_TOKENS, MESSAGES
        )
        routing_credit = provider.get_recorded_prompt_prefix(MODEL, SESSION)
        session_mod._write_eviction_sidecar(
            SESSION,
            MODEL,
            str(snapshot),
            slot_id=0,
            server_config=server_config,
        )
        sidecar = sidecar_path(snapshot)
        written = sidecar.exists()
        payload = json.loads(sidecar.read_text()) if written else None
    finally:
        logger.removeHandler(capture)
        logger.setLevel(previous_level)

    return {
        "mechanism": SIDECAR_MECHANISM,
        "key": SIDECAR_KEY,
        "key_value": enabled,
        "reader_enabled": full_coverage_enabled(server_config),
        "routing_credit_after_divergence": routing_credit,
        "snapshot_saved": snapshot.exists(),
        "sidecar_written": written,
        "sidecar_cached_tokens": payload["cached_tokens"] if payload else None,
        "log_lines": capture.lines,
    }


def _exercise_idle_lease_reuse(enabled: bool) -> dict:
    """Two foreign idle leases at the routing concurrency gate, key on/off."""
    import time

    import proxy.provider as provider
    import proxy.server as server

    server_config = _load_server_config()
    server_config[IDLE_LEASE_KEY] = enabled
    config = {"server": server_config}

    now = time.monotonic()
    records = {}
    # Saturate the shipped pool so the exercise measures the boundary at the
    # real pool size (4 slots since LP-0MXXWGOKK004NA6U) rather than a hardcoded 2.
    pool = int(server_config.get("session_slot_pool_size", 1) or 1)
    for index in range(pool):
        other = f"session-foreign-{index + 1}"
        token = 7_101 + len(records)
        records[(ENDPOINT, other)] = {
            "backend": "local",
            "started_at": now,
            "active": False,  # finished turn inside its no-preemption lease
            "expires_at": now + 25,
            "model_name": MODEL,
            "endpoint": ENDPOINT,
            "session": other,
            "dispatch_token": token,
            "dispatch_credits": [token],
            "streaming_dispatch_tokens": [],  # nothing streaming: verified idle
        }
    # Fresh process, so the registry is this exercise's own.
    server.local_dispatch_records = records
    server.local_generating_queries = 0
    server.local_active_queries = 0
    server.active_queries = 0
    server.local_generating_sessions = set()

    counted, limit = provider._get_local_concurrency_info(
        config, endpoint=ENDPOINT, session_id="session-newcomer"
    )
    admitted_count, admitted_limit = provider._get_local_concurrency_info(
        config,
        endpoint=ENDPOINT,
        session_id="session-newcomer",
        idle_reuse_admitted=True,
    )
    return {
        "mechanism": IDLE_LEASE_MECHANISM,
        "key": IDLE_LEASE_KEY,
        "key_value": enabled,
        "reader_enabled": provider._local_idle_lease_reuse_enabled(config),
        "pool": admitted_limit,
        "free_slots_at_gate": limit - counted,
        "free_slots_when_reuse_admitted": admitted_limit - admitted_count,
        "verdict": (
            "request served locally (foreign idle leases reused)"
            if admitted_limit - admitted_count > 0
            else "request falls through with local_concurrency_limit "
            "(foreign idle leases count as occupancy)"
        ),
    }


_EXERCISES = {
    SIDECAR_MECHANISM: _exercise_sidecar_coverage,
    IDLE_LEASE_MECHANISM: _exercise_idle_lease_reuse,
}


def _run_child(mechanism: str, enabled: bool) -> dict:
    """Run one exercise state in a fresh interpreter (the restart)."""
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--child",
        mechanism,
        "--state",
        "true" if enabled else "false",
    ]
    completed = subprocess.run(
        command, capture_output=True, text=True, cwd=str(REPO_ROOT)
    )
    if completed.returncode != 0:
        raise SystemExit(
            f"exercise child failed ({mechanism} state={'true' if enabled else 'false'}):\n"
            f"{completed.stderr.strip()}"
        )
    for line in completed.stdout.splitlines():
        if line.startswith("{"):
            return json.loads(line)
    raise SystemExit(f"exercise child produced no record:\n{completed.stdout}")


def _describe(record: dict) -> str:
    if record["mechanism"] == SIDECAR_MECHANISM:
        written = "sidecar written" if record["sidecar_written"] else "no sidecar"
        tokens = (
            f" cached_tokens={record['sidecar_cached_tokens']}"
            if record["sidecar_written"]
            else ""
        )
        return (
            f"{record['key']}={record['key_value']}: {written}{tokens}; "
            f"log: {'; '.join(record['log_lines']) or '(none)'}"
        )
    return (
        f"{record['key']}={record['key_value']}: free slots at the gate "
        f"{record['free_slots_at_gate']}/{record['pool']}, after reuse admission "
        f"{record['free_slots_when_reuse_admitted']}/{record['pool']} -> "
        f"{record['verdict']}"
    )


def _child_entry(mechanism: str, enabled: bool) -> int:
    record = _EXERCISES[mechanism](enabled)
    sys.stdout.write(json.dumps(record) + "\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--child", choices=sorted(_EXERCISES), help=argparse.SUPPRESS)
    parser.add_argument("--state", choices=("true", "false"), help=argparse.SUPPRESS)
    parser.add_argument("--json", action="store_true", help="emit the records as JSON")
    args = parser.parse_args(argv)

    if args.child:
        if not args.state:
            parser.error("--child requires --state")
        return _child_entry(args.child, args.state == "true")

    records: list[dict] = []
    for mechanism in (SIDECAR_MECHANISM, IDLE_LEASE_MECHANISM):
        for enabled in STATES:
            records.append(_run_child(mechanism, enabled))

    if args.json:
        print(json.dumps({"records": records}, indent=2))
        return 0

    print("Rollback deactivation exercise (LP-0MXB3EQ3000972DL)")
    print(f"Shipped config: {CONFIG_PATH}")
    print("One key at a time; each state ran in a fresh process.\n")
    for record in records:
        print(f"- {_describe(record)}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(PROXY_DIR))
    raise SystemExit(main())
