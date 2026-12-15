#!/usr/bin/env python3
"""Contract tests for scripts/attribute_verified_idle_occupancy.py
(LP-0MXMI4TYQ002JJSC AC4)."""

from __future__ import annotations

import json
import os
import subprocess
import sys

SCRIPT = os.path.normpath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "scripts",
        "attribute_verified_idle_occupancy.py",
    )
)

DATE = "2026-12-13"


def _line(hms, message):
    return f"{DATE} {hms},000 - INFO - {message}\n"


def _admit_local(hms, session):
    return _line(
        hms,
        f"local_dispatch_outcome session={session} prompt_fp=fp "
        "outcome=local_accepted endpoint=http://localhost:8080",
    )


def _stream_started(hms, session):
    return _line(
        hms,
        f"Stream started: provider=local model=Qwen session={session} request=x",
    )


def _stream_finished(hms, session):
    return _line(
        hms,
        f"Stream finished: reason=stop tokens=1/1/2 session={session} "
        "provider=local model=Qwen",
    )


def _lease_renewed(hms, session):
    return _line(hms, f"lease_renewed session={session} reason=teardown")


def _lease_released(hms, session):
    return _line(hms, f"lease_released session={session} reason=client_disconnect")


def _guard(hms, session, *, occupancy, hold, busy, decision="reject",
           reason="eta_exceeds_budget_direct"):
    return _line(
        hms,
        "local_admission_guard "
        f"decision={decision} reason={reason} enforced=true "
        f"eta_prefill_s=4.6 eta_occupancy_s={occupancy} "
        f"occupant_hold_s={hold} occupant_service_s=13.8 occupant_lease_s=192.6 "
        "projected_wait_s=45.9 budget_s=30.0 bound_s=30.0 deadline_s=180.0 "
        "deadline_budget_s=171.0 new_tokens=3120 budget_tokens=25000 "
        f"busy_slots={busy} in_flight_prefills=0 gate_occupancy=0 "
        f"free_slot=true priority=medium policy=reject model=Qwen session={session}",
    )


def _run(log_dir, *extra):
    proc = subprocess.run(
        [
            sys.executable,
            SCRIPT,
            "--log-dir",
            str(log_dir),
            "--start",
            f"{DATE} 10:00:00",
            "--end",
            f"{DATE} 10:10:00",
            "--json",
            *extra,
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def test_idle_lease_line_replays_from_reject_to_admit(tmp_path):
    """An idle foreign lease prices occupancy 0 after the replay and the
    rejected small prompt flips to admit."""
    log = tmp_path / "proxy.log"
    log.write_text(
        _admit_local("09:59:50", "occ")
        + _stream_started("09:59:51", "occ")
        + _stream_finished("09:59:55", "occ")
        + _lease_renewed("09:59:56", "occ")
        + _guard("10:00:00", "newcomer", occupancy=41.3, hold=41.3, busy=1)
        + _line(
            "10:00:01",
            "Fallback triggered for model=x, from=local-qwen, to=remote, "
            "reason=local_concurrency_limit session=newcomer attempt=1",
        )
    )

    result = _run(tmp_path)

    assert result["guard_lines"] == 1
    assert result["verified_idle_applied"] == 1
    assert result["admit_flips"] == 1
    assert result["eta_occupancy_before"]["max"] == 41.3
    assert result["eta_occupancy_after"]["max"] == 0.0
    assert result["eta_rejects_before"] == 1
    assert result["eta_rejects_after"] == 0
    assert result["local_concurrency_limit_bounces"] == 1
    assert result["local_concurrency_limit_bounces_after_replay"] == 1


def test_active_streaming_lease_keeps_occupancy_and_rejection(tmp_path):
    """A genuinely streaming foreign session is not verified idle: the guard
    line is replayed unchanged."""
    log = tmp_path / "proxy.log"
    log.write_text(
        _admit_local("09:59:50", "busy")
        + _stream_started("09:59:51", "busy")
        + _guard("10:00:00", "newcomer", occupancy=41.3, hold=41.3, busy=1)
    )

    result = _run(tmp_path)

    assert result["guard_lines"] == 1
    assert result["verified_idle_applied"] == 0
    assert result["admit_flips"] == 0
    assert result["eta_occupancy_before"]["max"] == 41.3
    assert result["eta_occupancy_after"]["max"] == 41.3
    assert result["eta_rejects_before"] == 1
    assert result["eta_rejects_after"] == 1


def test_released_record_is_not_a_verified_idle_lease(tmp_path):
    """A released/evicted record is absent, so nothing is excluded."""
    log = tmp_path / "proxy.log"
    log.write_text(
        _admit_local("09:59:50", "gone")
        + _stream_finished("09:59:55", "gone")
        + _lease_renewed("09:59:56", "gone")
        + _lease_released("09:59:57", "gone")
        + _guard("10:00:00", "newcomer", occupancy=41.3, hold=41.3, busy=1)
    )

    result = _run(tmp_path)

    assert result["verified_idle_applied"] == 0
    assert result["admit_flips"] == 0
    assert result["eta_occupancy_after"]["max"] == 41.3
