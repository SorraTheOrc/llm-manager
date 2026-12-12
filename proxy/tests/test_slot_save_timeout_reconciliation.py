"""A timed-out save must not leave an unseedable snapshot (LP-0MX69A1OG008IOLF).

When the proxy's save call raises a client-side ``ReadTimeout``, llama-server has
usually finished writing the file. The proxy then believed ``saved=False`` and
wrote no sidecar, so the ``.bin`` sat on disk unseedable — the residual the
sidecar reconciliation kept reporting as "unpaired, no skip line".

The reconciliation trusts the disk instead of the timeout, but only for a file
that is present, non-empty and **size-stable**, so a partially written snapshot is
never paired.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "proxy"))

from proxy import router  # noqa: E402


def test_a_stable_complete_file_is_reconciled(tmp_path):
    snapshot = tmp_path / "slot_x.bin"
    snapshot.write_bytes(b"x" * 4096)

    size = router._reconcile_timed_out_save(str(snapshot))

    assert size == 4096


def test_an_absent_file_is_not_reconciled(tmp_path):
    assert router._reconcile_timed_out_save(str(tmp_path / "missing.bin")) is None


def test_an_empty_file_is_not_reconciled(tmp_path):
    snapshot = tmp_path / "slot_empty.bin"
    snapshot.write_bytes(b"")

    assert router._reconcile_timed_out_save(str(snapshot)) is None


def test_a_growing_file_is_not_reconciled(tmp_path, monkeypatch):
    """A write still in flight must never be paired with a sidecar."""
    snapshot = tmp_path / "slot_growing.bin"
    snapshot.write_bytes(b"x" * 10)
    real_sleep = router.time.sleep

    def _grow_then_sleep(_seconds):
        snapshot.write_bytes(b"x" * 20)  # the write continued during the wait
        real_sleep(0)

    monkeypatch.setattr(router.time, "sleep", _grow_then_sleep)

    assert router._reconcile_timed_out_save(str(snapshot)) is None


def test_a_bare_basename_is_not_reconciled():
    """llama-server resolves a basename itself; the proxy must not guess a dir."""
    assert router._reconcile_timed_out_save("slot_x.bin") is None
    assert router._reconcile_timed_out_save(None) is None


def test_the_wait_is_bounded():
    """The guard must stay tiny: a save path cannot block the pipeline."""
    assert router._RECONCILE_STABILITY_SECONDS <= 1.0


def test_router_reconciles_before_declaring_a_timeout_lost():
    """The call site exists and reports both outcomes distinctly."""
    source = (REPO_ROOT / "proxy" / "proxy" / "router.py").read_text()

    assert "_reconcile_timed_out_save" in source
    assert "slot_save reconciled" in source
    assert "reason=read_timeout_but_snapshot_present" in source
    assert "slot_save abandoned" in source


def test_a_genuine_failure_is_not_reconciled(monkeypatch):
    """A non-timeout failure keeps the pre-change contract: no sidecar.

    The `TestSidecarWriterOnSave::test_failed_save_writes_no_sidecar` contract
    still holds, because reconciliation is gated on the failure CLASS being a
    timeout — not on the boolean alone.
    """
    from proxy import session as session_mod

    session_mod._set_last_slot_call_failure("save", 0, "ReadTimeout")
    assert router._save_failed_with_timeout(0) is True

    session_mod._set_last_slot_call_failure("save", 0, "HTTPStatusError")
    assert router._save_failed_with_timeout(0) is False

    session_mod._set_last_slot_call_failure("save", 0, None)  # success clears it
    assert router._save_failed_with_timeout(0) is False


def test_the_failure_class_is_per_action_and_slot(monkeypatch):
    from proxy import session as session_mod

    session_mod._set_last_slot_call_failure("save", 1, "ConnectTimeout")
    assert router._save_failed_with_timeout(1) is True
    # A different slot is untouched by slot 1's failure.
    assert router._save_failed_with_timeout(0) is False
    session_mod._set_last_slot_call_failure("save", 1, None)
