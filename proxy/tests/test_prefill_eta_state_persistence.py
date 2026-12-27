"""Prefill-ETA calibration survives a proxy restart (LP-0MXRHA4W70039U80).

The 2026-12-17 00:53:16 restart wiped the calibration windows that live only in
process memory (``_samples`` / ``_contended_samples`` / ``_cold_samples`` in
``proxy/proxy/prefill_eta.py``) and the process came back with
``prefill_eta_samples`` 62–200 → 0, ``prefill_eta_calibrated`` true → false,
``deadline_capacity_calibrated`` true → false, ``deadline_capacity_tokens``
109,484 → **46,153** (the uncalibrated default prior 3.9 ms/token at the
shipped 180 s deadline — see :data:`INCIDENT_DEADLINE_CAPACITY_TOKENS`) and the
idle ``prefill_eta_seconds`` 22–26 s → **97.5–119 s** with a new ``cold`` rate
bucket. Dispatchers' 9,600-token admission probes were then refused, so idle
GPU capacity sat unused for hours.

The fix persisted here: the calibration snapshot is written to a state file
(next to ``proxy/provider-state.json``) and reloaded at startup, and — when no
snapshot exists — the uncalibrated cold prior stays **bounded** so a fresh
process cannot price a dispatch probe as a >deadline wait.

AC mapping:
- AC1  restart survival: the windows and the derived calibration/status fields
       are restored from the snapshot;
- AC2  bounded cold prior: with no snapshot, an idle-slot
       ``/llama/local/reserve`` probe (``estimated_tokens=9600``) is admitted,
       never refused ``prefill_eta_exceeds_deadline``;
- AC3  regression tests for both (this module);
- AC4  the incident's recognisable values are pinned as named constants
       (:data:`INCIDENT_DEADLINE_CAPACITY_TOKENS`,
       :data:`INCIDENT_IDLE_PREFILL_ETA_SECONDS`).
"""

from __future__ import annotations

import json

import pytest

from proxy import admission_reserve, prefill_eta

#: The model every row prices (matches the shipped local model name).
MODEL = "Qwen"
#: The dispatcher admission probe size from the incident.
PROBE_TOKENS = 9_600

# ---------------------------------------------------------------------------
# AC4 — the incident's recognisable values (2026-12-17 00:53:16 restart)
# ---------------------------------------------------------------------------

#: ``deadline_capacity_tokens`` the proxy published after the restart:
#: ``floor(180 s * 1000 / 3.9 ms/token)`` — the uncalibrated default prior.
INCIDENT_DEADLINE_CAPACITY_TOKENS = 46_153
#: Idle ``prefill_eta_seconds`` after the restart (reference prompt, cold prior):
#: the observed 100–119 s band, of which 97.5 s is the shipped-config figure.
INCIDENT_IDLE_PREFILL_ETA_SECONDS = (97.5, 119.0)
#: ``prefill_eta_seconds`` while the calibration survived (22–26 s band).
CALIBRATED_IDLE_PREFILL_ETA_SECONDS = (22.0, 26.0)
#: The shipped ``local_prefill_deadline_seconds`` the incident was priced with.
INCIDENT_PREFILL_DEADLINE_SECONDS = 180.0


def _cfg(**server_overrides) -> dict:
    """A config carrying the incident's shipped guard settings.

    Only the keys that govern the published ETA and the admission bound are
    set; everything else keeps the module defaults so a row cannot be
    accidentally satisfied by an unrelated knob.
    """
    server = {
        "local_admission_guard_policy": "reject",
        "local_admission_guard_min_samples": 5,
        "local_prefill_deadline_seconds": INCIDENT_PREFILL_DEADLINE_SECONDS,
        "local_admission_guard_budget_safety_fraction": 0.95,
        "local_cold_prefill_budget_tokens": 25_000,
        "contention_queue_max_wait_seconds": 30,
    }
    server.update(server_overrides)
    return {"server": server}


def _calibrate(model: str = MODEL, rate: float = 1.25) -> None:
    """Seed a *calibrated* solitary window at *rate* ms/token.

    The fitted rate (with the 1.2 conservatism factor) prices the reference
    prompt inside the calibrated 22–26 s band; a restart that restores the
    snapshot must publish that band, not the 97.5–119 s cold prior.
    """
    for _ in range(6):
        prefill_eta.record_dispatch_sample(
            model, 16_000, 0.0, 16_000 * rate, contended=False
        )


def _seed_cold(model: str = MODEL, rate: float = 3.9) -> None:
    """Seed a *calibrated* cold window (the deadline-capacity basis)."""
    for _ in range(6):
        prefill_eta.record_cold_measured_sample(
            model, 60_000, 0.0, 60_000, 60_000 * rate
        )


@pytest.fixture(autouse=True)
def _isolate_state(tmp_path, monkeypatch):
    """Point the snapshot at a per-test file and reset the windows.

    The env override is honoured through :func:`configure_calibration_state`,
    so no test can ever touch the real ``proxy/prefill-eta-state.json``.
    """
    monkeypatch.setenv(
        prefill_eta.PREFILL_ETA_STATE_FILE_ENV, str(tmp_path / "state.json")
    )
    prefill_eta.reset()
    prefill_eta.configure_calibration_state(
        prefill_eta.default_calibration_state_file()
    )
    yield
    prefill_eta.configure_calibration_state(None)
    prefill_eta.reset()


def _status(config: dict, **slots) -> dict:
    return prefill_eta.status_estimate(config, MODEL, **slots)


# ---------------------------------------------------------------------------
# AC1 — restart survival
# ---------------------------------------------------------------------------

class TestRestartSurvival:
    def test_calibrated_status_survives_a_restart(self, tmp_path):
        """AC1: the published calibration is restored, not recomputed cold."""
        prefill_eta.reset()
        _calibrate()
        _seed_cold()
        before = _status(_cfg(), total_slots=2, available_slots=2, active_queries=0)
        assert before["prefill_eta_calibrated"] is True
        assert before["deadline_capacity_calibrated"] is True
        assert before["prefill_eta_samples"] >= 5

        prefill_eta.save_calibration_state(force=True)
        # A restart: every window is gone from process memory.
        prefill_eta.reset()
        after_reset = _status(_cfg(), total_slots=2, available_slots=2, active_queries=0)
        assert after_reset["prefill_eta_calibrated"] is False
        assert after_reset["prefill_eta_samples"] == 0

        restored = prefill_eta.load_calibration_state()

        after = _status(_cfg(), total_slots=2, available_slots=2, active_queries=0)
        assert restored[0] > 0 and restored[1] > 0
        assert after["prefill_eta_calibrated"] is True, (
            "a restart must not reset the admission guard to an uncalibrated "
            "cold prior"
        )
        assert after["deadline_capacity_calibrated"] is True
        assert after["prefill_eta_samples"] == before["prefill_eta_samples"]
        # The published numbers are the calibrated ones, byte-for-byte: the
        # snapshot restores the samples, so the fit is identical.
        assert after["prefill_eta_rate_bucket"] == before["prefill_eta_rate_bucket"]
        assert after["deadline_capacity_tokens"] == before["deadline_capacity_tokens"]
        assert after["prefill_eta_seconds"] == before["prefill_eta_seconds"]

    def test_restored_idle_eta_is_the_calibrated_band_not_the_cold_prior(self):
        """AC1: the restored reference ETA stays in the 22–26 s band."""
        _calibrate(rate=1.25)
        prefill_eta.save_calibration_state(force=True)
        prefill_eta.reset()
        prefill_eta.load_calibration_state()

        eta = _status(
            _cfg(), total_slots=2, available_slots=2, active_queries=0
        )["prefill_eta_seconds"]

        low, high = CALIBRATED_IDLE_PREFILL_ETA_SECONDS
        assert eta is not None
        assert low <= eta <= high, (
            f"a restored process must price the reference prompt inside the "
            f"calibrated {low}-{high} s band, not the cold prior "
            f"({INCIDENT_IDLE_PREFILL_ETA_SECONDS})"
        )

    def test_cold_and_contended_windows_round_trip(self, tmp_path):
        """AC1: all three windows and the reference history are restored."""
        _calibrate()
        for _ in range(6):
            prefill_eta.record_dispatch_sample(
                MODEL, 16_000, 0.0, 16_000 * 3.0, contended=True
            )
        _seed_cold()
        prefill_eta.record_dispatch_sample(MODEL, 9_600, 0.5, 400.0)
        prefill_eta.save_calibration_state(force=True)

        prefill_eta.reset()
        assert not prefill_eta._samples
        assert not prefill_eta._contended_samples
        assert not prefill_eta._cold_samples
        assert not prefill_eta._recent_prompt_tokens

        prefill_eta.load_calibration_state()

        assert prefill_eta._samples and prefill_eta._contended_samples
        assert prefill_eta._cold_samples
        # The reference history (published as ``prefill_eta_reference_tokens``)
        # survives too, so the status payload keeps its own reference size.
        assert prefill_eta._recent_prompt_tokens.get(MODEL)
        assert prefill_eta._last_prompt_tokens.get(MODEL) == 9_600

    def test_snapshot_is_throttled_and_force_writes_immediately(self, tmp_path):
        """A dispatch flood cannot hammer the disk; a snapshot still lands."""
        _calibrate()
        # The recorders already wrote the snapshot; a manual save inside the
        # throttle window is a no-op and the file keeps the written content.
        path = prefill_eta.default_calibration_state_file()
        first = json.loads(path.read_text("utf-8"))
        prefill_eta.record_dispatch_sample(MODEL, 16_000, 0.0, 25_000.0)
        assert prefill_eta.save_calibration_state() is False
        assert json.loads(path.read_text("utf-8")) == first
        # A forced snapshot picks up the new sample.
        assert prefill_eta.save_calibration_state(force=True) is True
        second = json.loads(path.read_text("utf-8"))
        assert second["samples"] != first["samples"]

    def test_recording_a_sample_persists_it_without_an_explicit_save(self):
        """AC1: the snapshot is maintained by the recorders themselves."""
        _calibrate()
        prefill_eta.record_dispatch_sample(MODEL, 16_000, 0.0, 25_000.0)

        path = prefill_eta.default_calibration_state_file()
        assert path.exists(), "a recorded sample must reach the snapshot file"

    def test_startup_restore_is_wired_into_the_startup_path(self):
        """AC1: the proxy actually reloads the snapshot at startup."""
        import inspect

        from proxy import server as server_mod

        source = inspect.getsource(server_mod._startup_launch_persistence_tasks)
        assert "_startup_restore_prefill_eta_calibration()" in source

    def test_startup_restore_never_raises(self, monkeypatch):
        """A bad snapshot must never block proxy startup."""
        from proxy import server as server_mod

        def _boom(*_args, **_kwargs):
            raise RuntimeError("unreadable state file")

        monkeypatch.setattr(prefill_eta, "load_calibration_state", _boom)
        assert server_mod._startup_restore_prefill_eta_calibration() == (0, 0)


# ---------------------------------------------------------------------------
# AC1 — snapshot hygiene (corruption tolerance)
# ---------------------------------------------------------------------------

class TestSnapshotHygiene:
    @pytest.mark.parametrize(
        "payload",
        [
            "not json at all",
            "[]",
            "{}",
            json.dumps({"version": 999}),
            json.dumps({"version": prefill_eta.CALIBRATION_STATE_VERSION}),
        ],
    )
    def test_unusable_snapshot_restores_nothing(self, tmp_path, payload):
        prefill_eta.reset()
        _calibrate()
        prefill_eta.save_calibration_state(force=True)
        path = prefill_eta.default_calibration_state_file()
        path.write_text(payload, encoding="utf-8")
        prefill_eta.reset()

        assert prefill_eta.load_calibration_state() == (0, 0)
        assert not prefill_eta._samples

    def test_missing_snapshot_is_a_clean_start(self, tmp_path):
        prefill_eta.reset()

        assert prefill_eta.load_calibration_state(tmp_path / "absent.json") == (0, 0)

    def test_malformed_entries_are_skipped_while_valid_ones_survive(self):
        """One corrupt row must not discard a whole calibrated window."""
        prefill_eta.reset()
        _calibrate()
        prefill_eta.save_calibration_state(force=True)
        path = prefill_eta.default_calibration_state_file()
        raw = json.loads(path.read_text(encoding="utf-8"))
        bucket = next(iter(raw["samples"][MODEL]))
        raw["samples"][MODEL][bucket] = [
            ["nope", None, "x"],
            [0, 16_000, -1.0],
            [0, 16_000, 25_000.0],
        ]
        path.write_text(json.dumps(raw), encoding="utf-8")

        prefill_eta.reset()
        prefill_eta.load_calibration_state()

        restored = list(prefill_eta._samples[(MODEL, int(bucket))])
        assert restored == [(0, 16_000, 25_000.0)]

    def test_no_state_file_configured_disables_persistence(self):
        """The library default writes nothing (a test cannot leak a file)."""
        prefill_eta.configure_calibration_state(None)
        prefill_eta.reset()

        assert prefill_eta.save_calibration_state() is False
        assert prefill_eta.load_calibration_state() == (0, 0)
        prefill_eta.record_dispatch_sample(MODEL, 16_000, 0.0, 25_000.0)
        assert not prefill_eta.default_calibration_state_file().exists()

    def test_env_override_selects_the_snapshot_path(self, tmp_path, monkeypatch):
        target = tmp_path / "elsewhere.json"
        monkeypatch.setenv(prefill_eta.PREFILL_ETA_STATE_FILE_ENV, str(target))
        assert prefill_eta.default_calibration_state_file() == target


# ---------------------------------------------------------------------------
# AC2 — bounded uncalibrated cold prior
# ---------------------------------------------------------------------------

class TestBoundedColdPrior:
    def test_idle_dispatch_probe_is_not_refused_on_a_cold_start(self):
        """AC2: the incident's probe is admitted with no snapshot at all."""
        prefill_eta.reset()

        status, payload = admission_reserve.reserve(
            {"estimated_tokens": PROBE_TOKENS, "priority": "high", "dry_run": True},
            _cfg(),
            model=MODEL,
            busy_slots=0,
            in_flight_prefills=0,
            total_slots=2,
        )

        assert payload["reason"] != "prefill_eta_exceeds_deadline"
        assert status == 200 and payload["admit"] is True
        assert payload["projected_wait_s"] < INCIDENT_PREFILL_DEADLINE_SECONDS

    def test_cold_start_prior_is_bounded_by_the_deadline(self):
        """AC2: the uncalibrated prior cannot price a probe past the deadline."""
        prefill_eta.reset()

        capacity = prefill_eta.deadline_capacity(MODEL, PROBE_TOKENS, _cfg())
        eta, coeffs = prefill_eta.estimate_prefill_seconds(
            MODEL, PROBE_TOKENS, 0.0, _cfg()
        )

        assert coeffs.calibrated is False
        # The default prior is the shipped bounded value ...
        assert coeffs.prefill_ms_per_token == prefill_eta.DEFAULT_PREFILL_MS_PER_TOKEN
        # ... so the probe is a small fraction of what the deadline affords,
        # and the reference prompt still prices inside the deadline.
        assert capacity.tokens is not None
        assert PROBE_TOKENS < capacity.tokens
        assert eta < INCIDENT_PREFILL_DEADLINE_SECONDS

    def test_an_uncalibrated_process_never_refuses_on_its_own_price(self):
        """AC2: fail-open — the cold prior may only admit, never refuse.

        The flat cold-prefill token cap (``local_cold_prefill_budget_tokens``)
        is deliberately calibration-independent and out of scope here, so the
        sweep stays below it.
        """
        prefill_eta.reset()

        for priority in ("high", "default", "low"):
            for tokens in (1_000, PROBE_TOKENS, 24_000):
                decision = prefill_eta.evaluate_admission(
                    _cfg(),
                    MODEL,
                    tokens,
                    0.0,
                    priority,
                    busy_slots=0,
                    in_flight_prefills=0,
                    residency_measured=False,
                )
                assert decision.admit is True, (
                    f"uncalibrated cold prior refused {tokens} tokens at "
                    f"priority={priority}: {decision.reason}"
                )
                assert decision.calibrated is False

    def test_the_cold_start_capacity_is_the_incident_figure(self):
        """AC4: the recognisable 46,153-token uncalibrated capacity."""
        prefill_eta.reset()

        capacity = prefill_eta.deadline_capacity(MODEL, PROBE_TOKENS, _cfg())

        assert capacity.tokens == INCIDENT_DEADLINE_CAPACITY_TOKENS
        assert capacity.calibrated is False, (
            "an uncalibrated capacity is informational and never enforced"
        )
        assert capacity.cold_ms_per_token == prefill_eta.DEFAULT_PREFILL_MS_PER_TOKEN

    def test_restored_calibration_beats_the_cold_prior(self):
        """AC1+AC2: a restored process prices the probe from its own history."""
        _calibrate(rate=1.6)
        _seed_cold()
        prefill_eta.save_calibration_state(force=True)
        prefill_eta.reset()
        assert (
            _status(_cfg(), total_slots=2, available_slots=2)["prefill_eta_seconds"]
            is not None
        )
        cold_start_eta, _ = prefill_eta.estimate_prefill_seconds(
            MODEL, PROBE_TOKENS, 0.0, _cfg()
        )

        prefill_eta.load_calibration_state()

        restored_eta, coeffs = prefill_eta.estimate_prefill_seconds(
            MODEL, PROBE_TOKENS, 0.0, _cfg()
        )
        assert coeffs.calibrated is True
        assert restored_eta < cold_start_eta
