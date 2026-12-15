"""Per-turn virtual-slot scheduler with a bounded LRU snapshot pool.

LP-0MXNUGC3H006THEC (epic LP-0MXNUFNZM003YTA9, step 4). This module pins the
six acceptance criteria of the item:

* **AC1** — a session's slot is released and snapshotted at turn end and
  restored into *any* free physical slot on its next turn when the predicted
  cache hit clears the break-even threshold; at least four sessions interleave
  locally over the two physical slots without per-session lease starvation
  (:class:`TestPerTurnInterleaving` and the turn-end lease release in
  :class:`TestProxyWiring`).
* **AC2** — the snapshot pool is bounded by LRU and a configured disk budget,
  pruning is tested and leaves no orphan ``.ratio.json`` sidecar
  (:class:`TestSnapshotPool`).
* **AC3** — restore misses, failures and hybrid-attention invalidations fall
  back to cold prefill with no thrash (a break-even gate plus a per-session
  cooldown) (:class:`TestRestoreGate`).
* **AC4** — the 2-slot x 655,360 geometry is unchanged and a returning session
  keeps retention priority without starving neighbours
  (:class:`TestConfiguration` / :class:`TestPerTurnInterleaving`).
* **AC5** — the pool bake-off re-run (busy gate fixed) is committed with its
  go/no-go evidence (``proxy/tests/virtual_slot_bakeoff.py`` and its tests).
* **AC6** — these end-to-end tests cover swap/save/restore interleaving,
  LRU/disk-cap pruning, restore failure/invalidation fallback and fairness.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import proxy.router as router
import proxy.router_helpers as helpers
import pytest

from proxy import session as session_mod
from proxy import slot_cache_ratio
from proxy import virtual_slot_scheduler as vss

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _reset_scheduler():
    vss.reset_scheduler()
    yield
    vss.reset_scheduler()


def _server_config(tmp_path: Path | None = None, **server_overrides) -> dict:
    server = {
        "session_virtual_slot_enabled": True,
        "session_virtual_slot_pool_size": 8,
        "session_slot_pool_size": 2,
        "local_model_ctx_size": 655_360,
        "session_snapshot_pool_max_gib": 20,
        "session_snapshot_restore_min_cached_ratio": 0.05,
        "session_snapshot_restore_cooldown_seconds": 300,
        "session_snapshot_retention_priority_seconds": 900,
    }
    if tmp_path is not None:
        server["session_slot_save_path"] = str(tmp_path / "slot-cache")
        Path(server["session_slot_save_path"]).mkdir(parents=True, exist_ok=True)
    server.update(server_overrides)
    return {"server": server}


def _scheduler(tmp_path: Path, **server_overrides) -> vss.VirtualSlotScheduler:
    scheduler = vss.get_scheduler(_server_config(tmp_path, **server_overrides))
    assert scheduler is not None
    return scheduler


def _write_snapshot(
    directory: Path,
    session_id: str,
    *,
    cached_tokens: int,
    prompt_tokens: int | None = None,
    size_bytes: int = 2048,
) -> Path:
    """Write a snapshot ``.bin`` and its ``.ratio.json`` sidecar pair."""
    directory.mkdir(parents=True, exist_ok=True)
    snapshot = directory / f"slot_{session_id}.bin"
    snapshot.write_bytes(b"x" * size_bytes)
    written = slot_cache_ratio.write_slot_ratio_sidecar(
        snapshot,
        session_id=session_id,
        model="Qwen",
        cached_tokens=cached_tokens,
        prompt_tokens=prompt_tokens or cached_tokens,
        messages=[{"role": "user", "content": "hello"}],
    )
    assert written
    return snapshot


def _sidecar_path(snapshot: Path) -> Path:
    return slot_cache_ratio.sidecar_path(snapshot)


def _fake_server(config: dict) -> SimpleNamespace:
    """Minimal real server state for the router cleanup / lease helpers."""
    return SimpleNamespace(
        active_queries=0,
        active_queries_lock=asyncio.Lock(),
        per_model_queries={},
        per_model_queries_lock=asyncio.Lock(),
        local_active_queries=0,
        local_active_queries_lock=asyncio.Lock(),
        local_dispatch_records={},
        local_dispatch_records_lock=asyncio.Lock(),
        local_generating_queries=0,
        local_generating_queries_lock=asyncio.Lock(),
        local_generating_sessions=set(),
        local_prefill_in_flight={},
        local_prefill_in_flight_lock=asyncio.Lock(),
        config=config,
        logger=MagicMock(),
    )


def _logged(srv: SimpleNamespace) -> str:
    calls = []
    for method in ("info", "warning", "debug", "error"):
        for call in getattr(srv.logger, method).call_args_list:
            template = str(call.args[0]) if call.args else ""
            args = call.args[1:]
            if args and "%" in template:
                try:
                    calls.append(template % args)
                    continue
                except (TypeError, ValueError):
                    pass
            calls.append(template + " " + " ".join(str(a) for a in args))
    return "\n".join(calls)


# ---------------------------------------------------------------------------
# AC4: configuration and geometry
# ---------------------------------------------------------------------------


class TestConfiguration:
    def test_disabled_when_the_key_is_absent(self):
        cfg = vss.resolve_scheduler_config({"server": {"session_slot_pool_size": 2}})
        assert cfg.enabled is False
        assert vss.get_scheduler({"server": {"session_slot_pool_size": 2}}) is None
        decision = vss.gate_restore(
            "sess-a", "/tmp/slot_sess-a.bin", 10_000, {"server": {}}
        )
        assert decision.restore is True
        assert decision.reason == "disabled"

    def test_defaults_and_clamps(self, tmp_path):
        cfg = vss.resolve_scheduler_config(
            _server_config(
                tmp_path,
                session_virtual_slot_pool_size=0,
                session_snapshot_pool_max_gib=0,
                session_snapshot_restore_min_cached_ratio=4.0,
            )
        )
        assert cfg.enabled is True
        assert cfg.virtual_slots == 1  # clamped to a usable minimum
        assert cfg.snapshot_max_bytes == int(20.0 * 1024**3)
        assert cfg.restore_min_cached_ratio == 1.0

    def test_geometry_is_unchanged_2_slots_x_655360(self, tmp_path):
        config = _server_config(tmp_path)
        summary = vss.geometry_summary(config)
        assert summary == {
            "physical_slots": 2,
            "total_context_tokens": 655_360,
            "per_slot_context_tokens": 327_680,
        }
        scheduler = _scheduler(tmp_path, session_virtual_slot_pool_size=8)
        # The scheduler multiplexes logical slots; it never widens the geometry.
        assert scheduler.physical_slots == 2
        assert scheduler.virtual_slots == 8

    def test_shipped_config_documents_the_feature_with_unchanged_geometry(self):
        text = (REPO_ROOT / "proxy" / "config.yaml").read_text(encoding="utf-8")
        for key in (
            "session_virtual_slot_enabled: true",
            "session_virtual_slot_pool_size: 8",
            "session_snapshot_pool_max_gib: 20",
            "session_snapshot_restore_min_cached_ratio: 0.05",
            "session_snapshot_restore_cooldown_seconds: 300",
            "session_snapshot_retention_priority_seconds: 900",
        ):
            assert key in text
        assert "session_slot_pool_size: 2" in text
        assert "local_model_ctx_size: 655360" in text


# ---------------------------------------------------------------------------
# AC3: restore break-even gate
# ---------------------------------------------------------------------------


class TestRestoreGate:
    def test_break_even_prices_restore_cost_against_cold_prefill(self, tmp_path):
        cfg = vss.resolve_scheduler_config(_server_config(tmp_path))
        # Economic term dominates a tiny prompt: 0.09 s * 156 tok/s / 100.
        assert vss.break_even_cached_ratio(100, cfg) == pytest.approx(0.1404)
        # The configured floor dominates a normal prompt.
        assert vss.break_even_cached_ratio(10_000, cfg) == pytest.approx(0.05)

    def test_restore_skipped_below_break_even(self, tmp_path, caplog):
        caplog.set_level(logging.INFO, logger="llama-proxy")
        config = _server_config(tmp_path)
        snapshot = _write_snapshot(
            Path(config["server"]["session_slot_save_path"]),
            "sess-cold",
            cached_tokens=100,
        )
        decision = vss.gate_restore("sess-cold", snapshot, 10_000, config)
        assert decision.restore is False
        assert decision.reason == "below_break_even"
        assert decision.predicted_ratio < decision.break_even_ratio
        assert "slot_restore_skipped session=sess-col" in caplog.text
        assert "reason=below_break_even" in caplog.text

    def test_restore_allowed_above_break_even(self, tmp_path):
        config = _server_config(tmp_path)
        snapshot = _write_snapshot(
            Path(config["server"]["session_slot_save_path"]),
            "sess-warm",
            cached_tokens=9_000,
        )
        decision = vss.gate_restore("sess-warm", snapshot, 10_000, config)
        assert decision.restore is True
        assert decision.reason == "above_break_even"

    def test_a_snapshot_without_a_sidecar_has_no_prediction(self, tmp_path):
        config = _server_config(tmp_path)
        snapshot = Path(config["server"]["session_slot_save_path"]) / "slot_x.bin"
        snapshot.write_bytes(b"x" * 16)
        decision = vss.gate_restore("sess-x", snapshot, 10_000, config)
        assert decision.restore is False
        assert decision.reason == "no_prediction"

    def test_failed_restore_arms_a_cooldown(self, tmp_path):
        scheduler = _scheduler(tmp_path)
        gate = scheduler.gate
        assert gate.note_restore_outcome("sess-a", restored=False, now=100.0) == "failed"
        decision = gate.should_restore(
            "sess-a",
            "slot_sess-a.bin",
            10_000,
            server_config=_server_config(tmp_path),
            now=101.0,
        )
        assert decision.restore is False
        assert decision.reason == "restore_cooldown"
        # The cooldown expires and the gate prices the restore again.
        later = gate.should_restore(
            "sess-a",
            "slot_sess-a.bin",
            10_000,
            server_config=_server_config(tmp_path),
            now=500.0,
        )
        assert later.reason != "restore_cooldown"

    def test_invalidated_restore_drops_the_snapshot_and_cools_down(
        self, tmp_path, caplog
    ):
        caplog.set_level(logging.INFO, logger="llama-proxy")
        config = _server_config(tmp_path)
        scheduler = _scheduler(tmp_path)
        snapshot = _write_snapshot(
            Path(config["server"]["session_slot_save_path"]),
            "sess-inv",
            cached_tokens=9_000,
        )
        vss.note_snapshot_saved("sess-inv", snapshot, config)
        vss.note_restore_outcome("sess-inv", restored=True, server_config=config)

        outcome = vss.note_measured_turn(
            "sess-inv", cached_tokens=0, prompt_tokens=10_000, server_config=config
        )

        assert outcome == "invalidated"
        assert "sess-inv" not in scheduler.pool
        assert not snapshot.exists()
        assert not _sidecar_path(snapshot).exists()
        assert scheduler.gate.in_cooldown("sess-inv") is True
        assert "slot_restore_invalidated session=sess-inv" in caplog.text
        assert "fallback=cold_prefill" in caplog.text

    def test_confirmed_restore_keeps_and_touches_the_snapshot(self, tmp_path):
        config = _server_config(tmp_path)
        scheduler = _scheduler(tmp_path)
        snapshot = _write_snapshot(
            Path(config["server"]["session_slot_save_path"]),
            "sess-ok",
            cached_tokens=9_000,
        )
        vss.note_snapshot_saved("sess-ok", snapshot, config)
        before = scheduler.pool.get("sess-ok").last_used
        vss.note_restore_outcome("sess-ok", restored=True, server_config=config)
        outcome = vss.note_measured_turn(
            "sess-ok", cached_tokens=9_000, prompt_tokens=10_000, server_config=config
        )
        assert outcome == "confirmed"
        assert "sess-ok" in scheduler.pool
        assert scheduler.pool.get("sess-ok").last_used >= before
        assert scheduler.gate.in_cooldown("sess-ok") is False

    def test_measured_turn_without_pending_restore_is_a_noop(self, tmp_path):
        config = _server_config(tmp_path)
        assert (
            vss.note_measured_turn(
                "sess-none", cached_tokens=0, prompt_tokens=10_000, server_config=config
            )
            == "none"
        )


# ---------------------------------------------------------------------------
# AC2: bounded LRU snapshot pool and disk budget
# ---------------------------------------------------------------------------


class TestSnapshotPool:
    def test_lru_entry_cap_evicts_the_oldest_pair(self, tmp_path):
        config = _server_config(tmp_path, session_snapshot_pool_max_entries=4)
        directory = Path(config["server"]["session_slot_save_path"])
        scheduler = _scheduler(tmp_path, session_snapshot_pool_max_entries=4)
        snapshots = []
        for index in range(6):
            snapshot = _write_snapshot(
                directory, f"sess-{index}", cached_tokens=10_000 + index
            )
            snapshots.append(snapshot)
            vss.note_snapshot_saved(f"sess-{index}", snapshot, config)
        assert sorted(scheduler.pool.session_ids()) == [
            "sess-2",
            "sess-3",
            "sess-4",
            "sess-5",
        ]
        for evicted in snapshots[:2]:
            assert not evicted.exists()
            assert not _sidecar_path(evicted).exists()
        assert sorted(directory.glob("*.ratio.json")) == sorted(
            _sidecar_path(path) for path in snapshots[2:]
        )

    def test_disk_budget_evicts_until_the_cap_is_met(self, tmp_path):
        directory = tmp_path / "slot-cache"
        directory.mkdir()
        config = _server_config(
            tmp_path, session_snapshot_pool_max_gib=2000 / 1024**3
        )
        # 2000 bytes budget: four 800-byte snapshots cannot all be retained.
        scheduler = _scheduler(tmp_path, session_snapshot_pool_max_gib=2000 / 1024**3)
        snapshots = []
        for index in range(4):
            snapshot = _write_snapshot(
                directory, f"sess-{index}", cached_tokens=10_000, size_bytes=800
            )
            snapshots.append(snapshot)
            vss.note_snapshot_saved(f"sess-{index}", snapshot, config)
        assert scheduler.pool.total_bytes <= 2000
        assert len(scheduler.pool) <= 2
        for evicted in snapshots[: len(snapshots) - len(scheduler.pool)]:
            assert not evicted.exists()
            assert not _sidecar_path(evicted).exists()

    def test_retention_priority_protects_warm_snapshots_but_never_the_bound(self):
        pool = vss.SnapshotPool(max_entries=2, max_bytes=10**9)
        pool.record("warm", "warm.bin", size_bytes=10, now=1.0, retention_priority=True)
        pool.record("cold-a", "cold-a.bin", size_bytes=10, now=2.0)
        evicted = pool.prune()
        assert evicted == []
        pool.record("cold-b", "cold-b.bin", size_bytes=10, now=3.0)
        evicted = pool.prune()
        # The priority entry survives; the oldest cold one goes.
        assert [entry.session_id for entry in evicted] == ["cold-a"]
        assert "warm" in pool
        # When every entry carries priority the oldest is still evicted, so the
        # caps always converge (priority can never make the pool unbounded).
        pool.record("warm2", "warm2.bin", size_bytes=10, now=4.0, retention_priority=True)
        pool.record("warm3", "warm3.bin", size_bytes=10, now=5.0, retention_priority=True)
        evicted = pool.prune()
        # The remaining cold entry goes first, then the oldest priority entry:
        # priority changes the order, never the bound.
        assert [entry.session_id for entry in evicted] == ["cold-b", "warm"]
        assert len(pool) == 2

    def test_orphan_sidecars_are_swept(self, tmp_path):
        directory = tmp_path / "slot-cache"
        directory.mkdir()
        paired = _write_snapshot(directory, "sess-paired", cached_tokens=10)
        orphan = directory / "slot_orphan.bin"
        orphan.write_bytes(b"x" * 8)
        assert slot_cache_ratio.write_slot_ratio_sidecar(
            orphan,
            session_id="orphan",
            model="Qwen",
            cached_tokens=10,
            prompt_tokens=10,
            messages=[],
        )
        orphan.unlink()  # the snapshot is gone; the sidecar is left behind

        removed = vss.sweep_orphan_sidecars(directory)

        assert [Path(path).name for path in removed] == ["slot_orphan.bin.ratio.json"]
        assert not _sidecar_path(orphan).exists()
        assert _sidecar_path(paired).exists()

    def test_disk_sweep_enforces_entries_and_protects_the_just_saved_file(
        self, tmp_path
    ):
        directory = tmp_path / "slot-cache"
        directory.mkdir()
        config = _server_config(tmp_path, session_snapshot_pool_max_entries=2)
        snapshots = [
            _write_snapshot(directory, f"sess-{index}", cached_tokens=10, size_bytes=64)
            for index in range(4)
        ]
        report = vss.enforce_snapshot_budget(
            directory, config, protect=snapshots[-1]
        )
        assert report["removed"] >= 2
        remaining = sorted(directory.glob("slot_*.bin"))
        assert snapshots[-1] in remaining
        assert len(remaining) <= 2
        for snapshot in directory.glob("slot_*.bin"):
            assert _sidecar_path(snapshot).exists()
        assert list(directory.glob("*.ratio.json")) == sorted(
            _sidecar_path(path) for path in remaining
        )


# ---------------------------------------------------------------------------
# AC1/AC4: per-turn interleaving and fairness
# ---------------------------------------------------------------------------


class TestPerTurnInterleaving:
    def test_four_sessions_interleave_over_two_physical_slots(self, tmp_path):
        scheduler = _scheduler(tmp_path)
        sessions = ["sess-a", "sess-b", "sess-c", "sess-d"]

        first = scheduler.acquire(sessions[0])
        second = scheduler.acquire(sessions[1])
        assert first.slot == 0 and second.slot == 1
        assert scheduler.waiting_sessions() == []
        for session in sessions[2:]:
            plan = scheduler.acquire(session)
            assert plan.action == "queue"
        assert scheduler.waiting_sessions() == ["sess-c", "sess-d"]
        assert len(scheduler.active_sessions()) == 2  # never more than the physical pool

        # Turn end frees the physical slot for the waiting neighbour.
        assert scheduler.release("sess-a").slot == 0
        admitted = scheduler.admit_next()
        assert admitted.action == "admit_free_slot"
        assert admitted.session_id == "sess-c"
        assert admitted.slot == 0

        scheduler.release("sess-b")
        admitted = scheduler.admit_next()
        assert admitted.session_id == "sess-d"
        assert admitted.slot == 1

        served = {"sess-a", "sess-b", "sess-c", "sess-d"}
        assert len(served) == 4
        assert scheduler.waiting_sessions() == []

    def test_a_returning_session_restores_into_any_free_physical_slot(self, tmp_path):
        scheduler = _scheduler(tmp_path)
        assert scheduler.acquire("sess-a").slot == 0
        assert scheduler.acquire("sess-b").slot == 1
        scheduler.release("sess-a")
        # A neighbour takes the freed slot while sess-a is between turns.
        assert scheduler.acquire("sess-c").slot == 0
        scheduler.release("sess-b")
        plan = scheduler.acquire("sess-a")
        # "any free physical slot": sess-a returns into slot 1, not its old 0.
        assert plan.action == "admit_free_slot"
        assert plan.slot == 1

    def test_returning_session_with_cache_history_keeps_priority(self, tmp_path):
        scheduler = _scheduler(tmp_path)
        scheduler.acquire("sess-a")
        scheduler.acquire("sess-b")
        # A cold newcomer waits first, then a returning session with history.
        scheduler.acquire("sess-cold")
        snapshot = _write_snapshot(tmp_path / "slot-cache", "sess-warm", cached_tokens=9_000)
        vss.note_snapshot_saved("sess-warm", snapshot, _server_config(tmp_path))
        scheduler.acquire("sess-warm")
        assert scheduler.waiting_sessions() == ["sess-cold", "sess-warm"]

        scheduler.release("sess-a")
        admitted = scheduler.admit_next()
        assert admitted.session_id == "sess-warm"  # retention priority
        assert scheduler.waiting_skips["sess-cold"] == 1

        # The skipped neighbour ages past priority on the very next grant.
        scheduler.release("sess-b")
        admitted = scheduler.admit_next()
        assert admitted.session_id == "sess-cold"
        assert scheduler.starvation_grants == 1

    def test_neighbours_are_served_within_a_bounded_number_of_grants(self, tmp_path):
        scheduler = _scheduler(tmp_path)
        scheduler.acquire("sess-live-a")
        scheduler.acquire("sess-live-b")
        for session in ("sess-p1", "sess-p2", "sess-cold"):
            scheduler.acquire(session)
        for session in ("sess-p1", "sess-p2"):
            scheduler._note_cache_history(session)

        # A stream of priority waiters re-queueing every turn cannot starve the
        # cold neighbour: aging forces it a grant within max_priority_skips+1.
        grants: list[str] = []
        for _ in range(6):
            chosen = scheduler.select_next_waiter()
            assert chosen
            grants.append(chosen)
            # The granted session's turn ends and it returns; the two live
            # streams still own every physical slot, so it queues again.
            assert scheduler.acquire(chosen).action == "queue"
        assert "sess-cold" in grants
        assert grants.index("sess-cold") <= scheduler.cfg.max_priority_skips + len(
            ("sess-p1", "sess-p2")
        )
        assert scheduler.starvation_grants >= 1

    def test_virtual_session_table_and_pool_are_bounded(self, tmp_path):
        config = _server_config(tmp_path, session_virtual_slot_pool_size=4)
        scheduler = _scheduler(tmp_path, session_virtual_slot_pool_size=4)
        directory = Path(config["server"]["session_slot_save_path"])
        snapshots = []
        for index in range(6):
            snapshot = _write_snapshot(directory, f"sess-{index}", cached_tokens=10)
            snapshots.append(snapshot)
            vss.note_snapshot_saved(f"sess-{index}", snapshot, config)
        assert len(scheduler.pool) <= 4
        assert len(scheduler._sessions) <= 4
        for snapshot in snapshots[:2]:
            assert not snapshot.exists()


# ---------------------------------------------------------------------------
# AC1/AC3: proxy wiring (gate, save registration, turn-end lease release)
# ---------------------------------------------------------------------------


class TestProxyWiring:
    def test_restore_gate_skips_the_http_call_below_break_even(
        self, tmp_path, monkeypatch
    ):
        config = _server_config(tmp_path)
        snapshot = _write_snapshot(
            Path(config["server"]["session_slot_save_path"]),
            "sess-cold",
            cached_tokens=10,
        )
        call = AsyncMock(return_value=True)
        monkeypatch.setattr(session_mod, "_call_slot_endpoint", call)

        restored = asyncio.run(
            session_mod._restore_slot_snapshot(
                8080,
                0,
                str(snapshot),
                3.0,
                session_id="sess-cold",
                server_config=config["server"],
                estimated_tokens=10_000,
            )
        )

        assert restored is False
        call.assert_not_awaited()

    def test_restore_gate_allows_and_touches_the_pool_above_break_even(
        self, tmp_path, monkeypatch
    ):
        config = _server_config(tmp_path)
        snapshot = _write_snapshot(
            Path(config["server"]["session_slot_save_path"]),
            "sess-warm",
            cached_tokens=9_000,
        )
        vss.note_snapshot_saved("sess-warm", snapshot, config)
        scheduler = vss.get_scheduler(config)
        call = AsyncMock(return_value=True)
        monkeypatch.setattr(session_mod, "_call_slot_endpoint", call)

        restored = asyncio.run(
            session_mod._restore_slot_snapshot(
                8080,
                1,
                str(snapshot),
                3.0,
                session_id="sess-warm",
                server_config=config["server"],
                estimated_tokens=10_000,
            )
        )

        assert restored is True
        call.assert_awaited_once()
        assert scheduler.pool.get("sess-warm") is not None
        assert scheduler.gate._states["sess-warm"].pending_restore is True

    def test_snapshot_save_is_registered_in_the_bounded_pool(
        self, tmp_path, monkeypatch
    ):
        config = _server_config(tmp_path, session_snapshot_pool_max_entries=2)
        directory = Path(config["server"]["session_slot_save_path"])
        saved_paths = []

        async def _fake_save(llama_port, slot_id, filename, timeout, **kwargs):
            saved_paths.append(filename)
            Path(filename).write_bytes(b"x" * 128)
            slot_cache_ratio.write_slot_ratio_sidecar(
                filename,
                session_id=kwargs.get("session_id"),
                model="Qwen",
                cached_tokens=10_000,
                prompt_tokens=10_000,
                messages=[],
            )
            return True

        monkeypatch.setattr(session_mod, "_save_slot_snapshot", _fake_save)
        monkeypatch.setattr(
            session_mod,
            "_srv",
            lambda: SimpleNamespace(
                current_model="Qwen", logger=MagicMock(), config=config
            ),
        )
        scheduler = vss.get_scheduler(config)

        for index in range(3):
            session_id = f"sess-{index}"
            filename = directory / f"slot_{session_id}.bin"
            asyncio.run(
                session_mod.save_slot_on_turn_completion(
                    session_id,
                    config["server"],
                    plan=(index % 2, str(filename), 3.0),
                    now=1000.0 + index,
                )
            )

        assert len(scheduler.pool) == 2
        assert sorted(scheduler.pool.session_ids()) == ["sess-1", "sess-2"]
        assert len(list(directory.glob("slot_*.bin"))) == 2
        assert len(list(directory.glob("*.ratio.json"))) == 2

    def test_turn_end_releases_the_explicit_lease_when_enabled(self, tmp_path):
        config = _server_config(tmp_path)
        srv = _fake_server(config)
        session = "sess-explicit"
        backend = "local-qwen3"

        acquired, _owner, _count, _retry = asyncio.run(
            helpers._try_acquire_local_dispatch(
                srv, 2, session, backend, model_name="qwen3", request=None
            )
        )
        assert acquired is True
        assert session in {
            key[1] if isinstance(key, tuple) else key
            for key in srv.local_dispatch_records
        }

        asyncio.run(
            router._cleanup_after_request(
                srv,
                session,
                session_explicit=True,
                model_name="qwen3",
                backend=backend,
            )
        )

        # Per-turn lease: no per-session post-stream hold survives the turn.
        assert srv.local_dispatch_records == {}
        assert "reason=virtual_slot_turn_end" in _logged(srv)

    def test_turn_end_keeps_the_lease_when_the_scheduler_is_disabled(self, tmp_path):
        config = _server_config(tmp_path, session_virtual_slot_enabled=False)
        srv = _fake_server(config)
        session = "sess-explicit"
        backend = "local-qwen3"

        asyncio.run(
            helpers._try_acquire_local_dispatch(
                srv, 2, session, backend, model_name="qwen3", request=None
            )
        )
        asyncio.run(
            router._cleanup_after_request(
                srv,
                session,
                session_explicit=True,
                model_name="qwen3",
                backend=backend,
            )
        )

        # Pre-change behaviour: the inactive lease is retained for the
        # post-stream cooldown window.
        assert len(srv.local_dispatch_records) == 1
        record = next(iter(srv.local_dispatch_records.values()))
        assert record["active"] is False
        assert "reason=virtual_slot_turn_end" not in _logged(srv)

    def test_measured_turn_helper_invalidates_through_the_pool(self, tmp_path):
        config = _server_config(tmp_path)
        scheduler = _scheduler(tmp_path)
        snapshot = _write_snapshot(
            Path(config["server"]["session_slot_save_path"]),
            "sess-inv2",
            cached_tokens=9_000,
        )
        vss.note_snapshot_saved("sess-inv2", snapshot, config)
        vss.note_restore_outcome("sess-inv2", restored=True, server_config=config)

        outcome = vss.note_measured_turn(
            "sess-inv2", cached_tokens=0, prompt_tokens=10_000, server_config=config
        )

        assert outcome == "invalidated"
        assert "sess-inv2" not in scheduler.pool
        assert not snapshot.exists()
        assert not _sidecar_path(snapshot).exists()
        assert scheduler.gate.in_cooldown("sess-inv2")

    def test_scheduler_config_rebuilds_on_a_config_change(self, tmp_path):
        first = _scheduler(tmp_path, session_virtual_slot_pool_size=8)
        assert first.virtual_slots == 8
        second = _scheduler(tmp_path, session_virtual_slot_pool_size=4)
        assert second is not first
        assert second.virtual_slots == 4
