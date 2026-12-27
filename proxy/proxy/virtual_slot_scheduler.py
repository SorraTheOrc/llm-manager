"""Per-turn virtual-slot scheduler with a bounded LRU session snapshot pool.

LP-0MXNUGC3H006THEC (epic LP-0MXNUFNZM003YTA9, step 4).

Why
---

``session_slot_pool_size`` (shipped 4 since LP-0MXXWGOKK004NA6U; 2 x 327,680 when the scheduler landed) defines the physical GPU slot geometry (4 x 163,840 =
655,360 tokens total, unchanged by this module). Two sessions can hold a
physical slot at once; every other session falls back remote
(``local_concurrency_limit`` 649 times in the 2026-12-14 3 h window), and a
finished turn keeps its inactive lease reserved for the post-stream cooldown so
a third session cannot use the slot even while the GPU is idle.

Measured save/restore cost is cheap relative to a cold prefill: save 0.03-0.29 s,
restore 0.02-0.09 s and >= 99.4 % cache effectiveness
(``docs/slot-snapshot-pool-evaluation-LP-0MVN3KPEC007WWL5.md``) against 20-481 s
of cold prefill. The lever is therefore reuse and interleaving, not more slots.

What this module is
-------------------

Three composable pieces, all pure in-process state (no llama-server calls here;
the existing save/restore HTTP path stays the only caller of the slot API):

``SnapshotPool``
    Bounded **LRU** retained-snapshot pool keyed by session id, capped by a
    snapshot-entry limit and a configured disk budget (default 20 GiB). Pruning
    returns evicted entries and the caller retires each snapshot together with
    its ``.ratio.json`` sidecar, so no orphan sidecar can remain. Entries for
    sessions with cache history keep **retention priority** (they are the last
    to be evicted) but the pool always converges under its caps, so priority
    can never starve the bound.

``VirtualSlotScheduler``
    Maps up to N **virtual** session slots (default 8) onto the P physical slots
    (``session_slot_pool_size``, default 2) at **per-turn** granularity:

    - ``acquire(session_id)`` grants any free physical slot for the turn (a
      returning session is *not* pinned to its old slot);
    - ``release(session_id)`` frees the physical slot at turn end so a waiting
      neighbour can take it, while the session's snapshot stays in the bounded
      pool as its virtual slot;
    - ``select_next_waiter()`` is the fairness policy: a returning session with
      cache history keeps retention priority, and a bounded skip counter ages
      every other waiter so no neighbour is starved.

``RestoreGate``
    The restore **break-even** gate: skip a restore whose predicted cached
    ratio does not clear the break-even threshold (the restore cost priced
    against the measured cold-prefill rate, with a configured floor) and fall
    back to cold prefill. Restore failures and restored-but-invalidated
    snapshots (hybrid-attention checkpoint invalidation: restore returned 200
    but the measured cached ratio is ~0) drop the stale snapshot and arm a
    per-session cooldown, so the same unprofitable restore is not retried every
    turn (no thrash).

All entry points are fail-open: a malformed config, an unreadable sidecar or a
missing snapshot degrades to "no virtual slot scheduling / no restore", which is
the pre-change behaviour, and never raises into the request path.
"""

from __future__ import annotations

import logging
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger("llama-proxy")

# ---------------------------------------------------------------------------
# Configuration keys (server block of proxy/config.yaml)
# ---------------------------------------------------------------------------

SESSION_VIRTUAL_SLOT_ENABLED_KEY = "session_virtual_slot_enabled"
SESSION_VIRTUAL_SLOT_POOL_SIZE_KEY = "session_virtual_slot_pool_size"
SESSION_SNAPSHOT_POOL_MAX_GIB_KEY = "session_snapshot_pool_max_gib"
SESSION_SNAPSHOT_POOL_MAX_ENTRIES_KEY = "session_snapshot_pool_max_entries"
SESSION_SNAPSHOT_RESTORE_MIN_CACHED_RATIO_KEY = (
    "session_snapshot_restore_min_cached_ratio"
)
SESSION_SNAPSHOT_RESTORE_COOLDOWN_SECONDS_KEY = (
    "session_snapshot_restore_cooldown_seconds"
)
SESSION_SNAPSHOT_RETENTION_PRIORITY_SECONDS_KEY = (
    "session_snapshot_retention_priority_seconds"
)

#: Shipped default: 8 virtual session slots over the 2 physical slots (the
#: virtual-slot spike proposed 8; the item requires >= 4 interleaving).
DEFAULT_VIRTUAL_SLOT_POOL_SIZE = 8
#: Configured disk budget for retained snapshots (the cleanup budget, <= 20 GiB).
DEFAULT_SNAPSHOT_POOL_MAX_GIB = 20.0
#: Minimum predicted cached ratio a restore must promise to be worth issuing.
DEFAULT_RESTORE_MIN_CACHED_RATIO = 0.05
#: Cooldown after a failed or invalidated restore for that session.
DEFAULT_RESTORE_COOLDOWN_SECONDS = 300.0
#: Window in which a returning session's snapshot keeps retention priority.
DEFAULT_RETENTION_PRIORITY_SECONDS = 900.0
#: Number of skipped slots a waiter tolerates before aging forces its turn.
DEFAULT_MAX_PRIORITY_SKIPS = 1

#: Measured restore cost used for the break-even term (C3 worst under-load
#: 60k+ band, 0.089 s -> 0.09 s). The restore cost is tiny next to the cold
#: prefill it replaces; the gate is the floor against unprofitable churn.
MEASURED_RESTORE_COST_SECONDS = 0.09
#: Most conservative measured cold prefill rate (epic: 156-254 tok/s).
MEASURED_COLD_PREFILL_TOKENS_PER_SECOND = 156.0

DEFAULT_SNAPSHOT_MAX_BYTES = int(DEFAULT_SNAPSHOT_POOL_MAX_GIB * 1024**3)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def _server_slice(server_config: Any) -> dict:
    """Return the ``server`` config dict from either shape (never raises)."""
    if not isinstance(server_config, dict):
        return {}
    nested = server_config.get("server")
    if isinstance(nested, dict):
        return nested
    return server_config


def _as_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "1", "yes", "on"):
            return True
        if lowered in ("false", "0", "no", "off", ""):
            return False
        return default
    if value is None:
        return default
    return bool(value)


def _as_float(value: Any, default: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if parsed != parsed:  # NaN
        return default
    return parsed


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class SchedulerConfig:
    """Resolved virtual-slot scheduler configuration (fail-open defaults)."""

    enabled: bool = False
    virtual_slots: int = DEFAULT_VIRTUAL_SLOT_POOL_SIZE
    snapshot_max_entries: int = DEFAULT_VIRTUAL_SLOT_POOL_SIZE
    snapshot_max_bytes: int = DEFAULT_SNAPSHOT_MAX_BYTES
    restore_min_cached_ratio: float = DEFAULT_RESTORE_MIN_CACHED_RATIO
    restore_cooldown_seconds: float = DEFAULT_RESTORE_COOLDOWN_SECONDS
    retention_priority_seconds: float = DEFAULT_RETENTION_PRIORITY_SECONDS
    max_priority_skips: int = DEFAULT_MAX_PRIORITY_SKIPS
    physical_slots: int = 2
    restore_cost_seconds: float = MEASURED_RESTORE_COST_SECONDS
    cold_prefill_tokens_per_second: float = MEASURED_COLD_PREFILL_TOKENS_PER_SECOND
    save_path: str | None = None


def resolve_scheduler_config(server_config: Any) -> SchedulerConfig:
    """Resolve the scheduler config from the ``server`` block.

    ``session_virtual_slot_enabled`` defaults to ``False`` when absent, so every
    existing deployment/test keeps the pre-change behaviour until the feature is
    explicitly enabled (the shipped ``proxy/config.yaml`` sets it ``true``).
    The physical geometry (``session_slot_pool_size`` / ``local_model_ctx_size``)
    is read only so the scheduler can report it; this module never mutates it.
    """
    cfg = _server_slice(server_config)
    enabled = _as_bool(cfg.get(SESSION_VIRTUAL_SLOT_ENABLED_KEY), False)
    virtual_slots = max(
        1, _as_int(cfg.get(SESSION_VIRTUAL_SLOT_POOL_SIZE_KEY), DEFAULT_VIRTUAL_SLOT_POOL_SIZE)
    )
    max_gib = _as_float(
        cfg.get(SESSION_SNAPSHOT_POOL_MAX_GIB_KEY), DEFAULT_SNAPSHOT_POOL_MAX_GIB
    )
    if max_gib <= 0:
        max_gib = DEFAULT_SNAPSHOT_POOL_MAX_GIB
    snapshot_max_bytes = int(max_gib * 1024**3)
    default_entries = virtual_slots
    snapshot_max_entries = max(
        1, _as_int(cfg.get(SESSION_SNAPSHOT_POOL_MAX_ENTRIES_KEY), default_entries)
    )
    min_ratio = _as_float(
        cfg.get(SESSION_SNAPSHOT_RESTORE_MIN_CACHED_RATIO_KEY),
        DEFAULT_RESTORE_MIN_CACHED_RATIO,
    )
    min_ratio = min(1.0, max(0.0, min_ratio))
    cooldown = _as_float(
        cfg.get(SESSION_SNAPSHOT_RESTORE_COOLDOWN_SECONDS_KEY),
        DEFAULT_RESTORE_COOLDOWN_SECONDS,
    )
    if cooldown < 0:
        cooldown = DEFAULT_RESTORE_COOLDOWN_SECONDS
    priority_window = _as_float(
        cfg.get(SESSION_SNAPSHOT_RETENTION_PRIORITY_SECONDS_KEY),
        DEFAULT_RETENTION_PRIORITY_SECONDS,
    )
    physical_slots = max(1, _as_int(cfg.get("session_slot_pool_size"), 2))
    save_path = cfg.get("session_slot_save_path")
    return SchedulerConfig(
        enabled=enabled,
        virtual_slots=virtual_slots,
        snapshot_max_entries=snapshot_max_entries,
        snapshot_max_bytes=snapshot_max_bytes,
        restore_min_cached_ratio=min_ratio,
        restore_cooldown_seconds=cooldown,
        retention_priority_seconds=priority_window,
        max_priority_skips=DEFAULT_MAX_PRIORITY_SKIPS,
        physical_slots=physical_slots,
        save_path=str(save_path) if save_path else None,
    )


def virtual_slot_enabled(server_config: Any) -> bool:
    """True when the virtual-slot scheduler is enabled in *server_config*."""
    try:
        return resolve_scheduler_config(server_config).enabled
    except Exception:  # pragma: no cover - defensive
        return False


# ---------------------------------------------------------------------------
# Bounded LRU snapshot pool
# ---------------------------------------------------------------------------


@dataclass
class SnapshotEntry:
    """One retained session snapshot tracked by :class:`SnapshotPool`."""

    session_id: str
    filename: str
    tokens: int = 0
    size_bytes: int = 0
    last_used: float = 0.0
    retention_priority: bool = False


def retire_snapshot_files(entry: SnapshotEntry) -> bool:
    """Delete *entry*'s snapshot file and its ``.ratio.json`` sidecar together.

    Deleting the pair through the shared sidecar helper is the same coupling
    the invalidation path uses (``LP-0MVK0E80C009HUQC``), so a pruned snapshot
    can never leave an orphan sidecar behind. Returns True when the snapshot
    file was actually removed. Never raises.
    """
    removed = False
    try:
        path = Path(entry.filename)
        try:
            path.unlink(missing_ok=True)
            removed = not path.exists()
        except Exception:
            pass
        try:
            from proxy.slot_cache_ratio import delete_slot_ratio_sidecar

            delete_slot_ratio_sidecar(entry.filename)
        except Exception:
            pass
    except Exception:  # pragma: no cover - defensive
        pass
    return removed


class SnapshotPool:
    """Bounded LRU retention of session snapshots.

    Bounded by both an entry count (``max_entries``) and a disk budget
    (``max_bytes``). Least-recently-used entries are evicted first, except that
    entries carrying **retention priority** (a returning session with cache
    history) are evicted only after every non-priority entry; if every entry is
    protected the oldest is still evicted, so the pool always converges to its
    caps and priority can never defeat the bound.
    """

    def __init__(self, max_entries: int, max_bytes: int):
        self.max_entries = max(1, int(max_entries))
        self.max_bytes = max(0, int(max_bytes))
        self._entries: OrderedDict[str, SnapshotEntry] = OrderedDict()
        self.evictions = 0

    def record(
        self,
        session_id: str,
        filename: str,
        *,
        tokens: int = 0,
        size_bytes: int = 0,
        now: float | None = None,
        retention_priority: bool = False,
    ) -> SnapshotEntry:
        """Insert or refresh *session_id*'s snapshot as most-recently-used."""
        stamp = time.monotonic() if now is None else float(now)
        entry = SnapshotEntry(
            session_id=session_id,
            filename=str(filename),
            tokens=max(0, int(tokens or 0)),
            size_bytes=max(0, int(size_bytes or 0)),
            last_used=stamp,
            retention_priority=bool(retention_priority),
        )
        self._entries.pop(session_id, None)
        self._entries[session_id] = entry
        return entry

    def touch(
        self,
        session_id: str,
        *,
        now: float | None = None,
        retention_priority: bool | None = None,
    ) -> SnapshotEntry | None:
        """Mark *session_id*'s snapshot most-recently-used (LRU access)."""
        entry = self._entries.get(session_id)
        if entry is None:
            return None
        entry.last_used = time.monotonic() if now is None else float(now)
        if retention_priority is not None:
            entry.retention_priority = bool(retention_priority)
        self._entries.move_to_end(session_id)
        return entry

    def get(self, session_id: str) -> SnapshotEntry | None:
        return self._entries.get(session_id)

    def remove(self, session_id: str) -> SnapshotEntry | None:
        return self._entries.pop(session_id, None)

    def clear(self) -> None:
        self._entries.clear()

    def session_ids(self) -> list[str]:
        return list(self._entries.keys())

    def entries(self) -> list[SnapshotEntry]:
        return list(self._entries.values())

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, session_id: object) -> bool:
        return session_id in self._entries

    @property
    def total_bytes(self) -> int:
        return sum(entry.size_bytes for entry in self._entries.values())

    def _victim(self) -> SnapshotEntry:
        """Pick the next LRU victim: non-priority entries before priority ones."""
        oldest_plain: SnapshotEntry | None = None
        oldest_any: SnapshotEntry | None = None
        for entry in self._entries.values():
            if oldest_any is None or entry.last_used < oldest_any.last_used:
                oldest_any = entry
            if not entry.retention_priority and (
                oldest_plain is None or entry.last_used < oldest_plain.last_used
            ):
                oldest_plain = entry
        victim = oldest_plain if oldest_plain is not None else oldest_any
        assert victim is not None
        return victim

    def prune(self) -> list[SnapshotEntry]:
        """Evict LRU entries until both caps hold; return the evicted entries."""
        evicted: list[SnapshotEntry] = []
        while self._entries and (
            len(self._entries) > self.max_entries
            or self.total_bytes > self.max_bytes
        ):
            victim = self._victim()
            self._entries.pop(victim.session_id, None)
            evicted.append(victim)
            self.evictions += 1
        return evicted


# ---------------------------------------------------------------------------
# Restore break-even gate and no-thrash guard
# ---------------------------------------------------------------------------


def break_even_cached_ratio(
    prompt_tokens: int,
    cfg: SchedulerConfig,
) -> float:
    """Minimum predicted cached ratio at which a restore pays for itself.

    A restore saves roughly ``ratio * prompt_tokens / cold_rate`` seconds of
    cold prefill and costs ``restore_cost_seconds`` (measured 0.02-0.09 s). It
    is unprofitable when the saved time is below the restore cost:

        ratio > restore_cost_seconds * cold_rate / prompt_tokens

    The configured ``restore_min_cached_ratio`` floor is applied on top so a
    low-confidence prediction (a partial snapshot, a diverged prefix) is never
    restored merely because the prompt is huge.
    """
    tokens = max(1, int(prompt_tokens or 0))
    economic = (
        max(0.0, cfg.restore_cost_seconds) * max(0.0, cfg.cold_prefill_tokens_per_second)
    ) / tokens
    return max(cfg.restore_min_cached_ratio, economic)


@dataclass
class RestoreDecision:
    """The break-even gate's verdict for one restore candidate."""

    restore: bool
    reason: str
    predicted_ratio: float = 0.0
    break_even_ratio: float = 0.0


def predicted_snapshot_ratio(
    slot_filename: str | Path | None,
    prompt_tokens: int,
    server_config: Any = None,
    *,
    incoming_messages: int | None = None,
) -> float | None:
    """Predicted cached ratio for *slot_filename* from its sidecar.

    Returns ``None`` when the snapshot or its readable sidecar is missing (the
    caller then falls back to cold prefill). Uses the same
    ``ratio_from_sidecar``/``safety_margin`` chain as the routing seed so the
    gate and the routing credit cannot disagree.
    """
    if not slot_filename:
        return None
    try:
        from proxy.slot_cache_ratio import (
            ratio_from_sidecar,
            read_slot_ratio_sidecar,
            safety_margin,
        )

        meta = read_slot_ratio_sidecar(slot_filename)
        if not isinstance(meta, dict):
            return None
        return ratio_from_sidecar(
            meta,
            prompt_tokens,
            safety_margin(_server_slice(server_config)),
            incoming_messages=incoming_messages,
        )
    except Exception:
        return None


@dataclass
class _RestoreState:
    failures: int = 0
    cooldown_until: float = 0.0
    invalidated_snapshots: int = 0
    pending_restore: bool = False


class RestoreGate:
    """Break-even restore gate + no-thrash guard (per-session state)."""

    def __init__(self, cfg: SchedulerConfig):
        self.cfg = cfg
        self._states: dict[str, _RestoreState] = {}
        self.skipped = 0
        self.invalidated = 0
        self.failed = 0

    #: Cap on tracked per-session gate state (one small record per session).
    MAX_STATES = 1000

    def _state(self, session_id: str) -> _RestoreState:
        state = self._states.get(session_id)
        if state is None:
            if len(self._states) >= self.MAX_STATES:
                # Drop the oldest non-pending record; a live restore attempt
                # keeps its state so its measurement can still invalidate it.
                for key, candidate in self._states.items():
                    if not candidate.pending_restore:
                        self._states.pop(key, None)
                        break
            state = _RestoreState()
            self._states[session_id] = state
        return state

    def in_cooldown(self, session_id: str, *, now: float | None = None) -> bool:
        state = self._states.get(session_id)
        if state is None:
            return False
        stamp = time.monotonic() if now is None else float(now)
        return state.cooldown_until > stamp

    def should_restore(
        self,
        session_id: str,
        slot_filename: str | Path | None,
        prompt_tokens: int,
        *,
        server_config: Any = None,
        now: float | None = None,
        incoming_messages: int | None = None,
    ) -> RestoreDecision:
        """Decide whether to issue the restore, from predicted cached ratio."""
        cfg = self.cfg
        if int(prompt_tokens or 0) <= 0:
            # No trustworthy prompt estimate: fail open (pre-change behaviour)
            # rather than refusing a restore on absent data.
            return RestoreDecision(True, "unknown_prompt_size", 0.0, 0.0)
        threshold = break_even_cached_ratio(prompt_tokens, cfg)
        if not session_id or not slot_filename:
            return RestoreDecision(False, "no_snapshot", 0.0, threshold)
        if self.in_cooldown(session_id, now=now):
            self.skipped += 1
            return RestoreDecision(False, "restore_cooldown", 0.0, threshold)
        predicted = predicted_snapshot_ratio(
            slot_filename,
            prompt_tokens,
            server_config,
            incoming_messages=incoming_messages,
        )
        if predicted is None:
            self.skipped += 1
            return RestoreDecision(False, "no_prediction", 0.0, threshold)
        if predicted < threshold:
            self.skipped += 1
            return RestoreDecision(False, "below_break_even", predicted, threshold)
        return RestoreDecision(True, "above_break_even", predicted, threshold)

    def note_restore_outcome(
        self,
        session_id: str,
        *,
        restored: bool,
        now: float | None = None,
    ) -> str:
        """Record a restore attempt's immediate outcome.

        A failed restore arms the per-session cooldown so the same unprofitable
        restore is not retried every turn; a success marks a pending restore so
        the measured cached ratio of the served turn can confirm or invalidate
        it (:meth:`note_measured_turn`).
        """
        if not session_id:
            return "ignored"
        stamp = time.monotonic() if now is None else float(now)
        state = self._state(session_id)
        if restored:
            state.pending_restore = True
            state.failures = 0
            return "restored"
        state.failures += 1
        state.pending_restore = False
        state.cooldown_until = stamp + max(0.0, self.cfg.restore_cooldown_seconds)
        self.failed += 1
        return "failed"

    def note_measured_turn(
        self,
        session_id: str,
        *,
        measured_cached_ratio: float | None,
        prompt_tokens: int,
        now: float | None = None,
    ) -> str:
        """Confirm a pending restore or classify it as invalidated.

        Hybrid-attention checkpoints can be silently ignored: the restore
        returns 200 and the next turn re-prefills the whole prompt. A measured
        cached ratio below the break-even threshold for a turn that restored is
        therefore treated as an **invalidation**: the stale snapshot is marked
        for removal and the session is put in cooldown, falling back to cold
        prefill instead of restoring the useless snapshot again (no thrash).

        Returns ``"confirmed"``, ``"invalidated"``, ``"below_break_even"`` or
        ``"none"`` (no pending restore).
        """
        if not session_id:
            return "none"
        state = self._states.get(session_id)
        if state is None or not state.pending_restore:
            return "none"
        state.pending_restore = False
        if measured_cached_ratio is None:
            return "confirmed"
        threshold = break_even_cached_ratio(prompt_tokens, self.cfg)
        if measured_cached_ratio < threshold:
            state.invalidated_snapshots += 1
            state.cooldown_until = (
                (time.monotonic() if now is None else float(now))
                + max(0.0, self.cfg.restore_cooldown_seconds)
            )
            self.invalidated += 1
            return "invalidated"
        return "confirmed"

    def reset(self) -> None:
        self._states.clear()


# ---------------------------------------------------------------------------
# Per-turn virtual-slot scheduler
# ---------------------------------------------------------------------------


@dataclass
class VirtualSession:
    """A session's virtual-slot bookkeeping (retained across turns)."""

    session_id: str
    last_served: float = 0.0
    turns: int = 0
    has_cache_history: bool = False


@dataclass
class Waiter:
    """One session waiting for a physical slot (fairness bookkeeping)."""

    session_id: str
    enqueued_seq: int
    has_cache_history: bool = False
    skipped: int = 0
    enqueued_at: float = 0.0


@dataclass
class TurnPlan:
    """What the scheduler did for one turn (diagnostics/tests)."""

    action: str
    session_id: str
    slot: int | None = None
    victim: str | None = None
    reason: str = ""


class VirtualSlotScheduler:
    """Per-turn virtual slots over the fixed physical slot geometry.

    ``physical_slots`` is the real GPU geometry (``session_slot_pool_size``,
    never changed here). ``virtual_slots`` is how many logical sessions may
    keep a retained snapshot in the pool (default 8, at least 4 interleaving).
    """

    def __init__(self, cfg: SchedulerConfig, *, now: float | None = None):
        self.cfg = cfg
        self.physical_slots = max(1, int(cfg.physical_slots))
        self.virtual_slots = max(1, int(cfg.virtual_slots))
        self.pool = SnapshotPool(cfg.snapshot_max_entries, cfg.snapshot_max_bytes)
        self.gate = RestoreGate(cfg)
        self._slot_owner: dict[int, str] = {}
        self._sessions: OrderedDict[str, VirtualSession] = OrderedDict()
        self._waiters: list[Waiter] = []
        self._waiter_seq = 0
        self._clock = time.monotonic() if now is None else float(now)
        self.swaps = 0
        self.waiting_skips: dict[str, int] = {}
        self.starvation_grants = 0

    # -- clock ------------------------------------------------------------

    def _now(self, now: float | None = None) -> float:
        return self._clock if now is None else float(now)

    # -- virtual session table -------------------------------------------

    def _session(self, session_id: str, now: float | None = None) -> VirtualSession:
        existing = self._sessions.get(session_id)
        if existing is not None:
            self._sessions.move_to_end(session_id)
            return existing
        session = VirtualSession(session_id=session_id)
        self._sessions[session_id] = session
        self._evict_virtual_sessions(now)
        return session

    def _evict_virtual_sessions(self, now: float | None = None) -> list[str]:
        """Bound the virtual session table by ``virtual_slots`` (LRU)."""
        evicted: list[str] = []
        active = set(self._slot_owner.values())
        while len(self._sessions) > self.virtual_slots:
            victim_id = None
            for candidate_id, candidate in self._sessions.items():
                if candidate_id in active:
                    continue
                victim_id = candidate_id
                break
            if victim_id is None:
                break
            self._sessions.pop(victim_id, None)
            entry = self.pool.remove(victim_id)
            if entry is not None:
                retire_snapshot_files(entry)
            elif self.cfg.save_path:
                # No tracked entry: still drop the session's snapshot if a
                # file exists under the configured root.
                retired = _retire_session_snapshot_files(victim_id, self.cfg.save_path)
                if retired:
                    evicted.append(victim_id)
                continue
            evicted.append(victim_id)
        return evicted

    def _note_cache_history(self, session_id: str, *, warm: bool = True) -> None:
        session = self._sessions.get(session_id)
        if session is not None and warm:
            session.has_cache_history = True

    # -- physical slot ownership -----------------------------------------

    def owner_of(self, slot: int) -> str | None:
        return self._slot_owner.get(slot)

    def slot_of(self, session_id: str) -> int | None:
        for slot, owner in self._slot_owner.items():
            if owner == session_id:
                return slot
        return None

    def free_slot(self) -> int | None:
        for slot in range(self.physical_slots):
            if slot not in self._slot_owner:
                return slot
        return None

    def active_sessions(self) -> list[str]:
        return list(self._slot_owner.values())

    def waiting_sessions(self) -> list[str]:
        return [waiter.session_id for waiter in self._waiters]

    # -- turn lifecycle ---------------------------------------------------

    def acquire(self, session_id: str, *, now: float | None = None) -> TurnPlan:
        """Acquire any free physical slot for *session_id*'s turn (or queue)."""
        stamp = self._now(now)
        if not session_id:
            return TurnPlan("refuse", "", reason="no_session")
        session = self._session(session_id, stamp)
        session.last_served = stamp
        existing = self.slot_of(session_id)
        if existing is not None:
            return TurnPlan("admit_in_place", session_id, slot=existing,
                            reason="already_owns_slot")
        free = self.free_slot()
        if free is not None:
            self._slot_owner[free] = session_id
            session.turns += 1
            self._drop_waiter(session_id)
            return TurnPlan("admit_free_slot", session_id, slot=free,
                            reason="free_slot")
        # No physical slot free: queue for fairness. A waiter that arrives while
        # the pool is busy is queued behind earlier waiters but retains its
        # cache history for the priority policy.
        self._enqueue_waiter(session_id, stamp, session.has_cache_history)
        self.swaps += 1
        return TurnPlan("queue", session_id, reason="physical_slots_busy")

    def bind(
        self, session_id: str, slot: int, *, now: float | None = None
    ) -> TurnPlan:
        """Bind *session_id* to the physical *slot* the proxy assigned it.

        The proxy's own registry (``session._slot_owners``) remains the
        authority for which physical slot holds a dispatch; this keeps the
        scheduler's per-turn table in step with it so turn-end release and
        fairness bookkeeping observe the real assignment.
        """
        stamp = self._now(now)
        if not session_id:
            return TurnPlan("refuse", "", reason="no_session")
        session = self._session(session_id, stamp)
        session.last_served = stamp
        session.turns += 1
        for existing_slot, owner in list(self._slot_owner.items()):
            if owner == session_id and existing_slot != int(slot):
                self._slot_owner.pop(existing_slot, None)
        previous = self._slot_owner.get(slot)
        self._slot_owner[int(slot)] = session_id
        self._drop_waiter(session_id)
        action = "admit_in_place" if previous == session_id else "admit_free_slot"
        return TurnPlan(action, session_id, slot=int(slot), reason="proxy_assignment")

    def release(self, session_id: str, *, now: float | None = None) -> TurnPlan:
        """Release the physical slot at turn end; keep the session retained."""
        stamp = self._now(now)
        slot = self.slot_of(session_id)
        if slot is None:
            return TurnPlan("noop", session_id, reason="no_slot_held")
        self._slot_owner.pop(slot, None)
        session = self._sessions.get(session_id)
        if session is not None:
            session.last_served = stamp
        return TurnPlan("released", session_id, slot=slot, reason="turn_end")

    def _enqueue_waiter(
        self, session_id: str, now: float, has_cache_history: bool
    ) -> Waiter:
        for waiter in self._waiters:
            if waiter.session_id == session_id:
                waiter.has_cache_history = waiter.has_cache_history or has_cache_history
                return waiter
        waiter = Waiter(
            session_id=session_id,
            enqueued_seq=self._waiter_seq,
            has_cache_history=has_cache_history,
            enqueued_at=now,
        )
        self._waiter_seq += 1
        self._waiters.append(waiter)
        return waiter

    def _drop_waiter(self, session_id: str) -> None:
        self._waiters = [w for w in self._waiters if w.session_id != session_id]

    def select_next_waiter(self) -> str | None:
        """Fairness policy: choose which waiter gets the freed physical slot.

        A **returning session with cache history** keeps retention priority
        (spec: "returning sessions with cache history keep retention priority"),
        but a waiter that has already been skipped ``max_priority_skips`` times
        ages past every priority waiter so it can never be starved (spec:
        "neighbours are not starved"). Within a class the oldest waiter wins.
        """
        if not self._waiters:
            return None
        aged = [
            w for w in self._waiters if w.skipped >= self.cfg.max_priority_skips
        ]
        if aged:
            chosen = min(aged, key=lambda w: w.enqueued_seq)
            self.starvation_grants += 1
        else:
            priority = [w for w in self._waiters if w.has_cache_history]
            pool = priority if priority else self._waiters
            chosen = min(pool, key=lambda w: w.enqueued_seq)
        for waiter in self._waiters:
            if waiter.session_id != chosen.session_id:
                waiter.skipped += 1
                self.waiting_skips[waiter.session_id] = waiter.skipped
        self._drop_waiter(chosen.session_id)
        self.waiting_skips.pop(chosen.session_id, None)
        return chosen.session_id

    def admit_next(self, *, now: float | None = None) -> TurnPlan:
        """Admit the next fair waiter into a free physical slot (if any)."""
        stamp = self._now(now)
        free = self.free_slot()
        if free is None:
            return TurnPlan("queue", "", reason="physical_slots_busy")
        next_id = self.select_next_waiter()
        if next_id is None:
            return TurnPlan("queue", "", reason="no_waiters")
        self._slot_owner[free] = next_id
        session = self._session(next_id, stamp)
        session.turns += 1
        session.last_served = stamp
        return TurnPlan("admit_free_slot", next_id, slot=free, reason="fair_queue")

    # -- snapshot retention -----------------------------------------------

    def note_snapshot_saved(
        self,
        session_id: str,
        filename: str,
        *,
        tokens: int = 0,
        size_bytes: int = 0,
        now: float | None = None,
    ) -> list[SnapshotEntry]:
        """Retain a freshly saved snapshot and prune over the caps.

        The saved snapshot is recorded as the most-recently-used entry (with
        retention priority because it carries this session's cache history);
        LRU pruning then evicts older entries and retires their snapshot file
        with its sidecar. Returns the evicted entries.
        """
        stamp = self._now(now)
        session = self._session(session_id, stamp)
        session.has_cache_history = True
        size = int(size_bytes or 0)
        if size <= 0:
            size = _file_size(filename)
        if tokens <= 0:
            tokens = _sidecar_cached_tokens(filename)
        prior = self.pool.get(session_id)
        # "Returning session with cache history" means the session has already
        # been served before: a first save is ordinary and evicts first, a
        # re-saved (or restored) session is the one worth protecting. The pool
        # always converges under its caps, so this can never starve the bound.
        priority = prior is not None or session.turns > 1
        self.pool.record(
            session_id,
            filename,
            tokens=tokens,
            size_bytes=size,
            now=stamp,
            retention_priority=priority,
        )
        evicted = self.pool.prune()
        for entry in evicted:
            retire_snapshot_files(entry)
            logger.info(
                "snapshot_pool_evicted session=%s slot=%s reason=lru_cap "
                "retained=%d/%d bytes=%d/%d",
                entry.session_id[:8] if entry.session_id else "unknown",
                Path(entry.filename).name,
                len(self.pool),
                self.pool.max_entries,
                self.pool.total_bytes,
                self.pool.max_bytes,
            )
        return evicted

    def touch_snapshot(
        self, session_id: str, *, now: float | None = None
    ) -> SnapshotEntry | None:
        """Record a restore access (LRU touch) and mark cache history."""
        stamp = self._now(now)
        session = self._sessions.get(session_id)
        if session is not None:
            session.has_cache_history = True
        return self.pool.touch(session_id, now=stamp)

    def forget_snapshot(
        self,
        session_id: str,
        *,
        retire_file: bool = True,
        clear_gate: bool = False,
    ) -> SnapshotEntry | None:
        """Drop a session's retained snapshot from the pool (retiring files).

        ``clear_gate`` also forgets the session's restore-gate state. An
        invalidation keeps it (the cooldown must survive the dropped snapshot so
        the same unprofitable restore is not retried next turn); a session
        invalidation clears it.
        """
        entry = self.pool.remove(session_id)
        if entry is not None and retire_file:
            retire_snapshot_files(entry)
        self._sessions.pop(session_id, None)
        if clear_gate:
            self.gate._states.pop(session_id, None)
        return entry

    def reset(self) -> None:
        self.pool.clear()
        self.gate.reset()
        self._slot_owner.clear()
        self._sessions.clear()
        self._waiters.clear()
        self.waiting_skips.clear()
        self._waiter_seq = 0
        self.swaps = 0
        self.starvation_grants = 0


# ---------------------------------------------------------------------------
# Snapshot file helpers (best effort, never raise)
# ---------------------------------------------------------------------------


def _file_size(filename: str | Path | None) -> int:
    if not filename:
        return 0
    try:
        return int(Path(filename).stat().st_size)
    except Exception:
        return 0


def _sidecar_cached_tokens(filename: str | Path | None) -> int:
    if not filename:
        return 0
    try:
        from proxy.slot_cache_ratio import read_slot_ratio_sidecar

        meta = read_slot_ratio_sidecar(filename)
        if isinstance(meta, dict):
            return max(0, int(meta.get("cached_tokens") or 0))
    except Exception:
        pass
    return 0


def _retire_session_snapshot_files(session_id: str, save_path: str) -> bool:
    """Retire every snapshot candidate for *session_id* under *save_path*."""
    removed = False
    try:
        root = Path(save_path)
        safe = "".join(
            ch if ch.isalnum() or ch in "._-" else "_" for ch in (session_id or "")
        )
        candidates = [root / f"slot_{safe}.bin"]
        try:
            candidates.extend(child / f"slot_{safe}.bin" for child in root.glob("*/"))
        except Exception:
            pass
        for candidate in candidates:
            if candidate.exists():
                entry = SnapshotEntry(session_id=session_id, filename=str(candidate))
                if retire_snapshot_files(entry):
                    removed = True
            else:
                try:
                    from proxy.slot_cache_ratio import delete_slot_ratio_sidecar

                    delete_slot_ratio_sidecar(candidate)
                except Exception:
                    pass
    except Exception:  # pragma: no cover - defensive
        pass
    return removed


def sweep_orphan_sidecars(slot_dir: str | Path | None) -> list[str]:
    """Delete ``.ratio.json`` sidecars whose snapshot is gone.

    A sidecar without its ``.bin`` is the orphan the cleanup path exists to
    prevent; this is the disk-level sweep that guarantees none remains.
    Returns the deleted sidecar paths. Never raises.
    """
    removed: list[str] = []
    if not slot_dir:
        return removed
    try:
        root = Path(slot_dir)
        if not root.exists():
            return removed
        for sidecar in sorted(root.glob("*.ratio.json")):
            name = sidecar.name
            base = name[: -len(".ratio.json")]
            snapshot = sidecar.with_name(base)
            if not snapshot.exists():
                try:
                    sidecar.unlink(missing_ok=True)
                    removed.append(str(sidecar))
                except Exception:
                    pass
    except Exception:  # pragma: no cover - defensive
        pass
    return removed


def enforce_snapshot_budget(
    slot_dir: str | Path | None,
    server_config: Any,
    *,
    protect: str | Path | None = None,
) -> dict:
    """Enforce the configured disk budget over snapshots on disk (LRU).

    Scans ``slot_*.bin`` in *slot_dir*, deletes orphan sidecars, then removes
    the least-recently-modified snapshot (with its sidecar) until the total
    size fits ``session_snapshot_pool_max_gib``. *protect* names a snapshot
    that must not be evicted (the one just saved). Never raises.
    """
    report = {
        "removed": 0,
        "orphan_sidecars_removed": 0,
        "bytes_before": 0,
        "bytes_after": 0,
    }
    if not slot_dir:
        return report
    try:
        cfg = resolve_scheduler_config(server_config)
        root = Path(slot_dir)
        if not root.exists():
            return report
        protected = str(Path(protect).name) if protect else None
        orphans = sweep_orphan_sidecars(root)
        report["orphan_sidecars_removed"] = len(orphans)
        snapshots: list[tuple[float, int, Path]] = []
        total = 0
        for snapshot in root.glob("slot_*.bin"):
            try:
                stat = snapshot.stat()
            except Exception:
                continue
            snapshots.append((stat.st_mtime, stat.st_size, snapshot))
            total += stat.st_size
        report["bytes_before"] = total
        budget = int(cfg.snapshot_max_bytes)
        snapshots.sort(key=lambda row: row[0])
        remaining = len(snapshots)
        for _mtime, size, snapshot in snapshots:
            over_bytes = total > budget
            over_count = remaining > cfg.snapshot_max_entries
            if not (over_bytes or over_count):
                break
            if protected is not None and snapshot.name == protected:
                continue
            entry = SnapshotEntry(session_id=snapshot.stem, filename=str(snapshot))
            retire_snapshot_files(entry)
            total = max(0, total - size)
            remaining -= 1
            report["removed"] += 1
        report["bytes_after"] = max(0, total)
    except Exception:  # pragma: no cover - defensive
        pass
    return report


# ---------------------------------------------------------------------------
# Process-wide scheduler (lazily created from the server config)
# ---------------------------------------------------------------------------

_scheduler: VirtualSlotScheduler | None = None


def get_scheduler(server_config: Any = None) -> VirtualSlotScheduler | None:
    """Return the process scheduler when enabled, else ``None``.

    The scheduler is created lazily from *server_config*; a config change (the
    resolved ``SchedulerConfig`` differs) rebuilds it so tests and reloads
    cannot inherit stale state.
    """
    global _scheduler
    try:
        cfg = resolve_scheduler_config(server_config)
        if not cfg.enabled:
            return None
        if _scheduler is None or _scheduler.cfg != cfg:
            _scheduler = VirtualSlotScheduler(cfg)
        return _scheduler
    except Exception:  # pragma: no cover - defensive
        return None


def reset_scheduler() -> None:
    """Forget the process scheduler (tests and process reset)."""
    global _scheduler
    if _scheduler is not None:
        _scheduler.reset()
    _scheduler = None


# ---------------------------------------------------------------------------
# Integration helpers (fail-open; called from the request/save paths)
# ---------------------------------------------------------------------------


def gate_restore(
    session_id: str | None,
    slot_filename: str | Path | None,
    prompt_tokens: int,
    server_config: Any = None,
    *,
    incoming_messages: int | None = None,
) -> RestoreDecision:
    """Break-even restore gate for the request path.

    When the scheduler is disabled the gate is inert (``restore=True``), so the
    pre-change restore path is byte-for-byte unchanged.
    """
    try:
        scheduler = get_scheduler(server_config)
        if scheduler is None:
            return RestoreDecision(True, "disabled", 0.0, 0.0)
        if not session_id:
            return RestoreDecision(True, "no_session", 0.0, 0.0)
        decision = scheduler.gate.should_restore(
            session_id,
            slot_filename,
            int(prompt_tokens or 0),
            server_config=server_config,
            incoming_messages=incoming_messages,
        )
        if not decision.restore:
            logger.info(
                "slot_restore_skipped session=%s slot=%s reason=%s predicted_ratio=%.3f "
                "break_even_ratio=%.3f prompt_tokens=%d",
                session_id[:8] if session_id else "unknown",
                Path(str(slot_filename)).name if slot_filename else "unknown",
                decision.reason,
                decision.predicted_ratio,
                decision.break_even_ratio,
                int(prompt_tokens or 0),
            )
        return decision
    except Exception:  # pragma: no cover - defensive
        return RestoreDecision(True, "error", 0.0, 0.0)


def note_restore_outcome(
    session_id: str | None,
    *,
    restored: bool,
    server_config: Any = None,
) -> str:
    """Record a restore attempt outcome (fail-open)."""
    try:
        scheduler = get_scheduler(server_config)
        if scheduler is None or not session_id:
            return "disabled"
        return scheduler.gate.note_restore_outcome(session_id, restored=restored)
    except Exception:  # pragma: no cover - defensive
        return "error"


def note_measured_turn(
    session_id: str | None,
    *,
    cached_tokens: int,
    prompt_tokens: int,
    server_config: Any = None,
) -> str:
    """Confirm/invalidate a pending restore from a served turn's measurement.

    When a restored snapshot turns out to have been invalidated (hybrid
    attention checkpoint invalidation: measured cached ratio ≈ 0), the stale
    snapshot is dropped from the pool and its file retired so the next turn
    falls back to cold prefill instead of restoring it again.
    """
    try:
        scheduler = get_scheduler(server_config)
        if scheduler is None or not session_id:
            return "disabled"
        prompt = int(prompt_tokens or 0)
        cached = max(0, int(cached_tokens or 0))
        measured_ratio = (cached / prompt) if prompt > 0 else None
        outcome = scheduler.gate.note_measured_turn(
            session_id,
            measured_cached_ratio=measured_ratio,
            prompt_tokens=prompt,
        )
        if outcome == "invalidated":
            entry = scheduler.pool.get(session_id)
            filename = entry.filename if entry is not None else None
            scheduler.forget_snapshot(session_id, retire_file=True)
            logger.info(
                "slot_restore_invalidated session=%s slot=%s measured_ratio=%.3f "
                "fallback=cold_prefill cooldown_s=%.0f",
                session_id[:8] if session_id else "unknown",
                Path(filename).name if filename else "unknown",
                measured_ratio or 0.0,
                scheduler.cfg.restore_cooldown_seconds,
            )
        return outcome
    except Exception:  # pragma: no cover - defensive
        return "error"


def note_snapshot_saved(
    session_id: str | None,
    filename: str | Path | None,
    server_config: Any = None,
    *,
    tokens: int = 0,
) -> None:
    """Register a saved snapshot in the bounded LRU pool and enforce the cap."""
    try:
        scheduler = get_scheduler(server_config)
        if scheduler is None or not session_id or not filename:
            return
        size = _file_size(filename)
        scheduler.note_snapshot_saved(
            session_id,
            str(filename),
            tokens=tokens,
            size_bytes=size,
        )
        enforce_snapshot_budget(
            _server_slice(server_config).get("session_slot_save_path"),
            server_config,
            protect=str(filename),
        )
        # The disk sweep can remove a snapshot the pool still tracks (a stale
        # entry from another writer): drop it so the pool never advertises a
        # file that no longer exists.
        for entry in list(scheduler.pool.entries()):
            try:
                exists = Path(entry.filename).exists()
            except Exception:
                exists = False
            if not exists:
                scheduler.pool.remove(entry.session_id)
    except Exception:  # pragma: no cover - defensive
        logger.debug("note_snapshot_saved failed", exc_info=True)


def forget_session_snapshot(session_id: str | None, server_config: Any = None) -> None:
    """Drop a session's retained snapshot from the scheduler pool (invalidation)."""
    try:
        scheduler = get_scheduler(server_config)
        if scheduler is None or not session_id:
            return
        scheduler.forget_snapshot(session_id, retire_file=False, clear_gate=True)
    except Exception:  # pragma: no cover - defensive
        pass


def note_turn_end(
    session_id: str | None,
    server_config: Any = None,
    *,
    now: float | None = None,
) -> None:
    """End a session's turn: release the physical slot, keep the virtual one."""
    try:
        scheduler = get_scheduler(server_config)
        if scheduler is None or not session_id:
            return
        plan = scheduler.release(session_id, now=now)
        if plan.action == "released":
            logger.debug(
                "virtual_slot_released session=%s slot=%s",
                session_id[:8] if session_id else "unknown",
                plan.slot,
            )
    except Exception:  # pragma: no cover - defensive
        pass


def note_turn_start(
    session_id: str | None,
    server_config: Any = None,
    *,
    slot_id: int | None = None,
    now: float | None = None,
) -> TurnPlan:
    """Start a session's turn on the scheduler (best-effort diagnostics).

    When *slot_id* is supplied (the proxy's own physical assignment) the
    scheduler binds that exact slot; otherwise it allocates any free slot.
    """
    try:
        scheduler = get_scheduler(server_config)
        if scheduler is None or not session_id:
            return TurnPlan("disabled", session_id or "", reason="disabled")
        if slot_id is not None:
            return scheduler.bind(session_id, int(slot_id), now=now)
        return scheduler.acquire(session_id, now=now)
    except Exception:  # pragma: no cover - defensive
        return TurnPlan("error", session_id or "", reason="error")


def geometry_summary(server_config: Any = None) -> dict:
    """Report the configured physical geometry the scheduler preserves."""
    cfg = _server_slice(server_config)
    physical = max(1, _as_int(cfg.get("session_slot_pool_size"), 2))
    total = _as_int(cfg.get("local_model_ctx_size"), 0)
    if total <= 0:
        try:
            from proxy.provider import _get_active_local_ctx_size

            total = int(_get_active_local_ctx_size(cfg))
        except Exception:
            total = 0
    return {
        "physical_slots": physical,
        "total_context_tokens": total,
        "per_slot_context_tokens": total // physical if total else 0,
    }
