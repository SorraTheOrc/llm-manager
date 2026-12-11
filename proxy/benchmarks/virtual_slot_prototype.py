"""Harness-side virtual-slot prototype: 8 logical sessions over 2 physical slots.

LP-0MVKU49VY006FVBU, measurement 5 of the virtual-slot spike (parent
LP-0MVGD9ZKI004ETTE). This is the end-to-end contention comparison behind the
spike: what does 8 sessions multiplexed onto 2 physical slots cost, against 2
sessions on 2 slots?

Two invariants shape the design:

* **No production behaviour change.** The prototype lives entirely in the
  benchmark harness: an 8-entry logical→physical table owned by the driver, with
  save/restore issued through llama-server's own slot API. Nothing here is
  importable by the proxy's request path, and nothing here decides routing.
* **A run that would starve live inference is not a result.** The driver is
  gated on a quiet-window check and records an explicit validity caveat when it
  proceeds anyway; two prior live sweeps failed under concurrent load (600–760 s
  stalls), so the failure mode is known and must be recorded, not retried.

The state machine and the aggregation are pure and live here; the driver in
:mod:`benchmarks.slot_save_restore_benchmark` supplies I/O.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

BASELINE = "A_two_sessions_two_slots"
VIRTUAL = "B_eight_sessions_two_slots"


class SlotTable:
    """Logical session → physical slot, with swap-in/swap-out bookkeeping.

    The table is the whole prototype. Two properties matter:

    * a **swap-out always saves first**, so the occupant's prefix survives the
      eviction — a table that evicts without saving measures the wrong thing;
    * a swap that fails leaves the table **unchanged**, so a failed swap cannot
      silently alias two sessions onto one slot.
    """

    def __init__(self, physical_slots: Sequence[int]):
        if not physical_slots:
            raise ValueError("at least one physical slot is required")
        self.physical_slots = list(physical_slots)
        self.assignment: dict[str, int] = {}
        self.swaps_in = 0
        self.swaps_out = 0
        self.swap_failures = 0
        self.saves = 0
        self.restores = 0

    # -- queries ---------------------------------------------------------
    def slot_for(self, session: str) -> int | None:
        return self.assignment.get(session)

    def occupant(self, slot: int) -> str | None:
        for session, bound in self.assignment.items():
            if bound == slot:
                return session
        return None

    def free_slot(self) -> int | None:
        taken = set(self.assignment.values())
        for slot in self.physical_slots:
            if slot not in taken:
                return slot
        return None

    # -- transitions -----------------------------------------------------
    def bind(self, session: str, slot: int) -> None:
        """Bind *session* to *slot*, clearing any previous holder of that slot."""
        previous = self.occupant(slot)
        if previous is not None and previous != session:
            del self.assignment[previous]
        self.assignment[session] = slot

    def swap_out(self, slot: int) -> str | None:
        """Evict the slot's occupant; the caller must have saved it first."""
        occupant = self.occupant(slot)
        if occupant is not None:
            del self.assignment[occupant]
            self.swaps_out += 1
        return occupant


def plan_turn(
    table: SlotTable,
    session: str,
    *,
    saved: bool | None = None,
) -> dict[str, Any]:
    """Decide what one dispatch must do for *session* (pure; no I/O).

    Returns a plan the driver executes:

    * ``admit_in_place`` — the session already owns a slot;
    * ``admit_free_slot`` — a physical slot is unoccupied;
    * ``swap_in`` — the session must take a slot from another session, which
      must be **saved first** (``save_victim`` says which).

    ``saved`` carries the driver's report of whether the victim's save succeeded;
    when it did not, the plan is refused rather than executed, because evicting an
    unsaved prefix destroys the very reuse the prototype exists to measure.
    """
    bound = table.slot_for(session)
    if bound is not None:
        return {"action": "admit_in_place", "slot": bound, "session": session}

    free = table.free_slot()
    if free is not None:
        return {"action": "admit_free_slot", "slot": free, "session": session}

    victim_slot = table.physical_slots[0]
    victim = table.occupant(victim_slot)
    if saved is False:
        return {
            "action": "refuse_victim_save_failed",
            "slot": victim_slot,
            "session": session,
            "victim": victim,
        }
    return {
        "action": "swap_in",
        "slot": victim_slot,
        "session": session,
        "victim": victim,
        "save_victim": victim,
    }


def bucket_latencies(values: Sequence[float]) -> dict[str, float | None]:
    """p50/p90 of a latency sample (nearest-rank, same as the sibling tools)."""
    if not values:
        return {"p50": None, "p90": None}
    ordered = sorted(values)
    return {"p50": _pct(ordered, 50), "p90": _pct(ordered, 90)}


def _pct(ordered: Sequence[float], pct: float) -> float:
    if len(ordered) == 1:
        return ordered[0]
    rank = max(0, min(len(ordered) - 1, round(pct / 100.0 * (len(ordered) - 1))))
    return ordered[rank]


def summarise(
    *,
    runs: dict[str, Iterable[dict[str, Any]]],
    turns_total: int,
    quiet_window: bool,
    caveat: str | None = None,
) -> dict[str, Any]:
    """Build ``contention.json``: both configurations, plus an explicit A/B delta.

    Each run entry carries ``session``, ``first_byte_s``, ``restored_hit``,
    ``abandoned`` and the table's counters. Both configurations are summarised
    side by side so the delta column is computed, not eyeballed.
    """
    configs: dict[str, dict[str, Any]] = {}
    for label, entries in runs.items():
        entries = list(entries)
        ttft = [e["first_byte_s"] for e in entries if e.get("first_byte_s") is not None]
        configs[label] = {
            "turns": len(entries),
            "sessions": len({e.get("session") for e in entries if e.get("session")}),
            "ttft": bucket_latencies(ttft),
            "abandoned": sum(1 for e in entries if e.get("abandoned")),
            "completions": sum(1 for e in entries if e.get("completed")),
            "restored_hits": sum(1 for e in entries if e.get("restored_hit")),
            "saves": sum(int(e.get("saves", 0)) for e in entries),
            "restores": sum(int(e.get("restores", 0)) for e in entries),
            "swap_failures": sum(int(e.get("swap_failures", 0)) for e in entries),
        }

    delta: dict[str, Any] = {}
    if BASELINE in configs and VIRTUAL in configs:
        a, b = configs[BASELINE], configs[VIRTUAL]
        delta = {
            "ttft_p50_delta_s": _delta(b["ttft"]["p50"], a["ttft"]["p50"]),
            "ttft_p90_delta_s": _delta(b["ttft"]["p90"], a["ttft"]["p90"]),
            "abandon_delta": b["abandoned"] - a["abandoned"],
            "restored_hit_rate_a": _rate(a),
            "restored_hit_rate_b": _rate(b),
            "extra_saves": b["saves"] - a["saves"],
            "extra_restores": b["restores"] - a["restores"],
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "measurement": "virtual_slot_contention",
        "configurations": configs,
        "ab_delta": delta,
        "turns_total": turns_total,
        "quiet_window": quiet_window,
        "validity_caveat": caveat
        or (
            None
            if quiet_window
            else "Run proceeded outside a quiet window: live traffic was present, so "
            "latencies are an upper bound and the A/B delta is not load-controlled."
        ),
        "production_change": False,
    }


def _delta(b: float | None, a: float | None) -> float | None:
    if a is None or b is None:
        return None
    return round(b - a, 3)


def _rate(config: dict[str, Any]) -> float | None:
    turns = config.get("turns") or 0
    return round(config["restored_hits"] / turns, 4) if turns else None


def verdict_line(result: dict[str, Any]) -> str:
    """One sentence: what does 8-over-2 cost against 2-over-2 (AC5-style)."""
    delta = result.get("ab_delta") or {}
    if not delta:
        return "Both configurations were not measured: no A/B delta can be stated."
    p50 = delta.get("ttft_p50_delta_s")
    p90 = delta.get("ttft_p90_delta_s")
    abandons = delta.get("abandon_delta")
    caveat = result.get("validity_caveat")
    tail = f" Validity: {caveat}" if caveat else ""
    return (
        f"Eight sessions over two physical slots move first-byte latency by "
        f"{p50:+.2f} s at p50 and {p90:+.2f} s at p90 against two sessions over "
        f"two slots, with {abandons:+d} abandoned turns.{tail}"
        if p50 is not None and p90 is not None and abandons is not None
        else "A/B delta incomplete: one configuration is missing a latency sample."
    )


def render_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Virtual-slot contention: 8 sessions over 2 physical slots",
        "",
        verdict_line(result),
        "",
        "| configuration | sessions | turns | TTFT p50 s | TTFT p90 s | abandoned | completions | restored hits | saves | restores | swap failures |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for label, config in (result.get("configurations") or {}).items():
        ttft = config.get("ttft") or {}
        lines.append(
            f"| {label} | {config.get('sessions')} | {config.get('turns')} | "
            f"{_fmt(ttft.get('p50'))} | {_fmt(ttft.get('p90'))} | "
            f"{config.get('abandoned')} | {config.get('completions')} | "
            f"{config.get('restored_hits')} | {config.get('saves')} | "
            f"{config.get('restores')} | {config.get('swap_failures')} |"
        )
    delta = result.get("ab_delta") or {}
    if delta:
        lines.append("")
        lines.append(
            f"**A/B delta (B − A):** TTFT p50 {_fmt(delta.get('ttft_p50_delta_s'))} s, "
            f"p90 {_fmt(delta.get('ttft_p90_delta_s'))} s; "
            f"abandoned {delta.get('abandon_delta'):+d}; "
            f"extra saves {delta.get('extra_saves'):+d}, "
            f"extra restores {delta.get('extra_restores'):+d}."
        )
    lines.append("")
    if result.get("validity_caveat"):
        lines.append(f"**Validity caveat:** {result['validity_caveat']}")
    else:
        lines.append("Measured in a quiet window: the A/B delta is load-controlled.")
    lines.append("")
    lines.append(
        "Harness-side only: no production routing, slot table or admission behaviour "
        "is changed by this prototype."
    )
    return "\n".join(lines)


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def write_artifact(result: dict[str, Any], output_dir: Path | str, run_label: str) -> Path:
    directory = Path(output_dir) / str(run_label)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "contention.json").write_text(json.dumps(result, indent=2) + "\n")
    (directory / "contention-report.md").write_text(render_markdown(result))
    return directory
