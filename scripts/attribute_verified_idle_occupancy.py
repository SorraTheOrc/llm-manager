#!/usr/bin/env python3
"""Replay the guard's verified-idle occupancy fix over a proxy-log window.

LP-0MXMI4TYQ002JJSC AC4. The admission guard priced a foreign occupant's
remaining work from its lease age even when the lease was verified idle (no
in-flight streaming dispatch token), while the routing concurrency gate already
treats the same lease as non-occupancy. The fix prices a verified-idle foreign
lease at **zero** occupancy using that same predicate.

This tool measures the impact on **equal windows**: it reads one retained
proxy-log window, reports the observed *before* numbers, then replays the same
window under the new pricing to report the *after* numbers. It is read-only:
no proxy or dispatch behaviour is read or changed.

Measured quantities (``--json``)
--------------------------------

``eta_occupancy_before`` / ``eta_occupancy_after``
    Distribution (count, mean, p50, p90, p99, max) of the guard's
    ``eta_occupancy_s`` over every priced ``local_admission_guard`` line
    (``eta_prefill_s`` and ``eta_occupancy_s`` both present).

``eta_rejects_before`` / ``eta_rejects_after``
    Count of guard refusals whose reason is an ETA bound
    (``eta_exceeds_budget*``, ``prefill_eta_exceeds_deadline``,
    ``prefill_eta_exceeds_safety_budget``).

``local_concurrency_limit_bounces``
    Count of ``Fallback triggered ... reason=local_concurrency_limit`` lines.
    The guard occupancy term is downstream of the concurrency gate, so the
    replay does not change this count; it is reported as the before/after watch
    metric required by AC4.

``verified_idle_applied`` / ``admit_flips``
    Guard lines where a verified-idle foreign lease was present, and how many of
    those replay from ``reject`` to ``admit``.

Method
------

The local dispatch-record lifecycle is reconstructed from the proxy log lines
already emitted (the same lifecycle method as
``attribute_local_concurrency.py``): a session is *streaming* between its local
admission/first stream and its local ``Stream finished``, *finished* until
``lease_renewed``, *idle* until ``lease_released``/``local_eviction``. A foreign
session present and not streaming at the guard timestamp is a verified-idle
lease. The replay removes those from ``busy_slots`` and, when no streaming
foreign session remains, zeros the measured ``occupant_hold_s``; the resulting
occupancy is ``max(eta_prefill_s * after_busy_slots, after_occupant_hold)`` and
the ETA bounds are re-evaluated from the logged budget/deadline fields.

Limitations: the log does not carry each occupant record's own evidence, so a
line with both a streaming and an idle foreign session keeps the logged
measured hold (the replay is conservative there); an untracked measured-slot
term is not separable from the log and is left in place.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.proxy_logs import iter_proxy_log_lines

TS = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")
KV = re.compile(r"(\w+)=([^\s]+)")

GUARD = "local_admission_guard decision="
FALLBACK = "Fallback triggered"
FALLBACK_REASON = "reason=local_concurrency_limit"
DISPATCH_OUTCOME = "local_dispatch_outcome "
FIRST_BYTE = "dispatch_first_byte_ms="
STREAM_STARTED = "Stream started:"
STREAM_FINISHED = "Stream finished:"
LEASE_RENEWED = "lease_renewed "
LEASE_RELEASED = "lease_released "
LOCAL_EVICTION = "local_eviction "

ANONYMOUS = frozenset({"", "unknown"})
STATE_TTL = timedelta(hours=1)


def _is_named(session: str | None) -> bool:
    return bool(session) and session not in ANONYMOUS


def _parse_ts(line: str) -> datetime | None:
    match = TS.match(line)
    if match is None:
        return None
    try:
        return datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def _kv(line: str, anchor: str) -> dict[str, str]:
    index = line.find(anchor)
    if index < 0:
        return {}
    return dict(KV.findall(line[index + len(anchor):]))


@dataclass
class _Session:
    streaming: int = 0
    first_byte: bool = False
    present: bool = False
    expires_at: datetime | None = None
    last_seen: datetime | None = None

    def is_present(self, moment: datetime) -> bool:
        if self.streaming > 0:
            return True
        if not self.present:
            return False
        return self.expires_at is None or moment <= self.expires_at


class _State:
    def __init__(self, lease_timeout: float, teardown_grace: float) -> None:
        self.sessions: dict[str, _Session] = {}
        self.lease_timeout = lease_timeout
        self.teardown_grace = teardown_grace

    def _session(self, session: str, moment: datetime) -> _Session:
        state = self.sessions.get(session)
        if state is None:
            state = _Session()
            self.sessions[session] = state
        state.last_seen = moment
        return state

    def admit_local(self, session: str, moment: datetime) -> None:
        state = self._session(session, moment)
        # Both ``local_dispatch_outcome outcome=local_accepted`` and
        # ``Stream started: provider=local`` describe the same dispatch, so a
        # second admit line for an already-streaming session is idempotent.
        state.streaming = 1
        state.first_byte = False
        state.present = True
        state.expires_at = None

    def mark_first_byte(self, session: str, moment: datetime) -> None:
        state = self._session(session, moment)
        state.first_byte = True

    def finish_local(self, session: str, moment: datetime) -> None:
        state = self._session(session, moment)
        state.streaming = 0
        state.first_byte = False
        state.present = True
        state.expires_at = moment + timedelta(seconds=self.teardown_grace)

    def lease_renewed(self, session: str, moment: datetime) -> None:
        state = self._session(session, moment)
        if state.streaming == 0:
            state.present = True
            state.expires_at = moment + timedelta(seconds=self.lease_timeout)

    def release(self, session: str, moment: datetime) -> None:
        state = self._session(session, moment)
        state.streaming = 0
        state.present = False
        state.expires_at = None

    def prune(self, moment: datetime) -> None:
        cutoff = moment - STATE_TTL
        stale = [
            key
            for key, state in self.sessions.items()
            if state.streaming == 0
            and not state.present
            and state.last_seen is not None
            and state.last_seen < cutoff
        ]
        for key in stale:
            del self.sessions[key]

    def foreign_counts(self, session: str, moment: datetime) -> tuple[int, int]:
        """``(prefilling_foreign, verified_idle_foreign)`` at *moment*.

        A session that is streaming after its first byte is still a present
        record (counts in ``busy_slots``), but the guard's measured occupant
        term only prices a record with ``first_byte_seen`` false. So the
        first return counts only foreign sessions still *prefilling*.
        """
        prefilling = 0
        idle = 0
        for key, state in self.sessions.items():
            if key == session or not state.is_present(moment):
                continue
            if state.streaming > 0:
                if not state.first_byte:
                    prefilling += 1
            else:
                idle += 1
        return prefilling, idle


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    index = min(
        len(sorted_values) - 1,
        max(0, int(round((pct / 100.0) * (len(sorted_values) - 1)))),
    )
    return sorted_values[index]


def _distribution(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p90": 0.0, "p99": 0.0, "max": 0.0}
    ordered = sorted(values)
    return {
        "count": len(ordered),
        "mean": round(sum(ordered) / len(ordered), 2),
        "p50": round(_percentile(ordered, 50), 2),
        "p90": round(_percentile(ordered, 90), 2),
        "p99": round(_percentile(ordered, 99), 2),
        "max": round(ordered[-1], 2),
    }


def _float(fields: dict[str, str], key: str) -> float | None:
    try:
        return float(fields[key])
    except (KeyError, TypeError, ValueError):
        return None


def _int(fields: dict[str, str], key: str, default: int = 0) -> int:
    try:
        return int(float(fields[key]))
    except (KeyError, TypeError, ValueError):
        return default


def _is_eta_reason(reason: str) -> bool:
    return reason.startswith(
        (
            "eta_exceeds_budget",
            "prefill_eta_exceeds_deadline",
            "prefill_eta_exceeds_safety_budget",
        )
    )


def _after_occupancy(
    fields: dict[str, str], streaming_foreign: int, idle_foreign: int
) -> tuple[float, float]:
    """Return ``(after_occupancy_s, after_projected_s)`` for one guard line."""
    eta = _float(fields, "eta_prefill_s") or 0.0
    before_occupancy = _float(fields, "eta_occupancy_s") or 0.0
    if idle_foreign <= 0:
        return before_occupancy, eta + before_occupancy
    busy_before = _int(fields, "busy_slots", 0)
    # The floor the guard actually priced from: ``busy_slots`` normally, or
    # ``gate_occupancy`` under the opt-in free-gate rung (detectable because
    # the logged occupancy is below ``eta * busy_slots``).
    floor_basis = busy_before
    free_gate = False
    if eta > 0.0 and before_occupancy + 1e-6 < eta * busy_before:
        floor_basis = _int(fields, "gate_occupancy", 0)
        free_gate = True
    after_busy = max(0, busy_before - idle_foreign)
    after_basis = min(floor_basis, after_busy) if free_gate else after_busy
    hold = _float(fields, "occupant_hold_s") or 0.0
    if streaming_foreign == 0:
        after_hold = 0.0
    else:
        after_hold = hold
    after_occupancy = max(eta * after_basis, after_hold)
    # The fix can only lower occupancy; guard against a reconstruction
    # over-estimate from an unlogged state transition.
    after_occupancy = min(after_occupancy, before_occupancy)
    return after_occupancy, eta + after_occupancy


def _after_reject(
    fields: dict[str, str], reason: str, decision: str, projected: float
) -> bool:
    """Re-evaluate the ETA bounds; non-ETA refusals keep their verdict."""
    if decision != "reject":
        # The fix can only lower occupancy, so an admitted line stays admitted
        # (including an observe-policy line whose reason is an ETA token).
        return False
    if reason and not _is_eta_reason(reason):
        return True
    eta = _float(fields, "eta_prefill_s") or 0.0
    budget = _float(fields, "budget_s") or 0.0
    deadline = _float(fields, "deadline_s") or 0.0
    deadline_budget = _float(fields, "deadline_budget_s") or 0.0
    if budget > 0.0 and projected > budget:
        return True
    if deadline > 0.0 and projected >= deadline:
        return True
    if deadline_budget > 0.0 and eta > deadline_budget:
        return True
    return False


def attribute(
    log_dir: str,
    window_start: datetime,
    window_end: datetime,
    *,
    lease_timeout_seconds: float = 30.0,
    teardown_grace_seconds: float = 60.0,
    warmup_seconds: float = 6 * 3600.0,
) -> dict:
    """Report before/after guard occupancy metrics for one log window."""
    state = _State(lease_timeout_seconds, teardown_grace_seconds)
    read_from = window_start - timedelta(seconds=max(0.0, warmup_seconds))

    occupancy_before: list[float] = []
    occupancy_after: list[float] = []
    eta_rejects_before = 0
    eta_rejects_after = 0
    verified_idle_applied = 0
    admit_flips = 0
    bounces = 0
    occupancy_changed = 0
    processed_lines = 0

    relevant = []
    for _path, line in iter_proxy_log_lines(Path(log_dir)):
        if not any(
            marker in line
            for marker in (
                GUARD,
                FALLBACK_REASON,
                DISPATCH_OUTCOME,
                FIRST_BYTE,
                STREAM_STARTED,
                STREAM_FINISHED,
                LEASE_RENEWED,
                LEASE_RELEASED,
                LOCAL_EVICTION,
            )
        ):
            continue
        moment = _parse_ts(line)
        if moment is None or moment < read_from or moment > window_end:
            continue
        relevant.append((moment, line.rstrip("\n")))
    # Rotated files may overlap or be named in a non-chronological scheme:
    # sort and de-duplicate so the lifecycle machine sees each line once, in
    # order (the same method as attribute_local_concurrency.py).
    relevant.sort(key=lambda item: (item[0], item[1]))
    deduped: list[tuple[datetime, str]] = []
    previous: tuple[datetime, str] | None = None
    for item in relevant:
        if item == previous:
            continue
        deduped.append(item)
        previous = item

    for moment, line in deduped:
        processed_lines += 1
        if processed_lines % 50000 == 0:
            state.prune(moment)

        if GUARD in line:
            if moment < window_start:
                continue
            fields = _kv(line, "local_admission_guard ")
            decision = fields.get("decision", "")
            reason = fields.get("reason", "")
            streaming_foreign, idle_foreign = state.foreign_counts(
                fields.get("session", ""), moment
            )
            after_occupancy, after_projected = _after_occupancy(
                fields, streaming_foreign, idle_foreign
            )
            if idle_foreign > 0:
                verified_idle_applied += 1
            before_occ = _float(fields, "eta_occupancy_s")
            eta = _float(fields, "eta_prefill_s")
            if before_occ is not None and eta is not None:
                occupancy_before.append(before_occ)
                occupancy_after.append(after_occupancy)
                if abs(before_occ - after_occupancy) > 1e-9:
                    occupancy_changed += 1
            before_reject = decision == "reject"
            after_reject = _after_reject(fields, reason, decision, after_projected)
            if _is_eta_reason(reason):
                if before_reject:
                    eta_rejects_before += 1
                if after_reject:
                    eta_rejects_after += 1
            if before_reject and not after_reject:
                admit_flips += 1
            continue

        if moment >= window_start and FALLBACK in line and FALLBACK_REASON in line:
            bounces += 1
            continue

        # Lifecycle transitions are applied for warm-up and in-window lines.
        if FIRST_BYTE in line:
            session = _kv(line, "dispatch_first_byte_ms=").get("session", "")
            if _is_named(session):
                state.mark_first_byte(session, moment)
        elif DISPATCH_OUTCOME in line:
            fields = _kv(line, DISPATCH_OUTCOME)
            session = fields.get("session", "")
            if _is_named(session) and fields.get("outcome") == "local_accepted":
                state.admit_local(session, moment)
        elif STREAM_STARTED in line and " provider=local" in line:
            session = _kv(line, "Stream started:").get("session", "")
            if _is_named(session):
                state.admit_local(session, moment)
        elif STREAM_FINISHED in line and " provider=local" in line:
            session = _kv(line, STREAM_FINISHED).get("session", "")
            if _is_named(session):
                state.finish_local(session, moment)
        elif LEASE_RENEWED in line:
            session = _kv(line, LEASE_RENEWED).get("session", "")
            if _is_named(session):
                state.lease_renewed(session, moment)
        elif LEASE_RELEASED in line:
            session = _kv(line, LEASE_RELEASED).get("session", "")
            if _is_named(session):
                state.release(session, moment)
        elif LOCAL_EVICTION in line:
            session = _kv(line, LOCAL_EVICTION).get("session", "")
            if _is_named(session):
                state.release(session, moment)

    return {
        "window": {"start": window_start.isoformat(sep=" "), "end": window_end.isoformat(sep=" ")},
        "guard_lines": len(occupancy_before),
        "eta_occupancy_before": _distribution(occupancy_before),
        "eta_occupancy_after": _distribution(occupancy_after),
        "eta_rejects_before": eta_rejects_before,
        "eta_rejects_after": eta_rejects_after,
        "verified_idle_applied": verified_idle_applied,
        "occupancy_changed_lines": occupancy_changed,
        "admit_flips": admit_flips,
        "local_concurrency_limit_bounces": bounces,
        "local_concurrency_limit_bounces_after_replay": bounces,
        "method": (
            "replay: lifecycle-reconstructed verified-idle foreign leases "
            "removed from busy_slots and, when no streaming foreign session "
            "remains, from occupant_hold_s; ETA bounds re-evaluated from the "
            "logged budget/deadline fields (equal [start, end) window)"
        ),
    }


def _render(result: dict) -> str:
    before = result["eta_occupancy_before"]
    after = result["eta_occupancy_after"]
    lines = [
        f"window: {result['window']['start']} -> {result['window']['end']}",
        f"guard lines priced: {result['guard_lines']}",
        "eta_occupancy_s before: "
        f"p50={before['p50']} p90={before['p90']} p99={before['p99']} max={before['max']} mean={before['mean']}",
        "eta_occupancy_s after:  "
        f"p50={after['p50']} p90={after['p90']} p99={after['p99']} max={after['max']} mean={after['mean']}",
        f"eta rejects: {result['eta_rejects_before']} -> {result['eta_rejects_after']}",
        f"verified-idle lines: {result['verified_idle_applied']} admit flips: {result['admit_flips']}",
        f"local_concurrency_limit bounces: {result['local_concurrency_limit_bounces']} "
        f"(after replay {result['local_concurrency_limit_bounces_after_replay']})",
    ]
    return "\n".join(lines)


def _parse_dt(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d %H:%M:%S")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--log-dir", default="/var/log/llama-proxy")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--lease-timeout-seconds", type=float, default=30.0)
    parser.add_argument("--teardown-grace-seconds", type=float, default=60.0)
    parser.add_argument("--warmup-seconds", type=float, default=6 * 3600.0)
    args = parser.parse_args(argv)

    result = attribute(
        args.log_dir,
        _parse_dt(args.start),
        _parse_dt(args.end),
        lease_timeout_seconds=args.lease_timeout_seconds,
        teardown_grace_seconds=args.teardown_grace_seconds,
        warmup_seconds=args.warmup_seconds,
    )
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(_render(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
