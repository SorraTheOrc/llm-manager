#!/usr/bin/env python3
"""Live busy-engine probe for ``/llama/local/status`` (LP-0MW3ED85H001AX7Z).

Drives a controlled local decode through the proxy — using a **local-only**
model so the request can never be bounced to a paid remote tier — while polling
the status endpoint at a fixed cadence. It then reports the post-change
contract metrics measured during the decode-only active-generation window:

  * **stale-poll rate** — fraction of polls whose ``slots_detail_stale`` /
    ``slot_counts_stale`` / ``slots_stale`` is true (AC1);
  * **ETA availability** — fraction of polls with a usable
    ``prefill_eta_seconds`` / ``queue_eta_seconds``, and how often an explicit
    ``*_eta_stale`` marker + age is published instead (AC3);
  * **no fossil ``generating``** — after this probe's own dispatch is released,
    no slot may keep reporting ``phase=decode`` / ``lease_state=generating`` for
    the probe's session (AC2);
  * **decode throughput** — tokens/s from the engine's own per-slot
    ``n_decoded`` counter, cross-checked against the streamed-chunk cadence
    (AC4: a status read must not slow the running decode).

The script is *diagnostic evidence*, not an assertion gate: the committed
regression suite (``proxy/tests/test_slots_busy_engine_policy.py``) pins the
contract in CI, and this script produces the live numbers a work item records.
It exits non-zero only when the probe itself cannot run.

Usage (against a running proxy whose local engine is loaded — use a quiet
window so the probe's own decode is the only load, which makes the throughput
figure comparable to the nightly baseline)::

    python3 proxy/scripts/probe_busy_status.py \
        --base-url http://127.0.0.1:8000 \
        --model private --max-tokens 256 --json
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import uuid

try:
    import httpx
except ImportError:  # pragma: no cover - operator convenience message
    sys.stderr.write(
        "error: httpx is required (run with the proxy venv: "
        "proxy/.venv/bin/python3 proxy/scripts/probe_busy_status.py)\n"
    )
    raise SystemExit(2)


_FOSSIL_PHASES = {"decode", "generating"}
_FOSSIL_LEASE_STATES = {"generating", "decode"}


def _drive_decode(
    base_url: str,
    model: str,
    max_tokens: int,
    session_id: str,
    prompt: str,
    out: dict,
) -> None:
    """Run one streaming local chat completion, recording token timestamps."""
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = {
        "X-Session-Id": session_id,
        # Pin local while the request fits; the local-only model chain also
        # guarantees no remote tier can serve it.
        "X-Local-Preference": "local-preferred",
    }
    token_times: list[float] = []
    usage = None
    error = None
    started = time.monotonic()
    try:
        with httpx.Client(timeout=300.0) as client:
            with client.stream("POST", url, json=payload, headers=headers) as resp:
                if resp.status_code != 200:
                    body = resp.read().decode("utf-8", "replace")[:500]
                    error = f"HTTP {resp.status_code}: {body}"
                    out.update(
                        {
                            "started": started,
                            "finished": time.monotonic(),
                            "token_times": token_times,
                            "usage": usage,
                            "error": error,
                        }
                    )
                    return
                for raw_line in resp.iter_lines():
                    if not raw_line:
                        continue
                    line = raw_line.strip()
                    if line.startswith("data:"):
                        line = line[5:].strip()
                    if line == "[DONE]":
                        break
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    choices = chunk.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        # Qwen3 emits thinking tokens as ``reasoning_content``
                        # and the answer as ``content``; count both so the
                        # cadence reflects real decode throughput.
                        if delta.get("content") or delta.get("reasoning_content"):
                            token_times.append(time.monotonic())
    except Exception as exc:  # pragma: no cover - network/environment failure
        error = f"{type(exc).__name__}: {exc}"
    out.update(
        {
            "started": started,
            "finished": time.monotonic(),
            "token_times": token_times,
            "usage": usage,
            "error": error,
        }
    )


def _slot_for_session(payload: dict, session_id: str) -> dict | None:
    for slot in payload.get("slots") or []:
        if slot.get("owner_session_id") == session_id:
            return slot
    return None


def _poll_status(base_url: str, status_path: str, timeout: float) -> dict:
    url = f"{base_url.rstrip('/')}{status_path}"
    with httpx.Client(timeout=timeout) as client:
        resp = client.get(url)
        resp.raise_for_status()
        body = resp.json()
        # Attach a client-side receive timestamp for window arithmetic.
        body["_received_at"] = time.monotonic()
        return body


def _summarise(
    *,
    polls: list[dict],
    session_id: str,
    decode_started: float,
    decode_finished: float,
    settle_seconds: float,
    stream_tok_s: float | None,
    slot_tok_s: float | None,
) -> dict:
    def in_decode_window(p: dict) -> bool:
        t = p["_received_at"]
        return decode_started <= t <= decode_finished

    window = [p for p in polls if in_decode_window(p)] or polls
    n = len(window)

    def rate(pred) -> float:
        return (sum(1 for p in window if pred(p)) / n) if n else 0.0

    detail_stale = rate(lambda p: bool(p.get("slots_detail_stale")))
    counts_stale = rate(lambda p: bool(p.get("slot_counts_stale")))
    slots_stale = rate(lambda p: bool(p.get("slots_stale")))

    eta_available = rate(
        lambda p: p.get("prefill_eta_seconds") is not None
        and p.get("queue_eta_seconds") is not None
    )
    prefill_eta_nonnull = rate(lambda p: p.get("prefill_eta_seconds") is not None)
    queue_eta_nonnull = rate(lambda p: p.get("queue_eta_seconds") is not None)
    prefill_eta_stale = rate(lambda p: bool(p.get("prefill_eta_stale")))
    queue_eta_stale = rate(lambda p: bool(p.get("queue_eta_stale")))
    # "honest" = value published (live or stale-marked) OR no measurement yet.
    # The defect is a silent null for the whole window while a value existed.
    eta_honest = rate(
        lambda p: (
            p.get("prefill_eta_seconds") is not None
            or p.get("prefill_eta_stale")
            or (p.get("prefill_eta_samples") in (0, None))
        )
    )

    # Fossil check: only polls after release (+ grace), where a slot still
    # attributes the probe's session to an active decode/lease.
    grace = 3.0
    fossil_polls = []
    for p in polls:
        if p["_received_at"] < decode_finished + grace:
            continue
        slot = _slot_for_session(p, session_id)
        if slot is None:
            continue
        phase = (slot.get("phase") or "").lower()
        lease = (slot.get("lease_state") or "").lower()
        if phase in _FOSSIL_PHASES or lease in _FOSSIL_LEASE_STATES:
            fossil_polls.append(
                {
                    "age_after_release_s": round(p["_received_at"] - decode_finished, 2),
                    "slot_id": slot.get("slot_id"),
                    "phase": slot.get("phase"),
                    "lease_state": slot.get("lease_state"),
                    "abandoned": slot.get("abandoned"),
                    "abandonment_reason": slot.get("abandonment_reason"),
                }
            )

    acquired = [p for p in polls if _slot_for_session(p, session_id) is not None]
    schema = window[0].get("status_schema_version") if window else None
    metrics_available = window[0].get("slots_metrics_available") if window else None
    field_sources = window[0].get("slots_field_sources") if window else None

    return {
        "session_id": session_id,
        "poll_count": len(polls),
        "decode_window_poll_count": n,
        "status_schema_version": schema,
        "slots_metrics_available": metrics_available,
        "slots_field_sources_sample": field_sources,
        "acquired_poll_count": len(acquired),
        "slots_detail_stale_rate": round(detail_stale, 4),
        "slot_counts_stale_rate": round(counts_stale, 4),
        "slots_stale_rate": round(slots_stale, 4),
        "prefill_eta_present_rate": round(prefill_eta_nonnull, 4),
        "queue_eta_present_rate": round(queue_eta_nonnull, 4),
        "both_eta_present_rate": round(eta_available, 4),
        "prefill_eta_stale_rate": round(prefill_eta_stale, 4),
        "queue_eta_stale_rate": round(queue_eta_stale, 4),
        "eta_honest_rate": round(eta_honest, 4),
        "fossil_generating_polls": fossil_polls,
        "decode_tok_per_s_from_stream": (
            round(stream_tok_s, 2) if stream_tok_s is not None else None
        ),
        "decode_tok_per_s_from_slot_counter": (
            round(slot_tok_s, 2) if slot_tok_s is not None else None
        ),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--status-path", default="/llama/local/status")
    ap.add_argument("--model", default="private", help="local-only model alias")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--poll-interval", type=float, default=1.0)
    ap.add_argument("--settle-seconds", type=float, default=8.0)
    ap.add_argument(
        "--prompt",
        default=(
            "Write a long, detailed numbered list of practical techniques for "
            "keeping a large language model generating text continuously for a "
            "minute or more. Be thorough and explain each technique."
        ),
    )
    ap.add_argument("--json", action="store_true", help="emit a JSON report")
    ap.add_argument(
        "--control",
        action="store_true",
        help=(
            "control run: drive the decode WITHOUT status polling, to compare "
            "decode throughput against the polled run (AC4: a status read must "
            "not delay the generation)"
        ),
    )
    args = ap.parse_args(argv)

    session_id = f"probe-{uuid.uuid4().hex[:12]}"
    decode: dict = {}
    gen_thread = threading.Thread(
        target=_drive_decode,
        args=(
            args.base_url,
            args.model,
            args.max_tokens,
            session_id,
            args.prompt,
            decode,
        ),
        daemon=True,
    )

    polls: list[dict] = []
    decode_started = None
    decode_finished = None
    gen_thread.start()

    if args.control:
        # AC4 control: no status polling during the decode at all.
        gen_thread.join()
        decode_started = decode.get("started")
        decode_finished = decode.get("finished")
        token_times = decode.get("token_times") or []
        stream_tok_s = None
        if len(token_times) >= 2 and token_times[-1] > token_times[0]:
            stream_tok_s = (len(token_times) - 1) / (token_times[-1] - token_times[0])
        result = {
            "ok": not decode.get("error"),
            "mode": "control-no-status-polling",
            "session_id": session_id,
            "error": decode.get("error"),
            "usage": decode.get("usage"),
            "decode_seconds": round((decode_finished or 0) - (decode_started or 0), 2),
            "decode_tok_per_s_from_stream": (
                round(stream_tok_s, 2) if stream_tok_s is not None else None
            ),
        }
        print(json.dumps(result, indent=2) if args.json else result)
        return 0 if result["ok"] else 1

    # Poll until the generation finishes, then keep polling for the settle
    # window so a released-but-fossil slot would be observed.
    while True:
        running = gen_thread.is_alive()
        try:
            polls.append(_poll_status(args.base_url, args.status_path, timeout=10.0))
        except Exception as exc:
            sys.stderr.write(f"warning: status poll failed: {exc}\n")
        if not running:
            break
        time.sleep(args.poll_interval)

    gen_thread.join(timeout=5.0)
    decode_started = decode.get("started")
    decode_finished = decode.get("finished")

    settle_until = time.monotonic() + args.settle_seconds
    while time.monotonic() < settle_until:
        try:
            polls.append(_poll_status(args.base_url, args.status_path, timeout=10.0))
        except Exception as exc:
            sys.stderr.write(f"warning: status poll failed: {exc}\n")
        time.sleep(args.poll_interval)

    if decode.get("error"):
        result = {
            "ok": False,
            "error": decode["error"],
            "session_id": session_id,
            "hint": (
                "the probe could not run a local decode (local engine busy/idle "
                "gate or unreachable) — retry in a quiet window"
            ),
        }
        print(json.dumps(result, indent=2) if args.json else result)
        return 1

    token_times = decode.get("token_times") or []
    stream_tok_s = None
    if len(token_times) >= 2 and token_times[-1] > token_times[0]:
        stream_tok_s = (len(token_times) - 1) / (token_times[-1] - token_times[0])

    # Slot-counter throughput: sample the engine's own n_decoded counter on the
    # *processing* slot across polls. We deliberately do not key on
    # owner_session_id: a slot reused inside the session-affinity idle window
    # can still carry the previous owner's id while it decodes for the current
    # request, so the authoritative signal is is_processing / n_decoded itself.
    samples = []
    for p in polls:
        processing = [
            s
            for s in (p.get("slots") or [])
            if s.get("is_processing") and isinstance(s.get("n_decoded"), int)
        ]
        if processing:
            samples.append(
                (p["_received_at"], sum(s["n_decoded"] for s in processing))
            )
    slot_tok_s = None
    if len(samples) >= 2 and samples[-1][0] > samples[0][0]:
        d_tokens = samples[-1][1] - samples[0][1]
        d_time = samples[-1][0] - samples[0][0]
        if d_time > 0 and d_tokens >= 0:
            slot_tok_s = d_tokens / d_time

    summary = _summarise(
        polls=polls,
        session_id=session_id,
        decode_started=decode_started or time.monotonic(),
        decode_finished=decode_finished or time.monotonic(),
        settle_seconds=args.settle_seconds,
        stream_tok_s=stream_tok_s,
        slot_tok_s=slot_tok_s,
    )
    summary["ok"] = True
    summary["usage"] = decode.get("usage")
    summary["decode_seconds"] = round(
        (decode_finished or 0) - (decode_started or 0), 2
    )

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        for key, value in summary.items():
            print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
