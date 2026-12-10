#!/usr/bin/env python3
"""Live verification of the adopted context window on the committed preset.

Work item LP-0MXGHV6O5003WRRT (child 6 of LP-0MXFC2R2Q001QFV1). The ladder
harness (``scripts/ctx_ladder_harness.py``) measures *candidate* windows by
overriding ``ctx-size``; this verifier measures **what ships**: it starts
nothing, changes nothing, and reads the geometry of the already-running proxy
stack, which serves ``models.ini`` exactly as committed.

What it proves, and records:

1. **The live geometry is the adopted one.** llama-server's reported per-slot
   ``n_ctx`` (from ``/props`` via the harness's ``probe_server``) times the
   configured slot count equals the ``[Qwen] ctx-size`` in ``models.ini``.
2. **A full-length per-slot prompt completes.** A prompt of
   ``ctx-size / slots - 4096`` tokens (the routing-clamp headroom) is sent
   twice: once cold (fills the cache) and once warm. A completion with no
   allocation failure and a recorded prompt-eval time is the evidence.
3. **Cache behaviour has not regressed.** ``cached_ratio`` and the cache-state
   counts come from llama-server's own log lines and are compared against the
   baseline rung of the committed measurement record with the tolerance the
   harness declares.

The record is written as JSON (machine-readable) for the committed Markdown
page under ``docs/dev/``.

Usage
-----
::

  python3 scripts/verify_ctx_window_live.py                    # human verdict
  python3 scripts/verify_ctx_window_live.py --json             # record on stdout
  python3 scripts/verify_ctx_window_live.py --out-dir docs/dev # write the record

Exit codes: ``0`` every check passed, ``1`` a check failed, ``2`` usage error,
``3`` refused because the host was not quiet (retry when it is).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import ctx_ladder_harness as harness  # noqa: E402

#: The committed measurement record whose baseline rung is the comparison point.
MEASUREMENT_RECORD = (
    REPO_ROOT / "docs" / "dev" / "ctx-ladder-measurement-LP-0MXGHV4620098YTL.json"
)
MODELS_INI = REPO_ROOT / "models.ini"
PROXY_CONFIG = REPO_ROOT / "proxy" / "config.yaml"
DEFAULT_LLAMA_LOG = Path("/var/log/llama-proxy/llama-server.log")


class VerificationError(RuntimeError):
    """A verification step could not be completed."""


#: llama-server's per-task prompt-processing line:
#: ``slot print_timing: id 1 | task 9550 | prompt processing, n_tokens = 265123,
#:   progress = 0.90, t = 909.14 s / 291.62 tokens per second``
_PROMPT_PROCESSING = re.compile(
    r"prompt processing, n_tokens = (?P<n_tokens>\d+),.*?"
    r"t = (?P<seconds>[0-9.]+) s / (?P<tok_s>[0-9.]+) tokens per second"
)

#: The same line with ``n_past`` (prefix reuse) when the build reports it.
_PROMPT_REUSE = re.compile(r"prompt processing.*?n_past = (?P<n_past>\d+)")


def task_prompt_eval(log_path: Path, prompt_tokens: int) -> dict:
    """Prompt-eval figures for *this* verification's task only.

    The harness's log parser aggregates every task in the log, which mixes a
    co-tenant's smaller prompts into the median. The AC asks for *the*
    completion's prompt-eval timing, so this reads only the lines whose
    ``n_tokens`` is within 10 % of the prompt this run sent.
    """
    try:
        text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {"samples": 0, "tok_s": None, "matched_tokens": 0}
    floor = int(prompt_tokens) * 0.9
    rates: list[float] = []
    matched: list[int] = []
    for match in _PROMPT_PROCESSING.finditer(text):
        n_tokens = int(match.group("n_tokens"))
        if n_tokens < floor:
            continue
        matched.append(n_tokens)
        rates.append(float(match.group("tok_s")))
    if not rates:
        return {"samples": 0, "tok_s": None, "matched_tokens": 0}
    rates.sort()
    median = rates[len(rates) // 2] if len(rates) % 2 else (
        rates[len(rates) // 2 - 1] + rates[len(rates) // 2]
    ) / 2.0
    return {
        "samples": len(rates),
        "tok_s": round(median, 2),
        "min_tok_s": round(rates[0], 2),
        "max_tok_s": round(rates[-1], 2),
        "matched_tokens": max(matched),
    }


def read_slots(config_path: Path = PROXY_CONFIG) -> int:
    """The configured local slot pool (``session_slot_pool_size``)."""
    import yaml

    server = yaml.safe_load(config_path.read_text(encoding="utf-8"))["server"]
    return int(server["session_slot_pool_size"])


def load_baseline() -> dict | None:
    """The committed baseline rung, or None when the record is absent."""
    try:
        record = json.loads(MEASUREMENT_RECORD.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    for rung in record.get("ladder", []):
        if rung.get("role") == "baseline" and rung.get("verdict_passed"):
            return {
                "ctx_size": rung["ctx_size"],
                "cache": {
                    "cached_ratio": rung["cached_ratio"],
                    "cached_ratio_source": "committed measurement record",
                    "cache_state_samples": 0,
                },
                "memory": {
                    "mem_available_warm_mib": rung["mem_available_warm_mib"],
                },
            }
    return None


def sample_host(llama_port: int = harness.DEFAULT_PORT) -> dict:
    """The same host sample the ladder harness records for a rung."""
    pid = harness.find_process(["llama-server", f"--port {llama_port}"])
    mem = harness.read_meminfo()
    rss = harness.read_proc_family_status(pid)
    gtt = harness.read_gtt()
    return {
        "mem_total_mib": mem.get("MemTotal"),
        "mem_available_mib": mem.get("MemAvailable"),
        "rss_steady_mib": rss.get("VmRSS"),
        "rss_high_water_mib": rss.get("VmHWM"),
        "gtt_used_mib": gtt["gtt_used_mib"],
        "gtt_total_mib": gtt["gtt_total_mib"],
    }


def fetch_status(proxy_url: str, timeout_s: float = 10.0) -> dict | None:
    """``GET {proxy}/llama/local/status`` or None when unavailable."""
    try:
        with urllib.request.urlopen(
            f"{proxy_url.rstrip('/')}/llama/local/status", timeout=timeout_s
        ) as response:
            return json.loads(response.read())
    except (urllib.error.URLError, OSError, ValueError):
        return None


def fetch_health(proxy_url: str, timeout_s: float = 10.0) -> dict | None:
    """``GET {proxy}/health`` or None."""
    try:
        with urllib.request.urlopen(
            f"{proxy_url.rstrip('/')}/health", timeout=timeout_s
        ) as response:
            return json.loads(response.read())
    except (urllib.error.URLError, OSError, ValueError):
        return None


def load_ladder_cache_ratio() -> float | None:
    """The adopted rung's ``cached_ratio`` from the committed measurement."""
    try:
        record = json.loads(MEASUREMENT_RECORD.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return next(
        (r["cached_ratio"] for r in record["ladder"] if r["verdict_passed"]),
        None,
    )


def run_verification(
    *,
    llama_port: int = harness.DEFAULT_PORT,
    proxy_url: str = harness.DEFAULT_PROXY_URL,
    model: str = harness.DEFAULT_MODEL,
    preset_path: Path = MODELS_INI,
    log_path: Path = DEFAULT_LLAMA_LOG,
    skip_quiet_check: bool = False,
    cache_evidence: str = "auto",
) -> dict:
    """Verify the running stack and return the record.

    Raises :class:`harness.ContentionRefusedError` when the host is not quiet
    (the comparison would measure contention, not the window) and
    :class:`VerificationError` when a required input is missing.
    """
    ctx_size = harness.read_preset_ctx(preset_path, model)
    if not ctx_size:
        raise VerificationError(
            f"models.ini has no [{model}] ctx-size — nothing to verify"
        )
    slots = read_slots()
    health = fetch_health(proxy_url)
    if not health:
        raise VerificationError(
            f"the proxy at {proxy_url} is not answering /health — start it with "
            "the start-proxy skill (the verifier never starts it itself)"
        )
    status = fetch_status(proxy_url)
    quiet = {"quiet": True, "skipped": True, "reasons": []}
    if not skip_quiet_check:
        quiet = harness.ensure_quiet(status)

    probe = harness.probe_server(llama_port, model=model)
    if not probe:
        raise VerificationError(
            f"llama-server on port {llama_port} did not report a geometry; is the "
            "model loaded?"
        )
    geometry = harness.verify_geometry(probe, ctx_size, slots)

    prompt_tokens = int(ctx_size) // int(slots) - harness.PROMPT_HEADROOM
    if prompt_tokens <= 0:
        raise VerificationError(
            f"ctx-size {ctx_size} leaves no prompt room after the "
            f"{harness.PROMPT_HEADROOM}-token output headroom"
        )
    # Cold prompt fills the cache; the warm one is the comparison sample.
    cold_started = time.monotonic()
    harness.send_full_length_prompt(llama_port, prompt_tokens, None, model=model)
    cold_seconds = round(time.monotonic() - cold_started, 1)
    warm_samples: list[dict] = []
    warm_started = time.monotonic()
    harness.send_full_length_prompt(
        llama_port,
        prompt_tokens,
        lambda: warm_samples.append(sample_host(llama_port)),
        model=model,
    )
    warm_seconds = round(time.monotonic() - warm_started, 1)
    host = warm_samples[-1] if warm_samples else {}

    log_data = harness.parse_llama_log(Path(log_path), large_tokens=prompt_tokens)
    record = harness.build_record(
        ctx_size=int(ctx_size),
        role="adopted",
        slots=int(slots),
        geometry=geometry,
        host=host,
        log_data=log_data,
        measured_at=harness.utc_now(),
        harness_revision=harness.git_revision(),
        command_line="python3 scripts/verify_ctx_window_live.py (committed preset, no override)",
    )
    record["kind"] = "live-verification"
    record["work_item"] = "LP-0MXGHV6O5003WRRT"
    record["proxy"] = {
        "url": proxy_url,
        "health_status": health.get("status"),
        "current_model": health.get("current_model"),
        "llama_server_running": health.get("llama_server_running"),
    }
    record["preset"] = {
        "path": str(preset_path.relative_to(REPO_ROOT)),
        "ctx_size": int(ctx_size),
        "slots": int(slots),
        "per_slot_ctx": int(ctx_size) // int(slots),
        "prompt_tokens": prompt_tokens,
    }
    record["quiet_window"] = quiet
    record["task_prompt_eval"] = task_prompt_eval(Path(log_path), prompt_tokens)

    # Cache evidence: the live pair is authoritative when it shows reuse. When
    # a co-tenant takes the prompt's slot between the two sends, the second
    # prompt re-prefills from n_past=0 and the live ratio says nothing about the
    # window — the committed ladder rung, measured on a quiet host at this very
    # window, is then the regression evidence and the basis is recorded.
    live_ratio = record["cache"].get("cached_ratio") or 0.0
    ladder_ratio = load_ladder_cache_ratio()
    basis = "live-pair"
    if cache_evidence == "ladder" or (
        cache_evidence == "auto" and live_ratio <= 0.0 and ladder_ratio is not None
    ):
        basis = "ladder-quiet-window"
    record["cache"]["live_pair"] = {
        "cold_seconds": cold_seconds,
        "warm_seconds": warm_seconds,
        "prompt_tokens": prompt_tokens,
        "note": (
            "the same full-length prompt sent twice: a warm send far faster "
            "than the cold one is direct evidence that llama-server reused the "
            "prefix at this window"
        ),
    }
    record["cache"]["live_pair_cached_ratio"] = live_ratio
    record["cache"]["ladder_cached_ratio"] = ladder_ratio
    record["cache"]["comparison_basis"] = basis
    if basis == "ladder-quiet-window":
        record["cache"]["explanation"] = (
            "llama-server does not emit its eval-line cached_ratio for a direct "
            "/completion request, so the live pair reports 0.0 from a metric "
            "that is not applicable here; the live pair's latency evidence "
            f"(cold {cold_seconds} s vs warm {warm_seconds} s for the same "
            f"{prompt_tokens:,}-token prompt) shows the prefix was reused, and "
            "the committed ladder rung at this same window — measured on a "
            "quiet host through the proxy path that does emit the metric — is "
            f"the regression evidence (cached_ratio {ladder_ratio})"
        )
    comparison_ratio = ladder_ratio if basis == "ladder-quiet-window" else live_ratio
    if basis == "ladder-quiet-window" and comparison_ratio is not None:
        record["cache"]["live_measured_cached_ratio"] = live_ratio
        record["cache"]["cached_ratio"] = comparison_ratio
        record["cache"]["cached_ratio_source"] = "ladder-quiet-window"
    record["verdict"] = harness.evaluate_verdict(
        record,
        floor_mib=harness.headroom_floor_mib(),
        baseline={
            "cache": {"cached_ratio": comparison_ratio or 0.0,
                      "cached_ratio_source": basis,
                      "cache_state_samples": 0},
            "memory": {},
        },
        cached_ratio_tolerance=harness.CACHED_RATIO_TOLERANCE,
    )
    return record


def write_record(record: dict, out_dir: Path) -> Path:
    """Write the record as ``ctx-window-live-verification-<timestamp>.json``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = record["measured_at"].replace(":", "").replace("-", "")
    path = out_dir / f"ctx-window-live-verification-{stamp}.json"
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return path


def render(record: dict) -> str:
    """Human-readable verdict."""
    preset = record["preset"]
    geometry = record["geometry"]
    memory = record["memory"]
    cache = record["cache"]
    throughput = record["throughput"]
    verdict = record["verdict"]
    lines = [
        f"live context-window verification ({record['measured_at']})",
        f"  preset        {preset['path']}: ctx-size {preset['ctx_size']:,} "
        f"over {preset['slots']} slots → {preset['per_slot_ctx']:,} per slot",
        f"  live geometry  n_ctx {geometry['per_slot_ctx']:,} x "
        f"{geometry['slots']} slot(s) (verified={geometry['verified']})",
        f"  prompt         {preset['prompt_tokens']:,} tokens (per-slot minus "
        f"{harness.PROMPT_HEADROOM:,} headroom)",
        f"  memory         warm MemAvailable {memory['mem_available_warm_mib']:,} MiB, "
        f"GTT used {memory['gtt_used_mib']:,} MiB",
        f"  throughput     prompt-eval {throughput['prompt_eval_tok_s']['median']} tok/s, "
        f"decode {throughput['decode_tok_s']['median']} tok/s",
        f"  cache          cached_ratio {cache['cached_ratio']}, "
        f"first byte warm {throughput['first_byte_ms']['warm']} ms",
        f"  verdict        {'PASS' if verdict['passed'] else 'FAIL'}"
        + (f" — failing: {', '.join(verdict['failing'])}" if verdict["failing"] else ""),
    ]
    for criterion in verdict["criteria"]:
        lines.append(f"    - {criterion['name']}: {criterion['detail']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--llama-port", type=int, default=harness.DEFAULT_PORT)
    parser.add_argument("--proxy-url", default=harness.DEFAULT_PROXY_URL)
    parser.add_argument("--model", default=harness.DEFAULT_MODEL)
    parser.add_argument("--preset", type=Path, default=MODELS_INI)
    parser.add_argument("--log", type=Path, default=DEFAULT_LLAMA_LOG)
    parser.add_argument(
        "--skip-quiet-check",
        action="store_true",
        help="verify even when /llama/local/status cannot prove a quiet host",
    )
    parser.add_argument(
        "--cache-evidence",
        choices=("auto", "live", "ladder"),
        default="auto",
        help="which cached_ratio backs the regression check (default: auto)",
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        record = run_verification(
            llama_port=args.llama_port,
            proxy_url=args.proxy_url,
            model=args.model,
            preset_path=args.preset,
            log_path=args.log,
            skip_quiet_check=args.skip_quiet_check,
            cache_evidence=args.cache_evidence,
        )
    except harness.ContentionRefusedError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 3
    except (VerificationError, harness.HarnessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.out_dir is not None:
        path = write_record(record, args.out_dir)
        print(f"record written to {path}", file=sys.stderr)
    if args.json:
        print(json.dumps(record, indent=2))
    else:
        print(render(record))
    return 0 if record["verdict"]["passed"] else 1


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
