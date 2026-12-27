#!/usr/bin/env python3
# <!-- REFACTOR-LP-0MXJNQFPW007LZ3D
# smell: unused_import
# severity: critical
# description: Undefined name `run_memory_mode`
# -->
"""Slot save/restore measurement harness (LP-0MVKU0RG0002WWF2).

The reusable measurement core of the virtual-slot spike
(``LP-0MVGD9ZKI004ETTE``): every later measurement child drives this module
rather than growing its own plumbing. It can

1. build prompts of an **exact native token size** (38K / 72K / 100K / 124K by
   default) using the project's own tokenizer registry, so a "38K" fixture is
   38 000 Qwen tokens rather than a chars/4 guess;
2. drive llama-server's slot endpoints directly
   (``POST /slots/{id}?action=save`` and ``?action=restore``) with the proxy's
   real call shape;
3. issue a deterministic completion on the restored slot and read llama.cpp's
   own ``timings``; and
4. record failures as measurement outcomes instead of retrying them away.

Usage
-----
::

    # Offline: validate the four fixture sizes against the native tokenizer
    # (no llama-server, no GPU, no proxy needed)
    python3 -m proxy.benchmarks.slot_save_restore_benchmark --dry-run
    python3 -m proxy.benchmarks.slot_save_restore_benchmark --dry-run --json

    # Live: save + restore + one verification completion per band
    python3 -m proxy.benchmarks.slot_save_restore_benchmark \\
        --base-url http://127.0.0.1:8080 --slot-id 0 --model Qwen

Results land in ``results/<run-label>/raw.json`` (one row per attempt) and
``results/<run-label>/report.md``; ``--output-dir`` overrides the root (the
default is ``proxy/benchmarks/results``, the committed-artifact convention).

The save/restore request (``proxy/proxy/session.py::_call_slot_endpoint``)
-----------------------------------------------------------------------
``POST {base_url}/slots/{slot_id}?action={save|restore}`` with
``{"filename": <basename>}`` (plus ``model`` when one is configured). The
timeout is the live adaptive one from ``proxy/config.yaml``::

    min(session_slot_timeout_seconds
        + session_slot_timeout_per_token_seconds * target_tokens,
        session_slot_max_timeout_seconds)

i.e. ``min(3.0 + 0.0015 * tokens, 60)`` with the shipped values. Every attempt
records the timeout it was issued under, so a timeout is data about where that
model stops describing reality — never a harness failure.

Hit signal: both of llama-server's signals are supported
-------------------------------------------------------
A restore hit is defined by tokens, never by wall time::

    cached_tokens = prompt_total - timings.prompt_n

``prompt_total`` is the verification completion's ``usage.prompt_tokens``
(exact, chat template included) falling back to the fixture's native token
count; ``timings.prompt_n`` is what llama-server actually reprocessed, and
``prompt_n == 0`` is a full cache hit (ratio 1.0). The save/restore responses'
own echo (``n_saved`` / ``n_restored``) is recorded as ``server_tokens``
alongside — the harness therefore works whether or not llama-server echoes
those fields, and the llama-server log line (``prompt_save: ... length N``)
remains an independent third check.

Failure policy: record, never retry
-----------------------------------
Every attempt is one row with ``outcome`` in
``ok | http_error | timeout | exception | skipped``. A failed save skips its
restore (there is no snapshot to restore) and its completion; a restore whose
snapshot file is absent is ``skipped`` with ``error=snapshot_missing`` —
mirroring ``_restore_slot_snapshot``, which refuses a missing file. The run
continues to the next band, because a retry would silently replace a timeout
with a success and destroy the measurement the spike needs.

Import discipline
-----------------
This is an analysis tool, never production code: :data:`SLOT_SAVE_RESTORE_BENCHMARK_SENTINEL`
lets the guard test prove no production module imports it, and the module's own
import graph stays stdlib + ``httpx``. The tokenizer registry is resolved
**lazily** (``proxy.tokenizers.get_tokenizer`` — the read-only registry
``proxy.provider._get_tokenizer_for_model`` itself calls), so importing the
harness pulls in no request-path module; the parity test pins its counts to the
provider's resolution chain.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import re
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

import httpx

#: Copied into any module that imports this harness, so the AC5 guard test can
#: prove the harness stayed out of the production import graph.
SLOT_SAVE_RESTORE_BENCHMARK_SENTINEL = "slot-save-restore-benchmark"

TOOL_NAME = "slot_save_restore_benchmark"
SCHEMA_VERSION = 1

#: Repo root whose live config the harness describes. Matches
#: ``slot_benchmark.PROJECT_ROOT`` (reuse of the result-dir convention):
#: ``LLAMA_PROXY_BENCHMARK_ROOT`` lets the harness code live in a worktree while
#: it operates on the live checkout's config.
PROJECT_ROOT = Path(os.environ.get("LLAMA_PROXY_BENCHMARK_ROOT") or Path(__file__).resolve().parent.parent.parent)
CONFIG_YAML = PROJECT_ROOT / "proxy" / "config.yaml"
#: Append-only measurement artifacts live beside the harness (committed
#: convention: ``proxy/benchmarks/results/<run-label>/``).
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "results"

# ---------------------------------------------------------------------------
# Attempt vocabulary
# ---------------------------------------------------------------------------

OUTCOME_OK = "ok"
OUTCOME_HTTP_ERROR = "http_error"
OUTCOME_TIMEOUT = "timeout"
OUTCOME_EXCEPTION = "exception"
OUTCOME_SKIPPED = "skipped"

#: Every attempt row carries exactly these keys (``None`` where the request
#: never ran), so later measurement children only add columns.
ATTEMPT_FIELDS: tuple[str, ...] = (
    "sequence",
    "band",
    "target_tokens",
    "fixture_tokens",
    "action",
    "slot_id",
    "filename",
    "outcome",
    "elapsed_s",
    "timeout_s",
    "status_code",
    "error",
    "server_tokens",
    "server_ms",
    "prompt_n",
    "prompt_total",
    "prompt_ms",
    "prompt_per_second",
    "cached_tokens",
    "cached_ratio",
)

MAX_ERROR_CHARS = 300

#: Private module name for the by-path tokenizer registry load (see
#: :func:`_registry_get_tokenizer`).
_REGISTRY_MODULE_NAME = "_slot_save_restore_tokenizer_registry"


# ---------------------------------------------------------------------------
# Bands
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Band:
    """One prompt-size band: a display name and its native-token target."""

    name: str
    target_tokens: int


#: The four sizes the spike's measurement children need (38K / 72K / 100K /
#: 124K native tokens).
DEFAULT_BANDS: tuple[Band, ...] = (
    Band("38k", 38_000),
    Band("72k", 72_000),
    Band("100k", 100_000),
    Band("124k", 124_000),
)

_BANDS_BY_NAME = {band.name: band for band in DEFAULT_BANDS}


def parse_bands(spec: str | None = None) -> tuple[Band, ...]:
    """Parse a ``--bands`` spec (names and/or explicit token counts)."""
    if spec is None or not str(spec).strip():
        return DEFAULT_BANDS
    bands: list[Band] = []
    for raw in str(spec).split(","):
        token = raw.strip().lower()
        if not token:
            continue
        if token in _BANDS_BY_NAME:
            bands.append(_BANDS_BY_NAME[token])
            continue
        if token.isdigit() and int(token) > 0:
            size = int(token)
            name = f"{size // 1000}k" if size % 1000 == 0 else str(size)
            bands.append(Band(name, size))
            continue
        known = ", ".join(band.name for band in DEFAULT_BANDS)
        raise ValueError(f"unknown band {raw.strip()!r}; use a name ({known}) or an explicit token count")
    if not bands:
        raise ValueError("no bands requested")
    return tuple(bands)


# ---------------------------------------------------------------------------
# Adaptive timeout model (production parity, pinned by a test)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TimeoutModel:
    """The live slot-persistence timeout model (three config keys)."""

    base_seconds: float = 3.0
    per_token_seconds: float = 0.0015
    cap_seconds: float = 60.0

    def timeout_for(self, tokens: int) -> float:
        """``min(base + per_token * tokens, cap)`` — the production formula."""
        return min(self.base_seconds + self.per_token_seconds * max(0, int(tokens)), self.cap_seconds)


#: The values shipped in ``proxy/config.yaml``: ``min(3.0 + 0.0015 * tokens, 60)``.
DEFAULT_TIMEOUT_MODEL = TimeoutModel()

_TIMEOUT_KEYS = {
    "base_seconds": "session_slot_timeout_seconds",
    "per_token_seconds": "session_slot_timeout_per_token_seconds",
    "cap_seconds": "session_slot_max_timeout_seconds",
}


def timeout_model_from_config(server_config: dict | None) -> TimeoutModel:
    """Build a :class:`TimeoutModel` from a ``server:`` config mapping."""
    config = server_config or {}

    def _read(field_name: str, default: float) -> float:
        value = config.get(_TIMEOUT_KEYS[field_name])
        try:
            return default if value is None else float(value)
        except (TypeError, ValueError):
            return default

    return TimeoutModel(
        base_seconds=_read("base_seconds", DEFAULT_TIMEOUT_MODEL.base_seconds),
        per_token_seconds=_read("per_token_seconds", DEFAULT_TIMEOUT_MODEL.per_token_seconds),
        cap_seconds=_read("cap_seconds", DEFAULT_TIMEOUT_MODEL.cap_seconds),
    )


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load ``config.yaml`` (fail-open to ``{}``: the harness runs in worktrees)."""
    path = Path(config_path) if config_path is not None else CONFIG_YAML
    try:
        import yaml

        loaded = yaml.safe_load(path.read_text())
    except Exception:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def resolve_timeout_model(config_path: Path | None = None) -> TimeoutModel:
    """The configured timeout model, or the shipped defaults when unreadable."""
    server = load_config(config_path).get("server")
    return timeout_model_from_config(server if isinstance(server, dict) else {})


def resolve_snapshot_dir(config_path: Path | None = None) -> Path:
    """Directory llama-server writes slot snapshots into."""
    server = load_config(config_path).get("server")
    configured = server.get("session_slot_save_path") if isinstance(server, dict) else None
    if configured:
        return Path(str(configured))
    return PROJECT_ROOT / "slot-cache"


# ---------------------------------------------------------------------------
# Native tokenizer resolution (lazy, read-only)
# ---------------------------------------------------------------------------


class TokenizerUnavailableError(RuntimeError):
    """No native tokenizer could be resolved, so exact fixture sizes are impossible."""


@dataclass(frozen=True)
class TokenizerResolution:
    """A lazily resolved native tokenizer plus the config entry it came from."""

    name: str
    tokenizer: Any
    source: str
    model: str | None = None

    def count(self, text: str) -> int:
        """Exact native token count of *text*; raises rather than guessing."""
        try:
            encoded = self.tokenizer.encode(text)
        except Exception as exc:  # pragma: no cover - registry errors are exceptional
            raise TokenizerUnavailableError(
                f"tokenizer {self.name!r} failed to encode the fixture: {exc}"
            ) from exc
        ids = getattr(encoded, "ids", None)
        if ids is None:
            raise TokenizerUnavailableError(f"tokenizer {self.name!r} returned no token ids")
        return len(ids)


def _registry_get_tokenizer() -> Callable[[str], Any] | None:
    """Load ``proxy/tokenizers.py`` by file path — read-only, package-free.

    The registry module is a leaf (logging plus a lazy ``tokenizers`` import),
    but importing it as ``proxy.tokenizers`` executes
    ``proxy/proxy/__init__.py``, which imports the production *server*. A
    measurement harness must not drag the request-path application into its
    process, so the module file is loaded directly under a private name. The
    registry is exactly the lookup ``proxy.provider._get_tokenizer_for_model``
    uses for a model that declares ``tokenizer: <name>`` (multiplier 1.0); the
    parity test pins this harness's counts to that chain.
    """
    existing = sys.modules.get(_REGISTRY_MODULE_NAME)
    if existing is not None:
        return getattr(existing, "get_tokenizer", None)
    path = Path(__file__).resolve().parents[1] / "proxy" / "tokenizers.py"
    if not path.is_file():
        return None
    try:
        spec = importlib.util.spec_from_file_location(_REGISTRY_MODULE_NAME, path)
        if spec is None or spec.loader is None:  # pragma: no cover - defensive
            return None
        module = importlib.util.module_from_spec(spec)
        sys.modules[_REGISTRY_MODULE_NAME] = module
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(_REGISTRY_MODULE_NAME, None)
        return None
    return getattr(module, "get_tokenizer", None)


def _registry_tokenizer(name: str) -> Any:
    """Resolve *name* from the project's own tokenizer registry (read-only)."""
    get_tokenizer = _registry_get_tokenizer()
    if get_tokenizer is None:
        return None
    return get_tokenizer(name)


def resolve_tokenizer(model: str | None = None, config_path: Path | None = None) -> TokenizerResolution:
    """Resolve the native tokenizer that sizes the fixtures.

    *model* names a ``models:`` entry in ``config.yaml``. ``None`` means "the
    config's ``default_model``", falling back to the first model entry that
    declares a ``tokenizer:`` — the harness measures a *model's* vocabulary, not
    a llama-server alias, so it never guesses.
    """
    path = Path(config_path) if config_path is not None else CONFIG_YAML
    config = load_config(config_path)
    models = config.get("models")
    if not isinstance(models, dict) or not models:
        raise TokenizerUnavailableError(
            f"{path} declares no models: mapping; pass --config with the live config.yaml"
        )
    entry: Any = None
    entry_name: str | None = None
    if model is None:
        default_name = config.get("default_model")
        if isinstance(default_name, str) and isinstance(models.get(default_name), dict):
            if models[default_name].get("tokenizer"):
                entry, entry_name = models[default_name], default_name
        if entry is None:
            for name, candidate in models.items():
                if isinstance(candidate, dict) and candidate.get("tokenizer"):
                    entry, entry_name = candidate, str(name)
                    break
    else:
        entry = models.get(model)
        entry_name = model
    if not isinstance(entry, dict):
        raise TokenizerUnavailableError(
            f"model {entry_name!r} is not declared in {path}; pass --tokenizer-model with a key from the "
            "config's models: mapping"
        )
    name = entry.get("tokenizer")
    if not name:
        raise TokenizerUnavailableError(
            f"model {entry_name!r} declares no native tokenizer in {path}; add `tokenizer: qwen` to that model "
            "entry so fixture sizes are native Qwen tokens rather than a chars/token guess"
        )
    tokenizer = _registry_tokenizer(str(name))
    if tokenizer is None:
        raise TokenizerUnavailableError(
            f"native tokenizer {name!r} is unavailable (vendored tokenizer.json missing, or the `tokenizers` "
            "package is not installed); run scripts/vendor_qwen4_tokenizer.sh and `pip install tokenizers` — "
            "the harness never falls back to a character guess"
        )
    return TokenizerResolution(name=str(name), tokenizer=tokenizer, source="proxy.tokenizers", model=entry_name)


# ---------------------------------------------------------------------------
# Fixture construction: exact native token sizes
# ---------------------------------------------------------------------------

#: The salt leads the prompt so two bands (or two runs) never share a KV prefix
#: — a shared prefix would let the shorter band's snapshot serve the longer
#: band's restore and silently understate both.
HEADER_TEMPLATE = "SLOT SAVE/RESTORE BENCHMARK salt={salt} target={target_tokens}\n"
PROMPT_TAIL = "\nReply with the number of integers above.\n"

#: Bounded fitting: numeric content tokenises at ~1 token per character, so a
#: handful of measure/adjust rounds converges. Never an unbounded loop.
MAX_FIT_ITERATIONS = 8
#: Accepted overshoot of a fitted fixture (tokens). Granularity is a whole
#: number (~4 tokens); this leaves room for it without a runaway fixture.
SIZE_TOLERANCE_TOKENS = 16
#: Safety valve against a counter that cannot grow (a saturating stub, a
#: truncated tokenizer): stop rather than allocate an unbounded prompt.
MAX_BODY_CHARS_PER_TARGET_TOKEN = 4


class FixtureSizeError(RuntimeError):
    """A fixture cannot reach its band's native token target."""

    def __init__(self, band: str, target_tokens: int, reached_tokens: int) -> None:
        self.band = band
        self.target_tokens = target_tokens
        self.reached_tokens = reached_tokens
        super().__init__(
            f"fixture for band {band} cannot reach its target size: reached {reached_tokens} native tokens "
            f"of the {target_tokens} required. Check the tokenizer ('{band}' fixtures use the model's native "
            "vocabulary) and the model's ctx-size before measuring."
        )


def _salt_seed(salt: str) -> int:
    """Deterministic RNG seed for *salt* (independent of ``PYTHONHASHSEED``)."""
    return int(sha256(salt.encode("utf-8")).hexdigest()[:16], 16)


def _header(target_tokens: int, salt: str) -> str:
    return HEADER_TEMPLATE.format(salt=salt, target_tokens=target_tokens)


def _numeric_body(salt: str, chars: int) -> str:
    """Deterministic comma-separated integers of exactly *chars* characters."""
    if chars <= 0:
        return ""
    rng = random.Random(_salt_seed(salt))
    parts: list[str] = []
    used = 0
    while used < chars:
        piece = f"{rng.randint(1, 999_999)},"
        parts.append(piece)
        used += len(piece)
    return "".join(parts)[:chars]


def render_prompt(target_tokens: int, salt: str, body_chars: int) -> str:
    """Render the salted fixture prompt with an explicit numeric-body size."""
    return _header(target_tokens, salt) + _numeric_body(salt, body_chars) + PROMPT_TAIL


def build_salted_prompt(target_tokens: int, salt: str) -> str:
    """Deterministic, uniquely salted prompt of roughly *target_tokens* tokens.

    The body is numeric by design: the production tokenizer consumes ~1 token
    per character for comma-separated integers (measured 3 894 tokens for a
    3 894-character body), so a character budget is a tight first guess that
    :func:`fit_fixture` then corrects against the *native* count.
    """
    if target_tokens <= 0:
        raise ValueError("target_tokens must be positive")
    budget = max(1, target_tokens - len(_header(target_tokens, salt)) - len(PROMPT_TAIL))
    return render_prompt(target_tokens, salt, budget)


@dataclass(frozen=True)
class Fixture:
    """One band's prompt, sized to its exact native token count."""

    band: Band
    salt: str
    text: str
    native_tokens: int

    @property
    def prompt_chars(self) -> int:
        return len(self.text)


def fit_fixture(
    band: Band,
    salt: str,
    counter: Callable[[str], int],
    *,
    tolerance: int = SIZE_TOLERANCE_TOKENS,
) -> Fixture:
    """Fit *band*'s prompt to ``band.target_tokens`` native tokens.

    *counter* is any ``text -> native token count`` callable (the resolved
    tokenizer's :meth:`TokenizerResolution.count`, or a stub in tests). The loop
    measures, adjusts by the observed tokens-per-character ratio, and stops at
    an exact hit or at the tightest overshoot within *tolerance*. A fixture that
    cannot reach its target raises :class:`FixtureSizeError` — the caller (and
    ``--dry-run``) fails loudly rather than measuring an undersized band.
    """
    target = band.target_tokens
    overhead = len(_header(target, salt)) + len(PROMPT_TAIL)
    body_chars = max(1, target - overhead)
    max_body_chars = max(1, target * MAX_BODY_CHARS_PER_TARGET_TOKEN)
    best: tuple[int, int] | None = None  # (body_chars, native_tokens)
    reached = 0
    for _ in range(MAX_FIT_ITERATIONS):
        text = render_prompt(target, salt, body_chars)
        reached = int(counter(text))
        if reached >= target and (best is None or reached < best[1]):
            best = (body_chars, reached)
        if best is not None and (reached == target or best[1] - target <= tolerance):
            break
        if reached <= 0:
            break
        tokens_per_char = reached / max(1, len(text))
        delta_chars = int(round((target - reached) / tokens_per_char))
        if delta_chars == 0:
            delta_chars = 1 if target > reached else -1
        new_body_chars = min(max_body_chars, max(1, body_chars + delta_chars))
        if new_body_chars == body_chars:
            break
        body_chars = new_body_chars
    if best is None:
        raise FixtureSizeError(band=band.name, target_tokens=target, reached_tokens=reached)
    text = render_prompt(target, salt, best[0])
    return Fixture(band=band, salt=salt, text=text, native_tokens=best[1])


def plan_fixtures(
    bands: Sequence[Band],
    counter: Callable[[str], int],
    *,
    salt: str,
) -> list[Fixture]:
    """Build every band's fixture, failing loudly on the first unreachable one."""
    return [fit_fixture(band, salt, counter) for band in bands]


def default_salt() -> str:
    """A salt unique to this run (bands stay cold across runs)."""
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


# ---------------------------------------------------------------------------
# Attempt rows
# ---------------------------------------------------------------------------


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _base_row(
    *,
    sequence: int,
    band: str | None,
    target_tokens: int | None,
    fixture_tokens: int | None,
    action: str,
) -> dict[str, Any]:
    row: dict[str, Any] = dict.fromkeys(ATTEMPT_FIELDS)
    row.update(
        sequence=sequence,
        band=band,
        target_tokens=target_tokens,
        fixture_tokens=fixture_tokens,
        action=action,
    )
    return row


def _truncate(text: str, limit: int = MAX_ERROR_CHARS) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _request_json(response: Any) -> dict[str, Any]:
    try:
        body = response.json()
    except Exception:
        return {}
    return body if isinstance(body, dict) else {}


def _first_number(body: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        value = body.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


def _server_ms(body: dict[str, Any]) -> float | None:
    timings = body.get("timings") if isinstance(body.get("timings"), dict) else body
    value = _first_number(timings, "save_ms", "restore_ms")
    return None if value is None else round(value, 1)


def _classify_exception(exc: BaseException) -> tuple[str, str]:
    """Map an exception to ``(outcome, error_text)``.

    Timeouts are their own outcome: a measured timeout is the quantity the
    spike's adaptive-timeout question is about, not an incidental error.
    """
    outcome = OUTCOME_TIMEOUT if isinstance(exc, httpx.TimeoutException) else OUTCOME_EXCEPTION
    detail = str(exc) or type(exc).__name__
    return outcome, _truncate(f"{type(exc).__name__}: {detail}")


def slot_action_row(
    client: httpx.Client,
    *,
    base_url: str,
    slot_id: int,
    action: str,
    filename: str,
    timeout_s: float,
    model: str | None = None,
    sequence: int = 0,
    band: str | None = None,
    target_tokens: int | None = None,
    fixture_tokens: int | None = None,
) -> dict[str, Any]:
    """Issue one save/restore and record its outcome — one attempt, no retry.

    Mirrors ``proxy/proxy/session.py::_call_slot_endpoint``: the payload is the
    snapshot's **basename** (llama-server joins it onto its own cache dir), the
    timeout is the caller's adaptive one, and the response echo (``n_saved`` /
    ``n_restored``, ``timings.save_ms`` / ``timings.restore_ms``) is recorded
    alongside — never required, because the hit signal is token based.
    """
    row = _base_row(
        sequence=sequence,
        band=band,
        target_tokens=target_tokens,
        fixture_tokens=fixture_tokens,
        action=action,
    )
    row.update(slot_id=int(slot_id), filename=Path(filename).name, timeout_s=float(timeout_s))
    payload: dict[str, Any] = {"filename": Path(filename).name}
    if model:
        payload["model"] = model
    url = f"{base_url.rstrip('/')}/slots/{int(slot_id)}?action={action}"
    started = time.monotonic()
    try:
        response = client.post(url, json=payload, timeout=timeout_s)
    except Exception as exc:
        outcome, error = _classify_exception(exc)
        row["outcome"] = outcome
        row["error"] = error
        row["elapsed_s"] = round(time.monotonic() - started, 3)
        return row
    row["elapsed_s"] = round(time.monotonic() - started, 3)
    row["status_code"] = getattr(response, "status_code", None)
    if row["status_code"] != 200:
        row["outcome"] = OUTCOME_HTTP_ERROR
        body_text = getattr(response, "text", "")
        row["error"] = _truncate(f"http_{row['status_code']}: {body_text}")
        return row
    row["outcome"] = OUTCOME_OK
    body = _request_json(response)
    server_tokens = _first_number(body, "n_saved", "n_restored")
    row["server_tokens"] = None if server_tokens is None else int(server_tokens)
    row["server_ms"] = _server_ms(body)
    return row


def derive_cached(prompt_total: int | None, prompt_n: int | None) -> tuple[int | None, float | None]:
    """``cached_tokens = prompt_total - timings.prompt_n`` (and its ratio).

    A zero-prefill completion (``prompt_n == 0``) is a **full** cache hit: the
    restored KV satisfied the whole prompt, so ``cached_tokens == prompt_total``
    and ``cached_ratio == 1.0``. Without both numbers there is no hit signal and
    the row carries ``None`` rather than a guess.
    """
    if prompt_total is None or prompt_n is None:
        return None, None
    total = max(0, int(prompt_total))
    processed = max(0, int(prompt_n))
    cached = max(0, total - processed)
    ratio = (cached / total) if total > 0 else None
    return cached, (round(ratio, 4) if ratio is not None else None)


def completion_row(
    client: httpx.Client,
    *,
    base_url: str,
    prompt: str,
    model: str,
    timeout_s: float,
    id_slot: int | None = None,
    prompt_total_hint: int | None = None,
    filename: str | None = None,
    sequence: int = 0,
    band: str | None = None,
    target_tokens: int | None = None,
    fixture_tokens: int | None = None,
    n_cache_reuse: int | None = None,
    seed: int | None = None,
    max_tokens: int = 1,
    cache_prompt: bool = True,
    capture_content: bool = False,
) -> dict[str, Any]:
    """One deterministic completion on the restored slot; records llama.cpp's timings.

    By default ``max_tokens`` is 1 and the temperature 0, so the call is a
    prefill probe. ``cache_prompt`` stays **enabled** (unlike the ubatch A/B,
    which disables it to measure a real prefill): the restored KV prefix must be
    reusable or the hit signal vanishes. *id_slot* pins the completion to the
    restored slot.

    The cache-reuse measurement (LP-0MXI5Z0FA005QQGE) additionally passes the
    per-request ``n_cache_reuse`` body field, a fixed ``seed``, a longer
    ``max_tokens`` and ``capture_content`` so reuse-on and reuse-off completions
    can be compared byte for byte. When ``n_cache_reuse`` is ``None`` the field
    is omitted, preserving every pre-existing request shape.
    """
    row = _base_row(
        sequence=sequence,
        band=band,
        target_tokens=target_tokens,
        fixture_tokens=fixture_tokens,
        action="completion",
    )
    row.update(slot_id=None if id_slot is None else int(id_slot), filename=filename, timeout_s=float(timeout_s))
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": int(max_tokens),
        "temperature": 0.0,
        "stream": False,
        "cache_prompt": bool(cache_prompt),
    }
    if id_slot is not None:
        payload["id_slot"] = int(id_slot)
    if n_cache_reuse is not None:
        payload["n_cache_reuse"] = int(n_cache_reuse)
        row["n_cache_reuse"] = int(n_cache_reuse)
    if seed is not None:
        payload["seed"] = int(seed)
        row["seed"] = int(seed)
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    started = time.monotonic()
    try:
        response = client.post(url, json=payload, timeout=timeout_s)
    except Exception as exc:
        outcome, error = _classify_exception(exc)
        row["outcome"] = outcome
        row["error"] = error
        row["elapsed_s"] = round(time.monotonic() - started, 3)
        return row
    row["elapsed_s"] = round(time.monotonic() - started, 3)
    row["status_code"] = getattr(response, "status_code", None)
    if row["status_code"] != 200:
        row["outcome"] = OUTCOME_HTTP_ERROR
        row["error"] = _truncate(f"http_{row['status_code']}: {getattr(response, 'text', '')}")
        return row
    row["outcome"] = OUTCOME_OK
    body = _request_json(response)
    timings = body.get("timings") if isinstance(body.get("timings"), dict) else {}
    usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
    prompt_n = _first_number(timings, "prompt_n")
    usage_total = _first_number(usage, "prompt_tokens")
    prompt_total = int(usage_total) if usage_total is not None else prompt_total_hint
    row["prompt_n"] = None if prompt_n is None else int(prompt_n)
    row["prompt_total"] = prompt_total
    row["prompt_ms"] = _first_number(timings, "prompt_ms")
    row["prompt_per_second"] = _first_number(timings, "prompt_per_second")
    row["cached_tokens"], row["cached_ratio"] = derive_cached(prompt_total, row["prompt_n"])
    if capture_content:
        choices = body.get("choices") if isinstance(body.get("choices"), list) else []
        message = {}
        if choices and isinstance(choices[0], dict):
            maybe = choices[0].get("message")
            if isinstance(maybe, dict):
                message = maybe
        row["content"] = message.get("content")
        row["reasoning_content"] = message.get("reasoning_content")
    return row


def _skipped_row(
    action: str,
    reason: str,
    *,
    sequence: int,
    slot_id: int | None,
    filename: str | None,
    timeout_s: float | None,
    band: str | None,
    target_tokens: int | None,
    fixture_tokens: int | None,
) -> dict[str, Any]:
    row = _base_row(
        sequence=sequence,
        band=band,
        target_tokens=target_tokens,
        fixture_tokens=fixture_tokens,
        action=action,
    )
    row.update(outcome=OUTCOME_SKIPPED, error=reason, slot_id=slot_id, filename=filename, timeout_s=timeout_s)
    return row


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def snapshot_filename(fixture: Fixture, slot_id: int, run_label: str | None = None) -> str:
    """Snapshot basename for *fixture* (unique per salt, band and slot)."""
    raw = f"{fixture.salt}-{fixture.band.name}"
    if run_label:
        raw = f"{run_label}-{raw}"
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", raw)
    return f"slot_save_restore_{safe}-s{int(slot_id)}.bin"


def measure_band(
    fixture: Fixture,
    client: httpx.Client,
    *,
    base_url: str,
    slot_id: int,
    model: str,
    timeout_model: TimeoutModel = DEFAULT_TIMEOUT_MODEL,
    snapshot_dir: Path | None = None,
    sequence_start: int = 0,
    run_label: str | None = None,
    completion_timeout: float = 600.0,
) -> list[dict[str, Any]]:
    """Save, restore and verify one band; every attempt is one row, never retried."""
    band = fixture.band
    timeout_s = timeout_model.timeout_for(band.target_tokens)
    filename = snapshot_filename(fixture, slot_id, run_label)
    snapshot_path = (Path(snapshot_dir) / filename) if snapshot_dir is not None else None
    common = {
        "band": band.name,
        "target_tokens": band.target_tokens,
        "fixture_tokens": fixture.native_tokens,
    }
    rows: list[dict[str, Any]] = []
    seq = sequence_start

    save = slot_action_row(
        client,
        base_url=base_url,
        slot_id=slot_id,
        action="save",
        filename=str(snapshot_path) if snapshot_path is not None else filename,
        timeout_s=timeout_s,
        model=model,
        sequence=seq,
        **common,
    )
    rows.append(save)
    seq += 1

    reason: str | None = None
    if save["outcome"] != OUTCOME_OK:
        reason = f"save_failed:{save['outcome']}"
    elif snapshot_path is not None and not snapshot_path.exists():
        # Mirrors ``_restore_slot_snapshot``: a missing file is never sent to
        # llama-server, so the row records why instead of a doomed request.
        reason = "snapshot_missing"
    if reason is not None:
        rows.append(
            _skipped_row(
                "restore",
                reason,
                sequence=seq,
                slot_id=slot_id,
                filename=filename,
                timeout_s=timeout_s,
                **common,
            )
        )
        rows.append(
            _skipped_row(
                "completion",
                reason,
                sequence=seq + 1,
                slot_id=slot_id,
                filename=filename,
                timeout_s=completion_timeout,
                **common,
            )
        )
        return rows

    restore = slot_action_row(
        client,
        base_url=base_url,
        slot_id=slot_id,
        action="restore",
        filename=filename,
        timeout_s=timeout_s,
        model=model,
        sequence=seq,
        **common,
    )
    rows.append(restore)
    seq += 1

    if restore["outcome"] != OUTCOME_OK:
        reason = f"restore_failed:{restore['outcome']}"
        rows.append(
            _skipped_row(
                "completion",
                reason,
                sequence=seq,
                slot_id=slot_id,
                filename=filename,
                timeout_s=completion_timeout,
                **common,
            )
        )
        return rows

    rows.append(
        completion_row(
            client,
            base_url=base_url,
            prompt=fixture.text,
            model=model,
            timeout_s=completion_timeout,
            id_slot=slot_id,
            prompt_total_hint=fixture.native_tokens,
            filename=filename,
            sequence=seq,
            **common,
        )
    )
    return rows


def fixture_payload(fixture: Fixture) -> dict[str, Any]:
    """The fixture's size metadata, as recorded in ``raw.json``."""
    return {
        "band": fixture.band.name,
        "target_tokens": fixture.band.target_tokens,
        "native_tokens": fixture.native_tokens,
        "delta_tokens": fixture.native_tokens - fixture.band.target_tokens,
        "prompt_chars": fixture.prompt_chars,
        "salt": fixture.salt,
    }


def percentile(values: Sequence[float], pct: float) -> float:
    """Linear-interpolated percentile of *values* (0.0 for an empty sequence)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (pct / 100.0)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def _latency_block(values: Sequence[float]) -> dict[str, Any]:
    return {
        "n": len(values),
        "p50": round(percentile(values, 50), 3),
        "p90": round(percentile(values, 90), 3),
        "max": round(max(values), 3) if values else None,
    }


def summarise(rows: Sequence[dict[str, Any]], fixtures: Sequence[Fixture]) -> dict[str, Any]:
    """Per-band and overall summary of the attempt rows."""
    band_summaries: list[dict[str, Any]] = []
    for fixture in fixtures:
        band_rows = [row for row in rows if row["band"] == fixture.band.name]
        by_action = {row["action"]: row for row in band_rows}
        save = by_action.get("save")
        restore = by_action.get("restore")
        completion = by_action.get("completion")
        cached_tokens = completion.get("cached_tokens") if completion else None
        band_summaries.append(
            {
                **fixture_payload(fixture),
                "save_outcome": save["outcome"] if save else None,
                "save_seconds": save["elapsed_s"] if save else None,
                "restore_outcome": restore["outcome"] if restore else None,
                "restore_seconds": restore["elapsed_s"] if restore else None,
                "completion_outcome": completion["outcome"] if completion else None,
                "prompt_n": completion["prompt_n"] if completion else None,
                "prompt_total": completion["prompt_total"] if completion else None,
                "cached_tokens": cached_tokens,
                "cached_ratio": completion["cached_ratio"] if completion else None,
                "hit": bool(cached_tokens),
            }
        )
    save_seconds = [row["elapsed_s"] for row in rows if row["action"] == "save" and row["outcome"] == OUTCOME_OK]
    restore_seconds = [
        row["elapsed_s"] for row in rows if row["action"] == "restore" and row["outcome"] == OUTCOME_OK
    ]
    verified = [row for row in rows if row["action"] == "completion" and row["cached_ratio"] is not None]
    ratios = [row["cached_ratio"] for row in verified]
    overall = {
        "attempts": len(rows),
        "save_ok": len(save_seconds),
        "restore_ok": len(restore_seconds),
        "verified": len(verified),
        "hits": sum(1 for row in verified if row["cached_tokens"]),
        "timeouts": sum(1 for row in rows if row["outcome"] == OUTCOME_TIMEOUT),
        "http_errors": sum(1 for row in rows if row["outcome"] == OUTCOME_HTTP_ERROR),
        "exceptions": sum(1 for row in rows if row["outcome"] == OUTCOME_EXCEPTION),
        "skipped": sum(1 for row in rows if row["outcome"] == OUTCOME_SKIPPED),
        "save_seconds": _latency_block([value for value in save_seconds if value is not None]),
        "restore_seconds": _latency_block([value for value in restore_seconds if value is not None]),
        "mean_cached_ratio": round(sum(ratios) / len(ratios), 4) if ratios else None,
        "bands": len(fixtures),
    }
    return {"bands": band_summaries, "overall": overall}


def run_benchmark(
    *,
    fixtures: Sequence[Fixture],
    client: httpx.Client,
    base_url: str = "http://127.0.0.1:8080",
    slot_id: int = 0,
    model: str = "Qwen",
    timeout_model: TimeoutModel = DEFAULT_TIMEOUT_MODEL,
    snapshot_dir: Path | None = None,
    run_label: str = "run",
    completion_timeout: float = 600.0,
    tokenizer: str | None = None,
    tokenizer_model: str | None = None,
    salt: str | None = None,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Drive every fixture: save, restore, verify. Returns the result record."""
    rows: list[dict[str, Any]] = []
    for fixture in fixtures:
        rows.extend(
            measure_band(
                fixture,
                client,
                base_url=base_url,
                slot_id=slot_id,
                model=model,
                timeout_model=timeout_model,
                snapshot_dir=snapshot_dir,
                sequence_start=len(rows),
                run_label=None,  # the run label is embedded in the salt already
                completion_timeout=completion_timeout,
            )
        )
    result: dict[str, Any] = {
        "tool": TOOL_NAME,
        "schema_version": SCHEMA_VERSION,
        "sentinel": SLOT_SAVE_RESTORE_BENCHMARK_SENTINEL,
        "run_label": run_label,
        "generated_at": generated_at or _now(),
        "base_url": base_url,
        "model": model,
        "slot_id": int(slot_id),
        "tokenizer": tokenizer,
        "tokenizer_model": tokenizer_model,
        "salt": salt,
        "timeout_model": {
            "base_seconds": timeout_model.base_seconds,
            "per_token_seconds": timeout_model.per_token_seconds,
            "cap_seconds": timeout_model.cap_seconds,
        },
        "fixtures": [fixture_payload(fixture) for fixture in fixtures],
        "rows": rows,
    }
    result["summary"] = summarise(rows, fixtures)
    return result


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _format(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_markdown(result: dict[str, Any]) -> str:
    """Markdown report: fixtures, one row per attempt, then the summary."""
    lines: list[str] = []
    lines.append(f"# Slot save/restore benchmark — {result.get('run_label')}")
    lines.append("")
    lines.append(f"- generated_at: {result.get('generated_at')}")
    lines.append(f"- base_url: {result.get('base_url')}")
    lines.append(f"- model: {result.get('model')} (tokenizer: {result.get('tokenizer')})")
    lines.append(f"- slot_id: {result.get('slot_id')}  salt: {result.get('salt')}")
    lines.append("- hit definition: `cached_tokens = prompt_total - timings.prompt_n` (tokens, never latency)")
    lines.append("")

    lines.append("## Fixtures")
    lines.append("")
    lines.append("| band | target tokens | native tokens | delta | prompt chars |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for fixture in result.get("fixtures") or []:
        lines.append(
            f"| {fixture.get('band')} | {fixture.get('target_tokens')} | {fixture.get('native_tokens')} "
            f"| {fixture.get('delta_tokens')} | {fixture.get('prompt_chars')} |"
        )
    lines.append("")

    lines.append("## Attempts")
    lines.append("")
    lines.append(
        "| # | band | action | outcome | elapsed_s | timeout_s | prompt_n | prompt_total "
        "| cached_tokens | cached_ratio | error |"
    )
    lines.append("| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for row in result.get("rows") or []:
        lines.append(
            f"| {row.get('sequence')} | {row.get('band')} | {row.get('action')} | {row.get('outcome')} "
            f"| {_format(row.get('elapsed_s'))} | {_format(row.get('timeout_s'))} "
            f"| {_format(row.get('prompt_n'))} | {_format(row.get('prompt_total'))} "
            f"| {_format(row.get('cached_tokens'))} | {_format(row.get('cached_ratio'), 4)} "
            f"| {row.get('error') or ''} |"
        )
    lines.append("")

    summary = result.get("summary") or {}
    overall = summary.get("overall") or {}
    lines.append("## Summary")
    lines.append("")
    lines.append("| band | save | save_s | restore | restore_s | prompt_n | cached_tokens | cached_ratio | hit |")
    lines.append("| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |")
    for band in summary.get("bands") or []:
        lines.append(
            f"| {band.get('band')} | {_format(band.get('save_outcome'))} "
            f"| {_format(band.get('save_seconds'))} | {_format(band.get('restore_outcome'))} "
            f"| {_format(band.get('restore_seconds'))} | {_format(band.get('prompt_n'))} "
            f"| {_format(band.get('cached_tokens'))} | {_format(band.get('cached_ratio'), 4)} "
            f"| {'yes' if band.get('hit') else 'no'} |"
        )
    lines.append("")
    lines.append(
        f"- attempts: {overall.get('attempts')}  ok saves: {overall.get('save_ok')}  "
        f"ok restores: {overall.get('restore_ok')}  verified: {overall.get('verified')}  "
        f"hits: {overall.get('hits')}"
    )
    lines.append(
        f"- timeouts: {overall.get('timeouts')}  http_errors: {overall.get('http_errors')}  "
        f"exceptions: {overall.get('exceptions')}  skipped: {overall.get('skipped')}"
    )
    save_block = overall.get("save_seconds") or {}
    restore_block = overall.get("restore_seconds") or {}
    lines.append(
        f"- save s: p50 {_format(save_block.get('p50'))} / p90 {_format(save_block.get('p90'))} "
        f"(n={save_block.get('n')})"
    )
    lines.append(
        f"- restore s: p50 {_format(restore_block.get('p50'))} / p90 {_format(restore_block.get('p90'))} "
        f"(n={restore_block.get('n')})"
    )
    lines.append(f"- mean cached_ratio: {_format(overall.get('mean_cached_ratio'), 4)}")
    lines.append("")
    return "\n".join(lines)


def _erase_slot(
    client: httpx.Client,
    *,
    base_url: str,
    slot_id: int,
    model: str | None,
    timeout_s: float,
    sequence: int,
    **common,
) -> dict[str, Any]:
    """Erase a slot's KV cache and report **whether anything was erased**.

    Two llama-server behaviours make this its own function rather than a
    ``slot_action_row(action="erase")`` call:

    * a slot action **requires ``model``** — omitting it is refused with
      ``400 model name is missing from the request``;
    * including ``filename`` makes the erase a **no-op** (``n_erased: 0``), which
      looks like success and clears nothing.

    Both were measured on this host (2026-12-11): ``{"model": ...}`` erases
    72 127 tokens, ``{"model": ..., "filename": ...}`` erases 0. Because
    ``slot_action_row`` always sends a filename, every "clear" in the first two
    sweep runs silently left the prefix resident — the restore run reported a
    100 % hit and the invalidation run's prefix-drift guard caught it.

    ``erased_tokens`` is therefore the clearance proof: only a positive count
    means the slot was actually cleared, and a pair whose clear erased nothing is
    reported as unproven rather than kept as evidence.
    """
    row = _base_row(sequence=sequence, band=common.get("band"),
                    target_tokens=common.get("target_tokens"),
                    fixture_tokens=common.get("fixture_tokens"), action="erase")
    row.update(slot_id=int(slot_id), timeout_s=float(timeout_s))
    payload: dict[str, Any] = {}
    if model:
        payload["model"] = model
    url = f"{base_url.rstrip('/')}/slots/{int(slot_id)}?action=erase"
    started = time.monotonic()
    try:
        response = client.post(url, json=payload, timeout=timeout_s)
    except Exception as exc:
        outcome, error = _classify_exception(exc)
        row.update(outcome=outcome, error=error,
                   elapsed_s=round(time.monotonic() - started, 3),
                   erased_tokens=None)
        return row
    row["elapsed_s"] = round(time.monotonic() - started, 3)
    row["status_code"] = getattr(response, "status_code", None)
    if row["status_code"] != 200:
        row["outcome"] = OUTCOME_HTTP_ERROR
        row["error"] = _truncate(
            f"http_{row['status_code']}: {getattr(response, 'text', '')}"
        )
        row["erased_tokens"] = None
        return row
    row["outcome"] = OUTCOME_OK
    erased = _first_number(_request_json(response), "n_erased")
    row["erased_tokens"] = None if erased is None else int(erased)
    return row


def _meminfo() -> dict[str, int]:
    """Current ``/proc/meminfo`` as KiB integers (empty when unreadable)."""
    try:  # run as `python3 -m benchmarks.…` from proxy/
        from benchmarks import memory_pressure
    except ImportError:  # repo root on sys.path
        from proxy.benchmarks import memory_pressure

    try:
        return memory_pressure.parse_meminfo(Path("/proc/meminfo").read_text())
    except OSError:
        return {}


def _read_bandwidth(path: Path | None) -> tuple[int | None, float | None]:
    """Sequential read of *path* to /dev/null, as the restore path would read it.

    Returns ``(bytes, elapsed_s)``. Reading the file is the measurement: the
    proxy's restore reads the whole snapshot, so the page-cache residency of the
    file is exactly what makes that read cheap or expensive.
    """
    if path is None:
        return None, None
    started = time.monotonic()
    total = 0
    try:
        with open(path, "rb") as fh:
            while True:
                chunk = fh.read(8 * 1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
    except OSError:
        return None, None
    return total, round(time.monotonic() - started, 4)


def run_memory_mode(
    *,
    fixtures: Sequence[Fixture],
    client: httpx.Client,
    base_url: str = "http://127.0.0.1:8080",
    slot_id: int = 0,
    model: str = "Qwen",
    timeout_model: TimeoutModel = DEFAULT_TIMEOUT_MODEL,
    snapshot_dir: Path | None = None,
    completion_timeout: float = 600.0,
    max_write_mib: float | None = None,
    n_target: int = 8,
    run_label: str | None = None,
    vram_mib: float | None = None,
) -> dict[str, Any]:
    """Save up to *n_target* distinct snapshots under a page-cache budget.

    The budget is applied **before** the first save (LP-0MVKU49K1002FJ2X
    constraint): a measurement that fills the page cache and harms live inference
    is not a measurement. Snapshots that do not fit are recorded as truncation.
    """
    try:  # run as `python3 -m benchmarks.…` from proxy/
        from benchmarks import memory_pressure
    except ImportError:  # repo root on sys.path
        from proxy.benchmarks import memory_pressure

    before = _meminfo()
    budget = memory_pressure.budget_bytes(
        before.get("MemAvailable", 0), max_write_mib
    )
    entries: list[dict[str, Any]] = []
    spent = 0
    truncated_at: int | None = None

    for index, fixture in enumerate(fixtures):
        if index >= n_target:
            break
        prompt = render_prompt(
            fixture.band.target_tokens, f"{fixture.salt}-mem{index}", len(fixture.text)
        )
        completion = completion_row(
            client, base_url=base_url, prompt=prompt, model=model,
            timeout_s=completion_timeout, id_slot=slot_id,
            prompt_total_hint=fixture.native_tokens, sequence=index,
            band=fixture.band.name, target_tokens=fixture.band.target_tokens,
            fixture_tokens=fixture.native_tokens,
        )
        if completion.get("outcome") != OUTCOME_OK:
            entries.append({"size_bytes": None, "prompt_tokens": None,
                            "error": f"completion_{completion.get('outcome')}"})
            continue
        filename = snapshot_filename(fixture, slot_id, run_label)
        save = slot_action_row(
            client, base_url=base_url, slot_id=slot_id, action="save",
            filename=filename, timeout_s=timeout_model.timeout_for(
                fixture.band.target_tokens
            ), model=model, sequence=index, band=fixture.band.name,
            target_tokens=fixture.band.target_tokens,
            fixture_tokens=fixture.native_tokens,
        )
        path = Path(snapshot_dir, Path(filename).name) if snapshot_dir else None
        size = None
        try:
            size = path.stat().st_size if path else None
        except OSError:
            size = None
        if size is not None and spent + size > budget["bytes"]:
            # Budget reached: stop and record it. Deleting the just-written
            # snapshot would hide that the run stopped early.
            truncated_at = index
            break
        spent += size or 0
        read_bytes, read_elapsed = _read_bandwidth(path)
        entries.append(
            {
                "size_bytes": size if size is not None else read_bytes,
                "prompt_tokens": completion.get("prompt_total"),
                "read_elapsed_s": read_elapsed,
                "save_outcome": save.get("outcome"),
                "slot_id": slot_id,
            }
        )

    after = _meminfo()
    result = memory_pressure.summarise(
        entries,
        before=before,
        after=after,
        budget=budget,
        n_target=n_target,
        vram_mib=vram_mib,
    )
    if truncated_at is not None:
        result["budget"]["truncated"] = True
        result["budget"]["truncated_at"] = truncated_at
        result["budget"]["planned_bytes"] = spent
    return result


def _log_size(path: Path | None) -> int:
    """Byte size of the llama-server log, or 0 when it is not readable.

    llama.cpp lines carry no timestamps, so byte offsets are the only way to tie
    a marker to an attempt (LP-0MVKU2J0T0023RRW AC4).
    """
    try:
        return path.stat().st_size if path else 0
    except OSError:
        return 0


def _read_span(path: Path | None, start: int, end: int) -> str:
    if not path or end <= start:
        return ""
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            fh.seek(start)
            return fh.read(end - start)
    except OSError:
        return ""


def _drift_prompt(prompt: str) -> str:
    """The prefix-drift shape: same tail, deliberately different head.

    The head is what a cache hit depends on, so changing it *must* defeat the
    restore. If it does not, the hit signal is over-crediting and the run fails
    its guard (AC3).
    """
    head, sep, tail = prompt.partition("\n")
    return f"DRIFTED-HEAD {head}{sep}{tail}"


def _extension_prompt(prompt: str) -> str:
    """The one-turn extension: the same prompt plus a short follow-up turn."""
    return prompt + "\n\nFollow-up: reply with the single word OK."


def run_invalidation(
    *,
    fixtures: Sequence[Fixture],
    client: httpx.Client,
    base_url: str = "http://127.0.0.1:8080",
    slot_id: int = 0,
    second_slot_id: int | None = None,
    model: str = "Qwen",
    timeout_model: TimeoutModel = DEFAULT_TIMEOUT_MODEL,
    snapshot_dir: Path | None = None,
    completion_timeout: float = 600.0,
    run_label: str | None = None,
    llama_log: Path | None = None,
    hit_threshold: float = 0.9,
) -> dict[str, Any]:
    """Drive the five restore shapes and attribute llama.cpp markers (AC1/AC4).

    Shapes: exact replay, one-turn extension, prefix drift, cold control, and a
    cross-slot restore. Where a second slot cannot be driven the cross-slot shape
    is **recorded** as ``skipped:no_second_slot`` rather than silently dropped
    (AC1). Every attempt records the slot id it used and the llama-server log
    byte span it covers.
    """
    try:  # run as `python3 -m benchmarks.…` from proxy/
        from benchmarks import invalidation as invalidation_module
    except ImportError:  # repo root on sys.path
        from proxy.benchmarks import invalidation as invalidation_module

    attempts: list[dict[str, Any]] = []
    spans: list[dict[str, Any]] = []

    def _attempt(
        shape: str,
        relation: str,
        fixture: Fixture,
        prompt: str,
        use_slot: int,
        *,
        save_first: bool,
        replay_prompt: str | None = None,
    ) -> None:
        """One shape. *prompt* is what gets prefilled and saved (when saving);
        *replay_prompt* is what is sent afterwards, defaulting to *prompt*.

        The split is load-bearing for ``prefix_drift``: the snapshot must be of
        the ORIGINAL head, and the replay must carry a DIFFERENT head. Saving the
        drifted prompt and replaying it measures a shape against itself and always
        reports a hit (measured 2026-12-11, LP-0MXKBKR8V003QL3H).
        """
        common = {
            "band": fixture.band.name,
            "target_tokens": fixture.band.target_tokens,
            "fixture_tokens": fixture.native_tokens,
        }
        timeout_s = timeout_model.timeout_for(fixture.band.target_tokens)
        filename = snapshot_filename(fixture, slot_id, run_label)
        index = len(attempts)
        span_start = _log_size(llama_log)
        save = restore = None
        if save_first:
            # A save snapshots whatever the slot currently holds, so the slot must
            # hold this session's prefix BEFORE the save. Without this prefill the
            # snapshot is empty and every shape measures a cold replay while
            # looking like a restore measurement (first real run, 2026-12-11).
            completion_row(
                client, base_url=base_url, prompt=prompt, model=model,
                timeout_s=completion_timeout, id_slot=use_slot,
                prompt_total_hint=fixture.native_tokens, filename=filename,
                sequence=index, **common
            )
            save = slot_action_row(
                client, base_url=base_url, slot_id=use_slot, action="save",
                filename=filename, timeout_s=timeout_s, model=model,
                sequence=index, **common
            )
            # Erase must carry ``model``: llama-server refuses a model-less slot
            # action with 400, which silently left the prefix in place and made
            # ``cold_control`` report a 100 % hit-rate.
            _erase_slot(
                client, base_url=base_url, slot_id=use_slot,
                timeout_s=timeout_s, model=model, sequence=index, **common
            )
            restore = slot_action_row(
                client, base_url=base_url, slot_id=use_slot, action="restore",
                filename=filename, timeout_s=timeout_s, model=model,
                sequence=index, **common
            )
        else:
            _erase_slot(
                client, base_url=base_url, slot_id=use_slot,
                timeout_s=timeout_s, model=model, sequence=index, **common
            )
        replay = completion_row(
            client, base_url=base_url, prompt=replay_prompt or prompt, model=model,
            timeout_s=completion_timeout, id_slot=use_slot,
            prompt_total_hint=fixture.native_tokens, filename=filename,
            sequence=index, **common
        )
        span_end = _log_size(llama_log)
        attempts.append(
            {
                "shape": shape,
                "slot_relation": relation,
                "slot_id": use_slot,
                "cold": None,
                "save": save,
                "restore": restore,
                "restored": replay,
                "log_span": {"start": span_start, "end": span_end},
                **common,
            }
        )
        spans.append({"attempt": index, "start": span_start, "end": span_end})

    for fixture in fixtures:
        prompt = render_prompt(
            fixture.band.target_tokens, fixture.salt, len(fixture.text)
        )
        _attempt("exact_replay", invalidation_module.SAME_SLOT, fixture, prompt,
                 slot_id, save_first=True)
        _attempt("one_turn_extension", invalidation_module.SAME_SLOT, fixture,
                 _extension_prompt(prompt), slot_id, save_first=True)
        # Drift: save the ORIGINAL head, then replay a prompt whose head differs,
        # so a hit is impossible unless the credit is wrong (AC3).
        _attempt("prefix_drift", invalidation_module.SAME_SLOT, fixture, prompt,
                 slot_id, save_first=True, replay_prompt=_drift_prompt(prompt))
        # Cold control: a prompt never sent earlier in this run. Erasing the slot
        # is not enough — llama-server's prompt cache still serves a prompt the
        # run already prefilled, which made the old control report 97 % "cached"
        # (LP-0MXKBKR8V003QL3H AC5).
        _attempt("cold_control", invalidation_module.SAME_SLOT, fixture,
                 render_prompt(fixture.band.target_tokens,
                               f"{fixture.salt}-cold-unseen", len(fixture.text)),
                 slot_id, save_first=False)
        if second_slot_id is None:
            attempts.append(
                {
                    "shape": "cross_slot",
                    "slot_relation": invalidation_module.SKIPPED_NO_SECOND_SLOT,
                    "slot_id": None,
                    **{
                        "band": fixture.band.name,
                        "target_tokens": fixture.band.target_tokens,
                        "fixture_tokens": fixture.native_tokens,
                    },
                }
            )
        else:
            _attempt("cross_slot", invalidation_module.CROSS_SLOT, fixture,
                     _extension_prompt(prompt), second_slot_id, save_first=True)

    # Marker attribution over the whole log, then bucket per attempt.
    text = _read_span(llama_log, 0, _log_size(llama_log))
    markers = invalidation_module.parse_markers(text) if text else []
    attributed = invalidation_module.attribute(markers, spans)
    for index, found in attributed["by_attempt"].items():
        attempts[index]["markers"] = found

    result = invalidation_module.summarise(
        attempts,
        hit_threshold=hit_threshold,
        unattributed_markers=len(attributed["unattributed"]),
        attempted_shapes=[a["shape"] for a in attempts],
    ) | {"attempts_detail": attempts}
    # AC4 (LP-0MXJB0FI8004E9N8): the cross-slot vs same-slot delta stated in one
    # sentence, emitted into the result artefact so the results doc can quote it
    # verbatim instead of paraphrasing.
    result["verdict_sentence"] = _invalidation_verdict_sentence(result)
    return result


def _invalidation_verdict_sentence(result: dict) -> str:
    """One-sentence cross-slot vs same-slot invalidation delta (AC4)."""
    cells = result.get("cells") or {}

    def _agg(pairs):
        att = 0
        hits = 0
        for shape, relation in pairs:
            for c in cells.values():
                if c.get("shape") != shape or c.get("slot_relation") != relation:
                    continue
                n = int(c.get("attempts") or 0)
                att += n
                hits += round(float(c.get("hit_rate") or 0.0) * n)
        return (100.0 * hits / att if att else None), att

    same_rate, same_att = _agg(
        [("exact_replay", "same_slot"), ("one_turn_extension", "same_slot")]
    )
    cross_rate, cross_att = _agg([("cross_slot", "cross_slot")])
    if same_rate is None or cross_rate is None:
        return "cross-slot vs same-slot delta: not measured (missing cell)."
    return (
        f"Cross-slot and same-slot restore hit rates are "
        f"{'identical' if abs(cross_rate - same_rate) < 1e-9 else 'different'} "
        f"({same_rate:.0f}% same-slot vs {cross_rate:.0f}% cross-slot, "
        f"delta {cross_rate - same_rate:+.0f} pp) for the working shapes "
        f"(exact_replay, one_turn_extension, cross_slot); prefix_drift and "
        f"cold_control are 0% controls by design."
    )


def _fetch_build_info(client: httpx.Client, base_url: str) -> str | None:
    """Read llama-server's ``build_info`` from ``/props`` (read-only, fail-open)."""
    try:
        response = client.get(f"{base_url.rstrip('/')}/props", timeout=5.0)
        if getattr(response, "status_code", None) != 200:
            return None
        body = _request_json(response)
        for key in ("build_info", "build"):
            value = body.get(key)
            if isinstance(value, str) and value:
                return value
    except Exception:
        return None
    return None


def _cache_reuse_removed_mid_prompt(prompt: str) -> str:
    """The chunk-reuse-positive shape: cached prompt = new prompt + extra span.

    llama-server's chunk reuse walks the cached prompt looking for the *new*
    prompt's remaining tokens.  A prompt whose head changed cannot match (the
    new head's tokens are not in the cache); a cached prompt with an extra
    middle span that the new prompt omits is what shifts and recovers the
    matching suffix.  The span sits near the end so the matching suffix is a
    few hundred tokens -- long enough for thresholds 64/256, short enough that
    threshold 1024 must decline it.
    """
    cut = int(len(prompt) * 0.85)
    extra = "\nREMOVED-MID-BLOCK " + " ".join(f"q{i}" for i in range(40)) + "\n"
    return prompt[:cut] + extra + prompt[cut:]


def _cache_reuse_skipped_completion(reason: str) -> dict[str, Any]:
    return {
        "outcome": OUTCOME_SKIPPED,
        "error": _truncate(reason),
        "prompt_n": None,
        "prompt_total": None,
        "prompt_ms": None,
        "prompt_per_second": None,
        "cached_tokens": None,
        "cached_ratio": None,
        "elapsed_s": None,
        "content": None,
        "reasoning_content": None,
    }


def run_cache_reuse(
    *,
    fixtures: Sequence[Fixture],
    client: httpx.Client,
    base_url: str = "http://127.0.0.1:8080",
    slot_id: int = 0,
    second_slot_id: int | None = None,
    model: str = "Qwen",
    timeout_model: TimeoutModel = DEFAULT_TIMEOUT_MODEL,
    completion_timeout: float = 600.0,
    run_label: str | None = None,
    thresholds: Sequence[int] = (64, 256, 1024),
    max_tokens: int = 16,
    seed: int = 1234,
    llama_log: Path | None = None,
    build_info: str | None = None,
) -> dict[str, Any]:
    """Drive the ``n_cache_reuse`` sweep with an in-run reuse-off baseline.

    Every (shape, threshold) pair is prepared from a clean, repeatable slot
    state; the reuse-off baseline (threshold 0) is measured in the same run so
    AC2 never compares across runs.  Each replay is one pinned completion with
    a fixed seed and greedy temperature 0 (max_tokens > 1) whose output is
    compared byte for byte between reuse-on and reuse-off (AC1).  Every replay
    records the llama-server log byte span around it; log markers are parsed
    and attributed to exactly one attempt (AC4).
    """
    try:  # run as `python3 -m benchmarks.…` from proxy/
        from benchmarks import cache_reuse as cache_reuse_module
    except ImportError:  # repo root on sys.path
        from proxy.benchmarks import cache_reuse as cache_reuse_module

    attempts: list[dict[str, Any]] = []
    spans: list[dict[str, Any]] = []

    def _append_skipped(fixture: Fixture, shape: str) -> None:
        common = {
            "band": fixture.band.name,
            "target_tokens": fixture.band.target_tokens,
            "fixture_tokens": fixture.native_tokens,
        }
        attempts.append(
            {
                "sequence": len(attempts),
                "shape": shape,
                "slot_relation": cache_reuse_module.SKIPPED_NO_SECOND_SLOT,
                "threshold": 0,
                "variant": cache_reuse_module.REUSE_OFF,
                "slot_id": None,
                "source_slot_id": slot_id,
                "prep": None,
                "completion": _cache_reuse_skipped_completion("no_second_slot"),
                "log_span": {"start": 0, "end": 0},
                "markers": [],
                **common,
            }
        )

    def _run_variant(
        fixture: Fixture,
        shape: str,
        source_prompt: str | None,
        replay_prompt: str,
        threshold: int,
        variant: str,
        target_slot: int,
        source_slot: int,
    ) -> None:
        sequence = len(attempts)
        common = {
            "band": fixture.band.name,
            "target_tokens": fixture.band.target_tokens,
            "fixture_tokens": fixture.native_tokens,
        }
        slot_timeout = timeout_model.timeout_for(fixture.band.target_tokens)
        prep: dict[str, Any] = {}
        prep_ok = True

        if shape == "cold_control":
            erase = _erase_slot(
                client, base_url=base_url, slot_id=target_slot,
                timeout_s=slot_timeout, model=model, sequence=sequence, **common
            )
            prep["erase"] = erase
            prep_ok = erase.get("outcome") == OUTCOME_OK
        else:
            filename = snapshot_filename(
                fixture,
                source_slot,
                f"{run_label}-{shape}-{variant}-t{threshold}-{sequence}",
            )
            erase_source = _erase_slot(
                client, base_url=base_url, slot_id=source_slot,
                timeout_s=slot_timeout, model=model, sequence=sequence, **common
            )
            prefill = completion_row(
                client, base_url=base_url, prompt=source_prompt or replay_prompt,
                model=model, timeout_s=completion_timeout, id_slot=source_slot,
                prompt_total_hint=fixture.native_tokens, sequence=sequence,
                n_cache_reuse=0, **common,
            )
            save = slot_action_row(
                client, base_url=base_url, slot_id=source_slot, action="save",
                filename=filename, timeout_s=slot_timeout, model=model,
                sequence=sequence, **common,
            )
            erase_target = _erase_slot(
                client, base_url=base_url, slot_id=target_slot,
                timeout_s=slot_timeout, model=model, sequence=sequence, **common
            )
            restore = slot_action_row(
                client, base_url=base_url, slot_id=target_slot, action="restore",
                filename=filename, timeout_s=slot_timeout, model=model,
                sequence=sequence, **common,
            )
            prep = {
                "erase_source": erase_source,
                "prefill": prefill,
                "save": save,
                "erase_target": erase_target,
                "restore": restore,
            }
            prep_ok = all(
                step.get("outcome") == OUTCOME_OK
                for step in (erase_source, prefill, save, erase_target, restore)
            )

        span_start = _log_size(llama_log)
        if prep_ok:
            completion = completion_row(
                client,
                base_url=base_url,
                prompt=replay_prompt,
                model=model,
                timeout_s=completion_timeout,
                id_slot=target_slot,
                prompt_total_hint=fixture.native_tokens,
                sequence=sequence,
                n_cache_reuse=int(threshold),
                seed=int(seed),
                max_tokens=int(max_tokens),
                cache_prompt=(shape != "cold_control"),
                capture_content=True,
                **common,
            )
        else:
            failed = [name for name, row in prep.items() if row.get("outcome") != OUTCOME_OK]
            completion = _cache_reuse_skipped_completion(
                f"prep_failed: {', '.join(failed) or 'unknown'}"
            )
        span_end = _log_size(llama_log)

        attempt = {
            "sequence": sequence,
            "shape": shape,
            "slot_relation": (
                cache_reuse_module.CROSS_SLOT
                if shape == "cross_slot"
                else cache_reuse_module.SAME_SLOT
            ),
            "threshold": int(threshold),
            "variant": variant,
            "slot_id": target_slot,
            "source_slot_id": source_slot,
            "prep": prep,
            "completion": completion,
            "log_span": {"start": span_start, "end": span_end},
            "markers": [],
            "replay_prompt": replay_prompt,
            "prompt_sha256": sha256(replay_prompt.encode("utf-8")).hexdigest(),
            **common,
        }
        attempts.append(attempt)
        spans.append(
            {
                "attempt": sequence,
                "start": span_start,
                "end": span_end,
                "slot_id": target_slot,
            }
        )

    for fixture in fixtures:
        base_prompt = render_prompt(
            fixture.band.target_tokens, fixture.salt, len(fixture.text)
        )
        for shape in cache_reuse_module.SHAPES:
            if shape == "cross_slot" and second_slot_id is None:
                _append_skipped(fixture, shape)
                continue
            if shape == "exact_replay":
                source_prompt, replay_prompt = base_prompt, base_prompt
                target_slot, source_slot = slot_id, slot_id
            elif shape == "one_turn_extension":
                source_prompt, replay_prompt = base_prompt, _extension_prompt(base_prompt)
                target_slot, source_slot = slot_id, slot_id
            elif shape == "prefix_drift":
                source_prompt, replay_prompt = base_prompt, _drift_prompt(base_prompt)
                target_slot, source_slot = slot_id, slot_id
            elif shape == "removed_mid_block":
                source_prompt = _cache_reuse_removed_mid_prompt(base_prompt)
                replay_prompt = base_prompt
                target_slot, source_slot = slot_id, slot_id
            elif shape == "cold_control":
                source_prompt = None
                replay_prompt = render_prompt(
                    fixture.band.target_tokens,
                    f"{fixture.salt}-cold-unseen",
                    len(fixture.text),
                )
                target_slot, source_slot = slot_id, slot_id
            else:  # cross_slot
                source_prompt, replay_prompt = base_prompt, _extension_prompt(base_prompt)
                target_slot, source_slot = int(second_slot_id), slot_id

            for threshold, variant in (
                [(0, cache_reuse_module.REUSE_OFF)]
                + [(int(t), cache_reuse_module.REUSE_ON) for t in thresholds]
            ):
                _run_variant(
                    fixture,
                    shape,
                    source_prompt,
                    replay_prompt,
                    threshold,
                    variant,
                    target_slot,
                    source_slot,
                )

    marker_list: list[dict[str, Any]] = []
    unattributed: list[dict[str, Any]] = []
    if spans and llama_log:
        region_start = min(span["start"] for span in spans)
        region_end = max(span["end"] for span in spans)
        text = _read_span(llama_log, region_start, region_end)
        if text:
            marker_list = cache_reuse_module.parse_markers(text)
            for marker in marker_list:
                marker["offset"] += region_start
        attributed = cache_reuse_module.attribute(marker_list, spans)
        unattributed = attributed["unattributed"]
        for index, found in attributed["by_attempt"].items():
            attempts[index]["markers"] = found

    result = cache_reuse_module.summarise(
        attempts,
        thresholds=thresholds,
        build_info=build_info,
        unattributed_markers=len(unattributed),
    )
    result["unattributed_marker_details"] = unattributed
    result["attempts_detail"] = [
        {key: value for key, value in attempt.items() if key != "replay_prompt"}
        for attempt in attempts
    ]
    return result


def run_restore_pairs(
    *,
    fixtures: Sequence[Fixture],
    client: httpx.Client,
    base_url: str = "http://127.0.0.1:8080",
    slot_id: int = 0,
    model: str = "Qwen",
    reps: int = 1,
    timeout_model: TimeoutModel = DEFAULT_TIMEOUT_MODEL,
    snapshot_dir: Path | None = None,
    completion_timeout: float = 600.0,
    run_label: str | None = None,
) -> list[dict[str, Any]]:
    """Run the paired cold / save-erase-restore / replay measurement.

    Order per repetition — the clearing steps are the measurement (LP-0MVKU2IOR000T1OD
    constraint): a restore issued into a slot that still holds the same prefix
    proves nothing, so the slot is erased **before** the cold run and again
    between save and restore, and ``clear_proven`` records whether both erases
    succeeded. A pair whose clearance could not be proven is reported, never
    silently kept as evidence.
    """
    pairs: list[dict[str, Any]] = []
    for fixture in fixtures:
        for rep in range(max(1, int(reps))):
            rep_salt = f"{fixture.salt}-rep{rep}"
            prompt = render_prompt(
                fixture.band.target_tokens, rep_salt, len(fixture.text)
            )
            common = {
                "band": fixture.band.name,
                "target_tokens": fixture.band.target_tokens,
                "fixture_tokens": fixture.native_tokens,
            }
            timeout_s = timeout_model.timeout_for(fixture.band.target_tokens)
            filename = snapshot_filename(fixture, slot_id, run_label)

            erase_cold = _erase_slot(
                client, base_url=base_url, slot_id=slot_id,
                timeout_s=timeout_s, sequence=len(pairs) * 6, model=model, **common
            )
            cold = completion_row(
                client,
                base_url=base_url,
                prompt=prompt,
                model=model,
                timeout_s=completion_timeout,
                id_slot=slot_id,
                prompt_total_hint=fixture.native_tokens,
                filename=filename,
                sequence=len(pairs) * 5 + 1,
                **common,
            )
            save = slot_action_row(
                client, base_url=base_url, slot_id=slot_id, action="save",
                filename=filename, timeout_s=timeout_s, model=model,
                sequence=len(pairs) * 5 + 2, **common
            )
            erase_mid = _erase_slot(
                client, base_url=base_url, slot_id=slot_id,
                timeout_s=timeout_s, sequence=len(pairs) * 6 + 3, model=model, **common
            )
            restore = slot_action_row(
                client, base_url=base_url, slot_id=slot_id, action="restore",
                filename=filename, timeout_s=timeout_s, model=model,
                sequence=len(pairs) * 5 + 4, **common
            )
            replay = completion_row(
                client,
                base_url=base_url,
                prompt=prompt,
                model=model,
                timeout_s=completion_timeout,
                id_slot=slot_id,
                prompt_total_hint=fixture.native_tokens,
                filename=filename,
                sequence=len(pairs) * 5 + 5,
                **common,
            )
            replay["restore_outcome"] = restore.get("outcome")
            replay["restore_status_code"] = restore.get("status_code")
            pairs.append(
                {
                    **common,
                    "cold": cold,
                    "save": save,
                    "erase_before_cold": erase_cold.get("outcome"),
                    "erase_before_restore": erase_mid.get("outcome"),
                    "restore": restore,
                    "restored": replay,
                    # The MID erase carries the proof: it must have erased a
                    # positive number of tokens, or the restore landed on a slot
                    # that still held the prefix and the "hit" proves nothing. The
                    # COLD erase owes no such proof — erasing an already-empty slot
                    # legitimately reports 0, which is the *right* pre-state for a
                    # cold run.
                    "clear_proven": (
                        erase_cold.get("outcome") == OUTCOME_OK
                        and (erase_mid.get("erased_tokens") or 0) > 0
                    ),
                    "erased_cold": erase_cold.get("erased_tokens"),
                    "erased_mid": erase_mid.get("erased_tokens"),
                }
            )
    return pairs


def run_save_cost(
    *,
    fixtures: Sequence[Fixture],
    client: httpx.Client,
    base_url: str = "http://127.0.0.1:8080",
    slot_id: int = 0,
    model: str = "Qwen",
    reps: int = 1,
    timeout_model: TimeoutModel = DEFAULT_TIMEOUT_MODEL,
    snapshot_dir: Path | None = None,
    completion_timeout: float = 600.0,
    salt: str | None = None,
    sequence_start: int = 0,
) -> list[dict[str, Any]]:
    """Drive ``reps`` save attempts per fixture (LP-0MVKU2ID0005FOJN).

    Per repetition: a **unique** salted prompt is completed into the slot to
    force a real prefill, then saved. The prompt must differ per rep, or the
    second completion is a cache hit and the slot holds less than the fixture
    intends — the save would then measure the wrong state.

    Failures are recorded in their outcome class and **never retried**: the
    intermittent save ReadTimeout is a result this measurement exists to
    capture.
    """
    rows: list[dict[str, Any]] = []
    for fixture in fixtures:
        for rep in range(max(1, int(reps))):
            rep_salt = f"{fixture.salt}-rep{rep}"
            # ``fixture.text`` is the sized prompt; re-render only to inject
            # the per-rep salt so no two reps share a prefix.
            prompt = render_prompt(
                fixture.band.target_tokens, rep_salt, len(fixture.text)
            )
            completion = completion_row(
                client,
                base_url=base_url,
                prompt=prompt,
                model=model,
                timeout_s=completion_timeout,
                id_slot=slot_id,
                prompt_total_hint=fixture.native_tokens,
                sequence=sequence_start + len(rows),
                band=fixture.band.name,
                target_tokens=fixture.band.target_tokens,
                fixture_tokens=fixture.native_tokens,
            )
            rows.append(completion)
            if completion.get("outcome") != OUTCOME_OK:
                # No prefill, no state to save: recording a save here would
                # time a save of an empty slot.
                continue
            filename = snapshot_filename(fixture, slot_id)
            save = slot_action_row(
                client,
                base_url=base_url,
                slot_id=slot_id,
                action="save",
                filename=filename,
                timeout_s=timeout_model.timeout_for(fixture.band.target_tokens),
                model=model,
                sequence=sequence_start + len(rows),
                band=fixture.band.name,
                target_tokens=fixture.band.target_tokens,
                fixture_tokens=fixture.native_tokens,
            )
            # On-disk size is part of the cost; it is measured after the save
            # and only when the save reported success.
            save["prompt_total"] = completion.get("prompt_total")
            if save.get("outcome") == OUTCOME_OK:
                save["snapshot_bytes"] = _snapshot_bytes(
                    snapshot_dir, save.get("filename")
                )
            rows.append(save)
    return rows


def _snapshot_bytes(snapshot_dir: Path | None, filename: Any) -> int | None:
    """On-disk snapshot size, or ``None`` when it cannot be read.

    llama-server joins the basename onto its own cache directory, so the size
    is looked up there; a missing file is reported as unknown rather than 0,
    which would silently understate the cost.
    """
    if not snapshot_dir or not filename:
        return None
    try:
        return Path(snapshot_dir, Path(str(filename)).name).stat().st_size
    except OSError:
        return None


def write_results(
    result: dict[str, Any],
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    run_label: str | None = None,
) -> Path:
    """Write ``<output_dir>/<run-label>/raw.json`` + ``report.md``; returns the directory."""
    label = run_label or result.get("run_label") or "run"
    directory = Path(output_dir) / str(label)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "raw.json").write_text(json.dumps(result, indent=2) + "\n")
    (directory / "report.md").write_text(render_markdown(result))
    return directory


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Slot save/restore measurement harness (native-token fixtures)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8080", help="llama-server base URL")
    parser.add_argument("--model", default="Qwen", help="Model name sent to llama-server (default: Qwen)")
    parser.add_argument(
        "--tokenizer-model",
        default=None,
        help="config.yaml models: entry whose native tokenizer sizes the fixtures (default: default_model)",
    )
    parser.add_argument("--slot-id", type=int, default=0, help="Slot used for save/restore/verify (default: 0)")
    parser.add_argument(
        "--bands",
        default=None,
        help="Comma-separated band names (38k,72k,100k,124k) or explicit token counts (default: all four)",
    )
    parser.add_argument("--config", type=Path, default=None, help=f"config.yaml to read (default: {CONFIG_YAML})")
    parser.add_argument(
        "--snapshot-dir",
        type=Path,
        default=None,
        help="Directory llama-server writes snapshots into (default: session_slot_save_path)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Root for results/<run-label>/ (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument("--run-label", default=None, help="Result directory name (default: timestamp)")
    parser.add_argument("--salt", default=None, help="Fixture salt (default: timestamp)")
    parser.add_argument("--completion-timeout", type=float, default=600.0, help="Verification timeout, seconds")
    parser.add_argument(
        "--mode",
        choices=("save", "restore", "invalidation", "cache-reuse", "memory", "restore-verify"),
        default="restore-verify",
        help="save = size/cost table only (LP-0MVKU2ID0005FOJN); "
        "restore = paired cold-vs-restored hit-rate (LP-0MVKU2IOR000T1OD); "
        "invalidation = the five restore shapes + marker attribution "
        "(LP-0MVKU2J0T0023RRW); "
        "cache-reuse = n_cache_reuse correctness gate, reuse fraction per shape "
        "and threshold, shift cost, log-confirmed chunks "
        "(LP-0MXI5Z0FA005QQGE); "
        "memory = footprint/page-cache pressure for N snapshots "
        "(LP-0MVKU49K1002FJ2X); "
        "restore-verify = the save/restore/verify run (default)",
    )
    parser.add_argument(
        "--n-target",
        type=int,
        default=8,
        help="memory mode: snapshots to hold (default: 8, the spike geometry)",
    )
    parser.add_argument(
        "--max-write-mib",
        type=float,
        default=None,
        help="memory mode: hard cap on bytes written (default: a quarter of "
        "MemAvailable, so live inference keeps its headroom)",
    )
    parser.add_argument(
        "--second-slot-id",
        type=int,
        default=None,
        help="invalidation/cache-reuse mode: slot used for the cross-slot shape "
        "(omitted => recorded as skipped:no_second_slot)",
    )
    parser.add_argument(
        "--llama-log",
        default=None,
        help="invalidation/cache-reuse mode: llama-server log to attribute "
        "markers from (e.g. /var/log/llama-proxy/llama-server.log)",
    )
    parser.add_argument(
        "--thresholds",
        default="64,256,1024",
        help="cache-reuse mode: comma-separated n_cache_reuse thresholds to sweep "
        "(default: 64,256,1024; 0 is always the in-run baseline)",
    )
    parser.add_argument(
        "--reuse-max-tokens",
        type=int,
        default=16,
        help="cache-reuse mode: completion tokens generated for the correctness "
        "comparison (default: 16)",
    )
    parser.add_argument(
        "--reuse-seed",
        type=int,
        default=1234,
        help="cache-reuse mode: fixed sampling seed for the correctness comparison "
        "(default: 1234)",
    )
    parser.add_argument(
        "--hit-threshold",
        type=float,
        default=0.9,
        help="restore mode: cached_ratio at or above this is a hit (default: 0.9)",
    )
    parser.add_argument(
        "--reps",
        type=int,
        default=1,
        help="save mode: attempts per size band (default: 1)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate fixture sizes; no HTTP, no GPU")
    parser.add_argument("--json", action="store_true", help="Emit JSON (dry-run plan or run result)")
    return parser


def dry_run_payload(
    fixtures: Sequence[Fixture],
    *,
    model: str,
    tokenizer: str,
    tokenizer_model: str | None,
    salt: str,
    timeout_model: TimeoutModel,
) -> dict[str, Any]:
    """The ``--dry-run`` plan: exact native sizes and the timeout each band gets."""
    return {
        "dry_run": True,
        "generated_at": _now(),
        "model": model,
        "tokenizer": tokenizer,
        "tokenizer_model": tokenizer_model,
        "salt": salt,
        "bands": [
            {
                **fixture_payload(fixture),
                "timeout_s": round(timeout_model.timeout_for(fixture.band.target_tokens), 3),
            }
            for fixture in fixtures
        ],
    }


def _print_dry_run(plan: dict[str, Any]) -> None:
    print(
        f"Slot save/restore fixtures (native tokenizer '{plan['tokenizer']}', "
        f"model {plan['model']}, tokenizer model {plan['tokenizer_model']})"
    )
    print(f"{'band':>6} {'target':>8} {'native':>8} {'delta':>6} {'timeout_s':>9} {'chars':>9}")
    for band in plan["bands"]:
        print(
            f"{band['band']:>6} {band['target_tokens']:>8} {band['native_tokens']:>8} "
            f"{band['delta_tokens']:>+6} {band['timeout_s']:>9.1f} {band['prompt_chars']:>9}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        bands = parse_bands(args.bands)
    except ValueError as exc:
        parser.error(str(exc))  # exits 2

    timeout_model = resolve_timeout_model(args.config)
    try:
        resolution = resolve_tokenizer(args.tokenizer_model, args.config)
    except TokenizerUnavailableError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    salt = args.salt or default_salt()
    try:
        fixtures = plan_fixtures(bands, resolution.count, salt=salt)
    except FixtureSizeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.dry_run:
        plan = dry_run_payload(
            fixtures,
            model=args.model,
            tokenizer=resolution.name,
            tokenizer_model=resolution.model,
            salt=salt,
            timeout_model=timeout_model,
        )
        if args.json:
            print(json.dumps(plan, indent=2))
        else:
            _print_dry_run(plan)
        return 0

    run_label = args.run_label or f"slot_save_restore_{salt}"
    snapshot_dir = args.snapshot_dir or resolve_snapshot_dir(args.config)
    if args.mode == "memory":
        try:  # run as `python3 -m benchmarks.…` from proxy/
            from benchmarks import memory_pressure
        except ImportError:  # repo root on sys.path
            from proxy.benchmarks import memory_pressure

        with httpx.Client() as client:
            result = run_memory_mode(
                fixtures=fixtures,
                client=client,
                base_url=args.base_url,
                slot_id=args.slot_id,
                model=args.model,
                timeout_model=timeout_model,
                snapshot_dir=snapshot_dir,
                completion_timeout=args.completion_timeout,
                max_write_mib=args.max_write_mib,
                n_target=args.n_target,
                run_label=run_label,
            )
        result.update(
            {
                "run_label": run_label,
                "generated_at": _now(),
                "model": args.model,
                "slot_id": int(args.slot_id),
                "salt": salt,
            }
        )
        result["verdict"] = memory_pressure.verdict_line(result)
        directory = memory_pressure.write_artifact(result, args.output_dir, run_label)
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(memory_pressure.render_markdown(result))
            print(f"raw results: {directory / 'memory.json'}")
        return 0

    if args.mode == "invalidation":
        try:  # run as `python3 -m benchmarks.…` from proxy/
            from benchmarks import invalidation as invalidation_module
        except ImportError:  # repo root on sys.path
            from proxy.benchmarks import invalidation as invalidation_module

        with httpx.Client() as client:
            result = run_invalidation(
                fixtures=fixtures,
                client=client,
                base_url=args.base_url,
                slot_id=args.slot_id,
                second_slot_id=args.second_slot_id,
                model=args.model,
                timeout_model=timeout_model,
                snapshot_dir=snapshot_dir,
                completion_timeout=args.completion_timeout,
                run_label=run_label,
                llama_log=Path(args.llama_log) if args.llama_log else None,
                hit_threshold=args.hit_threshold,
            )
        result.update(
            {
                "run_label": run_label,
                "generated_at": _now(),
                "base_url": args.base_url,
                "model": args.model,
                "salt": salt,
                "llama_log": args.llama_log,
            }
        )
        directory = invalidation_module.write_artifact(
            result, args.output_dir, run_label
        )
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(invalidation_module.render_markdown(result))
            print(f"raw results: {directory / 'invalidation.json'}")
        if not (result.get("drift_guard") or {}).get("ok", True):
            print(
                "error: prefix-drift credited a hit — the restore signal is "
                "over-crediting, so the run is not trustworthy",
                file=sys.stderr,
            )
            return 1
        return 0

    if args.mode == "cache-reuse":
        try:  # run as `python3 -m benchmarks.…` from proxy/
            from benchmarks import cache_reuse as cache_reuse_module
        except ImportError:  # repo root on sys.path
            from proxy.benchmarks import cache_reuse as cache_reuse_module

        try:
            thresholds = cache_reuse_module.parse_thresholds(args.thresholds)
        except ValueError as exc:
            parser.error(str(exc))  # exits 2
        with httpx.Client() as client:
            build_info = _fetch_build_info(client, args.base_url)
            result = run_cache_reuse(
                fixtures=fixtures,
                client=client,
                base_url=args.base_url,
                slot_id=args.slot_id,
                second_slot_id=args.second_slot_id,
                model=args.model,
                timeout_model=timeout_model,
                completion_timeout=args.completion_timeout,
                run_label=run_label,
                thresholds=thresholds,
                max_tokens=args.reuse_max_tokens,
                seed=args.reuse_seed,
                llama_log=Path(args.llama_log) if args.llama_log else None,
                build_info=build_info,
            )
        result.update(
            {
                "run_label": run_label,
                "generated_at": _now(),
                "base_url": args.base_url,
                "model": args.model,
                "slot_id": int(args.slot_id),
                "second_slot_id": args.second_slot_id,
                "salt": salt,
                "llama_log": args.llama_log,
                "build_info": build_info,
                "max_tokens": args.reuse_max_tokens,
                "seed": args.reuse_seed,
            }
        )
        directory = cache_reuse_module.write_artifact(result, args.output_dir, run_label)
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(cache_reuse_module.render_markdown(result))
            print(f"raw results: {directory / 'cache_reuse.json'}")
        if not (result.get("correctness") or {}).get("ok", False):
            print(
                "error: cache-reuse correctness gate failed — reuse-on and reuse-off "
                "completions diverged (or could not be verified); offending prompt "
                "recorded in the artifact",
                file=sys.stderr,
            )
            return 1
        return 0

    if args.mode == "restore":
        try:  # run as `python3 -m benchmarks.…` from proxy/
            from benchmarks import restore_hit as restore_module
        except ImportError:  # repo root on sys.path
            try:  # run as `python3 -m benchmarks.…` from proxy/
                from benchmarks import restore_hit as restore_module
            except ImportError:  # repo root on sys.path
                from proxy.benchmarks import restore_hit as restore_module

        with httpx.Client() as client:
            pairs = run_restore_pairs(
                fixtures=fixtures,
                client=client,
                base_url=args.base_url,
                slot_id=args.slot_id,
                model=args.model,
                reps=args.reps,
                timeout_model=timeout_model,
                snapshot_dir=snapshot_dir,
                completion_timeout=args.completion_timeout,
                run_label=run_label,
            )
        result = {
            **restore_module.pair_summary(pairs, hit_threshold=args.hit_threshold),
            "run_label": run_label,
            "generated_at": _now(),
            "base_url": args.base_url,
            "model": args.model,
            "slot_id": int(args.slot_id),
            "reps": args.reps,
            "salt": salt,
            "pairs": pairs,
        }
        result["verdict"] = restore_module.verdict_line(result)
        directory = restore_module.write_artifact(result, args.output_dir, run_label)
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(restore_module.render_markdown(result))
            print(f"raw results: {directory / 'restore.json'}")
        return 0

    if args.mode == "save":
        try:  # run as `python3 -m benchmarks.…` from proxy/
            from benchmarks import save_cost as save_cost_module
        except ImportError:  # repo root on sys.path
            try:  # run as `python3 -m benchmarks.…` from proxy/
                from benchmarks import save_cost as save_cost_module
            except ImportError:  # repo root on sys.path
                from proxy.benchmarks import save_cost as save_cost_module

        with httpx.Client() as client:
            rows = run_save_cost(
                fixtures=fixtures,
                client=client,
                base_url=args.base_url,
                slot_id=args.slot_id,
                model=args.model,
                reps=args.reps,
                timeout_model=timeout_model,
                snapshot_dir=snapshot_dir,
                completion_timeout=args.completion_timeout,
                salt=salt,
            )
        result = {
            **save_cost_module.summarise_saves(rows),
            "run_label": run_label,
            "generated_at": _now(),
            "base_url": args.base_url,
            "model": args.model,
            "slot_id": int(args.slot_id),
            "reps": args.reps,
            "salt": salt,
            "rows": rows,
        }
        directory = save_cost_module.write_artifact(result, args.output_dir, run_label)
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(save_cost_module.render_markdown(result))
            print(f"raw results: {directory / 'save.json'}")
        if not result["ok"]:
            print("error: no save completed — nothing was measured", file=sys.stderr)
            return 1
        return 0

    with httpx.Client() as client:
        result = run_benchmark(
            fixtures=fixtures,
            client=client,
            base_url=args.base_url,
            slot_id=args.slot_id,
            model=args.model,
            timeout_model=timeout_model,
            snapshot_dir=snapshot_dir,
            run_label=run_label,
            completion_timeout=args.completion_timeout,
            tokenizer=resolution.name,
            tokenizer_model=resolution.model,
            salt=salt,
        )
    directory = write_results(result, args.output_dir, run_label)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(render_markdown(result))
        print(f"raw results: {directory / 'raw.json'}")
    if not result["summary"]["overall"]["save_ok"]:
        print("error: no save completed — nothing was measured", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
