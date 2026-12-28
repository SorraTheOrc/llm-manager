"""
Utility Module

Pure helper functions and text-processing utilities extracted from the
monolithic server.py. Functions in this module do NOT depend on server
module-level state unless accessed via the lazy _srv() import pattern.
"""

import asyncio
import gzip
import json
import logging
import os
import re
import shutil
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path

import httpx
import yaml

from proxy.session import ContentOnlyConsoleHandler


# ---------------------------------------------------------------------------
# Lazy server import — avoids circular imports when server.py imports us
# ---------------------------------------------------------------------------
def _srv():
    import proxy.server as _m
    return _m


def _lifecycle():
    import proxy.lifecycle as _m
    return _m


# ===================================================================
# Token counting helpers
# ===================================================================

def _get_tiktoken_encoding_for_model(model_name: str | None):
    """Get the tiktoken encoding for a given model name."""
    try:
        import tiktoken
    except ImportError:
        return None
    try:
        if model_name:
            return tiktoken.encoding_for_model(model_name)
    except Exception:
        pass
    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def count_text_tokens(text: str, model_name: str | None = None) -> int:
    """Count tokens in text using tiktoken if available, otherwise a heuristic."""
    if not text:
        return 0
    enc = _get_tiktoken_encoding_for_model(model_name)
    if enc:
        try:
            return len(enc.encode(text))
        except Exception:
            pass
    # heuristic: 1 token ~ 4 bytes UTF-8
    return max(1, len(text.encode('utf-8')) // 4)


# ===================================================================
# Provider / identifier helpers
# ===================================================================

def normalize_provider_name(name: str | None) -> str | None:
    """Normalize provider display/identifier strings.

    Current compatibility rules:
      - "Local Proxy" (case-insensitive) is treated as "Proxy".
    """
    if not name:
        return name
    try:
        n = str(name).strip()
    except Exception:
        return name
    if n.lower() == "local proxy":
        return "Proxy"
    return n


# ===================================================================
# Tool call and response extraction helpers
# ===================================================================

def _extract_tool_call_from_reasoning(reasoning_content: str | None) -> str | None:
    """Extract a tool call XML pattern from reasoning_content.

    When a model with thinking mode enabled (like Qwen) generates tool calls
    during its thinking phase, they appear in reasoning_content rather than
    content. This function extracts well-formed <function=...>...</function>
    patterns from reasoning content.

    Returns the matched tool call XML string, or None if no tool call found.
    """
    if not reasoning_content:
        return None
    # Match <function=...>...</function> block
    match = re.search(r'<function=[^>]*>.*?</function>', reasoning_content, re.DOTALL)
    if match:
        return match.group(0)
    return None


def _extract_assistant_content(resp_json: dict) -> str | None:
    """Extract assistant content from a non-streaming OpenAI-style response.

    Prefer explicit message.content when it is non-empty. If message.content
    is present but empty/whitespace-only, treat it as absent and fall back to
    reasoning_content extraction (tool call extraction).

    Plain (non-tool) reasoning text is **not** promoted into content
    (LP-0MTTSBT0R004HC6B): the full thinking text stays untouched in
    ``reasoning_content`` (session history persists it unchanged) and
    ``None`` is returned when no tool call is found. The presence of
    reasoning_content is checked separately by ``_is_empty_response`` to
    avoid classifying thinking-only turns as empty (no retry/fallback).

    Returns extracted content string, tool call string, or None when no
    usable content is found.
    """
    srv = _srv()
    try:
        choices = resp_json.get("choices", [])
        if choices:
            message = choices[0].get("message", {})
            content = message.get("content")
            # Treat None or empty/whitespace-only strings as missing content
            if content is not None:
                try:
                    if isinstance(content, str):
                        if content.strip():
                            return str(content)
                        # empty string -> treat as missing and fall through
                    else:
                        # Non-string content (rare) - return its string form
                        return str(content)
                except Exception:
                    # On any extraction error, fall through to reasoning_content
                    pass

            # Fall back to extracting tool call from reasoning_content
            reasoning_content = message.get("reasoning_content")
            tool_call = _extract_tool_call_from_reasoning(reasoning_content)
            if tool_call:
                srv.logger.info(
                    "Extracted tool call from reasoning_content (non-streaming): %.80s",
                    tool_call,
                )
                return tool_call

            # Plain (non-tool) reasoning text is NOT promoted into content
            # (LP-0MTTSBT0R004HC6B): the full thinking text stays in
            # reasoning_content (session history persists it unchanged).
            # Return None; _is_empty_response treats thinking-only as
            # non-empty via its own reasoning_content check.
    except Exception:
        pass
    return None


def _snippet_body(text: str, max_len: int = 512) -> str:
    """Return a truncated body snippet for logging.

    SSE comment lines (starting with ":") are stripped to prevent raw
    keep-alive traffic from polluting log lines (LP-0MU1RXFFC003RYC4).
    The raw body is model output (safe), but we truncate defensively to
    avoid oversized log lines and to prevent any accidental secret leakage
    in edge cases (e.g. proxy debug dumps).
    """
    if not text:
        return "<empty>"
    # Strip SSE comment lines (start with ":") which are keep-alive signals
    lines = text.splitlines()
    filtered = [line for line in lines if not line.lstrip().startswith(":")]
    text = "\n".join(filtered)
    if not text:
        return "<empty>"
    snippet = text[:max_len]
    if len(text) > max_len:
        snippet += "..."
    return snippet


def _is_empty_response(response_text: str, resp_json: dict | None = None) -> bool:
    """Check if a response is effectively empty (no content, no tool calls).

    Used to detect cases where the model generates thinking content but
    produces no actual output. Returns True only if the response has no
    usable content, tool calls, or reasoning_content.

    Thinking-only responses (non-empty reasoning_content with no content
    or tool calls) are treated as non-empty (LP-0MTTSBT0R004HC6B): the
    thinking text is preserved in reasoning_content and should not trigger
    retry/fallback. This eliminates the need for placeholder synthesis.

    When resp_json is provided (OpenAI-style response), emptiness is determined
    by the presence of assistant content (text or tool calls) or
    reasoning_content in the JSON structure, not by the raw text length.
    When resp_json is not provided, falls back to checking if response_text
    is blank or whitespace-only.
    """
    if resp_json:
        # For JSON API responses, check the structured content
        content = _extract_assistant_content(resp_json)
        if content:
            return False
        # Check reasoning_content: tool calls count as content
        # and non-empty plain reasoning_content means the response is not empty
        try:
            choices = resp_json.get("choices", [])
            if choices:
                message = choices[0].get("message", {})
                rc = message.get("reasoning_content")
                if rc and _extract_tool_call_from_reasoning(rc):
                    return False
                # Thinking-only (no tool call): non-empty reasoning_content
                # means the response is not empty (LP-0MTTSBT0R004HC6B).
                if rc and isinstance(rc, str) and rc.strip():
                    return False
        except Exception:
            pass
        return True
    # Fallback: check if the raw response text is blank or whitespace-only
    if response_text and response_text.strip():
        return False
    return True


def _extract_assistant_content_from_sse(sse_text: str) -> str | None:
    """Extract concatenated assistant content from SSE stream text.

    Parses 'data: {json}' lines, extracting delta.content from each chunk.
    If no content is found, falls back to checking accumulated
    delta.reasoning_content for embedded tool call XML patterns
    (<function=...>...</function>).

    Plain (non-tool) reasoning text is **not** promoted into content:
    the full thinking text stays in ``reasoning_content`` (session history
    persists it unchanged) and None is returned when no tool call is found.
    The presence of reasoning_content is checked separately by
    ``_is_empty_response`` to avoid classifying thinking-only turns as
    empty (no retry/fallback).

    Returns concatenated content string, tool call string, or None.
    """
    srv = _srv()
    parts: list[str] = []
    reasoning_parts: list[str] = []
    for line in sse_text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            continue
        try:
            j = json.loads(payload)
            for choice in j.get("choices", []):
                delta = choice.get("delta", {})
                if isinstance(delta, dict):
                    if "content" in delta and delta["content"] is not None:
                        parts.append(str(delta["content"]))
                    # Collect reasoning_content regardless for fallback
                    if "reasoning_content" in delta and delta["reasoning_content"] is not None:
                        reasoning_parts.append(str(delta["reasoning_content"]))
        except Exception:
            continue

    # If we have regular content, return it (preferred)
    if parts:
        return "".join(parts)

    # Fall back to extracting tool call from accumulated reasoning_content
    if reasoning_parts:
        full_reasoning = "".join(reasoning_parts)
        tool_call = _extract_tool_call_from_reasoning(full_reasoning)
        if tool_call:
            srv.logger.info(
                "Extracted tool call from reasoning_content (streaming): %.80s",
                tool_call,
            )
            return tool_call
        # Plain (non-tool) reasoning text is NOT promoted into content
        # (LP-0MTTSBT0R004HC6B): the full thinking text stays in
        # reasoning_content (session history persists it unchanged).
        # Return None; _is_empty_response treats thinking-only as
        # non-empty via its own reasoning_content check.
            pass

    return None


def _extract_delta_text_from_sse_chunk(chunk_text: str) -> str:
    """Extract assistant delta content from a single SSE chunk.

    Uses delta.content and delta.reasoning_content fields and ignores wrapper JSON.
    """
    if not chunk_text:
        return ""
    parts: list[str] = []
    for line in chunk_text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            continue
        try:
            j = json.loads(payload)
        except Exception:
            continue
        for choice in j.get("choices", []):
            delta = choice.get("delta", {})
            if not isinstance(delta, dict):
                continue
            for key in ("reasoning_content", "content"):
                value = delta.get(key)
                if value is not None:
                    parts.append(str(value))
    return "".join(parts)


# ===================================================================
# SSE event re-framing
# ===================================================================

# An SSE event is terminated by a blank line: either LF LF or CR LF CR LF.
_SSE_EVENT_SEPARATOR_RE = re.compile(rb"\r\n\r\n|\n\n")


class SSEFrameOverflowError(ValueError):
    """Raised when a single SSE event exceeds the re-framer's buffer cap."""

    def __init__(self, pending_bytes: int, max_bytes: int):
        self.pending_bytes = pending_bytes
        self.max_bytes = max_bytes
        super().__init__(
            "SSE event exceeded the maximum buffered size "
            f"({pending_bytes} > {max_bytes} bytes); refusing to buffer further"
        )


class SSEEventReframer:
    """Re-frame an arbitrary byte stream into complete SSE events.

    Upstream ``aiter_bytes()`` reads are arbitrary: a single read may contain a
    complete event plus the start of the next, or end mid-event. Forwarding
    those bytes verbatim lets a later synthetic/retry event concatenate with
    the dangling partial, which the client's SSE decoder merges into one event
    whose ``data:`` payload is not valid JSON ("malformed server-sent event
    JSON").

    :meth:`feed` buffers trailing partial data and only returns bytes up to a
    complete event boundary (``\\n\\n`` or ``\\r\\n\\r\\n``), so complete
    events are still flushed as soon as they are read. A held partial is
    dropped on a stream transition via :meth:`discard_pending`, guaranteeing
    the next stream cannot be concatenated with the abandoned attempt.

    ``max_pending_bytes`` bounds the held partial. When a single event exceeds
    it, :meth:`feed` raises :class:`SSEFrameOverflowError` and clears the
    buffer: the framing can no longer be trusted, so the caller must fail
    closed (terminate the stream with an error) rather than buffer unbounded or
    forward a truncated tail as if it were a new event.
    """

    # A few MB is far larger than any well-formed OpenAI-compatible SSE event;
    # exceeding it means the upstream is not speaking event-framed SSE.
    DEFAULT_MAX_PENDING_BYTES = 8 * 1024 * 1024

    def __init__(self, max_pending_bytes: int | None = None):
        self.max_pending_bytes = (
            int(max_pending_bytes)
            if max_pending_bytes is not None
            else self.DEFAULT_MAX_PENDING_BYTES
        )
        self._pending = b""
        # Cumulative bytes dropped via discard_pending()/overflow (diagnostics).
        self.discarded_bytes = 0

    @property
    def pending(self) -> bytes:
        """The currently buffered trailing partial event (may be empty)."""
        return self._pending

    def has_pending(self) -> bool:
        return bool(self._pending)

    def feed(self, chunk: bytes) -> list[bytes]:
        """Return the complete events contained in *chunk*.

        Any trailing partial event is retained in :attr:`pending` and returned
        by a later call once its boundary arrives. Raises
        :class:`SSEFrameOverflowError` if the retained partial exceeds
        ``max_pending_bytes``.
        """
        if not chunk:
            return []
        if isinstance(chunk, (bytearray, memoryview)):
            chunk = bytes(chunk)
        self._pending += chunk
        events: list[bytes] = []
        start = 0
        for match in _SSE_EVENT_SEPARATOR_RE.finditer(self._pending):
            events.append(self._pending[start:match.end()])
            start = match.end()
        if start:
            self._pending = self._pending[start:]
        if len(self._pending) > self.max_pending_bytes:
            overflow = self._pending
            self._pending = b""
            self.discarded_bytes += len(overflow)
            raise SSEFrameOverflowError(len(overflow), self.max_pending_bytes)
        return events

    def discard_pending(self) -> bytes:
        """Drop any buffered partial event and return the dropped bytes.

        Call on every stream transition (retry, re-route, synthetic event,
        clean stop) so an abandoned attempt's partial can never be
        concatenated with the next stream's bytes.
        """
        dropped = self._pending
        self._pending = b""
        self.discarded_bytes += len(dropped)
        return dropped


# ===================================================================
# Empty response retry helper
# ===================================================================

async def _call_with_empty_retry(
    send_fn: Callable[[], Awaitable[httpx.Response]],
    path: str,
    max_retries: int = 2,
    retry_delay: float = 0.5,
) -> httpx.Response:
    """Call send_fn, retrying on empty responses up to max_retries times.

    A response is considered "empty" when it has no text content and no tool
    call embedded in reasoning_content (e.g. the model returned only thinking
    output without actual content). Retries use retry_delay seconds between
    attempts. Session context is preserved across retries because send_fn
    captures the same headers/body.

    Returns the first non-empty response, or the last response if all retries
    are exhausted.
    """
    lifecycle = _lifecycle()
    srv = _srv()
    for attempt in range(max_retries + 1):
        response = await lifecycle._call_with_backend_retries(send_fn, path=path, stream=False)
        try:
            content = response.content.decode('utf-8', errors='replace')
            resp_json = json.loads(content) if content else {}
        except Exception:
            return response  # not valid JSON or content not readable, use as-is

        if _is_empty_response(content or "", resp_json):
            body_snippet = _snippet_body(content)
            if attempt < max_retries:
                srv.logger.info(
                    "Empty response detected on attempt %s/%s, retrying... (body_snippet=%s)",
                    attempt + 1,
                    max_retries,
                    body_snippet,
                )
                await asyncio.sleep(retry_delay)
            else:
                srv.logger.warning(
                    "Empty response persisted after %s retries, returning empty response (body_snippet=%s)",
                    max_retries,
                    body_snippet,
                )
        else:
            if attempt > 0:
                srv.logger.info(
                    "Retry attempt %s produced non-empty response",
                    attempt + 1,
                )
            return response

    return response


# ===================================================================
# Header normalization
# ===================================================================

# Upstream response headers that MUST NOT be forwarded to downstream clients.
_OUTGOING_STRIPPED_HEADERS = frozenset({
    "content-encoding",
    "date",
    "server",
    "connection",
})


def _normalize_outgoing_headers(in_headers: dict, buffered: bool = False) -> dict:
    """Normalize headers before sending to clients.

    Strips upstream headers that should not be forwarded to the downstream
    client:

    - ``content-encoding`` — httpx auto-decompresses upstream bodies;
      forwarding the encoding header causes downstream clients to attempt
      double-decompression and fail.
    - ``date``, ``server`` — uvicorn/Starlette set these automatically;
      forwarding them creates duplicate RFC-violating headers.
    - ``connection`` — hop-by-hop header managed by the HTTP stack.
    - ``content-length`` — removed when ``transfer-encoding`` is present
      (for streaming).
    - ``transfer-encoding`` — removed in the buffered path (the framework
      will set the correct CL or TE for the new response body).
    """
    if not in_headers:
        return {}
    lc_map = {k.lower(): k for k in in_headers.keys()}
    out = dict(in_headers)

    # Always strip headers that uvicorn/Starlette set or that are incorrect
    # after httpx processing
    for lk in list(lc_map.keys()):
        if lk in _OUTGOING_STRIPPED_HEADERS:
            out.pop(lc_map[lk], None)
            del lc_map[lk]

    if buffered:
        # We're returning a buffered body; ensure Transfer-Encoding is not
        # forwarded (the framework computes Content-Length for the new body).
        if 'transfer-encoding' in lc_map:
            out.pop(lc_map['transfer-encoding'], None)
            # A TE-framed upstream has no trustworthy Content-Length.
            if 'content-length' in lc_map:
                out.pop(lc_map['content-length'], None)
    else:
        # Streaming or unknown delivery: do not forward Content-Length when TE exists
        if 'transfer-encoding' in lc_map and 'content-length' in lc_map:
            out.pop(lc_map['content-length'], None)

    return out


# ===================================================================
# Config loading
# ===================================================================

def _config_base_path() -> Path:
    """Return the authoritative base config path (``proxy/config.yaml``)."""
    from proxy.priority import proxy_dir

    return proxy_dir() / "config.yaml"


def _load_merged_config(overlay_path) -> dict:
    """Load the base config and deep-merge *overlay_path* on top of it.

    ``proxy/config.yaml`` is authoritative; a mode profile
    (``config-fast.yaml`` / ``config-cheap.yaml``) is an overlay that
    overrides only the values that differ. Merge semantics live in
    :func:`proxy.config_merge.deep_merge` (recursive dict merge; every other
    value replaces the base value wholesale).

    Special cases:

    * The overlay resolves to the base file itself (e.g.
      ``LLAMA_PROXY_CONFIG=proxy/config.yaml``) -> the file is loaded once and
      returned unchanged (no second load, no double validation).
    * The overlay file does not exist -> the base config alone is returned
      and a warning is logged.
    """
    from proxy.config_merge import deep_merge

    base_path = _config_base_path()
    with open(base_path) as f:
        base = yaml.safe_load(f) or {}

    overlay = Path(overlay_path)
    try:
        same_file = overlay.resolve() == base_path.resolve()
    except OSError:
        same_file = False
    if same_file:
        return base

    if not overlay.is_file():
        logging.getLogger("llama-proxy").warning(
            "Config overlay %s not found; falling back to base config %s",
            overlay,
            base_path,
        )
        return base

    with open(overlay) as f:
        overlay_cfg = yaml.safe_load(f) or {}
    if not isinstance(overlay_cfg, dict):
        return base
    return deep_merge(base, overlay_cfg)


def load_config(config_path: str | None = None) -> dict:
    """Load configuration from YAML file.

    ``proxy/config.yaml`` is the single authoritative config
    (LP-0MVDT94F0003VHUA AC4: the mode overlays and the
    ``LLAMA_PROXY_CONFIG`` selection were removed; load_config no longer
    consults a persisted mode).

    When *config_path* is given explicitly, only that file is loaded
    (unchanged backward-compatible behaviour — no merge with the base).
    """
    if config_path is None:
        cfg = _load_merged_config(_config_base_path())
    else:
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        if cfg is None:
            cfg = {}

    _validate_config(cfg)

    return cfg


def load_merged_config(config_path) -> dict:
    """Load *config_path* deep-merged on top of the authoritative base config.

    Unlike :func:`load_config`, this never returns a raw overlay: the base
    ``proxy/config.yaml`` is always merged underneath *config_path* (unless
    *config_path* is the base itself, in which case it is loaded once). This
    entry point remains for consumers that must see a **complete** config
    (the merged config is validated exactly like :func:`load_config`).
    """
    cfg = _load_merged_config(config_path)
    _validate_config(cfg)
    return cfg


def _validate_config(cfg: dict) -> None:
    """Run the standard config validators on *cfg* (raises ``ValueError``)."""
    # Validate system_prompt configurations
    _validate_prompt_configs(cfg)
    # Validate chain-hold configuration (LP-0MSH94Z7K007VKC9 AC5)
    _validate_chain_hold_config(cfg)
    # Validate compaction configuration (LP-0MTG6RW3L003X122)
    _validate_compaction_config(cfg)
    # Validate prompt-log configuration (LP-0MVP79OBP002G6Z1)
    _validate_prompt_log_config(cfg)
    # Validate per-provider priority labels (LP-0MVGPZWY0001JD1D AC5)
    _validate_priority_config(cfg)
    # Validate per-provider use_balance flags (LP-0MW46PAU4006SK7Z AC5)
    _validate_use_balance_config(cfg)


def _validate_use_balance_config(cfg: dict) -> None:
    """Validate per-provider ``use_balance`` flags (LP-0MW46PAU4006SK7Z AC5).

    Non-raising by design (AC3): a malformed value is coerced to ``False`` at
    the routing layer, so this hook only surfaces one WARN per malformed entry
    at load time.
    """
    from proxy.provider import validate_use_balance_config as _vubc

    _vubc(cfg)


def _validate_prompt_log_config(cfg: dict) -> None:
    """Validate the ``prompt_log:`` section (LP-0MVP79OBP002G6Z1).

    Raises ValueError when the section carries an invalid value; mirrors the
    ``_validate_compaction_config`` pattern (the section validator returns a
    problem list, this hook turns it into a startup failure).
    """
    from proxy.prompt_log import validate_prompt_log_config as _vplc

    problems = _vplc(cfg)
    if problems:
        raise ValueError(
            "Prompt log config validation failed: " + "; ".join(problems)
        )


def _validate_priority_config(cfg: dict) -> None:
    """Validate the per-provider priority labels (LP-0MVGPZWY0001JD1D AC5).

    Raises ValueError on first invalid config (mirrors
    ``_validate_chain_hold_config``).
    """
    from proxy.provider import validate_priority_config as _vpc_prio

    problems = _vpc_prio(cfg)
    if problems:
        raise ValueError(
            "Priority config validation failed: " + "; ".join(problems)
        )


def _validate_chain_hold_config(cfg: dict) -> None:
    """Validate the chain-hold configuration (``chain_hold_seconds`` /
    ``chain_hold_max_cycles``).

    Raises ValueError on first invalid config (mirrors
    ``_validate_prompt_configs``).
    """
    from proxy.provider import validate_chain_hold_config as _vchc

    problems = _vchc(cfg)
    if problems:
        raise ValueError("Chain-hold config validation failed: " + "; ".join(problems))


def _validate_compaction_config(cfg: dict) -> None:
    """Validate the compaction configuration (LP-0MTG6RW3L003X122).

    Raises ValueError on FATAL problems at startup.
    """
    from proxy.provider import validate_compaction_config as _vcc

    problems = _vcc(cfg)
    fatal_problems = [p for p in problems if p.startswith("FATAL: ")]
    if fatal_problems:
        raise ValueError(
            "Compaction config validation failed: " + "; ".join(fatal_problems)
        )


def _validate_prompt_configs(cfg: dict) -> None:
    """Validate system_prompt configurations for all model entries.

    Raises ValueError on first invalid config.
    """
    from proxy.prompt_resolver import validate_prompt_config as _vpc

    models = cfg.get("models", {})
    if not isinstance(models, dict):
        return

    for model_name, model_cfg in models.items():
        if not isinstance(model_cfg, dict):
            continue
        try:
            _vpc(model_cfg)
        except ValueError as e:
            raise ValueError(
                f"Model '{model_name}': {e}"
            ) from e


def _format_log_value(value: object) -> str:
    """Render an extra field value as its plain-text ``key=value`` form."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "None"
    if isinstance(value, (int, float, str)):
        return str(value)
    return json.dumps(value, default=str)


class KeyValueFormatter(logging.Formatter):
    """Formatter that renders structured ``extra`` fields as ``key=value`` pairs.

    The stock logging formatter only renders the message string and silently
    drops the ``extra`` dict passed to ``logger.info(msg, extra={...})``.
    This formatter appends each extra field (skipping reserved LogRecord
    attributes) as ``key=value`` so structured payloads are visible in the
    plain-text proxy.log, e.g.::

        status_request client_ip=192.168.0.191 llama_server_running=true
    """

    # LogRecord attributes owned by the logging machinery (not our extras)
    _RESERVED_ATTRS = frozenset(
        logging.LogRecord("m", logging.INFO, "p", 0, None, None, None, None).__dict__.keys()
        | {"message", "asctime", "taskName"}
    )

    def format(self, record: logging.LogRecord) -> str:
        base = super().format(record)
        pairs = []
        for key, value in sorted(record.__dict__.items()):
            if key in self._RESERVED_ATTRS:
                continue
            pairs.append(f"{key}={_format_log_value(value)}")
        if not pairs:
            return base
        return f"{base} {' '.join(pairs)}"


def _compress_file(path: Path) -> bool:
    """Gzip-compress *path* to ``path.gz``. Idempotent; returns ``True``
    only when a new ``.gz`` was created and the original was removed."""
    gz_path = Path(str(path) + ".gz")
    if gz_path.exists():
        return False
    try:
        with path.open("rb") as f_in, gzip.open(gz_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        path.unlink()
        return True
    except OSError:
        gz_path.unlink(missing_ok=True)
        return False


#: Timestamp suffixes understood on rotated ``proxy.log`` files. The in-process
#: handler names a rotation after the interval it closes (``%Y-%m-%d_%H``); a
#: startup archive of the live log is named after the *last write* in it
#: (``%Y-%m-%d_%H%M%S``) so a restart collision can never overwrite a window
#: (LP-0MVLHMAWV008EKTI).
_ROTATED_LOG_TS_FORMATS = ("%Y-%m-%d_%H", "%Y-%m-%d_%H%M%S")


def _parse_rotated_log_time(filename: str) -> datetime | None:
    """Parse the timestamp encoded in a ``proxy.log.<ts>[.<n>][.gz]`` name."""
    name = filename
    if name.endswith(".gz"):
        name = name[:-3]
    if not name.startswith("proxy.log."):
        return None
    date_str = name[len("proxy.log."):]
    # Drop a uniqueness suffix (``.1``, ``.2``, ...) added on a name collision.
    if "." in date_str:
        date_str = date_str.split(".", 1)[0]
    for fmt in _ROTATED_LOG_TS_FORMATS:
        try:
            return datetime.strptime(date_str, fmt)
        except ValueError:
            continue
    return None


def _archive_log_name(base: Path, stamp: datetime) -> Path:
    """Return a not-yet-existing archive path for *base* (never overwrites)."""
    suffix = stamp.strftime("%Y-%m-%d_%H%M%S")
    candidate = base.with_name(f"{base.name}.{suffix}")
    if not candidate.exists():
        return candidate
    for index in range(1, 1000):
        candidate = base.with_name(f"{base.name}.{suffix}.{index}")
        if not candidate.exists():
            return candidate
    # Extremely unlikely: fall back to a pid-qualified name.
    return base.with_name(f"{base.name}.{suffix}.pid{os.getpid()}")


def archive_live_log(
    log_file: Path, logger: logging.Logger | None = None
) -> Path | None:
    """Move a non-empty *log_file* aside so a restart cannot lose its window.

    ``TimedRotatingFileHandler`` opens the live file in append mode, so a
    restart normally keeps the existing content. The 2026-10-23 incident shows
    append mode alone is not a guarantee: a restart (or a second writer's
    rotation/truncate of the same path) left ``proxy.log`` starting at the new
    process's startup line, with the whole pre-restart interval missing from
    every retained file. Renaming the live file aside at startup makes that
    window an explicit archived file:

    * the archive is named after the file's last write
      (``proxy.log.YYYY-MM-DD_HHMMSS``), so it is discovered by the same
      prefix rules as every other rotated log and its coverage is unambiguous;
    * the new process always starts a fresh ``proxy.log``;
    * an existing rotated file is never overwritten — a name collision gets a
      ``.<n>`` suffix, so no window can be deleted by a rotation rename
      (``TimedRotatingFileHandler.doRollover`` would otherwise ``os.remove`` a
      same-named file);
    * a previous writer that is still alive (a wedged twin) keeps writing to
      the *archived inode* instead of interleaving with the new process.

    An empty (or missing) live file is left alone and no archive is created, so
    restarts without traffic leave no empty files behind.

    Returns the archive path, or ``None`` when nothing was archived.
    """
    log_file = Path(log_file)
    try:
        if not log_file.is_file() or log_file.stat().st_size == 0:
            return None
    except OSError:
        return None

    try:
        stamp = datetime.fromtimestamp(log_file.stat().st_mtime)
    except OSError:
        return None

    archive = _archive_log_name(log_file, stamp)
    try:
        os.replace(log_file, archive)
    except OSError as exc:
        if logger is not None:
            logger.warning(
                "Could not archive the previous proxy log %s (%s); the existing "
                "file is kept and will be appended to",
                log_file,
                exc,
            )
        return None

    if logger is not None:
        logger.info(
            "Rotated previous proxy log aside: %s (pre-restart window preserved)",
            archive.name,
        )
    return archive


def prune_logs(
    log_dir: Path,
    retention_days: int,
    logger: logging.Logger | None = None,
    compress_after_days: int = 1,
) -> int:
    """Prune and compress rotated log files in *log_dir*.

    Scans for rotated proxy logs and their ``.gz``-compressed variants. Two
    naming schemes are understood: the in-process handler's
    ``proxy.log.YYYY-MM-DD_HH`` (named after the interval it closes) and the
    restart archive's ``proxy.log.YYYY-MM-DD_HHMMSS`` (named after the file's
    last write, optionally with a ``.<n>`` collision suffix) — see
    :func:`archive_live_log`. Files older than *retention_days* are deleted;
    files within retention but older than *compress_after_days* are
    gzip-compressed. This satisfies AC2 (compression) alongside AC1 (retention
    pruning).

    Args:
        log_dir: Directory containing the rotated log files.
        retention_days: Number of days to retain rotated files.
        logger: Optional logger for prune/compress messages.
        compress_after_days: Rotate plain-text files older than this many
            days into ``.gz``.  Set to ``0`` to skip compression.

    Returns:
        The number of files deleted. (Compressed files are not counted.)
    """
    if not log_dir.is_dir():
        return 0

    # Filenames carry hour or second precision, so truncate the cutoffs
    # to the hour to avoid a file stamped N days ago at the same hour
    # appearing older than the exact datetime cutoffs.
    cutoff = (datetime.now() - timedelta(days=retention_days)).replace(minute=0, second=0, microsecond=0)
    compress_cutoff = (datetime.now() - timedelta(days=compress_after_days)).replace(minute=0, second=0, microsecond=0)
    deleted = 0

    for log_file in sorted(log_dir.glob("proxy.log.*")):
        if not log_file.is_file():
            continue

        is_gz = log_file.name.endswith(".gz")
        file_date = _parse_rotated_log_time(log_file.name)
        if file_date is None:
            continue

        if file_date < cutoff:
            log_file.unlink()
            deleted += 1
            if logger is not None:
                logger.info(
                    "Pruned old rotated log %s (%s > %s days old)",
                    log_file.name,
                    file_date.strftime("%Y-%m-%d %H"),
                    retention_days,
                )
        elif compress_after_days > 0 and not is_gz and file_date < compress_cutoff:
            # Compress retained-but-old files
            if _compress_file(log_file):
                if logger is not None:
                    logger.info(
                        "Compressed rotated log %s (%s, %s days old)",
                        log_file.name,
                        file_date.strftime("%Y-%m-%d %H"),
                        (datetime.now() - file_date).days,
                    )

    return deleted


def resolve_log_dir(config: dict) -> Path:
    """Return the log directory for *config*, creating it when possible.

    Extracted from :func:`setup_logging` so the single-instance guard can
    compute the same directory **before** logging is configured: the lock must
    be taken before :func:`archive_live_log` runs, otherwise a rejected second
    instance would rename the live log out from under the process that owns it
    (LP-0MVLHMAWV008EKTI AC1/AC2).

    Dev mode (``LLAMA_PROXY_DEV=1``) uses the XDG state directory; otherwise
    the configured ``logging.directory`` is used, falling back to the package's
    local ``logs/`` directory when the configured one is not writable.
    """
    if os.environ.get("LLAMA_PROXY_DEV") == "1":
        xdg_state = os.environ.get(
            "XDG_STATE_HOME", os.path.join(os.path.expanduser("~"), ".local", "state")
        )
        dir_path = Path(xdg_state) / "llama-proxy-dev" / "logs"
        dir_path.mkdir(parents=True, exist_ok=True)
        return dir_path

    log_config = config.get("logging", {})
    dir_path = Path(log_config.get("directory", "/var/log/llama-proxy"))
    try:
        dir_path.mkdir(parents=True, exist_ok=True)
    except PermissionError:
        dir_path = Path(__file__).parent.parent / "logs"
        dir_path.mkdir(parents=True, exist_ok=True)
        print(f"[INFO] Using local log directory: {dir_path}")
    return dir_path


def setup_logging(config: dict) -> logging.Logger:
    """Setup logging with time-based rotation.

    Creates a TimedRotatingFileHandler and a console handler (using
    ContentOnlyConsoleHandler from the session module). Assigns the
    log_dir to the server module for use by other modules.

    Rotated ``proxy.log.*`` files are pruned to the configured retention
    (default 7 days) on startup, ensuring the log directory stays within
    the expected disk footprint.  The in-process rotation is the primary
    mechanism; a ``logrotate`` drop-in (see HOST_INSTALL.md) provides
    a safety net for compression and pruning across restarts.

    A non-empty ``proxy.log`` found at startup is first **renamed aside** (see
    :func:`archive_live_log`), so a restart archives the pre-restart window
    instead of risking its loss, and the new process always starts a fresh
    file (LP-0MVLHMAWV008EKTI AC1).
    """
    srv = _srv()

    # Check for dev mode
    is_dev = os.environ.get("LLAMA_PROXY_DEV") == "1"

    log_config = config.get("logging", {})
    rotation_hours = log_config.get("rotation_hours", 6)
    retention_days = log_config.get("retention_days", 7)
    compress_after_days = log_config.get("compress_after_days", 1)
    log_level = log_config.get("level", "INFO")

    # Verbose per-chunk SSE logging: enabled by config logging.verbose_chunks
    # or LLAMA_PROXY_VERBOSE=1 (LP-0MS9GAN2P002NR4M). When enabled, STREAM
    # CHUNK lines are logged at INFO level; otherwise at DEBUG (suppressed at
    # the default INFO level).
    verbose_chunks = bool(log_config.get("verbose_chunks", False)) or (
        os.environ.get("LLAMA_PROXY_VERBOSE") == "1"
    )
    srv.verbose_chunks = verbose_chunks

    if is_dev:
        # Dev mode: XDG-based dev log directory with DEBUG level.
        log_level = "DEBUG"
        dir_path = resolve_log_dir(config)
        print(f"[INFO] Dev mode: using log directory {dir_path} at level {log_level}")
    else:
        # Configured directory, falling back to the local logs directory when
        # it is not writable.
        dir_path = resolve_log_dir(config)

    # Assign log_dir to the server module for use by other modules
    srv.log_dir = dir_path

    # Calculate backup count based on retention days and rotation interval
    backup_count = (retention_days * 24) // rotation_hours

    # Create logger
    logger = logging.getLogger("llama-proxy")
    logger.setLevel(getattr(logging, log_level.upper()))

    # File handler with rotation
    log_file = dir_path / "proxy.log"

    # Restart-safe archive (LP-0MVLHMAWV008EKTI AC1): move a non-empty live log
    # aside BEFORE the handler opens it, so the pre-restart window survives as
    # its own file and this process starts a fresh proxy.log. Renaming also
    # detaches any lingering previous writer (a wedged twin) onto the archived
    # inode instead of letting two writers interleave on one path.
    archived_live_log = archive_live_log(log_file)

    file_handler = TimedRotatingFileHandler(
        log_file,
        when="H",  # Hourly rotation
        interval=rotation_hours,
        backupCount=backup_count,
        encoding="utf-8"
    )
    file_handler.setFormatter(KeyValueFormatter(
        "%(asctime)s - %(levelname)s - %(message)s"
    ))
    logger.addHandler(file_handler)

    # Console handler for debugging
    console_handler = ContentOnlyConsoleHandler()
    console_handler.setFormatter(KeyValueFormatter(
        "%(asctime)s - %(levelname)s - %(message)s"
    ))
    logger.addHandler(console_handler)

    # Record the archive move in the NEW log so the restart is attributable
    # (the archive itself carried the move's cause; this line places it in
    # time). Logged only after the handler is attached so it reaches the file.
    if archived_live_log is not None:
        logger.info(
            "Rotated previous proxy log aside: %s (pre-restart window preserved)",
            archived_live_log.name,
        )

    # Prune old rotated files on startup (AC4: 9.3 GB backlog cleaned).
    # Compresses retained-but-old files for space savings (AC2).
    # Runs before the logger is returned so the prune/compress events are logged.
    try:
        pruned = prune_logs(
            dir_path, retention_days, logger=logger,
            compress_after_days=compress_after_days,
        )
        if pruned > 0:
            logger.info(
                "Pruned %d old rotated log files (retention: %d days)",
                pruned,
                retention_days,
            )
    except Exception:
        logger.exception("Failed to prune old log files (non-fatal)")

    logger.info(
        "Logging initialised at %s pid=%s",
        log_file,
        os.getpid(),
    )

    return logger
