"""Deliver the proxy usage report to the LLM-projects Discord webhook.

The nightly report is written to disk by :mod:`reporting`; this module is the
delivery layer that pushes it to the operator instead of leaving it parked in
``~/proxy-usage-reports/`` (LP-0MW2BD6G8001E960):

- **Report delivery.** A successful run posts the rendered report as a
  **sequence of Discord messages** (LP-0MXBW7HZ1003WXD6), readable on a phone
  without opening the attachment: (1) the ``## Performance metrics summary``
  scorecard table, (2) one message per ``Unmet`` metric's data section named by
  its ``data_section_anchor`` (deduplicated by anchor, in report order),
  (3) the ``## Summary by hour`` table, and (4) the complete ``report.md`` as
  a multipart file attachment riding on the final message. Every message body
  stays within Discord's :data:`MAX_CONTENT_CHARS` limit: an oversized part is
  split at line boundaries with table headers repeated on continuation.
- **Missing webhook.** When no webhook is configured the report itself says so
  — a ``- Discord delivery:`` bullet is patched into the header naming the
  config path that was searched — and nothing is sent. The operator therefore
  learns about the gap from the report, not from an absence of messages.
- **Failed runs.** A run that fails (the 05:00 cron is unattended) posts a
  short failure message to the same webhook, so silence on the channel means
  "ran and was fine", never "crashed at 05:00".

The webhook URL is a credential: it is **never** written to the report, the
``--json`` summary, the logs or an error message. Only the *source* of the
credential (the config path, or the ``--discord-webhook-url`` flag) is
reported.

Two design constraints shape the API:

- **The unchanged 05:00 cron line must keep working** (``python3
  .pi/skills/proxy-usage-analysis/scripts/analyze_proxy_usage.py >> cron.log``),
  so delivery is on by default and needs no new flag.
- **Every network call is injectable** through the ``poster`` argument, so the
  test suite can assert the exact payload without reaching Discord. The skill's
  ``tests/conftest.py`` additionally disables delivery for the whole suite.

Nothing here is fatal: delivery is fail-soft, and a dead webhook never masks
the analysis error that triggered the notification.
"""

from __future__ import annotations

import json
import os
import socket
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import config_loader
import performance_metrics as metric_registry

#: Worklog config (relative to the project root) that carries
#: ``discord.webhook_url``.
WORKLOG_CONFIG_RELATIVE = Path(".worklog") / "config.yaml"

#: Prefix of the report header bullet this module owns. The bullet is replaced
#: in place, never duplicated, so a re-rendered or re-delivered report carries
#: exactly one delivery line.
NOTE_PREFIX = "- Discord delivery:"

#: Discord rejects a message body longer than this (bytes are not the limit;
#: characters are).
MAX_CONTENT_CHARS = 2000

#: Seconds before a stalled webhook POST is abandoned.
DEFAULT_TIMEOUT_SECONDS = 30.0

#: Where the unattended daily run logs its output; named in failure messages so
#: the operator knows where the traceback is.
DEFAULT_LOG_HINT = "~/proxy-usage-reports/cron.log"

#: Discord sits behind Cloudflare, which rejects the default
#: ``Python-urllib/x.y`` agent with ``HTTP 403 error code: 1010`` (browser
#: signature ban) — the failure looks like a dead webhook but is only a missing
#: header. Discord's own docs recommend a ``DiscordBot (<url>, <version>)``
#: agent, so every request sends one.
USER_AGENT = "DiscordBot (https://github.com/rgardler/llm-proxy, 1.0)"

#: An injected HTTP poster: ``poster(url, body, headers, timeout) -> None``,
#: raising on any non-2xx response or transport error.
Poster = Callable[[str, bytes, dict, float], None]


class DiscordDeliveryError(RuntimeError):
    """A delivery attempt failed (transport error or a non-2xx response)."""


@dataclass
class WebhookSource:
    """Where the webhook credential came from (never the credential itself)."""

    url: str | None
    config_path: Path | None
    searched: str

    @property
    def configured(self) -> bool:
        return bool(self.url)


@dataclass
class DeliveryResult:
    """Outcome of one delivery attempt, safe to serialise into ``--json``."""

    configured: bool = False
    sent: bool = False
    note: str = ""
    error: str | None = None
    report_path: str | None = None
    attachment_name: str | None = None
    webhook_source: str | None = None
    #: How many of the delivery sequence's logical parts were sent: the
    #: summary, each unmet-metric detail section, the by-hour table and the
    #: attachment. ``0`` when nothing was sent.
    parts: int = 0

    def to_json(self) -> dict:
        return {
            "configured": self.configured,
            "sent": self.sent,
            "note": self.note,
            "error": self.error,
            "report_path": self.report_path,
            "attachment_name": self.attachment_name,
            "webhook_source": self.webhook_source,
            "parts": self.parts,
        }


# ---------------------------------------------------------------------------
# Webhook discovery
# ---------------------------------------------------------------------------


def find_worklog_config(
    explicit: str | Path | None = None, start: str | Path | None = None
) -> Path | None:
    """Locate ``.worklog/config.yaml``.

    ``explicit`` (``--discord-config``) wins outright, existing or not. Without
    it the search walks upward from ``start`` (the working directory by
    default), then falls back to the repository root derived from this file so
    a run from an unrelated directory still finds the project config.
    """
    if explicit:
        return Path(explicit).expanduser()
    candidates: list[Path] = []
    base = Path(start or os.getcwd()).resolve()
    for directory in (base, *base.parents):
        candidates.append(directory / WORKLOG_CONFIG_RELATIVE)
    # <repo>/.pi/skills/proxy-usage-analysis/scripts/discord_notify.py
    repo_root = Path(__file__).resolve().parents[4]
    candidates.append(repo_root / WORKLOG_CONFIG_RELATIVE)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _webhook_from_config(config_path: Path) -> str | None:
    mapping = config_loader.load_yaml_mapping(config_path)
    discord = mapping.get("discord") if isinstance(mapping, dict) else None
    url = discord.get("webhook_url") if isinstance(discord, dict) else None
    if not isinstance(url, str):
        return None
    return url.strip() or None


def resolve_webhook(
    webhook_url: str | None = None,
    config_path: str | Path | None = None,
    start: str | Path | None = None,
) -> WebhookSource:
    """Resolve the webhook URL and record where it came from.

    ``--discord-webhook-url`` wins, then ``discord.webhook_url`` in the worklog
    config. ``searched`` describes the search for the *report* note, so it must
    stay free of the credential.
    """
    if webhook_url and webhook_url.strip():
        return WebhookSource(
            url=webhook_url.strip(),
            config_path=None,
            searched="--discord-webhook-url",
        )
    config = find_worklog_config(explicit=config_path, start=start)
    if config is None:
        base = Path(start or os.getcwd()).resolve()
        return WebhookSource(
            url=None,
            config_path=None,
            searched=(
                f"no `{WORKLOG_CONFIG_RELATIVE.as_posix()}` found from "
                f"{base} upward"
            ),
        )
    return WebhookSource(
        url=_webhook_from_config(config),
        config_path=config,
        searched=f"`{config}`",
    )


# ---------------------------------------------------------------------------
# Message construction
# ---------------------------------------------------------------------------


def _truncate(content: str, limit: int = MAX_CONTENT_CHARS) -> str:
    """Trim *content* below Discord's limit, marking the cut."""
    if len(content) <= limit:
        return content
    marker = "… (truncated)"
    return content[: limit - len(marker)].rstrip() + marker


# ---------------------------------------------------------------------------
# Report parts (LP-0MXBW7HZ1003WXD6)
# ---------------------------------------------------------------------------

#: Report headings the delivery sequence extracts verbatim.
SUMMARY_HEADING = "## Performance metrics summary"
BY_HOUR_HEADING = "## Summary by hour"

#: The attachment is the final logical part of the delivery sequence.
ATTACHMENT_KIND = "attachment"


@dataclass(frozen=True)
class DeliveryPart:
    """One logical message part extracted from the rendered report."""

    kind: str  # "summary" | "detail" | "by_hour"
    title: str
    content: str  # ready-to-post body, starting with the bold title


def _section_bounds(report_text: str, heading: str) -> tuple[int, int] | None:
    """Line range of *heading*'s section up to the next ``## `` heading."""
    lines = report_text.splitlines()
    target = heading.strip()
    for index, line in enumerate(lines):
        if line.strip() == target:
            end = len(lines)
            for later in range(index + 1, len(lines)):
                if lines[later].startswith("## "):
                    end = later
                    break
            return index, end
    return None


def extract_section(report_text: str, heading: str) -> str | None:
    """Body of *heading*'s section (heading line excluded), or ``None``.

    ``None`` means the report has no such heading — a drifted or
    input-dependent section is skipped rather than posted as an empty message.
    """
    bounds = _section_bounds(report_text, heading)
    if bounds is None:
        return None
    start, end = bounds
    lines = report_text.splitlines()[start + 1 : end]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return None
    return "\n".join(lines)


def _render_part(title: str, body: str) -> str:
    """Give a part a bold title so split messages stay attributable."""
    return f"**{title}**\n\n{body}" if body else f"**{title}**"


def _unmet_anchors(performance_metrics: Mapping | None) -> set[str]:
    """Data-section anchors named by the window's ``Unmet`` metrics.

    The metric→section mapping comes from the committed registry
    (``metrics/performance_metrics.yaml``) via ``performance_metrics``; no
    second mapping lives here.
    """
    if not isinstance(performance_metrics, Mapping):
        return set()
    defaults = metric_registry.load_defaults()
    anchors: set[str] = set()
    for metric_id, entry in performance_metrics.items():
        if not isinstance(entry, Mapping):
            continue
        if entry.get("verdict") != metric_registry.UNMET:
            continue
        try:
            copy = metric_registry.detail_copy(metric_id, defaults)
        except ValueError:
            continue  # an unregistered metric id contributes no section
        anchor = copy.get("data_section_anchor")
        if anchor:
            anchors.add(anchor.strip())
    return anchors


def build_parts(
    report_text: str,
    performance_metrics: Mapping | None = None,
) -> list[DeliveryPart]:
    """Extract the ordered report parts from rendered ``report.md``.

    The sequence is: (1) the performance-metrics summary table, (2) one part
    per ``Unmet`` metric's data section in report order, deduplicated by
    anchor, and (3) the summary-by-hour table. The attachment is added by
    :func:`deliver` on the final message. Content is extracted from the
    rendered report, never re-computed, so the channel cannot disagree with
    the artefact on disk.
    """
    parts: list[DeliveryPart] = []
    summary_body = extract_section(report_text, SUMMARY_HEADING)
    if summary_body is not None:
        title = SUMMARY_HEADING.removeprefix("## ").strip()
        parts.append(
            DeliveryPart("summary", title, _render_part(title, summary_body))
        )

    anchors = _unmet_anchors(performance_metrics)
    if anchors:
        heading_positions: dict[str, int] = {}
        for index, line in enumerate(report_text.splitlines()):
            if line.startswith("## "):
                heading_positions.setdefault(line.strip(), index)
        ordered = sorted(
            (heading_positions[anchor], anchor)
            for anchor in anchors
            if anchor in heading_positions
        )
        for _, anchor in ordered:
            body = extract_section(report_text, anchor)
            if body is None:
                continue
            title = anchor.removeprefix("## ").strip()
            parts.append(DeliveryPart("detail", title, _render_part(title, body)))

    by_hour_body = extract_section(report_text, BY_HOUR_HEADING)
    if by_hour_body is not None:
        title = BY_HOUR_HEADING.removeprefix("## ").strip()
        parts.append(
            DeliveryPart("by_hour", title, _render_part(title, by_hour_body))
        )
    return parts


def _table_headers(lines: list[str]) -> dict[int, tuple[str, str]]:
    """Map each data-row index of a Markdown table to its header pair.

    The pair is ``(header_row, separator_row)`` so a continuation message can
    repeat it, keeping an orphaned body row readable after Discord reflows.
    """
    headers: dict[int, tuple[str, str]] = {}
    block_start: int | None = None
    for index, line in enumerate(lines):
        if not line.lstrip().startswith("|"):
            block_start = None
            continue
        if block_start is None:
            block_start = index
            continue
        if index <= block_start + 1:
            continue  # the header row and its separator
        separator = lines[block_start + 1] if block_start + 1 < len(lines) else ""
        headers[index] = (lines[block_start], separator)
    return headers


def chunk_content(text: str, limit: int = MAX_CONTENT_CHARS) -> list[str]:
    """Split *text* into message bodies no longer than *limit* characters.

    Splits happen at line boundaries (never mid-line, never mid-table-row) and
    in order with nothing dropped. A table that continues into a new message
    repeats its header pair so the rows are still interpretable.
    """
    if len(text) <= limit:
        return [text]
    lines = text.split("\n")
    headers = _table_headers(lines)
    chunks: list[str] = []
    current: list[str] = []

    def flush() -> None:
        nonlocal current
        if current:
            chunks.append("\n".join(current))
            current = []

    for index, line in enumerate(lines):
        if len(line) > limit:
            # No line boundary exists inside an over-long line; hard-split as
            # a last resort so no message can exceed the platform limit.
            flush()
            for start in range(0, len(line), limit):
                chunks.append(line[start : start + limit])
            continue
        if len("\n".join(current + [line])) <= limit:
            current.append(line)
            continue
        flush()
        prefix: list[str] = []
        header = headers.get(index)
        if header is not None:
            header_lines = [part for part in header if part]
            if len("\n".join(header_lines + [line])) <= limit:
                prefix = header_lines
        current = prefix + [line]
    flush()
    return chunks or [text]


def _plural(count: int, word: str) -> str:
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def _fmt_window(window_start: datetime | None, window_end: datetime | None) -> str:
    if window_start is None or window_end is None:
        return "window unknown"
    hours = (window_end - window_start).total_seconds() / 3600.0
    return (
        f"{window_start.strftime('%Y-%m-%d %H:%M')} → "
        f"{window_end.strftime('%Y-%m-%d %H:%M')} ({hours:.1f}h)"
    )


def build_message(
    data: dict,
    recommendations: list | None = None,
    *,
    window_start: datetime | None = None,
    window_end: datetime | None = None,
    attachment_name: str | None = None,
    top_n: int = 3,
) -> str:
    """Compose the Discord message body for a successful run.

    *data* is the ``--json`` summary, *recommendations* the generated
    ``Recommendation`` objects. The body stays short: the full report travels
    as the attachment, so the message only has to make the channel readable.
    """
    lines: list[str] = [f"**Proxy usage report — {_fmt_window(window_start, window_end)}**"]
    fallback = data.get("fallback_rate")
    busy = (data.get("local_busy") or {}).get("busy_pct")
    decode = (data.get("decode_speed") or {}).get("median_tok_s")
    parts = [
        f"Sessions **{data.get('sessions', 0)}**",
        f"requests **{data.get('total_requests', 0)}** "
        f"(local {data.get('local_requests', 0)} / remote {data.get('remote_requests', 0)})",
    ]
    lines.append(" · ".join(parts))
    figures = []
    if isinstance(fallback, (int, float)):
        figures.append(f"fallback **{fallback * 100:.1f}%**")
    if isinstance(busy, (int, float)):
        figures.append(f"local busy **{busy:.1f}%**")
    if isinstance(decode, (int, float)):
        figures.append(f"decode median **{decode:.1f} tok/s**")
    figures.append(f"**{data.get('errors', 0)}** error events")
    lines.append(" · ".join(figures))

    ranked = sorted(
        recommendations or [],
        key=lambda r: _severity_rank(getattr(r, "severity", "info")),
    )[:top_n]
    if ranked:
        lines.append("")
        lines.append("**Top findings**")
        for rec in ranked:
            severity = str(getattr(rec, "severity", "info")).upper()
            title = str(getattr(rec, "title", "")).strip()
            lines.append(f"• [{severity}] {title}")
    lines.append("")
    lines.append(
        f"Full report attached (`{attachment_name}`)."
        if attachment_name
        else "Full report attached."
    )
    return _truncate("\n".join(lines))


_SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}


def _severity_rank(severity: str) -> int:
    return _SEVERITY_ORDER.get(str(severity).lower(), len(_SEVERITY_ORDER))


def build_failure_message(
    detail: str,
    *,
    window_start: datetime | None = None,
    window_end: datetime | None = None,
    log_hint: str | None = DEFAULT_LOG_HINT,
) -> str:
    """Compose the Discord message body for a failed run."""
    lines = [
        f"⚠️ **proxy-usage-analysis failed** on `{socket.gethostname()}` "
        f"at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Window: {_fmt_window(window_start, window_end)}",
        f"Error: `{detail}`",
    ]
    if log_hint:
        lines.append(f"Log: `{log_hint}`")
    return _truncate("\n".join(lines))


def attachment_name_for(window_start: datetime | None, report_path: Path) -> str:
    """Dated attachment name so archived copies stay distinguishable."""
    if window_start is None:
        return report_path.name
    return f"proxy-usage-report-{window_start.strftime('%Y-%m-%d')}.md"


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------


def _multipart_body(payload: dict, files: list[tuple[str, bytes]]) -> tuple[bytes, dict]:
    """Encode a Discord webhook POST as ``multipart/form-data``.

    Discord expects the JSON payload in a ``payload_json`` part and each
    attachment in a ``files[N]`` part; the boundary is random per request. The
    ``User-Agent`` is part of the contract, not a nicety: Cloudflare answers the
    default Python agent with ``HTTP 403 error code: 1010``.
    """
    boundary = f"----proxyusage{uuid.uuid4().hex}"
    chunks: list[bytes] = [
        (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="payload_json"\r\n'
            "Content-Type: application/json\r\n\r\n"
        ).encode()
        + json.dumps(payload).encode("utf-8")
    ]
    for index, (filename, data) in enumerate(files):
        chunks.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="files[{index}]"; '
                f'filename="{filename}"\r\n'
                "Content-Type: text/markdown; charset=utf-8\r\n\r\n"
            ).encode()
            + data
        )
    chunks.append(f"--{boundary}--\r\n".encode())
    body = b"\r\n".join(chunks)
    return body, {
        "Content-Type": f"multipart/form-data; boundary={boundary}",
        "User-Agent": USER_AGENT,
    }


def _post_multipart(url: str, body: bytes, headers: dict, timeout: float) -> None:
    """POST a prepared multipart body to the webhook (the default poster).

    The URL is deliberately absent from every error message: it carries the
    webhook token.
    """
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            response.read()
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read()[:200].decode("utf-8", "replace").strip()
        except Exception:  # pragma: no cover - best-effort body read
            detail = ""
        suffix = f": {detail}" if detail else ""
        raise DiscordDeliveryError(f"HTTP {exc.code} from the Discord webhook{suffix}") from exc
    except urllib.error.URLError as exc:
        raise DiscordDeliveryError(
            f"cannot reach the Discord webhook: {exc.reason}"
        ) from exc
    except OSError as exc:  # socket timeouts and connection resets
        raise DiscordDeliveryError(f"cannot reach the Discord webhook: {exc}") from exc


def send_report(
    webhook_url: str,
    report_path: str | Path,
    content: str,
    *,
    attachment_name: str | None = None,
    poster: Poster | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> str:
    """POST *report_path* to the webhook as an attachment; return its name."""
    path = Path(report_path)
    name = attachment_name or path.name
    body, headers = _multipart_body(
        {"content": _truncate(content)}, [(name, path.read_bytes())]
    )
    (poster or _post_multipart)(webhook_url, body, headers, timeout)
    return name


def send_message(
    webhook_url: str,
    content: str,
    *,
    poster: Poster | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> None:
    """POST a plain (attachment-free) message — used for failure notices."""
    body, headers = _multipart_body({"content": _truncate(content)}, [])
    (poster or _post_multipart)(webhook_url, body, headers, timeout)


# ---------------------------------------------------------------------------
# The report's own delivery bullet
# ---------------------------------------------------------------------------


def set_delivery_note(report_path: str | Path, text: str) -> bool:
    """Write the ``- Discord delivery:`` bullet into the report header.

    Idempotent: an existing bullet is replaced in place, so re-delivering or
    re-rendering never accumulates lines. Returns ``True`` when the report was
    updated, ``False`` when it could not be read (delivery must not fail
    because the report is unreadable — that failure is reported separately).
    """
    path = Path(report_path)
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return False
    note = f"{NOTE_PREFIX} {text}"
    for index, line in enumerate(lines):
        if line.startswith(NOTE_PREFIX):
            lines[index] = note
            break
    else:
        anchors = ("- Lines parsed:", "- Generated:")
        for anchor in anchors:
            position = next(
                (i for i, line in enumerate(lines) if line.startswith(anchor)), None
            )
            if position is not None:
                lines.insert(position + 1, note)
                break
        else:  # pragma: no cover - a report without a header is not a report
            lines.append(note)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return True


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def deliver(
    report_path: str | Path,
    content: str = "",
    *,
    window_start: datetime | None = None,
    enabled: bool = True,
    webhook_url: str | None = None,
    config_path: str | Path | None = None,
    poster: Poster | None = None,
    start: str | Path | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    performance_metrics: Mapping | None = None,
) -> DeliveryResult:
    """Send the report as an ordered sequence of parts and record the outcome.

    Parts are extracted from the rendered report by :func:`build_parts` and
    posted sequentially; the complete ``report.md`` is attached to the final
    message. Every logical part (summary, each unmet-metric detail section,
    the by-hour table and the attachment) is counted so a partial delivery is
    reported honestly. Never raises: a failed send is reported through
    :class:`DeliveryResult` and the report bullet, so the analysis result is
    never lost to a delivery problem.
    """
    path = Path(report_path)
    if not enabled:
        result = DeliveryResult(
            configured=False,
            sent=False,
            note="disabled (--no-discord)",
            report_path=str(path),
            parts=0,
        )
        set_delivery_note(path, result.note)
        return result

    source = resolve_webhook(webhook_url, config_path, start=start)
    if not source.configured:
        result = DeliveryResult(
            configured=False,
            sent=False,
            note=(
                f"not configured — no `discord.webhook_url` in {source.searched}; "
                "report not sent to Discord"
            ),
            report_path=str(path),
            webhook_source=source.searched,
            parts=0,
        )
        set_delivery_note(path, result.note)
        return result

    name = attachment_name_for(window_start, path)
    try:
        report_text = path.read_text(encoding="utf-8", errors="replace")
        report_bytes = path.read_bytes()
        parts = build_parts(report_text, performance_metrics)
        if not parts:
            # A report without the expected sections still delivers its body.
            fallback = (content or "").strip() or f"Full report attached (`{name}`)."
            parts = [DeliveryPart(kind="message", title="", content=fallback)]

        # Flatten the parts into messages, tagging the last chunk of each part
        # and the final message that carries the attachment.
        messages: list[tuple[str, bool, bool]] = []  # (text, completes_part, is_final)
        for part in parts:
            chunks = chunk_content(part.content)
            for chunk_index, chunk in enumerate(chunks):
                messages.append((chunk, chunk_index == len(chunks) - 1, False))
        if messages:
            text, completes, _ = messages[-1]
            messages[-1] = (text, completes, True)

        total_parts = len(parts) + 1  # the attachment is the final part
        completed_parts = 0
        messages_sent = 0
        for text, completes_part, is_final in messages:
            files = [(name, report_bytes)] if is_final else []
            body, headers = _multipart_body({"content": text}, files)
            try:
                (poster or _post_multipart)(source.url or "", body, headers, timeout)
            except Exception as exc:  # fail-soft: earlier parts stay posted
                detail = str(exc) or type(exc).__name__
                if messages_sent:
                    note = (
                        f"report sent as {_plural(messages_sent, 'message')} "
                        f"({completed_parts} of {total_parts} parts) — {detail}"
                    )
                else:
                    note = f"failed — {detail} (0 of {total_parts} parts sent)"
                result = DeliveryResult(
                    configured=True,
                    sent=False,
                    note=note,
                    error=detail,
                    report_path=str(path),
                    attachment_name=name,
                    webhook_source=source.searched,
                    parts=completed_parts,
                )
                set_delivery_note(path, result.note)
                return result
            messages_sent += 1
            if completes_part:
                completed_parts += 1
    except Exception as exc:  # fail-soft: the report is already written
        detail = str(exc) or type(exc).__name__
        result = DeliveryResult(
            configured=True,
            sent=False,
            note=f"failed — {detail} (0 parts sent)",
            error=detail,
            report_path=str(path),
            attachment_name=name,
            webhook_source=source.searched,
            parts=0,
        )
        set_delivery_note(path, result.note)
        return result

    parts_sent = completed_parts + 1  # the attachment rides the final message
    result = DeliveryResult(
        configured=True,
        sent=True,
        note=(
            f"report sent as {_plural(messages_sent, 'message')} "
            f"({parts_sent} of {total_parts} parts) + attachment (`{name}`) at "
            f"{datetime.now().strftime('%H:%M:%S')}"
        ),
        report_path=str(path),
        attachment_name=name,
        webhook_source=source.searched,
        parts=parts_sent,
    )
    set_delivery_note(path, result.note)
    return result


def notify_failure(
    detail: str,
    *,
    window_start: datetime | None = None,
    window_end: datetime | None = None,
    log_hint: str | None = DEFAULT_LOG_HINT,
    enabled: bool = True,
    webhook_url: str | None = None,
    config_path: str | Path | None = None,
    poster: Poster | None = None,
    start: str | Path | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> DeliveryResult:
    """Announce a failed run on the webhook.

    Fail-soft by construction: this runs on the error path, so it must never
    raise, never mask the original failure and never change the exit code.
    """
    if not enabled:
        return DeliveryResult(
            configured=False, sent=False, note="disabled (--no-discord)"
        )
    source = resolve_webhook(webhook_url, config_path, start=start)
    if not source.configured:
        return DeliveryResult(
            configured=False,
            sent=False,
            note=f"not configured — no `discord.webhook_url` in {source.searched}",
            webhook_source=source.searched,
        )
    message = build_failure_message(
        detail, window_start=window_start, window_end=window_end, log_hint=log_hint
    )
    try:
        send_message(source.url or "", message, poster=poster, timeout=timeout)
    except Exception as exc:
        failure = str(exc) or type(exc).__name__
        return DeliveryResult(
            configured=True,
            sent=False,
            note=f"failed — {failure}",
            error=failure,
            webhook_source=source.searched,
        )
    return DeliveryResult(
        configured=True,
        sent=True,
        note="failure notice sent",
        webhook_source=source.searched,
    )
