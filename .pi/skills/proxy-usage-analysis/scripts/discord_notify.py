"""Deliver the proxy usage report to the LLM-projects Discord webhook.

The nightly report is written to disk by :mod:`reporting`; this module is the
delivery layer that pushes it to the operator instead of leaving it parked in
``~/proxy-usage-reports/`` (LP-0MW2BD6G8001E960):

- **Report delivery.** A successful run posts a concise **summary digest**
  drawn from the rendered report's ``## Performance metrics summary``
  scorecard table (LP-0MXBW7HZ1003WXD6): the Met/Unmet tally, one bullet per
  ``Unmet`` metric giving its actual value against target and tolerance, and
  the worst hour from the ``## Summary by hour`` table — followed by the
  complete ``report.md`` as a multipart file attachment on the final message.
  The full data sections and raw tables are never posted inline (manual review
  rejected the earlier full-section sequence as too large on a phone); they
  travel in the attachment. Every message body stays within Discord's
  :data:`MAX_CONTENT_CHARS` limit: an oversized digest is split at line
  boundaries in order with no content dropped or duplicated.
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
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import config_loader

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
    #: How many of the delivery's two logical parts were sent: the summary
    #: digest and the attachment. ``2`` on a complete delivery, ``1`` if only
    #: the digest posted, ``0`` when nothing was sent.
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
# Summary digest (LP-0MXBW7HZ1003WXD6)
# ---------------------------------------------------------------------------

#: Report sections the delivery digest reads. The scorecard table at the start
#: of the report is the source of the digest; the by-hour table supplies a
#: single "worst hour" line. Everything else stays in the attachment.
SUMMARY_HEADING = "## Performance metrics summary"
BY_HOUR_HEADING = "## Summary by hour"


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


def _split_row(line: str) -> list[str]:
    """Split a Markdown table row into stripped cells."""
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _parse_table(section_text: str) -> tuple[list[str], list[dict[str, str]]] | None:
    """Parse the first Markdown table in *section_text* into header and rows."""
    lines = [
        line for line in section_text.splitlines() if line.strip().startswith("|")
    ]
    if len(lines) < 3:
        return None
    header = _split_row(lines[0])
    if not header:
        return None
    rows: list[dict[str, str]] = []
    for raw in lines[2:]:
        cells = _split_row(raw)
        if len(cells) != len(header):
            continue
        rows.append(dict(zip(header, cells)))
    return header, rows


def _report_header_value(report_text: str, prefix: str) -> str | None:
    """Value of a header bullet (before the first ``## `` section), if present."""
    for line in report_text.splitlines():
        if line.startswith("## "):
            break
        if line.startswith(prefix):
            return line[len(prefix) :].strip()
    return None


def _scorecard_rows(report_text: str) -> list[dict[str, str]]:
    """Rows of the ``## Performance metrics summary`` table, in report order."""
    section = extract_section(report_text, SUMMARY_HEADING)
    if section is None:
        return []
    parsed = _parse_table(section)
    if parsed is None:
        return []
    _, rows = parsed
    return [
        row
        for row in rows
        if row.get("Metric") and row.get("Result")
    ]


def _count(value: str) -> int | None:
    try:
        return int(float(value.replace(",", "").strip()))
    except (AttributeError, ValueError):
        return None


def _worst_hour_line(report_text: str) -> str | None:
    """One-line summary of the hour with the most fallbacks, if the table exists."""
    section = extract_section(report_text, BY_HOUR_HEADING)
    if section is None:
        return None
    parsed = _parse_table(section)
    if parsed is None:
        return None
    header, rows = parsed
    if "Hour" not in header or "Fallbacks" not in header:
        return None
    best: tuple[int, dict[str, str]] | None = None
    for row in rows:
        hour = row.get("Hour", "").strip()
        if not hour or hour.lower() == "totals":
            continue
        fallbacks = _count(row.get("Fallbacks", ""))
        if fallbacks is None:
            continue
        if best is None or fallbacks > best[0]:
            best = (fallbacks, row)
    if best is None:
        return None
    fallbacks, row = best
    line = f"Worst hour: {row['Hour']} — {fallbacks} fallbacks"
    started = row.get("Requests started", "").strip()
    if started:
        line += f" of {started} requests"
    gpu = row.get("GPU computing (attributable)", "").strip()
    if gpu:
        line += f" (GPU computing {gpu})"
    return line


def build_summary(
    report_text: str,
    *,
    window_start: datetime | None = None,
    window_end: datetime | None = None,
) -> str:
    """Compose the concise delivery digest from the rendered ``report.md``.

    The digest draws its information from the scorecard table at the start of
    the report (tally, then one bullet per ``Unmet`` metric with actual vs
    target and tolerance) plus a single worst-hour line from the by-hour
    table — never the whole data sections, so the channel stays readable on a
    phone while the attachment carries the full analysis.
    """
    window = (
        _report_header_value(report_text, "- Window:")
        or _fmt_window(window_start, window_end)
    )
    lines: list[str] = [f"**Proxy usage report — {window}**"]
    sessions = _report_header_value(report_text, "- Sessions in window:")
    if sessions:
        lines.append("Sessions in window: " + sessions.replace(" | ", " · "))

    rows = _scorecard_rows(report_text)
    if rows:
        verdicts = [(row.get("Result") or "").strip() for row in rows]
        met = sum(1 for verdict in verdicts if verdict == "Met")
        unmet = sum(1 for verdict in verdicts if verdict == "Unmet")
        other = len(verdicts) - met - unmet
        tally = f"**Scorecard: {met} Met · {unmet} Unmet"
        if other:
            tally += f" · {other} insufficient history"
        tally += "**"
        lines.append("")
        lines.append(tally)
        unmet_rows = [
            row for row in rows if (row.get("Result") or "").strip() == "Unmet"
        ]
        if unmet_rows:
            for row in unmet_rows:
                bullet = (
                    f"• {row.get('Metric', '').strip()} — "
                    f"{row.get('Actual', '').strip()} vs target "
                    f"{row.get('Target', '').strip()}"
                )
                tolerance = row.get("Tolerance", "").strip()
                if tolerance:
                    bullet += f" ({tolerance})"
                lines.append(bullet)
        else:
            lines.append("No unmet metrics this window.")

    worst_hour = _worst_hour_line(report_text)
    if worst_hour:
        lines.append("")
        lines.append(worst_hour)
    return "\n".join(lines)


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
    *,
    window_start: datetime | None = None,
    enabled: bool = True,
    webhook_url: str | None = None,
    config_path: str | Path | None = None,
    poster: Poster | None = None,
    start: str | Path | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> DeliveryResult:
    """Send the summary digest, then the full report as an attachment.

    The digest is composed from the rendered report by :func:`build_summary`
    and posted first; the complete ``report.md`` rides on the final message.
    The two logical parts (digest, attachment) are counted so a partial
    delivery is reported honestly. Never raises: a failed send is reported
    through :class:`DeliveryResult` and the report bullet, so the analysis
    result is never lost to a delivery problem.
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
        digest = build_summary(
            report_text, window_start=window_start, window_end=None
        )
        attachment_text = f"Full report attached (`{name}`)."

        # Flatten into messages: the digest's chunks, then the attachment
        # message. ``completes_part`` marks the last chunk of the digest; the
        # attachment part is counted on success below.
        digest_chunks = chunk_content(digest)
        messages: list[tuple[str, bool, bool]] = [
            (chunk, index == len(digest_chunks) - 1, False)
            for index, chunk in enumerate(digest_chunks)
        ]
        messages.append((attachment_text, False, True))

        total_parts = 2  # the digest and the attachment
        completed_parts = 0
        messages_sent = 0
        for text, completes_part, is_final in messages:
            files = [(name, report_bytes)] if is_final else []
            body, headers = _multipart_body({"content": text}, files)
            try:
                (poster or _post_multipart)(source.url or "", body, headers, timeout)
            except Exception as exc:  # fail-soft: earlier messages stay posted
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
            note=f"failed — {detail} (0 of 2 parts sent)",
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
