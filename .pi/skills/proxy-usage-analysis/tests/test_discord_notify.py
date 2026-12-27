"""Delivery contract for the Discord webhook (LP-0MW2BD6G8001E960,
LP-0MXBW7HZ1003WXD6).

The nightly report is only useful if it reaches the operator, so these tests
pin the delivery behaviours the work items ask for:

- a successful run posts the report as a **sequence of parts** — the scorecard
  summary table, one detail part per unmet metric's report data section (in
  report order, deduplicated by anchor), the by-hour table, and finally the
  full ``report.md`` as an attachment on the last message;
- no posted message body exceeds Discord's 2000-character limit, oversized
  parts split at line boundaries and table headers repeat on continuation;
- delivery is fail-soft and partially reported when a later part fails;
- a missing webhook is *noted in the report* rather than failing silently;
- a failed run announces itself on the same webhook;
- the webhook URL is a credential and never reaches the report, the
  ``--json`` summary or an error message.

No test performs network I/O: every send injects a fake ``poster``, and
``tests/conftest.py`` blocks the real one for the whole suite.
"""

from __future__ import annotations

import json
import socket
import sys
from datetime import datetime
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import analyze_proxy_usage  # noqa: E402
import discord_notify  # noqa: E402

WEBHOOK = "https://discord.com/api/webhooks/123456789/secret-token-value"
WINDOW_START = datetime(2026, 11, 3, 15, 0, 0)
WINDOW_END = datetime(2026, 11, 4, 15, 0, 0)


def _report(tmp_path: Path, name: str = "report.md") -> Path:
    path = tmp_path / name
    path.write_text(
        "# Proxy Usage Analysis Report\n"
        "\n"
        "- Generated: 2026-11-04 15:35:01\n"
        "- Window: 2026-11-03 15:00:00 → 2026-11-04 15:00:00 (24.0h)\n"
        "- Lines parsed: 100 | lines skipped: 0\n"
        "\n"
        "## Performance metrics summary\n"
        "\n"
        "body\n",
        encoding="utf-8",
    )
    return path


def _rich_report(
    tmp_path: Path,
    *,
    by_hour_rows: list[str] | None = None,
    name: str = "report.md",
) -> Path:
    """A report carrying every section the delivery sequence extracts."""
    if by_hour_rows is None:
        by_hour_rows = [
            "| 2026-11-03 15:00-16:00 | serving | 12.5 % | 4 |",
            "| 2026-11-03 16:00-17:00 | idle | 0.0 % | 0 |",
        ]
    rows = "\n".join(by_hour_rows)
    path = tmp_path / name
    path.write_text(
        "# Proxy Usage Analysis Report\n"
        "\n"
        "- Generated: 2026-11-04 15:35:01\n"
        "- Window: 2026-11-03 15:00:00 → 2026-11-04 15:00:00 (24.0h)\n"
        "- Lines parsed: 100 | lines skipped: 0\n"
        "\n"
        "## Performance metrics summary\n"
        "\n"
        "**Baseline** is the best recorded value; **Result** is the verdict.\n"
        "\n"
        "| Metric | Baseline | Target | Tolerance | Actual | Result |\n"
        "|---|---|---|---|---|---|\n"
        "| Fallback rate | 10.0 % | 12.0 % | ±10 % | 20.0 % | Unmet |\n"
        "| Decode speed | 30.0 tok/s | 32.0 tok/s | ±10 % | 32.0 tok/s | Met |\n"
        "| Time to first token | 1.0 s | 1.0 s | ±10 % | n/a | Insufficient history |\n"
        "| Contention denials per hour | 5.0 | 5.0 | ±10 % | 9.0 | Unmet |\n"
        "| Prefill ETA accuracy | 10 % | 10 % | ±10 % | 20 % | Unmet |\n"
        "\n"
        "## Performance metric details\n"
        "\n"
        "### fallback_rate — Fallback rate\n"
        "\n"
        "**Importance:** detail prose that must not be posted as a part.\n"
        "\n"
        "## Summary by hour\n"
        "\n"
        "| Hour | State | GPU computing (attributable) | Requests started |\n"
        "|---|---|---|---|\n"
        f"{rows}\n"
        "\n"
        "The state vocabulary is defined after the table.\n"
        "\n"
        "## Fallback reasons\n"
        "\n"
        "| Reason | Count |\n"
        "|---|---|\n"
        "| context_overflow | 7 |\n"
        "\n"
        "## Decode speed\n"
        "\n"
        "| Group | Median |\n"
        "|---|---|\n"
        "| all | 32.0 |\n"
        "\n"
        "## Time to first token\n"
        "\n"
        "| Metric | Value |\n"
        "|---|---|\n"
        "| p90 | 1.0 s |\n"
        "\n"
        "## Error analysis\n"
        "\n"
        "unique-error-analysis-marker\n"
        "\n"
        "## Local contention prediction vs reality\n"
        "\n"
        "| Bucket | Denials |\n"
        "|---|---|\n"
        "| busy | 9.0 |\n"
        "\n"
        "## Session summary\n"
        "\n"
        "| Sessions | 3 |\n",
        encoding="utf-8",
    )
    return path


def _metrics(**verdicts: str) -> dict[str, dict]:
    """A ``performance_metrics`` block keyed by metric id."""
    return {metric_id: {"verdict": verdict} for metric_id, verdict in verdicts.items()}


def _unmet_metrics() -> dict[str, dict]:
    return _metrics(
        fallback_rate="Unmet",
        decode_speed="Met",
        time_to_first_token="Insufficient history",
        contention_denials_per_hour="Unmet",
        prefill_eta_accuracy="Unmet",
    )


def _config(tmp_path: Path, webhook: str | None = WEBHOOK, name: str = "config.yaml") -> Path:
    path = tmp_path / name
    lines = ["projectName: LLM Proxy", "prefix: LP"]
    if webhook is not None:
        lines += ["discord:", f"  webhook_url: {webhook}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _payload_from_body(body: bytes) -> dict:
    """Extract the JSON ``payload_json`` part from a multipart body."""
    decoded = body.decode("utf-8", "replace")
    marker = 'name="payload_json"'
    start = decoded.index(marker)
    start = decoded.index("\r\n\r\n", start) + 4
    end = decoded.index("\r\n--", start)
    return json.loads(decoded[start:end])


class Recorder:
    """Fake poster capturing every (url, body, headers, timeout) tuple."""

    def __init__(self, error: Exception | None = None, fail_on: int | None = None) -> None:
        self.calls: list[tuple[str, bytes, dict, float]] = []
        self.posted: list[tuple[str, bytes, dict, float]] = []
        self.error = error
        self.fail_on = fail_on

    def __call__(self, url, body, headers, timeout):
        self.calls.append((url, body, headers, timeout))
        if self.fail_on is not None and len(self.calls) == self.fail_on:
            raise self.error or discord_notify.DiscordDeliveryError(
                "HTTP 500 from the Discord webhook"
            )
        if self.fail_on is None and self.error is not None:
            raise self.error
        self.posted.append((url, body, headers, timeout))

    @property
    def body(self) -> bytes:
        assert self.calls, "the poster was never called"
        return self.calls[-1][1]

    @property
    def headers(self) -> dict:
        return self.calls[-1][2]

    def payload(self) -> dict:
        """Extract the JSON ``payload_json`` part from the last body."""
        return _payload_from_body(self.body)

    def payloads(self) -> list[dict]:
        """Every successfully posted payload, in send order."""
        return [_payload_from_body(entry[1]) for entry in self.posted]

    def contents(self) -> list[str]:
        return [payload["content"] for payload in self.payloads()]


# ---------------------------------------------------------------------------
# Webhook discovery
# ---------------------------------------------------------------------------


class TestWebhookResolution:
    def test_reads_webhook_from_the_worklog_config(self, tmp_path):
        config = _config(tmp_path)

        source = discord_notify.resolve_webhook(config_path=config)

        assert source.configured is True
        assert source.url == WEBHOOK
        assert source.config_path == config
        assert str(config) in source.searched

    def test_explicit_flag_wins_over_the_config(self, tmp_path):
        config = _config(tmp_path, webhook="https://discord.com/api/webhooks/9/other")

        source = discord_notify.resolve_webhook(
            "https://discord.com/api/webhooks/1/override", config_path=config
        )

        assert source.url == "https://discord.com/api/webhooks/1/override"
        assert source.searched == "--discord-webhook-url"

    def test_config_without_a_discord_section_is_not_configured(self, tmp_path):
        config = _config(tmp_path, webhook=None)

        source = discord_notify.resolve_webhook(config_path=config)

        assert source.configured is False
        assert source.url is None

    def test_missing_config_names_the_search_in_the_note(self, tmp_path, monkeypatch):
        monkeypatch.setattr(discord_notify, "find_worklog_config", lambda **_: None)

        source = discord_notify.resolve_webhook(start=tmp_path)

        assert source.configured is False
        assert "no `.worklog/config.yaml` found" in source.searched
        assert str(tmp_path) in source.searched

    def test_discovery_walks_up_from_the_working_directory(self, tmp_path):
        (tmp_path / ".worklog").mkdir()
        config = _config(tmp_path / ".worklog")
        nested = tmp_path / "a" / "b"
        nested.mkdir(parents=True)

        found = discord_notify.find_worklog_config(start=nested)

        assert found == config


# ---------------------------------------------------------------------------
# Multipart payload
# ---------------------------------------------------------------------------


class TestMultipartPayload:
    def test_report_is_sent_as_a_file_attachment(self, tmp_path):
        report = _report(tmp_path)
        recorder = Recorder()

        name = discord_notify.send_report(
            WEBHOOK, report, "hello", attachment_name="proxy-usage-report-2026-11-03.md",
            poster=recorder,
        )

        assert name == "proxy-usage-report-2026-11-03.md"
        headers = recorder.headers
        assert headers["Content-Type"].startswith("multipart/form-data; boundary=")
        body = recorder.body
        assert b'name="files[0]"; filename="proxy-usage-report-2026-11-03.md"' in body
        assert b"# Proxy Usage Analysis Report" in body  # the full report travels
        assert recorder.payload()["content"] == "hello"

    def test_every_request_carries_a_discord_user_agent(self, tmp_path):
        """Cloudflare rejects the default ``Python-urllib`` agent with HTTP 403
        error 1010, which reads like a dead webhook. The header is the fix."""
        recorder = Recorder()

        discord_notify.send_message(WEBHOOK, "hello", poster=recorder)

        assert recorder.headers["User-Agent"] == discord_notify.USER_AGENT
        assert not recorder.headers["User-Agent"].lower().startswith("python-urllib")

    def test_message_body_is_truncated_below_the_discord_limit(self):
        long_title = "x" * 5000

        content = discord_notify.build_message(
            {"sessions": 1, "total_requests": 1, "local_requests": 1, "remote_requests": 0},
            [],
            window_start=WINDOW_START,
            window_end=WINDOW_END,
        )
        trimmed = discord_notify._truncate(long_title)
        assert len(content) <= discord_notify.MAX_CONTENT_CHARS
        assert len(trimmed) == discord_notify.MAX_CONTENT_CHARS
        assert trimmed.endswith("… (truncated)")

    def test_message_lists_the_top_findings_by_severity(self):
        class Rec:
            def __init__(self, severity, title):
                self.severity = severity
                self.title = title

        recs = [
            Rec("info", "informational"),
            Rec("high", "high one"),
            Rec("medium", "medium one"),
            Rec("critical", "critical one"),
        ]

        content = discord_notify.build_message(
            {"sessions": 2, "total_requests": 3, "local_requests": 1, "remote_requests": 2},
            recs,
            window_start=WINDOW_START,
            window_end=WINDOW_END,
            attachment_name="report.md",
            top_n=3,
        )

        assert "[CRITICAL] critical one" in content
        assert "[HIGH] high one" in content
        assert "[MEDIUM] medium one" in content
        assert "informational" not in content
        assert "report.md" in content


# ---------------------------------------------------------------------------
# Part building and chunking (LP-0MXBW7HZ1003WXD6)
# ---------------------------------------------------------------------------


class TestPartBuilding:
    def test_parts_follow_the_report_delivery_sequence(self, tmp_path):
        report = _rich_report(tmp_path)

        parts = discord_notify.build_parts(
            report.read_text(encoding="utf-8"), _unmet_metrics()
        )

        assert [part.kind for part in parts] == [
            "summary",
            "detail",
            "detail",
            "by_hour",
        ]
        assert "Performance metrics summary" in parts[0].content
        assert "| Metric | Baseline | Target | Tolerance | Actual | Result |" in parts[0].content
        # Unmet metrics only, in report order, deduplicated by anchor.
        assert "Fallback reasons" in parts[1].content
        assert "context_overflow" in parts[1].content
        assert "Local contention prediction vs reality" in parts[2].content
        assert "| busy | 9.0 |" in parts[2].content
        assert "Summary by hour" in parts[3].content
        assert "2026-11-03 15:00-16:00" in parts[3].content

    def test_shared_anchor_and_met_metrics_are_not_duplicated_or_posted(self, tmp_path):
        report = _rich_report(tmp_path)

        parts = discord_notify.build_parts(
            report.read_text(encoding="utf-8"), _unmet_metrics()
        )

        detail_text = "\n".join(part.content for part in parts if part.kind == "detail")
        assert detail_text.count("Local contention prediction vs reality") == 1
        assert "Decode speed" not in detail_text
        assert "Time to first token" not in detail_text
        assert "Error analysis" not in detail_text
        assert "unique-error-analysis-marker" not in detail_text

    def test_no_unmet_metrics_yields_no_detail_part(self, tmp_path):
        report = _rich_report(tmp_path)

        parts = discord_notify.build_parts(
            report.read_text(encoding="utf-8"),
            _metrics(fallback_rate="Met", decode_speed="Insufficient history"),
        )

        assert [part.kind for part in parts] == ["summary", "by_hour"]
        assert all(part.content.strip() for part in parts)

    def test_anchorless_or_unknown_metrics_do_not_break_part_building(self, tmp_path):
        report = _rich_report(tmp_path)

        parts = discord_notify.build_parts(
            report.read_text(encoding="utf-8"),
            _metrics(unknown_metric="Unmet", decode_speed="Unmet"),
        )

        # decode_speed resolves; context_pressure's registered anchor is not
        # rendered in this synthetic report, so an absent section is skipped.
        assert [part.kind for part in parts] == ["summary", "detail", "by_hour"]
        assert "Decode speed" in parts[1].content


class TestChunking:
    def test_oversized_table_splits_at_line_boundaries_without_losing_or_duplicating_rows(self):
        rows = [
            f"| 2026-11-03 15:{i % 60:02d}-16:00 | serving | 12.5 % | "
            f"row-{i:03d}-{'x' * 30} |"
            for i in range(80)
        ]
        text = (
            "**Summary by hour**\n\n"
            "| Hour | State | GPU computing (attributable) | Requests started |\n"
            "|---|---|---|---|\n"
            + "\n".join(rows)
        )

        chunks = discord_notify.chunk_content(text)

        assert len(chunks) > 1
        assert all(len(chunk) <= discord_notify.MAX_CONTENT_CHARS for chunk in chunks)
        joined = "\n".join(chunks)
        # Every row traverses whole (never mid-line, never mid-row) and once.
        for index, row in enumerate(rows):
            marker = f"row-{index:03d}"
            assert joined.count(marker) == 1
            assert any(row in chunk for chunk in chunks), f"row {marker} was split"
        # A continued table repeats its header pair so the rows stay readable.
        header = "| Hour | State | GPU computing (attributable) | Requests started |"
        assert sum(1 for chunk in chunks if header in chunk) > 1
        assert sum(1 for chunk in chunks if "|---|---|---|---|" in chunk) > 1

    def test_a_part_under_the_limit_is_one_message(self):
        assert discord_notify.chunk_content("short body") == ["short body"]


# ---------------------------------------------------------------------------
# Delivery outcomes
# ---------------------------------------------------------------------------


class TestDeliver:
    def test_success_posts_the_sequence_and_attachment_on_the_final_message(self, tmp_path):
        report = _rich_report(tmp_path)
        recorder = Recorder()

        result = discord_notify.deliver(
            report,
            "**report**",
            window_start=WINDOW_START,
            config_path=_config(tmp_path),
            poster=recorder,
            performance_metrics=_unmet_metrics(),
        )

        assert result.configured is True
        assert result.sent is True
        assert result.attachment_name == "proxy-usage-report-2026-11-03.md"
        assert result.parts == 5  # summary + 2 detail parts + by_hour + attachment
        payloads = recorder.payloads()
        contents = recorder.contents()
        assert len(payloads) == 4
        assert "Performance metrics summary" in contents[0]
        assert "| Metric | Baseline | Target | Tolerance | Actual | Result |" in contents[0]
        assert "Fallback reasons" in contents[1]
        assert "Local contention prediction vs reality" in contents[2]
        assert "Summary by hour" in contents[3]
        # Non-unmet sections never get a part of their own.
        for content in contents[1:]:
            assert "Decode speed" not in content
            assert "Time to first token" not in content
            assert "unique-error-analysis-marker" not in content
        # The attachment rides only on the final message and carries the report.
        assert all(b'name="files[0]"' not in call[1] for call in recorder.calls[:-1])
        assert b'name="files[0]"; filename="proxy-usage-report-2026-11-03.md"' in recorder.calls[-1][1]
        assert b"# Proxy Usage Analysis Report" in recorder.calls[-1][1]
        text = report.read_text()
        assert "- Discord delivery: report sent as " in text
        assert "(5 of 5 parts) + attachment (`proxy-usage-report-2026-11-03.md`)" in text
        assert "proxy-usage-report-2026-11-03.md" in text

    def test_no_unmet_metrics_posts_summary_and_by_hour_plus_attachment(self, tmp_path):
        report = _rich_report(tmp_path)
        recorder = Recorder()

        result = discord_notify.deliver(
            report,
            "",
            config_path=_config(tmp_path),
            poster=recorder,
            performance_metrics=_metrics(decode_speed="Met"),
        )

        assert result.sent is True
        assert result.parts == 3  # summary + by_hour + attachment
        contents = recorder.contents()
        assert len(contents) == 2
        assert "Performance metrics summary" in contents[0]
        assert "Summary by hour" in contents[1]
        assert all(content.strip() for content in contents)
        assert "Fallback reasons" not in "\n".join(contents)
        assert b'name="files[0]"' in recorder.calls[-1][1]

    def test_no_message_exceeds_the_discord_limit_for_an_oversized_by_hour_table(self, tmp_path):
        rows = [
            f"| 2026-11-03 15:{i % 60:02d}-16:00 | serving | 12.5 % | "
            f"oversized-{i:03d}-{'y' * 30} |"
            for i in range(80)
        ]
        report = _rich_report(tmp_path, by_hour_rows=rows)
        recorder = Recorder()

        result = discord_notify.deliver(
            report,
            "",
            config_path=_config(tmp_path),
            poster=recorder,
            performance_metrics=_metrics(decode_speed="Met"),
        )

        assert result.sent is True
        contents = recorder.contents()
        assert all(len(content) <= discord_notify.MAX_CONTENT_CHARS for content in contents)
        by_hour_text = "\n".join(contents[1:])
        for index, row in enumerate(rows):
            marker = f"oversized-{index:03d}"
            assert by_hour_text.count(marker) == 1
            assert any(row in content for content in contents[1:])
        assert b'name="files[0]"' in recorder.calls[-1][1]

    def test_partial_failure_keeps_earlier_parts_and_reports_the_count(self, tmp_path):
        report = _rich_report(tmp_path)
        recorder = Recorder(
            error=discord_notify.DiscordDeliveryError("HTTP 500 from the Discord webhook"),
            fail_on=2,
        )

        result = discord_notify.deliver(
            report,
            "",
            config_path=_config(tmp_path),
            poster=recorder,
            performance_metrics=_unmet_metrics(),
        )

        assert result.configured is True
        assert result.sent is False
        assert "HTTP 500" in (result.error or "")
        assert result.parts == 1  # only the summary part completed before the failure
        assert len(recorder.posted) == 1
        assert "Performance metrics summary" in recorder.contents()[0]
        assert "(1 of 5 parts)" in result.note
        assert "- Discord delivery: " in report.read_text()
        assert "(1 of 5 parts)" in report.read_text()
        for key in (
            "configured",
            "sent",
            "note",
            "error",
            "report_path",
            "attachment_name",
            "webhook_source",
            "parts",
        ):
            assert key in result.to_json()

    def test_missing_webhook_is_noted_in_the_report_and_nothing_is_sent(self, tmp_path):
        report = _report(tmp_path)
        recorder = Recorder()

        result = discord_notify.deliver(
            report,
            "**report**",
            config_path=_config(tmp_path, webhook=None),
            poster=recorder,
        )

        assert result.configured is False
        assert result.sent is False
        assert result.parts == 0
        assert "not configured" in result.note
        assert recorder.calls == []
        text = report.read_text()
        assert "- Discord delivery: not configured" in text
        assert "config.yaml" in text  # names the config it searched

    def test_failed_send_is_reported_not_raised(self, tmp_path):
        report = _report(tmp_path)
        recorder = Recorder(error=discord_notify.DiscordDeliveryError("HTTP 500 from the Discord webhook"))

        result = discord_notify.deliver(
            report, "**report**", config_path=_config(tmp_path), poster=recorder
        )

        assert result.configured is True
        assert result.sent is False
        assert result.parts == 0
        assert result.note.startswith("failed — ")
        assert "HTTP 500" in (result.error or "")
        assert "- Discord delivery: failed —" in report.read_text()

    def test_disabled_delivery_sends_nothing_and_says_so(self, tmp_path):
        report = _report(tmp_path)
        recorder = Recorder()

        result = discord_notify.deliver(
            report, "**report**", enabled=False, config_path=_config(tmp_path), poster=recorder
        )

        assert result.sent is False
        assert result.parts == 0
        assert result.note == "disabled (--no-discord)"
        assert recorder.calls == []
        assert "- Discord delivery: disabled (--no-discord)" in report.read_text()

    def test_the_webhook_credential_never_reaches_the_report(self, tmp_path):
        report = _report(tmp_path)

        discord_notify.deliver(
            report,
            "**report**",
            config_path=_config(tmp_path),
            poster=Recorder(error=RuntimeError("boom")),
        )

        text = report.read_text()
        assert "secret-token-value" not in text
        assert WEBHOOK not in text

    def test_the_note_is_replaced_not_duplicated(self, tmp_path):
        report = _report(tmp_path)

        discord_notify.set_delivery_note(report, "not configured")
        discord_notify.set_delivery_note(report, "report sent as an attachment")

        text = report.read_text()
        assert text.count("- Discord delivery:") == 1
        assert "report sent as an attachment" in text
        assert "not configured" not in text

    def test_the_note_lands_in_the_header_before_the_first_section(self, tmp_path):
        report = _report(tmp_path)

        discord_notify.set_delivery_note(report, "report sent as an attachment")

        lines = report.read_text().splitlines()
        note = next(i for i, line in enumerate(lines) if line.startswith("- Discord delivery:"))
        first_section = next(i for i, line in enumerate(lines) if line.startswith("## "))
        assert note < first_section


# ---------------------------------------------------------------------------
# Failure notification
# ---------------------------------------------------------------------------


class TestFailureNotification:
    def test_failure_message_names_host_error_and_log(self, tmp_path):
        recorder = Recorder()

        result = discord_notify.notify_failure(
            "RuntimeError: boom",
            window_start=WINDOW_START,
            window_end=WINDOW_END,
            config_path=_config(tmp_path),
            poster=recorder,
        )

        assert result.sent is True
        content = recorder.payload()["content"]
        assert "proxy-usage-analysis failed" in content
        assert socket.gethostname() in content
        assert "RuntimeError: boom" in content
        assert "cron.log" in content
        assert b'name="files[0]"' not in recorder.body  # a notice, not a report

    def test_failure_notification_never_raises(self, tmp_path):
        result = discord_notify.notify_failure(
            "boom",
            config_path=_config(tmp_path),
            poster=Recorder(error=RuntimeError("webhook down")),
        )

        assert result.sent is False
        assert "webhook down" in (result.error or "")

    def test_failure_notification_is_skipped_when_not_configured(self, tmp_path):
        recorder = Recorder()

        result = discord_notify.notify_failure(
            "boom", config_path=_config(tmp_path, webhook=None), poster=recorder
        )

        assert result.configured is False
        assert recorder.calls == []


# ---------------------------------------------------------------------------
# CLI wiring
# ---------------------------------------------------------------------------


class TestCliWiring:
    """The unchanged cron invocation must deliver without any new flag."""

    def _args(self, tmp_path: Path, *extra: str) -> list[str]:
        log_dir = tmp_path / "logs"
        log_dir.mkdir(exist_ok=True)
        (log_dir / "proxy.log").write_text(
            "2026-11-03 16:00:00,000 - INFO - Stream started: provider=local model=Qwen3 "
            "session=s1 request=[]\n"
            "2026-11-03 16:00:05,000 - INFO - Stream finished: reason=stop "
            "tokens=100/10/110 session=s1 provider=local model=Qwen3 request=[]\n",
            encoding="utf-8",
        )
        return [
            "--log-dir",
            str(log_dir),
            "--start",
            "2026-11-03 15:00:00",
            "--end",
            "2026-11-04 15:00:00",
            "--output-dir",
            str(tmp_path / "out"),
            "--discord-config",
            str(_config(tmp_path)),
            "--json",
            *extra,
        ]

    def test_a_default_run_delivers_the_report(self, tmp_path, monkeypatch, capsys):
        recorder = Recorder()
        monkeypatch.setattr(discord_notify, "_post_multipart", recorder)

        assert analyze_proxy_usage.main(self._args(tmp_path)) == 0

        summary = json.loads(capsys.readouterr().out)
        assert summary["discord_delivery"]["sent"] is True
        assert summary["discord_delivery"]["parts"] >= 3
        assert b"# Proxy Usage Analysis Report" in recorder.body
        report = (tmp_path / "out" / "report.md").read_text()
        assert "- Discord delivery: report sent as " in report
        assert "parts)" in report

    def test_a_partial_delivery_failure_does_not_change_the_exit_code(
        self, tmp_path, monkeypatch, capsys
    ):
        recorder = Recorder(
            error=discord_notify.DiscordDeliveryError("HTTP 429 from the Discord webhook"),
            fail_on=2,
        )
        monkeypatch.setattr(discord_notify, "_post_multipart", recorder)

        assert analyze_proxy_usage.main(self._args(tmp_path)) == 0

        summary = json.loads(capsys.readouterr().out)
        assert summary["discord_delivery"]["sent"] is False
        assert summary["discord_delivery"]["parts"] >= 1
        assert "429" in summary["discord_delivery"]["error"]
        assert len(recorder.posted) >= 1

    def test_no_discord_flag_keeps_the_report_local(self, tmp_path, monkeypatch, capsys):
        recorder = Recorder()
        monkeypatch.setattr(discord_notify, "_post_multipart", recorder)

        assert analyze_proxy_usage.main(self._args(tmp_path, "--no-discord")) == 0

        assert recorder.calls == []
        summary = json.loads(capsys.readouterr().out)
        assert summary["discord_delivery"]["sent"] is False
        assert summary["discord_delivery"]["parts"] == 0
        assert summary["discord_delivery"]["note"] == "disabled (--no-discord)"

    def test_soft_failure_is_announced_and_the_exit_code_preserved(
        self, tmp_path, monkeypatch
    ):
        recorder = Recorder()
        monkeypatch.setattr(discord_notify, "_post_multipart", recorder)

        code = analyze_proxy_usage.main(
            [
                "--start",
                "2026-11-04 15:00:00",
                "--end",
                "2026-11-03 15:00:00",
                "--output-dir",
                str(tmp_path / "out"),
                "--discord-config",
                str(_config(tmp_path)),
            ]
        )

        assert code == 2
        assert len(recorder.calls) == 1
        content = recorder.payload()["content"]
        assert "proxy-usage-analysis failed" in content
        assert "window start must be before window end" in content

    def test_unexpected_exception_is_announced_then_re_raised(self, tmp_path, monkeypatch):
        recorder = Recorder()
        monkeypatch.setattr(discord_notify, "_post_multipart", recorder)

        def _boom(**_kwargs):
            raise RuntimeError("analysis exploded")

        monkeypatch.setattr(analyze_proxy_usage.reporting, "run_analysis", _boom)

        with pytest.raises(RuntimeError, match="analysis exploded"):
            analyze_proxy_usage.main(self._args(tmp_path))

        assert len(recorder.calls) == 1
        assert "analysis exploded" in recorder.payload()["content"]

    def test_failure_notification_survives_a_dead_webhook(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            discord_notify,
            "_post_multipart",
            Recorder(error=discord_notify.DiscordDeliveryError("HTTP 500")),
        )

        code = analyze_proxy_usage.main(
            [
                "--start",
                "2026-11-04 15:00:00",
                "--end",
                "2026-11-03 15:00:00",
                "--output-dir",
                str(tmp_path / "out"),
                "--discord-config",
                str(_config(tmp_path)),
            ]
        )

        assert code == 2  # the real failure still decides the exit code
