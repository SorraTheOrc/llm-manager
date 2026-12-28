"""Unit tests for the Prometheus alert digest (LP-0MXQ2GNK000271AY).

The digest polls Prometheus, dedupes firing alerts through a state file and
delivers Discord messages through ``discord_notify.send_message``. Every
network seam is injected: no test reaches Prometheus or Discord.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

MONITORING_DIR = Path(__file__).resolve().parents[1]
if str(MONITORING_DIR) not in sys.path:
    sys.path.insert(0, str(MONITORING_DIR))

import alert_digest  # noqa: E402

WEBHOOK = "https://discord.com/api/webhooks/123456789/secret-token-value"
T0 = datetime(2026, 12, 16, 5, 12, 0, tzinfo=UTC)


def firing_alert(**overrides):
    alert = {
        "labels": {
            "alertname": "LlamaMemoryHighCritical",
            "severity": "critical",
            "instance": "localhost:8000",
            "job": "llama-proxy",
        },
        "annotations": {
            "summary": "llama-server process memory usage > 90 % of the 42 GiB budget",
        },
        "state": "firing",
        "activeAt": "2026-12-15T05:12:00Z",
        "value": "5.3482016768e+10",
    }
    alert.update(overrides)
    return alert


class FakeFetcher:
    """Return canned /api/v1/alerts and /api/v1/rules payloads."""

    def __init__(self, alerts=None, rules=None, error=None):
        self.alerts = alerts if alerts is not None else []
        self.rules = rules if rules is not None else []
        self.error = error
        self.calls = []

    def __call__(self, url, timeout):
        self.calls.append(url)
        if self.error is not None:
            raise self.error
        if url.endswith("/api/v1/alerts"):
            return {"status": "success", "data": {"alerts": self.alerts}}
        if url.endswith("/api/v1/rules"):
            return {"status": "success", "data": {"groups": self.rules}}
        raise AssertionError(f"unexpected URL: {url}")


class RecordingPoster:
    def __init__(self, error=None):
        self.messages = []
        self.error = error

    def __call__(self, url, body, headers, timeout):
        if self.error is not None:
            raise self.error
        self.messages.append(body.decode("utf-8", "replace"))


def run(tmp_path, alerts=None, *, now=T0, poster=None, fetcher=None, **kwargs):
    poster = poster if poster is not None else RecordingPoster()
    fetcher = fetcher if fetcher is not None else FakeFetcher(alerts=alerts)
    result = alert_digest.run_digest(
        prometheus_url="http://127.0.0.1:9090",
        state_file=tmp_path / "state.json",
        webhook_url=kwargs.pop("webhook_url", WEBHOOK),
        config_path=kwargs.pop("config_path", None),
        fetcher=fetcher,
        poster=poster,
        now=now,
        **kwargs,
    )
    return result, poster, fetcher


def test_new_firing_alert_notified_with_required_fields(tmp_path):
    result, poster, _ = run(tmp_path, [firing_alert()])

    assert result["ok"] is True
    assert result["sent"] == 1
    assert len(poster.messages) == 1
    message = poster.messages[0]
    for expected in (
        "FIRING",
        "LlamaMemoryHighCritical",
        "Severity: critical",
        "Instance: localhost:8000",
        "State: firing",
        "Value: 5.3482016768e+10",
    ):
        assert expected in message

    state = json.loads((tmp_path / "state.json").read_text())
    assert len(state["alerts"]) == 1
    entry = next(iter(state["alerts"].values()))
    assert entry["state"] == "firing"
    assert entry["last_notified"].startswith("2026-12-16T05:12:00")


def test_webhook_url_never_appears_in_logs_result_or_state(tmp_path, caplog):
    caplog.set_level(logging.DEBUG, logger="alert_digest")
    result, poster, _ = run(tmp_path, [firing_alert()])

    assert poster.messages
    blob = json.dumps(result) + "\n" + (tmp_path / "state.json").read_text()
    blob += "\n" + "\n".join(poster.messages)
    blob += "\n" + "\n".join(record.getMessage() for record in caplog.records)
    assert "secret-token-value" not in blob
    assert WEBHOOK not in blob


def test_repeat_firing_suppressed_within_24h(tmp_path):
    poster = RecordingPoster()
    result1, _, _ = run(tmp_path, [firing_alert()], now=T0, poster=poster)
    result2, _, _ = run(tmp_path, [firing_alert()], now=T0 + timedelta(hours=1), poster=poster)

    assert result1["sent"] == 1
    assert result2["sent"] == 0
    assert len(poster.messages) == 1


def test_sustained_alert_renotified_after_24h(tmp_path):
    poster = RecordingPoster()
    run(tmp_path, [firing_alert()], now=T0, poster=poster)

    result, _, _ = run(tmp_path, [firing_alert()], now=T0 + timedelta(hours=24, minutes=1), poster=poster)

    assert result["sent"] == 1
    assert len(poster.messages) == 2
    sustained = poster.messages[1]
    assert "SUSTAINED" in sustained
    assert "LlamaMemoryHighCritical" in sustained
    assert "Severity: critical" in sustained
    assert "Instance: localhost:8000" in sustained
    assert "State: firing" in sustained
    assert "Value: 5.3482016768e+10" in sustained

    # Re-notification resets the 24 h clock.
    result3, _, _ = run(
        tmp_path,
        [firing_alert()],
        now=T0 + timedelta(hours=25),
        poster=poster,
    )
    assert result3["sent"] == 0


def test_resolved_alert_notified_once(tmp_path):
    poster = RecordingPoster()
    run(tmp_path, [firing_alert()], now=T0, poster=poster)

    result, _, _ = run(tmp_path, [], now=T0 + timedelta(hours=2), poster=poster)
    assert result["sent"] == 1
    assert len(poster.messages) == 2
    resolved = poster.messages[1]
    assert "RESOLVED" in resolved
    assert "LlamaMemoryHighCritical" in resolved
    assert "Severity: critical" in resolved
    assert "Instance: localhost:8000" in resolved
    assert "State: resolved" in resolved
    assert "Value: 5.3482016768e+10" in resolved

    state = json.loads((tmp_path / "state.json").read_text())
    assert state["alerts"] == {}

    # A second run with the same cleared state sends nothing more.
    result2, _, _ = run(tmp_path, [], now=T0 + timedelta(hours=3), poster=poster)
    assert result2["sent"] == 0
    assert len(poster.messages) == 2


def test_pending_alert_is_not_notified(tmp_path):
    pending = firing_alert(state="pending")
    result, poster, _ = run(tmp_path, [pending])

    assert result["sent"] == 0
    assert poster.messages == []
    assert json.loads((tmp_path / "state.json").read_text())["alerts"] == {}


def test_unconfigured_webhook_reported_clearly_not_silent(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("projectName: no discord here\n")
    poster = RecordingPoster()
    fetcher = FakeFetcher(alerts=[firing_alert()])

    result = alert_digest.run_digest(
        prometheus_url="http://127.0.0.1:9090",
        state_file=tmp_path / "state.json",
        webhook_url=None,
        config_path=config,
        fetcher=fetcher,
        poster=poster,
        now=T0,
    )

    assert result["configured"] is False
    assert poster.messages == []
    assert result["sent"] == 0
    # Fail-soft by default, non-zero only when strict is configured.
    assert result["exit_code"] == 0
    assert result["ok"] is False
    assert any("not configured" in error for error in result["errors"])
    assert any("discord.webhook_url" in error for error in result["errors"])
    assert any(str(config) in error for error in result["errors"])
    # No point querying Prometheus when nothing can be delivered.
    assert fetcher.calls == []


def test_unreachable_prometheus_fail_soft_and_strict_exit_code(tmp_path):
    poster = RecordingPoster()
    fetcher = FakeFetcher(error=OSError("connection refused"))

    result, _, _ = run(tmp_path, poster=poster, fetcher=fetcher)
    assert result["ok"] is False
    assert result["exit_code"] == 0
    assert any("Prometheus" in error for error in result["errors"])
    assert poster.messages == []
    assert not (tmp_path / "state.json").exists()

    strict_result, _, _ = run(tmp_path, poster=poster, fetcher=fetcher, strict=True)
    assert strict_result["ok"] is False
    assert strict_result["exit_code"] == 1


def test_delivery_failure_is_fail_soft_and_retried_next_run(tmp_path):
    failing = RecordingPoster(error=RuntimeError("HTTP 500 from the Discord webhook"))
    result, _, _ = run(tmp_path, [firing_alert()], now=T0, poster=failing)
    assert result["ok"] is False
    assert result["exit_code"] == 0
    assert result["sent"] == 0
    assert any("delivery failed" in error for error in result["errors"])
    # Not recorded as notified, so the next run retries.
    assert json.loads((tmp_path / "state.json").read_text())["alerts"] == {}

    working = RecordingPoster()
    retry, _, _ = run(tmp_path, [firing_alert()], now=T0 + timedelta(minutes=10), poster=working)
    assert retry["ok"] is True
    assert retry["sent"] == 1
    assert len(working.messages) == 1
    assert "FIRING" in working.messages[0]


def test_unhealthy_rule_group_notified_and_deduped(tmp_path):
    groups = [
        {
            "name": "llama-memory.rules",
            "file": "llama_memory_alerts.yaml",
            "health": "err",
            "lastError": "query failed: bad PromQL",
            "rules": [],
        },
        {
            "name": "gpu-compute.rules",
            "file": "gpu_compute_rules.yaml",
            "health": "ok",
            "rules": [],
        },
    ]
    poster = RecordingPoster()
    fetcher = FakeFetcher(alerts=[], rules=groups)

    result, _, _ = run(tmp_path, poster=poster, fetcher=fetcher)
    assert result["sent"] == 1
    assert "PrometheusRuleGroupUnhealthy" in poster.messages[0]
    assert "llama_memory_alerts.yaml:llama-memory.rules" in poster.messages[0]
    assert "bad PromQL" in poster.messages[0]

    poster2 = RecordingPoster()
    result2, _, _ = run(
        tmp_path,
        poster=poster2,
        fetcher=FakeFetcher(alerts=[], rules=groups),
        now=T0 + timedelta(minutes=10),
    )
    assert result2["sent"] == 0
    assert poster2.messages == []


def test_dry_run_sends_nothing_and_does_not_write_state(tmp_path):
    poster = RecordingPoster()
    result, _, _ = run(tmp_path, [firing_alert()], poster=poster, dry_run=True)

    assert result["ok"] is True
    assert result["sent"] == 0
    assert poster.messages == []
    assert not (tmp_path / "state.json").exists()
    assert result["notifications"][0]["kind"] == "firing"


def test_disabled_does_nothing(tmp_path):
    poster = RecordingPoster()
    fetcher = FakeFetcher(alerts=[firing_alert()])
    result = alert_digest.run_digest(
        prometheus_url="http://127.0.0.1:9090",
        state_file=tmp_path / "state.json",
        webhook_url=WEBHOOK,
        fetcher=fetcher,
        poster=poster,
        now=T0,
        enabled=False,
    )
    assert result["disabled"] is True
    assert result["exit_code"] == 0
    assert fetcher.calls == []
    assert poster.messages == []


def test_corrupt_state_file_is_fail_soft(tmp_path):
    (tmp_path / "state.json").write_text("{not json")
    poster = RecordingPoster()
    result, _, _ = run(tmp_path, [firing_alert()], poster=poster)

    assert result["ok"] is True
    assert result["sent"] == 1
    assert len(poster.messages) == 1


def test_default_state_file_respects_xdg_state_home(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state-root"))
    assert alert_digest.default_state_file() == (tmp_path / "state-root" / "prometheus-alert-digest" / "state.json")
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)
    assert alert_digest.default_state_file() == (
        Path.home() / ".local" / "state" / "prometheus-alert-digest" / "state.json"
    )
