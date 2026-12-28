#!/usr/bin/env python3
"""Poll Prometheus alerts and deliver them to Discord with dedupe/escalation.

The monitoring stack has no Alertmanager, so alerts used to be pull-only.
This script is the push path (LP-0MXQ2GNK000271AY):

- polls ``/api/v1/alerts`` and ``/api/v1/rules`` health;
- posts each **newly firing** alert to the Discord webhook with its name,
  severity, instance, state and value;
- dedupes through a JSON state file: firing is notified once, an alert still
  firing after 24 h is re-notified as **sustained**, and clearing notifies
  **resolved** once;
- is fail-soft: delivery/query failures are logged, left unrecorded so the
  next run retries, and the default exit status is 0. ``--strict`` (or
  ``ALERT_DIGEST_STRICT=1``) makes failures exit non-zero;
- reuses :mod:`discord_notify` for webhook discovery and delivery. The webhook
  URL is a credential and is never written to logs, state or ``--json`` output.

Set ``ALERT_DIGEST_ENABLED=0`` (or pass ``--disabled``) to silence it; pass
``--dry-run`` to see what would be posted without posting or updating state.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Reuse the existing Discord credential discovery and sender.
_REPO_ROOT = Path(__file__).resolve().parents[1]
_DISCORD_SCRIPTS = _REPO_ROOT / ".pi" / "skills" / "proxy-usage-analysis" / "scripts"
if str(_DISCORD_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_DISCORD_SCRIPTS))

import discord_notify  # noqa: E402

LOGGER = logging.getLogger("alert_digest")

DEFAULT_PROMETHEUS_URL = "http://127.0.0.1:9090"
DEFAULT_TIMEOUT_SECONDS = 10.0


def default_state_file() -> Path:
    """Default state path: ``${XDG_STATE_HOME:-~/.local/state}`` outside the repo."""
    base = os.environ.get("XDG_STATE_HOME", "").strip()
    root = Path(base).expanduser() if base else Path.home() / ".local" / "state"
    return root / "prometheus-alert-digest" / "state.json"


DEFAULT_STATE_FILE = default_state_file()
SUSTAINED_INTERVAL_SECONDS = 24 * 60 * 60

RULE_HEALTH_ALERTNAME = "PrometheusRuleGroupUnhealthy"


@dataclass
class Notification:
    """One message the digest wants to deliver."""

    kind: str  # "firing" | "sustained" | "resolved"
    key: str
    alert: dict[str, Any]
    message: str

    def to_json(self) -> dict[str, Any]:
        labels = self.alert.get("labels") or {}
        return {
            "kind": self.kind,
            "name": labels.get("alertname", "unknown"),
            "severity": labels.get("severity", "unknown"),
            "instance": labels.get("instance", labels.get("job", "unknown")),
            "state": self.alert.get("state", self.kind),
            "value": self.alert.get("value", ""),
            "message": self.message,
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_iso(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed


def _truthy(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def alert_key(labels: dict[str, Any]) -> str:
    """Stable key for dedupe: all labels in canonical JSON order."""
    return json.dumps(
        {str(k): str(v) for k, v in labels.items()},
        sort_keys=True,
        separators=(",", ":"),
    )


def _sanitize(text: str, secret: str | None) -> str:
    """Never let the webhook URL (a credential) reach logs or results."""
    if secret:
        text = text.replace(secret, "<webhook-url>")
    return text


def load_state(path: str | Path) -> dict[str, Any]:
    """Load the state file; a missing or corrupt file is an empty state."""
    state_path = Path(path)
    if not state_path.is_file():
        return {"alerts": {}}
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        LOGGER.warning("state file %s unreadable (%s); starting fresh", state_path, exc)
        return {"alerts": {}}
    if not isinstance(raw, dict) or not isinstance(raw.get("alerts"), dict):
        LOGGER.warning("state file %s has an unexpected shape; starting fresh", state_path)
        return {"alerts": {}}
    return raw


def save_state(path: str | Path, state: dict[str, Any]) -> None:
    """Atomically write the state file, creating its directory if needed."""
    state_path = Path(path)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = state_path.with_name(state_path.name + ".tmp")
    tmp_path.write_text(json.dumps(state, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, state_path)


def _get_json(url: str, timeout: float) -> dict[str, Any]:
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if not isinstance(payload, dict) or payload.get("status") != "success":
        raise ValueError(f"Prometheus API error from {url}")
    return payload


# ---------------------------------------------------------------------------
# Prometheus payloads
# ---------------------------------------------------------------------------


def _unhealthy_rule_group_alerts(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Turn non-ok rule groups into firing-shaped alert dicts."""
    data = payload.get("data")
    groups = data.get("groups") if isinstance(data, dict) else None
    if not isinstance(groups, list):
        return []
    result: list[dict[str, Any]] = []
    for group in groups:
        if not isinstance(group, dict):
            continue
        health = group.get("health")
        if not health or health == "ok":
            continue
        name = group.get("name") or "unknown"
        file_name = group.get("file") or "unknown"
        last_error = str(group.get("lastError") or "").strip()
        summary = f"rule group health is {health}"
        if last_error:
            summary += f": {last_error}"
        result.append(
            {
                "labels": {
                    "alertname": RULE_HEALTH_ALERTNAME,
                    "severity": "warning",
                    "instance": f"{file_name}:{name}",
                },
                "annotations": {"summary": summary},
                "state": "firing",
                "value": str(health),
            }
        )
    return result


# ---------------------------------------------------------------------------
# Message rendering and planning
# ---------------------------------------------------------------------------


def format_alert_message(
    kind: str,
    labels: dict[str, Any],
    state: str,
    value: Any,
    *,
    summary: str | None = None,
    first_notified: str | None = None,
) -> str:
    alertname = labels.get("alertname") or "unknown"
    severity = labels.get("severity") or "unknown"
    instance = labels.get("instance") or labels.get("job") or "unknown"
    if value in (None, ""):
        value_text = "n/a"
    else:
        value_text = str(value)

    if kind == "firing":
        header = f":rotating_light: FIRING: {alertname}"
    elif kind == "sustained":
        header = f":warning: SUSTAINED: {alertname}"
    elif kind == "resolved":
        header = f":white_check_mark: RESOLVED: {alertname}"
    else:  # pragma: no cover - defensive
        header = f"{kind.upper()}: {alertname}"

    lines = [
        header,
        f"Severity: {severity}",
        f"Instance: {instance}",
        f"State: {state}",
        f"Value: {value_text}",
    ]
    if kind == "sustained" and first_notified:
        lines.append(f"Sustained: firing since {first_notified} (>=24h)")
    if summary:
        lines.append(f"Summary: {summary}")
    return "\n".join(lines)


def plan_notifications(
    alerts: list[dict[str, Any]],
    tracked: dict[str, Any],
    now: datetime,
    *,
    preserve_keys: frozenset[str] = frozenset(),
) -> list[Notification]:
    """Decide which notifications are due; pure apart from reading *tracked*."""
    firing: dict[str, dict[str, Any]] = {}
    for alert in alerts:
        if not isinstance(alert, dict):
            continue
        if alert.get("state") != "firing":
            continue
        labels = alert.get("labels")
        if not isinstance(labels, dict):
            continue
        firing[alert_key(labels)] = alert

    notifications: list[Notification] = []
    for key in sorted(firing):
        alert = firing[key]
        labels = alert["labels"]
        value = alert.get("value", "")
        annotations = alert.get("annotations")
        summary = annotations.get("summary") if isinstance(annotations, dict) else None
        entry = tracked.get(key)
        if not isinstance(entry, dict):
            kind = "firing"
            message = format_alert_message(kind, labels, "firing", value, summary=summary)
        else:
            last_notified = _parse_iso(entry.get("last_notified"))
            if last_notified is None:
                last_notified = now
            elapsed = (now - last_notified).total_seconds()
            if elapsed < SUSTAINED_INTERVAL_SECONDS:
                continue
            kind = "sustained"
            message = format_alert_message(
                kind,
                labels,
                "firing",
                value,
                summary=summary,
                first_notified=entry.get("first_notified"),
            )
        notifications.append(Notification(kind, key, alert, message))

    for key in sorted(set(tracked) - set(firing) - set(preserve_keys)):
        entry = tracked.get(key)
        if not isinstance(entry, dict):
            continue
        labels = entry.get("labels")
        if not isinstance(labels, dict):
            continue
        message = format_alert_message(
            "resolved",
            labels,
            "resolved",
            entry.get("last_value", ""),
            summary=entry.get("summary"),
        )
        resolved_alert = {
            "labels": labels,
            "state": "resolved",
            "value": entry.get("last_value", ""),
        }
        notifications.append(Notification("resolved", key, resolved_alert, message))

    return notifications


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def run_digest(
    *,
    prometheus_url: str = DEFAULT_PROMETHEUS_URL,
    state_file: str | Path = DEFAULT_STATE_FILE,
    webhook_url: str | None = None,
    config_path: str | Path | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    fetcher: Callable[[str, float], dict[str, Any]] | None = None,
    poster: discord_notify.Poster | None = None,
    now: datetime | None = None,
    dry_run: bool = False,
    strict: bool = False,
    enabled: bool = True,
) -> dict[str, Any]:
    """Run one digest cycle and return a JSON-serialisable result."""
    now = now or datetime.now(UTC)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)
    state_path = Path(state_file).expanduser()
    base_url = (prometheus_url or DEFAULT_PROMETHEUS_URL).rstrip("/")
    get_json = fetcher or _get_json

    result: dict[str, Any] = {
        "ok": True,
        "configured": False,
        "disabled": False,
        "dry_run": dry_run,
        "prometheus_url": base_url,
        "state_file": str(state_path),
        "webhook_source": None,
        "notifications": [],
        "sent": 0,
        "errors": [],
        "exit_code": 0,
    }

    def finish() -> dict[str, Any]:
        result["ok"] = not result["errors"]
        result["exit_code"] = 1 if strict and not result["ok"] else 0
        return result

    if not enabled:
        result["disabled"] = True
        LOGGER.info("alert digest disabled (ALERT_DIGEST_ENABLED=0/--disabled)")
        return finish()

    source = discord_notify.resolve_webhook(webhook_url, config_path)
    result["webhook_source"] = source.searched
    secret = source.url
    result["configured"] = source.configured
    if not source.configured:
        message = _sanitize(
            "Discord webhook not configured — no `discord.webhook_url` found in "
            f"{source.searched}; alerts are NOT being delivered",
            secret,
        )
        LOGGER.error("%s", message)
        result["errors"].append(message)
        return finish()

    # Query alerts. A query failure leaves state untouched so the next run
    # sees the same transitions and retries.
    try:
        alerts_payload = get_json(f"{base_url}/api/v1/alerts", timeout)
        alerts = alerts_payload.get("data", {}).get("alerts", [])
        if not isinstance(alerts, list):
            raise ValueError("`data.alerts` is not a list")
    except (OSError, ValueError, urllib.error.URLError) as exc:
        message = f"Prometheus alerts query failed ({base_url}/api/v1/alerts): {exc}"
        message = _sanitize(message, secret)
        LOGGER.error("%s", message)
        result["errors"].append(message)
        return finish()

    alerts = list(alerts)

    # Rule health is best-effort: its failure is logged but alerts still flow.
    rules_fetch_failed = False
    try:
        rules_payload = get_json(f"{base_url}/api/v1/rules", timeout)
        alerts.extend(_unhealthy_rule_group_alerts(rules_payload))
    except (OSError, ValueError, urllib.error.URLError) as exc:
        rules_fetch_failed = True
        message = _sanitize(
            f"Prometheus rules-health query failed ({base_url}/api/v1/rules): {exc}",
            secret,
        )
        LOGGER.warning("%s", message)
        result["errors"].append(message)

    state = load_state(state_path)
    tracked = state["alerts"]
    preserve: frozenset[str] = frozenset()
    if rules_fetch_failed:
        preserve = frozenset(
            key
            for key, entry in tracked.items()
            if isinstance(entry, dict)
            and isinstance(entry.get("labels"), dict)
            and entry["labels"].get("alertname") == RULE_HEALTH_ALERTNAME
        )

    notifications = plan_notifications(alerts, tracked, now, preserve_keys=preserve)
    result["notifications"] = [n.to_json() for n in notifications]

    for notification in notifications:
        labels = notification.alert.get("labels") or {}
        alertname = labels.get("alertname", "unknown")
        if dry_run:
            LOGGER.info("dry-run: would send %s %s", notification.kind.upper(), alertname)
            continue
        try:
            discord_notify.send_message(
                secret or "",
                notification.message,
                poster=poster,
                timeout=timeout,
            )
        except Exception as exc:  # fail-soft: retry on the next run
            detail = _sanitize(str(exc) or type(exc).__name__, secret)
            message = f"delivery failed for {alertname} ({notification.kind}): {detail}"
            LOGGER.error("%s", message)
            result["errors"].append(message)
            continue

        result["sent"] += 1
        LOGGER.info("sent %s notification for %s", notification.kind, alertname)
        if notification.kind == "firing":
            annotations = notification.alert.get("annotations")
            summary = annotations.get("summary") if isinstance(annotations, dict) else None
            tracked[notification.key] = {
                "labels": labels,
                "state": "firing",
                "first_notified": now.isoformat(),
                "last_notified": now.isoformat(),
                "last_value": notification.alert.get("value", ""),
                "summary": summary,
            }
        elif notification.kind == "sustained":
            entry = tracked.setdefault(notification.key, {})
            entry["labels"] = labels
            entry["state"] = "firing"
            entry["last_notified"] = now.isoformat()
            entry["last_value"] = notification.alert.get("value", "")
        elif notification.kind == "resolved":
            tracked.pop(notification.key, None)

    if dry_run:
        return finish()

    # Persist even when nothing changed on a successful poll, so a fresh
    # install has a visible state file and empty resolutions are durable.
    try:
        save_state(state_path, {"alerts": tracked})
    except OSError as exc:
        message = f"cannot write state file {state_path}: {exc}"
        LOGGER.error("%s", message)
        result["errors"].append(message)
        return finish()

    return finish()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Poll Prometheus alerts and deliver them to the Discord webhook with dedupe and 24 h sustained escalation."
        )
    )
    parser.add_argument(
        "--prometheus-url",
        default=os.environ.get("PROMETHEUS_URL", DEFAULT_PROMETHEUS_URL),
        help="Prometheus base URL (default: %(default)s)",
    )
    parser.add_argument(
        "--state-file",
        default=os.environ.get("ALERT_DIGEST_STATE_FILE", str(DEFAULT_STATE_FILE)),
        help="Dedupe state file (default: %(default)s)",
    )
    parser.add_argument(
        "--discord-webhook-url",
        default=None,
        help="Webhook URL override (prefer discord.webhook_url in .worklog/config.yaml)",
    )
    parser.add_argument(
        "--discord-config",
        default=None,
        help="Explicit path to the worklog config carrying discord.webhook_url",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help="HTTP timeout in seconds (default: %(default)s)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Log what would be sent without posting or updating state",
    )
    parser.add_argument(
        "--strict",
        "--fail-on-error",
        dest="strict",
        action="store_true",
        default=_truthy(os.environ.get("ALERT_DIGEST_STRICT")),
        help="Exit non-zero on query/delivery/configuration failures",
    )
    parser.add_argument(
        "--disabled",
        action="store_true",
        help="Silence the digest (same as ALERT_DIGEST_ENABLED=0)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the result as JSON on stdout",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        stream=sys.stderr,
    )
    enabled = _truthy(os.environ.get("ALERT_DIGEST_ENABLED"), default=True)
    if args.disabled:
        enabled = False
    result = run_digest(
        prometheus_url=args.prometheus_url,
        state_file=args.state_file,
        webhook_url=args.discord_webhook_url,
        config_path=args.discord_config,
        timeout=args.timeout,
        dry_run=args.dry_run,
        strict=args.strict,
        enabled=enabled,
    )
    if args.json:
        print(json.dumps(result, sort_keys=True))
    return int(result["exit_code"])


if __name__ == "__main__":  # pragma: no cover - exercised via CLI
    sys.exit(main())
