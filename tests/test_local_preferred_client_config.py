"""Client-side ``local-preferred`` config for work sessions (LP-0MXNUFNZM003YTA9).

The server-side bounded-deferral policy is covered by
``proxy/tests/test_local_deferral_escalation_policy.py``. This module covers
the other half of epic AC3: work clients must actually *send*
``X-Local-Preference: local-preferred`` and retry the proxy's retryable
``429`` deferral responses (honouring ``Retry-After``) instead of surfacing a
failed turn.

The canonical client fragment lives in ``config/pi-agent/local-preferred-client.json``
(same tracked-overrides pattern as ``config/pi-agent/qwen-thinking-overrides.json``)
and is applied to the live pi/opencode configuration with
``scripts/apply_local_preferred_client_config.py``.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CANONICAL_PATH = REPO_ROOT / "config" / "pi-agent" / "local-preferred-client.json"
SCRIPT_PATH = REPO_ROOT / "scripts" / "apply_local_preferred_client_config.py"
PROXY_CONFIG_PATH = REPO_ROOT / "proxy" / "config.yaml"

PREFERENCE_HEADER = "X-Local-Preference"
PREFERENCE_VALUE = "local-preferred"


def _load_canonical() -> dict:
    return json.loads(CANONICAL_PATH.read_text(encoding="utf-8"))


def _script_module():
    spec = importlib.util.spec_from_file_location(
        "apply_local_preferred_client_config", SCRIPT_PATH
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _server_cfg() -> dict:
    data = yaml.safe_load(PROXY_CONFIG_PATH.read_text(encoding="utf-8"))
    return data.get("server", {})


def _header_value(headers: dict, name: str) -> str | None:
    """Case-insensitive header lookup (HTTP header names are case-insensitive)."""
    lowered = name.lower()
    for key, value in headers.items():
        if str(key).lower() == lowered:
            return value
    return None


# ---------------------------------------------------------------------------
# Canonical client fragment
# ---------------------------------------------------------------------------


class TestCanonicalClientConfig:
    def test_file_exists_and_parses(self):
        assert CANONICAL_PATH.is_file(), (
            f"canonical local-preferred client config missing at {CANONICAL_PATH}"
        )
        assert isinstance(_load_canonical(), dict)

    def test_pi_local_proxy_sends_local_preferred(self):
        data = _load_canonical()
        provider = data["pi_models"]["providers"]["Local Proxy"]
        assert _header_value(provider["headers"], PREFERENCE_HEADER) == PREFERENCE_VALUE

    def test_pi_retry_budget_matches_server_deferral_budget(self):
        """3 provider retries = 3 refusals + the 1 promoted request."""
        data = _load_canonical()
        retry = data["pi_settings"]["retry"]["provider"]
        server = _server_cfg()
        assert retry["maxRetries"] == int(server["local_deferral_max_refusals"])
        assert retry["maxRetries"] >= 1

    def test_pi_retry_delay_honours_the_server_retry_after_cap(self):
        """``maxRetryDelayMs`` must accept every Retry-After the proxy can send."""
        data = _load_canonical()
        retry = data["pi_settings"]["retry"]["provider"]
        server = _server_cfg()
        assert retry["maxRetryDelayMs"] >= int(server["max_retry_after_seconds"]) * 1000

    def test_opencode_llama_local_sends_local_preferred(self):
        data = _load_canonical()
        provider = data["opencode"]["provider"]["llama-local"]
        headers = provider["options"]["headers"]
        assert _header_value(headers, PREFERENCE_HEADER) == PREFERENCE_VALUE


# ---------------------------------------------------------------------------
# Apply / check script
# ---------------------------------------------------------------------------


@pytest.fixture
def env(tmp_path):
    """Isolated live-config copies plus the canonical fragment."""
    pi_dir = tmp_path / "pi-agent"
    pi_dir.mkdir()
    (pi_dir / "models.json").write_text(
        json.dumps(
            {
                "providers": {
                    "Local Proxy": {
                        "api": "openai-completions",
                        "baseUrl": "http://127.0.0.1:8000/v1",
                        "compat": {"sendSessionAffinityHeaders": True},
                        "models": [{"id": "code"}],
                    },
                    "deepseek": {"baseUrl": "https://api.deepseek.com"},
                }
            }
        ),
        encoding="utf-8",
    )
    (pi_dir / "settings.json").write_text(
        json.dumps(
            {
                "defaultProvider": "Local Proxy",
                "theme": "dark",
                "retry": {"maxRetries": 3},
            }
        ),
        encoding="utf-8",
    )
    opencode = tmp_path / "opencode" / "opencode.json"
    opencode.parent.mkdir()
    opencode.write_text(
        json.dumps(
            {
                "provider": {
                    "llama-local": {
                        "name": "LLama",
                        "options": {"baseURL": "http://127.0.0.1:8000/v1"},
                        "models": {"qwen": {"name": "Qwen"}},
                    },
                    "foundry-local": {"options": {"baseURL": "http://127.0.0.1:8002/v1"}},
                }
            }
        ),
        encoding="utf-8",
    )
    return {
        "pi_dir": pi_dir,
        "models": pi_dir / "models.json",
        "settings": pi_dir / "settings.json",
        "opencode": opencode,
    }


def _apply(env, **kwargs):
    mod = _script_module()
    return mod.apply_config(
        pi_agent_dir=env["pi_dir"],
        opencode_config=env["opencode"],
        canonical_path=CANONICAL_PATH,
        **kwargs,
    )


class TestApplyConfig:
    def test_adds_the_header_and_preserves_existing_pi_provider_fields(self, env):
        report = _apply(env)
        assert report["drift"] is False
        models = json.loads(env["models"].read_text(encoding="utf-8"))
        local = models["providers"]["Local Proxy"]
        assert _header_value(local["headers"], PREFERENCE_HEADER) == PREFERENCE_VALUE
        assert local["baseUrl"] == "http://127.0.0.1:8000/v1"
        assert local["compat"] == {"sendSessionAffinityHeaders": True}
        assert local["models"] == [{"id": "code"}]
        assert models["providers"]["deepseek"] == {
            "baseUrl": "https://api.deepseek.com"
        }

    def test_adds_provider_retry_settings_and_preserves_other_settings(self, env):
        _apply(env)
        settings = json.loads(env["settings"].read_text(encoding="utf-8"))
        assert settings["defaultProvider"] == "Local Proxy"
        assert settings["retry"]["maxRetries"] == 3
        assert settings["retry"]["provider"]["maxRetries"] >= 1
        assert settings["retry"]["provider"]["maxRetryDelayMs"] >= 60000

    def test_adds_opencode_header_and_preserves_options(self, env):
        _apply(env)
        data = json.loads(env["opencode"].read_text(encoding="utf-8"))
        local = data["provider"]["llama-local"]
        assert _header_value(local["options"]["headers"], PREFERENCE_HEADER) == PREFERENCE_VALUE
        assert local["options"]["baseURL"] == "http://127.0.0.1:8000/v1"
        assert local["models"] == {"qwen": {"name": "Qwen"}}
        assert data["provider"]["foundry-local"] == {
            "options": {"baseURL": "http://127.0.0.1:8002/v1"}
        }

    def test_is_idempotent(self, env):
        first = _apply(env)
        assert all(t["status"] == "changed" for t in first["targets"])
        before = {
            k: env[k].read_bytes() for k in ("models", "settings", "opencode")
        }
        second = _apply(env)
        assert second["drift"] is False
        assert all(t["status"] == "unchanged" for t in second["targets"])
        assert before == {
            k: env[k].read_bytes() for k in ("models", "settings", "opencode")
        }

    def test_check_reports_drift_before_apply_and_clean_after(self, env):
        drift = _apply(env, check=True)
        assert drift["drift"] is True
        assert drift["success"] is False
        # check must not write
        models = json.loads(env["models"].read_text(encoding="utf-8"))
        assert "headers" not in models["providers"]["Local Proxy"]

        _apply(env)
        clean = _apply(env, check=True)
        assert clean["drift"] is False
        assert clean["success"] is True

    def test_dry_run_reports_changes_without_writing(self, env):
        before = env["models"].read_bytes()
        report = _apply(env, dry_run=True)
        assert report["drift"] is True
        assert env["models"].read_bytes() == before
        assert any(t["status"] == "would-change" for t in report["targets"])

    def test_backup_written_only_when_changed(self, env):
        report = _apply(env)
        backups = list(env["pi_dir"].glob("models.json.bak.*"))
        assert len(backups) == 1
        assert any(t.get("backup") for t in report["targets"])
        _apply(env)
        assert len(list(env["pi_dir"].glob("models.json.bak.*"))) == 1

    def test_existing_header_with_different_case_is_replaced_not_duplicated(self, env):
        models = json.loads(env["models"].read_text(encoding="utf-8"))
        models["providers"]["Local Proxy"]["headers"] = {
            "x-local-preference": "remote-ok",
            "X-Custom": "keep",
        }
        env["models"].write_text(json.dumps(models), encoding="utf-8")
        _apply(env)
        local = json.loads(env["models"].read_text(encoding="utf-8"))["providers"][
            "Local Proxy"
        ]
        matches = [
            (k, v)
            for k, v in local["headers"].items()
            if str(k).lower() == PREFERENCE_HEADER.lower()
        ]
        assert matches == [(PREFERENCE_HEADER, PREFERENCE_VALUE)]
        assert local["headers"]["X-Custom"] == "keep"

    def test_creates_a_missing_target_file(self, env):
        env["models"].unlink()
        env["settings"].unlink()
        env["opencode"].unlink()
        report = _apply(env)
        assert report["drift"] is False
        models = json.loads(env["models"].read_text(encoding="utf-8"))
        assert _header_value(
            models["providers"]["Local Proxy"]["headers"], PREFERENCE_HEADER
        ) == PREFERENCE_VALUE
