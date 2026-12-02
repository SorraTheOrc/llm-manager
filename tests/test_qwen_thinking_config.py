"""Validation tests for Qwen thinking preservation in pi agent model configuration.

Tests verify that the canonical Qwen thinking overrides (tracked in
``config/pi-agent/qwen-thinking-overrides.json``) define thinking config for
all Qwen variants, and that the live ``~/.pi/agent/models.json`` (when present)
matches the canonical overrides.

This covers AC1 (thinkingFormat/thinkingLevelMap set), AC3 (all variants
reviewed), and AC4 (configuration-level validation that thinking is enabled).
Live transcript testing (AC4) is handled in proxy/tests/test_qwen_thinking_preserved.py.

Relevant work-item: LP-0MT5YLL36000ZYRT
"""

import copy
import json
import os
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CANONICAL_PATH = _REPO_ROOT / "config" / "pi-agent" / "qwen-thinking-overrides.json"
_LIVE_MODELS_JSON = Path.home() / ".pi" / "agent" / "models.json"

#: Live-config parity checks inspect the operator's ambient
#: ``~/.pi/agent/models.json``.  That file is rewritten outside the repo (model
#: discovery / manual sync) and legitimately drifts from the canonical
#: overrides, so it is not a hermetic input and must not gate a dev push.  It is
#: an operator verification, opt-in via ``RUN_LIVE_CONFIG_PARITY=1`` — the same
#: convention the suite already uses for ``RUN_LIVE_PROXY_E2E`` /
#: ``RUN_LIVE_TTS`` / ``RUN_LIVE_SLOTS_VERIFY``.  The canonical contract and the
#: parity *comparison logic* are covered by always-on, hermetic tests below
#: (LP-0MX58DM0F008X74D).
_RUN_LIVE_CONFIG_PARITY = os.environ.get("RUN_LIVE_CONFIG_PARITY") == "1"


def _load_canonical() -> dict:
    """Load the canonical Qwen thinking overrides."""
    return json.loads(_CANONICAL_PATH.read_text(encoding="utf-8"))


def _load_live_models() -> dict | None:
    """Load the live models.json, returning None when absent."""
    if not _LIVE_MODELS_JSON.is_file():
        return None
    return json.loads(_LIVE_MODELS_JSON.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# AC1 + AC3: Canonical overrides validate
# ---------------------------------------------------------------------------

class TestCanonicalOverrides:
    """Validate the canonical Qwen thinking overrides file structure and content."""

    def test_canonical_file_exists(self):
        """The canonical overrides file must exist in the repo."""
        assert _CANONICAL_PATH.exists(), (
            f"Canonical Qwen thinking overrides not found at {_CANONICAL_PATH}"
        )

    def test_canonical_json_parses(self):
        """The canonical file must be valid JSON."""
        data = _load_canonical()
        assert isinstance(data, dict)

    def test_canonical_has_providers_key(self):
        """The canonical file must have a providers key."""
        data = _load_canonical()
        assert "providers" in data

    def test_canonical_opencode_overrides_exist(self):
        """opencode provider must have modelOverrides in canonical config."""
        data = _load_canonical()
        assert "opencode" in data["providers"]
        assert "modelOverrides" in data["providers"]["opencode"]

    def test_canonical_opencode_go_overrides_exist(self):
        """opencode-go provider must have modelOverrides in canonical config."""
        data = _load_canonical()
        assert "opencode-go" in data["providers"]
        assert "modelOverrides" in data["providers"]["opencode-go"]

    def test_canonical_opencode_qwen35_has_thinking_config(self):
        """opencode qwen3.5-plus must have thinkingLevelMap."""
        data = _load_canonical()
        overrides = data["providers"]["opencode"]["modelOverrides"]
        model = overrides["qwen3.5-plus"]
        assert "thinkingLevelMap" in model

    def test_canonical_opencode_qwen36_has_thinking_config(self):
        """opencode qwen3.6-plus must have thinkingLevelMap."""
        data = _load_canonical()
        overrides = data["providers"]["opencode"]["modelOverrides"]
        model = overrides["qwen3.6-plus"]
        assert "thinkingLevelMap" in model

    def test_canonical_opencode_go_qwen36_has_thinking_format(self):
        """opencode-go qwen3.6-plus must have thinkingFormat + thinkingLevelMap."""
        data = _load_canonical()
        overrides = data["providers"]["opencode-go"]["modelOverrides"]
        model = overrides["qwen3.6-plus"]
        assert "compat" in model
        assert model["compat"].get("thinkingFormat") == "qwen"
        assert "thinkingLevelMap" in model

    def test_canonical_opencode_go_qwen37_max_has_thinking_format(self):
        """opencode-go qwen3.7-max must have thinkingFormat + thinkingLevelMap."""
        data = _load_canonical()
        overrides = data["providers"]["opencode-go"]["modelOverrides"]
        model = overrides["qwen3.7-max"]
        assert model["compat"].get("thinkingFormat") == "qwen"
        assert "thinkingLevelMap" in model

    def test_canonical_opencode_go_qwen37_plus_has_thinking_format(self):
        """opencode-go qwen3.7-plus must have thinkingFormat + thinkingLevelMap."""
        data = _load_canonical()
        overrides = data["providers"]["opencode-go"]["modelOverrides"]
        model = overrides["qwen3.7-plus"]
        assert model["compat"].get("thinkingFormat") == "qwen"
        assert "thinkingLevelMap" in model

    def test_canonical_opencode_go_qwen38_max_has_thinking_format(self):
        """opencode-go qwen3.8-max must have thinkingFormat + thinkingLevelMap."""
        data = _load_canonical()
        overrides = data["providers"]["opencode-go"]["modelOverrides"]
        model = overrides["qwen3.8-max"]
        assert model["compat"].get("thinkingFormat") == "qwen"
        assert "thinkingLevelMap" in model

    def test_all_expected_qwen_variants_covered(self):
        """All Qwen variants mentioned in the work item AC3 must have overrides."""
        data = _load_canonical()
        overrides = data["providers"]["opencode-go"]["modelOverrides"]
        expected = {"qwen3.6-plus", "qwen3.7-max", "qwen3.7-plus", "qwen3.8-max"}
        assert set(overrides.keys()) == expected, (
            f"Expected opencode-go variants {expected}, got {set(overrides.keys())}"
        )

    def test_opencode_qwen_variants_covered(self):
        """opencode Qwen variants must have overrides."""
        data = _load_canonical()
        overrides = data["providers"]["opencode"]["modelOverrides"]
        expected = {"qwen3.5-plus", "qwen3.6-plus"}
        assert set(overrides.keys()) == expected, (
            f"Expected opencode variants {expected}, got {set(overrides.keys())}"
        )

    def test_thinking_level_map_has_off_high_max(self):
        """All thinkingLevelMap values must map off→null, high→high, max→max."""
        data = _load_canonical()
        for provider in ("opencode", "opencode-go"):
            for model_id, model in data["providers"][provider]["modelOverrides"].items():
                tlm = model["thinkingLevelMap"]
                assert tlm.get("off") is None, (
                    f"{provider}/{model_id}: thinkingLevelMap.off must be null"
                )
                assert tlm.get("high") == "high", (
                    f"{provider}/{model_id}: thinkingLevelMap.high must be 'high'"
                )
                assert tlm.get("max") == "max", (
                    f"{provider}/{model_id}: thinkingLevelMap.max must be 'max'"
                )


# ---------------------------------------------------------------------------
# AC1 + AC3: Live config parity (when live file present)
# ---------------------------------------------------------------------------


def _opencode_go_parity_errors(live: dict, canonical: dict) -> list[str]:
    """Return human-readable parity errors for ``opencode-go`` overrides.

    Pure function so the comparison logic can be unit-tested hermetically
    without depending on the operator's ambient ``models.json``.
    """
    errors: list[str] = []
    providers = live.get("providers", {})
    if "opencode-go" not in providers:
        return ["Live config missing opencode-go provider"]
    actual = providers["opencode-go"].get("modelOverrides", {})
    expected = canonical["providers"]["opencode-go"]["modelOverrides"]
    for variant, expected_model in expected.items():
        actual_model = actual.get(variant)
        if actual_model is None:
            errors.append(f"Live missing {variant}")
            continue
        if actual_model.get("thinkingLevelMap") != expected_model.get("thinkingLevelMap"):
            errors.append(f"Live {variant} thinkingLevelMap mismatch")
        actual_compat = actual_model.get("compat", {})
        expected_compat = expected_model.get("compat", {})
        if actual_compat.get("thinkingFormat") != expected_compat.get("thinkingFormat"):
            errors.append(f"Live {variant} thinkingFormat mismatch")
    return errors


def _opencode_parity_errors(live: dict, canonical: dict) -> list[str]:
    """Return human-readable parity errors for ``opencode`` overrides."""
    errors: list[str] = []
    providers = live.get("providers", {})
    if "opencode" not in providers:
        return ["Live config missing opencode provider"]
    actual = providers["opencode"].get("modelOverrides", {})
    expected = canonical["providers"]["opencode"]["modelOverrides"]
    for variant, expected_model in expected.items():
        actual_model = actual.get(variant)
        if actual_model is None:
            errors.append(f"Live missing {variant}")
            continue
        if actual_model.get("thinkingLevelMap") != expected_model.get("thinkingLevelMap"):
            errors.append(f"Live {variant} thinkingLevelMap mismatch")
    return errors


class TestParityDetection:
    """Hermetic coverage of the live-vs-canonical comparison logic.

    These tests never read the operator's ambient ``models.json``; they prove
    the parity checks actually detect drift (so the opt-in live checks below
    stay meaningful) without making the dev-push gate environment-dependent.
    """

    def test_matching_config_has_no_errors(self):
        canonical = _load_canonical()
        live = copy.deepcopy(canonical)
        assert _opencode_go_parity_errors(live, canonical) == []
        assert _opencode_parity_errors(live, canonical) == []

    def test_missing_opencode_go_variant_is_detected(self):
        canonical = _load_canonical()
        live = copy.deepcopy(canonical)
        del live["providers"]["opencode-go"]["modelOverrides"]["qwen3.6-plus"]
        errors = _opencode_go_parity_errors(live, canonical)
        assert any("qwen3.6-plus" in e for e in errors), errors

    def test_missing_opencode_go_provider_is_detected(self):
        canonical = _load_canonical()
        live = copy.deepcopy(canonical)
        del live["providers"]["opencode-go"]
        errors = _opencode_go_parity_errors(live, canonical)
        assert errors == ["Live config missing opencode-go provider"]

    def test_thinking_format_mismatch_is_detected(self):
        canonical = _load_canonical()
        live = copy.deepcopy(canonical)
        live["providers"]["opencode-go"]["modelOverrides"]["qwen3.7-max"]["compat"][
            "thinkingFormat"
        ] = "none"
        errors = _opencode_go_parity_errors(live, canonical)
        assert any("qwen3.7-max thinkingFormat mismatch" in e for e in errors), errors

    def test_thinking_level_map_mismatch_is_detected(self):
        canonical = _load_canonical()
        live = copy.deepcopy(canonical)
        live["providers"]["opencode"]["modelOverrides"]["qwen3.5-plus"][
            "thinkingLevelMap"
        ]["off"] = "off"
        errors = _opencode_parity_errors(live, canonical)
        assert any("qwen3.5-plus thinkingLevelMap mismatch" in e for e in errors), errors


@pytest.mark.skipif(
    not _RUN_LIVE_CONFIG_PARITY,
    reason=(
        "operator live-config parity is opt-in; set RUN_LIVE_CONFIG_PARITY=1 "
        "to compare ~/.pi/agent/models.json against the canonical overrides"
    ),
)
class TestLiveConfigParity:
    """Compare live ~/.pi/agent/models.json against canonical overrides.

    Opt-in operator verification (``RUN_LIVE_CONFIG_PARITY=1``): the live file
    is ambient, mutable state and is not a hermetic gate input.  The canonical
    contract and the comparison logic are covered by always-on tests.
    """

    def test_live_config_exists(self):
        """The live models.json should exist on the operator's machine."""
        if not _LIVE_MODELS_JSON.is_file():
            pytest.skip("Live ~/.pi/agent/models.json not found (skipping live parity)")

    def test_live_config_has_opencode_overrides(self):
        """Live config must have opencode modelOverrides for Qwen."""
        live = _load_live_models()
        if live is None:
            pytest.skip("Live models.json not found")

        providers = live.get("providers", {})
        assert "opencode" in providers, "Live config missing opencode provider"
        assert "modelOverrides" in providers["opencode"], (
            "Live config missing opencode.modelOverrides"
        )
        overrides = providers["opencode"]["modelOverrides"]
        for variant in ("qwen3.5-plus", "qwen3.6-plus"):
            assert variant in overrides, f"Live config missing {variant}"

    def test_live_config_has_opencode_go_overrides(self):
        """Live config must have opencode-go modelOverrides for Qwen."""
        live = _load_live_models()
        if live is None:
            pytest.skip("Live models.json not found")

        providers = live.get("providers", {})
        assert "opencode-go" in providers, "Live config missing opencode-go provider"
        overrides = providers["opencode-go"]["modelOverrides"]
        for variant in ("qwen3.6-plus", "qwen3.7-max", "qwen3.7-plus", "qwen3.8-max"):
            assert variant in overrides, f"Live config missing {variant}"

    def test_live_config_opencode_qwen35_thinking(self):
        """Live opencode qwen3.5-plus must have thinking config."""
        live = _load_live_models()
        if live is None:
            pytest.skip("Live models.json not found")

        model = live["providers"]["opencode"]["modelOverrides"]["qwen3.5-plus"]
        assert "thinkingLevelMap" in model

    def test_live_config_opencode_go_qwen_thinking_format(self):
        """Live opencode-go qwen models must have thinkingFormat."""
        live = _load_live_models()
        if live is None:
            pytest.skip("Live models.json not found")

        for variant in ("qwen3.6-plus", "qwen3.7-max", "qwen3.7-plus", "qwen3.8-max"):
            model = live["providers"]["opencode-go"]["modelOverrides"][variant]
            compat = model.get("compat", {})
            assert compat.get("thinkingFormat") == "qwen", (
                f"Live opencode-go {variant}: expected thinkingFormat=qwen"
            )

    def test_live_config_matches_canonical_opencode(self):
        """Live opencode overrides must match canonical."""
        canonical = _load_canonical()
        live = _load_live_models()
        if live is None:
            pytest.skip("Live models.json not found")

        expected = canonical["providers"]["opencode"]["modelOverrides"]
        actual = live["providers"]["opencode"]["modelOverrides"]
        for variant, expected_model in expected.items():
            actual_model = actual.get(variant)
            assert actual_model is not None, f"Live missing {variant}"
            assert actual_model.get("thinkingLevelMap") == expected_model.get(
                "thinkingLevelMap"
            ), f"Live {variant} thinkingLevelMap mismatch"

    def test_live_config_matches_canonical_opencode_go(self):
        """Live opencode-go overrides must match canonical."""
        canonical = _load_canonical()
        live = _load_live_models()
        if live is None:
            pytest.skip("Live models.json not found")

        errors = _opencode_go_parity_errors(live, canonical)
        assert not errors, "; ".join(errors)
