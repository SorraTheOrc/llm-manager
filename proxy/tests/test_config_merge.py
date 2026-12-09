"""Config-merge tests.

The fast/cheap mode-overlay system (``config-fast.yaml`` / ``config-cheap.yaml``)
was removed with the mode axis (LP-0MVDT94F0003VHUA AC4): ``config.yaml`` is
the single authoritative config and ``load_config()`` no longer consults a
persisted mode or the ``LLAMA_PROXY_CONFIG`` overlay selection. This suite
pins the deep-merge primitive (still used for custom overlays) and the
simplified load path.

The golden merged-config fixtures (``merged_config_fast.json``,
``merged_config_cheap.json``, ``prededup_raw_*.json``) were deleted with the
golden suite: they copied the whole shipped config, so retuning a single value
(``sibling_fallback_cooldown_seconds`` 600 -> 300, commit 4e926e7c) desynced
them and failed 12 golden tests (LP-0MUYQ6CYZ0083X38). Shipped tuning is now
pinned as an invariant (``TestShippedSiblingFallbackTuning``), not as a frozen
copy of ``config.yaml``, so future retuning cannot resurface that drift.
"""

import json
import logging

import pytest
import yaml
from proxy.config_merge import deep_merge

# ---------------------------------------------------------------------------
# F1: deep_merge primitive
# ---------------------------------------------------------------------------


class TestDeepMerge:
    def test_returns_new_dict_not_base(self):
        result = deep_merge({}, {})
        assert result == {}
        base = {"a": 1}
        result = deep_merge(base, {})
        assert result == {"a": 1}
        assert result is not base

    def test_empty_overlay_inherits_base(self):
        assert deep_merge({"a": 1}, {}) == {"a": 1}

    def test_empty_base_yields_overlay(self):
        assert deep_merge({}, {"a": 1}) == {"a": 1}

    def test_overlay_scalar_overrides_base_scalar(self):
        assert deep_merge({"a": 1}, {"a": 2}) == {"a": 2}

    def test_missing_overlay_key_inherits_from_base(self):
        assert deep_merge({"a": 1, "b": 2}, {"a": 9}) == {"a": 9, "b": 2}

    def test_recursive_merge_at_arbitrary_depth(self):
        base = {"server": {"timeout": 30, "nested": {"x": 1}}}
        overlay = {"server": {"timeout": 45, "nested": {"y": 2}}}
        assert deep_merge(base, overlay) == {
            "server": {"timeout": 45, "nested": {"x": 1, "y": 2}},
        }

    def test_overlay_only_branch_is_added(self):
        assert deep_merge({}, {"server": {"new": 1}}) == {"server": {"new": 1}}

    def test_dict_over_scalar_replaces_whole_subtree(self):
        assert deep_merge({"a": 1}, {"a": {"b": 2}}) == {"a": {"b": 2}}

    def test_scalar_over_dict_replaces_whole_subtree(self):
        assert deep_merge({"a": {"b": 2}}, {"a": 1}) == {"a": 1}

    def test_overlay_list_replaces_base_list_wholesale(self):
        base = {"server": {"list": [1, 2, 3]}}
        overlay = {"server": {"list": [9]}}
        assert deep_merge(base, overlay) == {"server": {"list": [9]}}

    def test_overlay_list_is_copied_not_aliased(self):
        overlay = {"server": {"list": [9]}}
        result = deep_merge({}, overlay)
        result["server"]["list"].append(10)
        assert overlay["server"]["list"] == [9]

    def test_none_overlay_value_replaces(self):
        assert deep_merge({"a": 1}, {"a": None}) == {"a": None}

    def test_inputs_are_never_mutated(self):
        base = {"a": {"b": 1}}
        overlay = {"a": {"c": 2}}
        deep_merge(base, overlay)
        assert base == {"a": {"b": 1}}
        assert overlay == {"a": {"c": 2}}

    def test_mutating_result_does_not_affect_inputs(self):
        base = {"a": {"b": 1}}
        result = deep_merge(base, {})
        result["a"]["b"] = 99
        assert base == {"a": {"b": 1}}

    @pytest.mark.parametrize("bad", [None, [], "x", 5])
    def test_non_dict_base_raises_type_error(self, bad):
        with pytest.raises(TypeError):
            deep_merge(bad, {})

    @pytest.mark.parametrize("bad", [None, [], "x", 5])
    def test_non_dict_overlay_raises_type_error(self, bad):
        with pytest.raises(TypeError):
            deep_merge({}, bad)


# ---------------------------------------------------------------------------
# F2: load_config() — single authoritative base config
# ---------------------------------------------------------------------------


def _read_yaml(path):
    with open(path) as fh:
        return yaml.safe_load(fh)


def _base_config():
    from proxy.priority import proxy_dir

    return _read_yaml(proxy_dir() / "config.yaml")


class TestLoadConfig:
    """``load_config()`` resolves the base ``config.yaml`` directly; the
    mode overlays and ``LLAMA_PROXY_CONFIG`` selection are gone."""

    def test_no_path_loads_base_config(self):
        from proxy.utils import load_config

        cfg = load_config()
        assert cfg == _base_config()
        assert cfg["server"]["session_slot_pool_size"] == 2

    def test_explicit_path_loads_that_file_raw(self, monkeypatch, tmp_path):
        from proxy.utils import load_config

        custom = tmp_path / "other.yaml"
        custom.write_text("server:\n  timeout_keep_alive: 7\n", encoding="utf-8")
        cfg = load_config(config_path=str(custom))
        assert cfg == {"server": {"timeout_keep_alive": 7}}

    def test_validation_runs_once(self, monkeypatch):
        import proxy.utils as utils

        calls = []
        monkeypatch.setattr(
            utils, "_validate_prompt_configs", lambda cfg: calls.append("prompt")
        )
        monkeypatch.setattr(
            utils, "_validate_chain_hold_config", lambda cfg: calls.append("chain")
        )
        monkeypatch.setattr(
            utils, "_validate_compaction_config", lambda cfg: calls.append("compaction")
        )

        utils.load_config()

        assert calls == ["prompt", "chain", "compaction"]

    def test_returns_a_dict(self):
        from proxy.utils import load_config

        assert isinstance(load_config(), dict)


class TestLoadMergedConfig:
    """``load_merged_config`` still honours a custom overlay (backward
    compatibility for consumers that supply one)."""

    def test_overlay_merges_onto_base(self, tmp_path):
        from proxy.utils import load_merged_config

        overlay_path = tmp_path / "custom-overlay.yaml"
        overlay_path.write_text(
            "server:\n  timeout_keep_alive: 7\n", encoding="utf-8"
        )
        cfg = load_merged_config(str(overlay_path))
        assert cfg["server"]["timeout_keep_alive"] == 7
        assert cfg["server"]["startup_ramp"] == _base_config()["server"]["startup_ramp"]

    def test_base_itself_returns_base(self):
        from proxy.priority import proxy_dir
        from proxy.utils import load_merged_config

        cfg = load_merged_config(str(proxy_dir() / "config.yaml"))
        assert cfg == _base_config()

    def test_missing_overlay_falls_back_to_base(self, tmp_path, caplog):
        from proxy.utils import load_merged_config

        missing = tmp_path / "does-not-exist.yaml"
        with caplog.at_level(logging.WARNING, logger="llama-proxy"):
            cfg = load_merged_config(str(missing))
        assert cfg == _base_config()
        assert any("does-not-exist.yaml" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------------------
# Restart signature helper
# ---------------------------------------------------------------------------


class TestMergedConfigSha256:
    def test_deterministic_and_formatting_agnostic(self, tmp_path):
        from proxy.config_merge import merged_config_sha256

        base = tmp_path / "a.yaml"
        base.write_text("server:\n  x: 1\n", encoding="utf-8")
        overlay = tmp_path / "o.yaml"
        overlay.write_text("server:\n  y: 2\n", encoding="utf-8")

        h1 = merged_config_sha256(str(base), str(overlay))
        h2 = merged_config_sha256(str(base), str(overlay))
        assert h1 == h2
        assert len(h1) == 64

    def test_base_alone_hashes_stable(self, tmp_path):
        from proxy.config_merge import merged_config_sha256
        from proxy.priority import proxy_dir

        base = str(proxy_dir() / "config.yaml")
        assert merged_config_sha256(base, base) == merged_config_sha256(base, base)

    def test_models_ini_is_part_of_the_signature(self, tmp_path):
        """D1: editing a preset must change the signature (LP-0MVZ810NG008A3EW).

        The preset file sits next to the proxy directory (``<repo>/models.ini``)
        and is discovered from ``base_path``, so both the shell read path and
        the Python write path hash the same file without one side having to
        pass it explicitly.
        """
        from proxy.config_merge import merged_config_sha256

        proxy_dir = tmp_path / "proxy"
        proxy_dir.mkdir()
        base = proxy_dir / "config.yaml"
        base.write_text("server:\n  x: 1\n", encoding="utf-8")
        models_ini = tmp_path / "models.ini"
        models_ini.write_text(
            "[global]\nngl=99\n\n[Qwen3]\nhf-repo=unsloth/Qwen3.6-35B-A3B-GGUF:Q5_K_M\n",
            encoding="utf-8",
        )

        with_big_model = merged_config_sha256(base, base)

        # The operator mitigation of 2026-11-02: remove the extra preset.
        models_ini.write_text("[global]\nngl=99\n", encoding="utf-8")
        without_big_model = merged_config_sha256(base, base)

        assert with_big_model != without_big_model, (
            "a models.ini preset change left the restart signature unchanged, so "
            "the launcher would preserve a llama-server with a stale preset list"
        )

    def test_absent_models_ini_changes_nothing(self, tmp_path):
        """A deployment without presets keeps the historical hash."""
        from proxy.config_merge import merged_config_sha256

        proxy_dir = tmp_path / "proxy"
        proxy_dir.mkdir()
        base = proxy_dir / "config.yaml"
        base.write_text("server:\n  x: 1\n", encoding="utf-8")

        assert merged_config_sha256(base, base) == merged_config_sha256(
            base, base, models_ini_path=tmp_path / "absent.ini"
        )

    def test_explicit_models_ini_path_is_hashed(self, tmp_path):
        from proxy.config_merge import merged_config_sha256

        proxy_dir = tmp_path / "proxy"
        proxy_dir.mkdir()
        base = proxy_dir / "config.yaml"
        base.write_text("server:\n  x: 1\n", encoding="utf-8")
        presets = tmp_path / "elsewhere.ini"
        presets.write_text("[qwen3]\nctx-size=65536\n", encoding="utf-8")

        assert merged_config_sha256(
            base, base, models_ini_path=presets
        ) != merged_config_sha256(base, base)


# ---------------------------------------------------------------------------
# Shipped sibling-fallback tuning invariants (LP-0MUYQ6CYZ0083X38)
# ---------------------------------------------------------------------------


class TestShippedSiblingFallbackTuning:
    """Pin the shipped ``sibling_fallback_*`` tuning as invariants.

    The deleted golden fixtures froze a full copy of ``config.yaml``, so a
    retune of ``sibling_fallback_cooldown_seconds`` (600 -> 300, commit
    4e926e7c) failed 12 golden tests even though the shipped behaviour was
    correct. These asserts instead verify the documented contract from
    ``config.yaml``: the extended quarantine outlives the Tier-2
    ``provider_cooldown_seconds``, and the runtime helper honours the shipped
    value through the nested ``server`` key.
    """

    def test_cooldown_exceeds_provider_cooldown(self):
        from proxy.utils import load_config

        server = load_config()["server"]
        cooldown = server["sibling_fallback_cooldown_seconds"]
        provider_cooldown = server.get("provider_cooldown_seconds", 60)

        assert cooldown > provider_cooldown, (
            "sibling_fallback_cooldown_seconds must outlive the Tier-2 "
            "provider_cooldown_seconds so a quarantined gateway stays "
            "skipped across cross-request retry cycles (config.yaml docs)"
        )

    def test_shipped_value_is_respected_by_runtime_helper(self):
        from proxy.provider import _get_sibling_fallback_cooldown_seconds
        from proxy.utils import load_config

        cfg = load_config()
        shipped = cfg["server"]["sibling_fallback_cooldown_seconds"]

        assert _get_sibling_fallback_cooldown_seconds(cfg) == float(shipped)
