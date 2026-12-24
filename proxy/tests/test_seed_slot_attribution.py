"""Every seed outcome names the snapshot file it resolved (LP-0MVTFITHI00948Y5).

`missing_sidecar` recorded `stored_messages=0` by design and logged neither the
resolved `slot_<session>.bin` nor its sidecar, so the remaining per-session cause
could only be inferred by reading code. One extra field fixes that.
"""

from __future__ import annotations

import logging

import pytest

from proxy import slot_cache_ratio


def _line(caplog):
    return caplog.text


def _seed(tmp_path, caplog, *, sidecar: bool, outcome_kwargs=None):
    """Create a slot file (optionally with a sidecar) and run one seed."""
    slot = tmp_path / "slot_abc.bin"
    slot.write_bytes(b"x" * 16)
    if sidecar:
        slot_cache_ratio.write_slot_ratio_sidecar(
            slot,
            session_id="sess-1",
            model="Qwen",
            cached_tokens=1000,
            prompt_tokens=1000,
            messages=[{"role": "user", "content": "hi"}],
        )
    return slot


def test_found_names_the_resolved_slot_basename(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="llama-proxy.provider")
    slot = _seed(tmp_path, caplog, sidecar=True)

    slot_cache_ratio.log_seed_outcome(
        slot_cache_ratio.OUTCOME_FOUND,
        session_id="sess-1",
        model_name="Qwen",
        stored_messages=1,
        incoming_messages=1,
        age_s=0,
        cached_ratio=0.9,
        slot=str(slot),
    )

    text = _line(caplog)
    assert "slot=slot_abc.bin" in text
    assert "cached_ratio=0.90" in text
    # The field is appended LAST so existing parsers keep matching.
    assert text.strip().endswith("slot=slot_abc.bin")


def test_an_absolute_path_never_reaches_the_log(caplog):
    caplog.set_level(logging.INFO, logger="llama-proxy.provider")

    slot_cache_ratio.log_seed_outcome(
        slot_cache_ratio.OUTCOME_MISSING_SIDECAR,
        session_id="sess-1",
        model_name="Qwen",
        incoming_messages=3,
        slot="/home/rgardler/projects/llm/slot-cache/slot_abc.bin",
    )

    text = _line(caplog)
    assert "slot=slot_abc.bin" in text
    assert "/home/rgardler" not in text


def test_no_slot_means_no_field(caplog):
    caplog.set_level(logging.INFO, logger="llama-proxy.provider")

    slot_cache_ratio.log_seed_outcome(
        slot_cache_ratio.OUTCOME_MISSING_SIDECAR,
        session_id="sess-1",
        model_name="Qwen",
        incoming_messages=3,
    )

    assert "slot=" not in _line(caplog)


def test_the_existing_field_order_is_unchanged(caplog):
    caplog.set_level(logging.INFO, logger="llama-proxy.provider")

    slot_cache_ratio.log_seed_outcome(
        slot_cache_ratio.OUTCOME_EXPIRED,
        session_id="sess-1",
        model_name="Qwen",
        stored_messages=2,
        incoming_messages=4,
        age_s=900,
        cached_ratio=0.5,
        slot="slot_x.bin",
    )

    text = _line(caplog).strip()
    order = [f.split("=")[0] for f in text.split() if "=" in f]
    assert order[:7] == [
        "outcome",
        "session",
        "model",
        "stored_messages",
        "incoming_messages",
        "age_s",
        "cached_ratio",
    ]
    assert order[-1] == "slot"


@pytest.mark.parametrize(
    "outcome_name",
    [  # the CONSTANT NAMES, because the AST carries names, not values
        "OUTCOME_MISSING_SIDECAR",
        "OUTCOME_MISSING_SNAPSHOT",
        "OUTCOME_EXPIRED",
        "OUTCOME_MODEL_MISMATCH",
        "OUTCOME_PREFIX_MISMATCH",
        "OUTCOME_EMPTY_RATIO",
        "OUTCOME_FOUND",
    ],
)
def test_every_branch_passes_the_resolved_slot(outcome_name):
    """Each call site in the seed path supplies ``slot=`` (AC3).

    Parsed as AST rather than searched as text: the outcome constant also appears
    in the ``SEED_OUTCOMES`` tuple, and a substring search cannot tell a call site
    from that declaration.
    """
    import ast
    from pathlib import Path

    source = (Path(__file__).resolve().parents[1] / "proxy" / "slot_cache_ratio.py").read_text()
    tree = ast.parse(source)
    sites = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "log_seed_outcome"
        and node.args
        and isinstance(node.args[0], ast.Name)
        and node.args[0].id == outcome_name
    ]
    assert sites, f"no log_seed_outcome call for {outcome_name}"
    for node in sites:
        assert any(kw.arg == "slot" for kw in node.keywords), outcome_name
