#!/usr/bin/env python3
"""Tests for scripts/attribute_missing_sidecar.py (LP-0MVVI8TEU006KTOZ).

The script is the reproducible AC1 evidence for the writer-side sidecar gap:
it pins which save path (router vs eviction) produced each ``missing_sidecar``
snapshot in a window, with counts. These tests feed synthetic proxy-log lines
covering router saves, eviction saves (including the new unpaired-save skip),
window boundaries, ``.gz`` input and the empty-window case.
"""

import gzip
import json
import os
import subprocess
import sys

SCRIPT = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "scripts", "attribute_missing_sidecar.py")
)

WINDOW = "2026-10-29T12:58:32,2026-10-30T12:58:32"

# Inside the window unless noted. Session prefixes are 8 chars, as logged.
LINES = [
    # A router save for session 01a187be, then a seed after it -> router.
    "2026-10-29 13:00:00,000 - INFO - slot_save success session=01a187be slot=1",
    "2026-10-29 13:00:05,000 - INFO - slot_ratio_seed outcome=missing_sidecar session=01a187be model=Qwen3 stored_messages=0 incoming_messages=42 age_s=0 cached_ratio=0.00",
    # An eviction save for session audit-AH, then a seed after it -> eviction.
    "2026-10-29 14:00:00,000 - INFO - slot_save session=audit-AH slot=0 reason=tenancy_lease_expired saved=True source=eviction",
    "2026-10-29 14:00:09,000 - INFO - slot_ratio_seed outcome=missing_sidecar session=audit-AH model=Qwen3 stored_messages=0 incoming_messages=55 age_s=0 cached_ratio=0.00",
    # A seed with no save in the window -> no-save-in-window.
    "2026-10-29 15:00:00,000 - INFO - slot_ratio_seed outcome=missing_sidecar session=orphan22 model=Qwen3 stored_messages=0 incoming_messages=10 age_s=0 cached_ratio=0.00",
    # A pre-fix eviction save *failure* is counted separately from a success.
    "2026-10-30 09:30:00,000 - WARNING - slot_save session=audit-MS slot=1 reason=tenancy_lease_expired saved=False source=eviction",
    # Other outcomes must not be attributed.
    "2026-10-30 10:00:00,000 - INFO - slot_ratio_seed outcome=missing_snapshot session=01a187be model=Qwen3 stored_messages=4 incoming_messages=42 age_s=8 cached_ratio=0.00",
    # A slot_busy persistence skip.
    "2026-10-30 11:00:00,000 - INFO - slot persistence skipped session=01a187be slot=0 reason=slot_busy active_sessions=2",
    # Outside the window on both sides.
    "2026-10-29 12:00:00,000 - INFO - slot_ratio_seed outcome=missing_sidecar session=before00 model=Qwen3 stored_messages=0 incoming_messages=1 age_s=0 cached_ratio=0.00",
    "2026-10-30 13:00:00,000 - INFO - slot_ratio_seed outcome=missing_sidecar session=after000 model=Qwen3 stored_messages=0 incoming_messages=1 age_s=0 cached_ratio=0.00",
]


def _write(tmp_path, lines, name="proxy.log.2026-10-29_13"):
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _run(args, tmp_path):
    return subprocess.run(
        [sys.executable, SCRIPT] + args,
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
    )


def _json_report(tmp_path):
    result = _run(["--log-dir", str(tmp_path), "--window", WINDOW, "--json"], tmp_path)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_attributes_each_missing_sidecar_to_its_write_path(tmp_path):
    _write(tmp_path, LINES)

    report = _json_report(tmp_path)

    assert report["missing_sidecar_seeds"] == 3
    assert report["missing_sidecar_attribution"] == {
        "eviction": 1,
        "no-save-in-window": 1,
        "router": 1,
    }
    assert report["sessions"] == {
        "01a187be": {"router": 1},
        "audit-AH": {"eviction": 1},
        "orphan22": {"no-save-in-window": 1},
    }


def test_tallies_outcomes_saves_and_skips(tmp_path):
    _write(tmp_path, LINES)

    report = _json_report(tmp_path)

    assert report["seed_outcomes"] == {"missing_sidecar": 3, "missing_snapshot": 1}
    assert report["successful_saves"] == {"eviction": 1, "router": 1}
    assert report["persistence_skips"] == {
        "eviction_save_failed": 1,
        "slot_busy": 1,
    }


def test_out_of_window_lines_are_excluded(tmp_path):
    _write(tmp_path, LINES)

    report = _json_report(tmp_path)

    assert "before00" not in report["sessions"]
    assert "after000" not in report["sessions"]


def test_most_recent_save_wins(tmp_path):
    _write(
        tmp_path,
        [
            "2026-10-29 13:00:00,000 - INFO - slot_save success session=01a187be slot=1",
            "2026-10-29 13:10:00,000 - INFO - slot_save session=01a187be slot=1 reason=eviction saved=True source=eviction",
            "2026-10-29 13:20:00,000 - INFO - slot_ratio_seed outcome=missing_sidecar session=01a187be model=Qwen3 stored_messages=0 incoming_messages=4 age_s=0 cached_ratio=0.00",
        ],
    )

    report = _json_report(tmp_path)

    assert report["missing_sidecar_attribution"] == {"eviction": 1}


def test_gz_logs_are_read(tmp_path):
    path = tmp_path / "proxy.log.2026-10-29_12.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write("\n".join(LINES) + "\n")

    report = _json_report(tmp_path)

    assert report["missing_sidecar_seeds"] == 3


def test_empty_window_is_a_zero_report(tmp_path):
    _write(tmp_path, [])

    result = _run(["--log-dir", str(tmp_path), "--window", WINDOW], tmp_path)
    assert result.returncode == 0
    assert "missing_sidecar attribution: {} (total 0 across 0 sessions)" in result.stdout


def test_text_output_summarises_the_attribution(tmp_path):
    _write(tmp_path, LINES)

    result = _run(["--log-dir", str(tmp_path), "--window", WINDOW], tmp_path)

    assert result.returncode == 0
    assert "'eviction': 1" in result.stdout
    assert "'router': 1" in result.stdout


def test_invalid_window_is_rejected(tmp_path):
    result = _run(["--log-dir", str(tmp_path), "--window", "not-a-window"], tmp_path)

    assert result.returncode == 2
    assert "window" in result.stderr.lower()


def test_missing_log_dir_fails(tmp_path):
    result = _run(
        ["--log-dir", str(tmp_path / "nope"), "--window", WINDOW], tmp_path
    )

    assert result.returncode == 1
    assert "log directory not found" in result.stderr


# --- Convertibility classification (LP-0MXB3EHKJ004D3YL) -------------------
#
# A ``missing_sidecar`` seed is *convertible* when its attributed save had a
# trustworthy count at save time (no ``slot_sidecar_write_skipped
# reason=no_trustworthy_count`` line accompanied that save), and *structurally
# unconvertible* when the writer skipped for lack of a trustworthy count or
# when there was no save to convert.

CONVERTIBILITY_LINES = [
    # Router save with a trustworthy count (no skip) -> convertible.
    "2026-10-29 13:00:00,000 - INFO - slot_save success session=01a187be slot=1",
    "2026-10-29 13:00:05,000 - INFO - slot_ratio_seed outcome=missing_sidecar session=01a187be model=Qwen3 stored_messages=0 incoming_messages=42 age_s=0 cached_ratio=0.00",
    # Eviction save that logged the no-trustworthy-count skip -> unconvertible.
    "2026-10-29 14:00:00,000 - INFO - slot_save session=audit-AH slot=0 reason=tenancy_lease_expired saved=True source=eviction",
    "2026-10-29 14:00:00,000 - INFO - slot_sidecar_write_skipped reason=no_trustworthy_count source=eviction pairing=no_sidecar_source session=audit-AH slot=0 model=Qwen3",
    "2026-10-29 14:00:09,000 - INFO - slot_ratio_seed outcome=missing_sidecar session=audit-AH model=Qwen3 stored_messages=0 incoming_messages=55 age_s=0 cached_ratio=0.00",
    # Eviction save with a trustworthy count -> convertible.
    "2026-10-29 14:30:00,000 - INFO - slot_save session=audit-PH slot=0 reason=tenancy_lease_expired saved=True source=eviction",
    "2026-10-29 14:30:09,000 - INFO - slot_ratio_seed outcome=missing_sidecar session=audit-PH model=Qwen3 stored_messages=0 incoming_messages=55 age_s=0 cached_ratio=0.00",
    # Router save that logged the 0-token fallback skip -> unconvertible.
    "2026-10-29 16:00:00,000 - INFO - slot_save success session=01a19aaa slot=1",
    "2026-10-29 16:00:00,000 - INFO - slot_sidecar_write_skipped reason=no_trustworthy_count source=router session=01a19aaa slot=1 model=Qwen3",
    "2026-10-29 16:00:09,000 - INFO - slot_ratio_seed outcome=missing_sidecar session=01a19aaa model=Qwen3 stored_messages=0 incoming_messages=8 age_s=0 cached_ratio=0.00",
    # No save in the window -> structurally unconvertible.
    "2026-10-29 15:00:00,000 - INFO - slot_ratio_seed outcome=missing_sidecar session=orphan22 model=Qwen3 stored_messages=0 incoming_messages=10 age_s=0 cached_ratio=0.00",
    # A found seed sits in the hit-rate denominator but is not convertible.
    "2026-10-29 17:00:00,000 - INFO - slot_ratio_seed outcome=found session=01a1beef model=Qwen3 stored_messages=12 incoming_messages=14 age_s=30 cached_ratio=0.50",
]


def test_convertibility_classifies_each_bucket(tmp_path):
    _write(tmp_path, CONVERTIBILITY_LINES)

    report = _json_report(tmp_path)

    convertibility = report["missing_sidecar_convertibility"]
    assert convertibility["convertible"] == 2
    assert convertibility["structurally_unconvertible"] == 3
    assert convertibility["by_bucket"] == {
        "eviction": {"convertible": 1, "structurally_unconvertible": 1},
        "no-save-in-window": {"convertible": 0, "structurally_unconvertible": 1},
        "router": {"convertible": 1, "structurally_unconvertible": 1},
    }
    assert convertibility["by_mechanism"] == {
        "eviction_no_trustworthy_count": 1,
        "eviction_pairing": 1,
        "no_save_in_window": 1,
        "router_pairing": 1,
        "router_zero_token_fallback": 1,
    }
    # Every attributed seed is classified exactly once.
    assert (
        convertibility["convertible"]
        + convertibility["structurally_unconvertible"]
        == report["missing_sidecar_seeds"]
    )


def test_seed_hit_rate_projection_uses_convertible_gain(tmp_path):
    _write(tmp_path, CONVERTIBILITY_LINES)

    report = _json_report(tmp_path)

    assert report["seed_outcomes"] == {"found": 1, "missing_sidecar": 5}
    rate = report["seed_hit_rate"]
    assert rate["window_seed_lookups"] == 6
    assert rate["found"] == 1
    assert rate["hit_rate"] == round(1 / 6, 6)
    assert rate["convertible_gain"] == 2
    assert rate["projected_hit_rate"] == round(3 / 6, 6)
    assert rate["target"] == 0.9
    assert rate["shortfall_pp"] == 40.0


# The hit-rate denominator is not a hand-written constant: it is the sum of
# every ``slot_ratio_seed outcome=…`` line in the window. A fixture with one of
# each decisive outcome pins that the four buckets the item names
# (found / missing_sidecar / missing_snapshot / prefix_mismatch) all land in the
# denominator and add up to the window total.
SEED_ACCOUNTING_LINES = [
    "2026-10-29 13:00:00,000 - INFO - slot_ratio_seed outcome=found session=aaaa1111 model=Qwen3 stored_messages=12 incoming_messages=14 age_s=30 cached_ratio=0.50",
    "2026-10-29 13:00:05,000 - INFO - slot_ratio_seed outcome=missing_sidecar session=bbbb2222 model=Qwen3 stored_messages=0 incoming_messages=42 age_s=0 cached_ratio=0.00",
    "2026-10-29 13:00:09,000 - INFO - slot_ratio_seed outcome=missing_snapshot session=cccc3333 model=Qwen3 stored_messages=40 incoming_messages=119 age_s=100 cached_ratio=0.00",
    "2026-10-29 13:00:12,000 - INFO - slot_ratio_seed outcome=prefix_mismatch session=dddd4444 model=Qwen3 stored_messages=80 incoming_messages=40 age_s=120 cached_ratio=0.00",
]


def test_seed_hit_rate_denominator_is_the_window_total(tmp_path):
    """Every outcome is a lookup; the denominator is their sum, not a guess.

    The ``>= 90 %`` target is only meaningful if ``hit_rate`` divides the
    ``found`` count by *every* seed decision in the window. This fixed fixture
    holds one found, two lookup failures and one guard rejection, so the
    denominator must be 4 and the hit rate 0.25 — computed by the script from
    the log lines, never entered by hand.
    """
    _write(tmp_path, SEED_ACCOUNTING_LINES)

    report = _json_report(tmp_path)

    assert report["seed_outcomes"] == {
        "found": 1,
        "missing_sidecar": 1,
        "missing_snapshot": 1,
        "prefix_mismatch": 1,
    }
    rate = report["seed_hit_rate"]
    assert rate["window_seed_lookups"] == 4
    assert rate["window_seed_lookups"] == sum(report["seed_outcomes"].values())
    assert rate["found"] == 1
    assert rate["hit_rate"] == round(1 / 4, 6)


def test_skip_evidence_is_reported_per_source(tmp_path):
    _write(tmp_path, CONVERTIBILITY_LINES)

    report = _json_report(tmp_path)

    assert report["sidecar_write_skips"] == {
        "by_session": {
            "01a19aaa": {"router": 1},
            "audit-AH": {"eviction": 1},
        },
        "by_source": {"eviction": 1, "router": 1},
    }


def test_convertibility_keeps_pre_existing_output_keys(tmp_path):
    _write(tmp_path, LINES)

    report = _json_report(tmp_path)

    for key in (
        "window",
        "seed_outcomes",
        "successful_saves",
        "persistence_skips",
        "missing_sidecar_seeds",
        "missing_sidecar_attribution",
        "distinct_missing_sidecar_sessions",
        "sessions",
    ):
        assert key in report
    # The comparable attribution keys are unchanged by the classification.
    assert report["missing_sidecar_attribution"] == {
        "eviction": 1,
        "no-save-in-window": 1,
        "router": 1,
    }
