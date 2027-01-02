"""Contract tests for the post-change watchdog-terminal re-POST measurement.

LP-0MXQ2WU5H003BFA2 AC5: "No prefill_eta_exceeded release is followed by a
same-session local POST within 10 s in a post-change window."

The script under test
(``proxy/scripts/measure_watchdog_terminal_window.py``) pins that measurement
against the proxy log grammar so the committed window record is reproducible
instead of an ad-hoc ``/tmp`` script:

* a **release** is a ``lease_released … reason=prefill_eta_exceeded`` line;
* the **released request** is the prompt fingerprint on the paired
  ``local_eviction_after_acceptance … reason=prefill_eta_exceeded … prompt_fp=``
  line for the same session within 1 s;
* a **same-request local re-POST** (the AC5 violation) is a same-session
  ``local_dispatch_outcome … outcome=local_accepted`` with the *same*
  ``prompt_fp`` strictly after the release and at most 10 s later;
* a same-session local accept within the window with a *different*
  ``prompt_fp`` is a **new request** served under the prompt-scoped thrash
  cooldown (AC3) and is reported as context, never as a violation;
* a release with no paired fingerprint is counted ``unattributed`` — it is
  neither a silent pass nor a fabricated violation.
"""

from __future__ import annotations

import gzip
import importlib
import json
import sys
from datetime import datetime
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
START = datetime(2026, 12, 30, 12, 23, 0)
END = datetime(2027, 1, 1, 12, 23, 0)

SESSION = "herdr-1798729394-3525552-9339"
OTHER_SESSION = "audit-other-session"
FP_A = "a" * 64
FP_B = "b" * 64


def _module():
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    return importlib.import_module("measure_watchdog_terminal_window")


def _release(stamp: str, session: str = SESSION) -> str:
    return (
        f"2026-12-30 {stamp},026 - WARNING - lease_released session={session} "
        "reason=prefill_eta_exceeded endpoint=http://localhost:8080 "
        "elapsed_s=4.5 stalled_for_s=4.5"
    )


def _eviction(stamp: str, prompt_fp: str, session: str = SESSION) -> str:
    return (
        f"2026-12-30 {stamp},027 - ERROR - local_eviction_after_acceptance "
        f"session={session} reason=prefill_eta_exceeded estimated_tokens=18550 "
        f"new_tokens=0 eta_prefill_s=1.0 elapsed_s=4.5 slot_id=1 "
        f"llama_task_id=8198 endpoint=http://localhost:8080 prompt_fp={prompt_fp}"
    )


def _marker(stamp: str, session: str = SESSION) -> str:
    return (
        f"2026-12-30 {stamp},027 - INFO - local_dispatch_watchdog_terminal "
        f"session={session} reason=prefill_eta_exceeded turn=709fa08b markers=1 "
        "→ local terminal for this request; thrash cooldown armed"
    )


def _accept(stamp: str, prompt_fp: str, *, session: str = SESSION, turn: str = "68aa1176") -> str:
    return (
        f"2026-12-30 {stamp},798 - INFO - local_dispatch_outcome "
        f"session={session} prompt_fp={prompt_fp} outcome=local_accepted "
        "endpoint=http://localhost:8080 client_ip=192.168.0.191 "
        f"client_ip_source=direct client_port=64711 turn={turn}"
    )


def _one_release_log(*extra: str, session: str = SESSION) -> list[str]:
    lines = [
        _release("12:32:27", session),
        _eviction("12:32:27", FP_A, session),
        _marker("12:32:27", session),
    ]
    lines.extend(extra)
    return lines


def test_new_request_local_accept_within_window_is_context_not_violation():
    module = _module()
    report = module.analyse_lines(
        _one_release_log(_accept("12:32:33", FP_B)),
        START,
        END,
    )
    assert report["releases_total"] == 1
    assert report["releases_with_terminal_marker"] == 1
    assert report["releases_unattributed"] == 0
    assert report["same_request_repost_count"] == 0
    assert report["new_request_local_accepts"] == 1
    assert report["zero_same_request_reposts"] is True


def test_same_request_repost_within_window_is_a_violation():
    module = _module()
    report = module.analyse_lines(
        _one_release_log(_accept("12:32:29", FP_A)),
        START,
        END,
    )
    assert report["same_request_repost_count"] == 1
    assert report["zero_same_request_reposts"] is False
    violation = report["same_request_reposts"][0]
    assert violation["session"] == SESSION
    assert violation["prompt_fp"] == FP_A
    assert violation["gap_seconds"] == pytest.approx(2.772, abs=0.01)
    assert violation["turn"] == "68aa1176"


def test_repost_window_boundary_is_inclusive_then_exclusive():
    module = _module()
    at_boundary = module.analyse_lines(_one_release_log(_accept("12:32:37", FP_A)), START, END)
    # release at 12:32:27.026; accept at 12:32:37.798 is 10.772 s later (> 10 s)
    assert at_boundary["same_request_repost_count"] == 0
    just_inside = module.analyse_lines(
        [
            _release("12:32:27"),
            _eviction("12:32:27", FP_A),
            _marker("12:32:27"),
            _accept("12:32:36", FP_A),
        ],
        START,
        END,
    )
    # accept at 12:32:36.798 is 9.772 s later (<= 10 s)
    assert just_inside["same_request_repost_count"] == 1


def test_other_session_same_prompt_is_not_a_violation():
    module = _module()
    report = module.analyse_lines(
        _one_release_log(_accept("12:32:29", FP_A, session=OTHER_SESSION)),
        START,
        END,
    )
    assert report["same_request_repost_count"] == 0
    assert report["new_request_local_accepts"] == 0


def test_release_without_paired_fingerprint_is_unattributed():
    module = _module()
    lines = [
        _release("12:32:27"),
        _marker("12:32:27"),
        _accept("12:32:29", FP_A),
    ]
    report = module.analyse_lines(lines, START, END)
    assert report["releases_total"] == 1
    assert report["releases_unattributed"] == 1
    assert report["same_request_repost_count"] == 0


def test_window_boundaries_exclude_outside_releases_but_scan_trailing_accepts():
    module = _module()
    lines = [
        # before the window — ignored
        _release("12:22:59"),
        _eviction("12:22:59", FP_A),
        _marker("12:22:59"),
        # inside the window, near the end: accept 5 s after the release (inside window + 10 s)
        "2027-01-01 12:22:59,000 - WARNING - lease_released session="
        f"{SESSION} reason=prefill_eta_exceeded endpoint=http://localhost:8080",
        "2027-01-01 12:22:59,001 - ERROR - local_eviction_after_acceptance "
        f"session={SESSION} reason=prefill_eta_exceeded prompt_fp={FP_A}",
        "2027-01-01 12:22:59,001 - INFO - local_dispatch_watchdog_terminal "
        f"session={SESSION} reason=prefill_eta_exceeded turn=t1 markers=1",
        "2027-01-01 12:23:04,000 - INFO - local_dispatch_outcome "
        f"session={SESSION} prompt_fp={FP_A} outcome=local_accepted turn=t2",
        # after the window — ignored
        "2027-01-01 12:23:00,000 - WARNING - lease_released session="
        f"{SESSION} reason=prefill_eta_exceeded endpoint=http://localhost:8080",
        "2027-01-01 12:23:00,001 - ERROR - local_eviction_after_acceptance "
        f"session={SESSION} reason=prefill_eta_exceeded prompt_fp={FP_B}",
    ]
    report = module.analyse_lines(lines, START, END)
    assert report["releases_total"] == 1
    assert report["same_request_repost_count"] == 1


def test_analyse_paths_reads_plain_and_gzip_logs(tmp_path):
    module = _module()
    plain = tmp_path / "proxy.log.2026-12-30_12"
    plain.write_text("\n".join(_one_release_log(_accept("12:32:29", FP_A))) + "\n")
    gz = tmp_path / "proxy.log.2026-12-30_18.gz"
    with gzip.open(gz, "wt", encoding="utf-8") as handle:
        handle.write("\n".join(_one_release_log(session=OTHER_SESSION)) + "\n")

    report = module.analyse_paths([plain, gz], START, END)
    assert report["releases_total"] == 2
    assert report["same_request_repost_count"] == 1
    assert report["zero_same_request_reposts"] is False


def test_cli_json_and_text_output(tmp_path, capsys):
    module = _module()
    log = tmp_path / "proxy.log"
    log.write_text("\n".join(_one_release_log(_accept("12:32:33", FP_B))) + "\n")
    args = [
        "--log",
        str(log),
        "--start",
        "2026-12-30 12:23:00",
        "--end",
        "2027-01-01 12:23:00",
    ]

    assert module.main(args + ["--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["releases_total"] == 1
    assert payload["zero_same_request_reposts"] is True

    assert module.main(args) == 0
    text = capsys.readouterr().out
    assert "same_request_repost_count: 0" in text
    assert "releases_total: 1" in text
