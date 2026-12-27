"""Every guard verdict names the session it priced.

LP-0MXNBG3AW009QDM6. `_idle_admission_budget_verdict` called
``record_guard_decision`` without ``session_id=``, so one of the three guard call
sites emitted ``session=unknown`` on 31 lines in the live log while the
surrounding lines for the same turn named the session. Every analysis joins on
``session=``, so those refusals were unattributable even though the data existed.

The test enumerates the call sites rather than pinning the one that was wrong:
the class of defect is "a new call site forgot an argument", and there will be a
fourth call site one day.
"""

from __future__ import annotations

import ast
import logging
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "proxy"))

from proxy.prefill_eta import AdmissionDecision  # noqa: E402

from proxy import prefill_eta  # noqa: E402

PROVIDER_PATH = REPO_ROOT / "proxy" / "proxy" / "provider.py"


def _guard_call_sites() -> list[ast.Call]:
    """Every ``record_guard_decision(...)`` call in ``provider.py``."""
    tree = ast.parse(PROVIDER_PATH.read_text(encoding="utf-8"))
    sites: list[ast.Call] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = getattr(func, "attr", None) or getattr(func, "id", None)
        if name == "record_guard_decision":
            sites.append(node)
    return sites


def test_the_call_sites_were_found():
    """A guard on an empty set proves nothing."""
    assert len(_guard_call_sites()) >= 3


def test_every_guard_call_site_names_the_session():
    """A new call site that forgets ``session_id=`` fails here, not in the log."""
    missing = [
        site.lineno
        for site in _guard_call_sites()
        if not any(kw.arg == "session_id" for kw in site.keywords)
    ]

    assert not missing, (
        "record_guard_decision call site(s) at line(s) "
        f"{missing} omit session_id= -- the verdict would log session=unknown "
        "and could not be joined to its own turn"
    )


def _decision() -> AdmissionDecision:
    return AdmissionDecision(
        admit=False,
        reason="prefill_budget_exceeded",
        eta_prefill_seconds=0.0,
        budget_seconds=30.0,
        policy="reject",
        calibrated=True,
        samples=10,
        new_tokens=120_000,
        budget_tokens=25_000,
    )


def test_the_line_carries_the_session_when_one_is_known(caplog):
    caplog.set_level(logging.INFO, logger="llama-proxy")
    prefill_eta.record_guard_decision(
        _decision(), session_id="herdr-123-456-789", model="Qwen"
    )

    assert "session=herdr-123-456-789" in caplog.text
    assert "session=unknown" not in caplog.text


def test_the_line_says_unknown_only_when_there_is_no_session(caplog):
    """Genuine absence must stay distinguishable from the defect."""
    caplog.set_level(logging.INFO, logger="llama-proxy")
    prefill_eta.record_guard_decision(_decision(), session_id=None, model="Qwen")

    assert "session=unknown" in caplog.text
