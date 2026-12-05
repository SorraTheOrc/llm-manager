"""Documentation-drift tests for contention-queue pacing vs admission.

LP-0MXAH5B3O001OW1W (child of LP-0MXAH53HX00693UZ). The *behaviour* of the
queue and the admission guard is unit-tested elsewhere; this module pins the
**operator-facing contract** that the number is consumed under two meanings:

* ``contention_queue_max_wait_seconds`` is the request queue-wait budget **and**
  the number published as ``prefill_budget_seconds``; a backlog dispatcher uses
  that published number as a *dispatch pacing* threshold, so lowering it also
  slows backlog dispatch;
* the proxy's own refusal bound is ``local_prefill_deadline_seconds``
  (``prefill_admission_budget_seconds``), so the ordering block reads as
  "pace here / refuse there";
* the intended end state is the proxy as the single admission authority via the
  dispatch-class probe, with consumer-side re-derivation deprecated but
  ``prefill_budget_seconds`` keeping its name and meaning for ever.

The shipped numbers are **derived** from ``proxy/config.yaml`` (and from the
resolvers the guard uses), never frozen as literals, so a deliberate retune
must update the prose and the test moves with it — it fails only when the prose
and the shipped configuration disagree.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from proxy import prefill_eta

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "proxy" / "config.yaml"
ROUTER_DOC = REPO_ROOT / "docs" / "llama-router.md"

#: The consumers that read the published pacing number. Named in both the
#: config comment and the router doc so an operator can find them.
PACING_CONSUMER = "evaluatePrefillPacing"
PACING_CONSUMER_FILE = "downtime-worker.idle.ts"

#: The ordering keys whose shipped values the prose must state. The second
#: element is the code default for keys that ship as defaults rather than as
#: explicit ``server:`` entries.
ORDERING_KEYS = (
    ("contention_queue_max_wait_seconds", 60.0),
    ("local_dispatch_queue_wait_budget_seconds", 45.0),
    ("local_prefill_deadline_seconds", 120.0),
    ("local_dispatch_first_byte_timeout_seconds", 840.0),
    ("local_dispatch_max_prefill_seconds", 900.0),
)


def _shipped_config() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def _server_config() -> dict:
    return _shipped_config()["server"]


def _collapse(text: str) -> str:
    """Collapse wrapping whitespace so phrase assertions ignore line breaks."""
    return re.sub(r"\s+", " ", text)


def _normalised(path: Path) -> str:
    """Text with comment markers stripped and whitespace collapsed.

    The prose wraps mid-sentence, so phrase assertions run against a normalised
    form rather than a fixed line layout.
    """
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.lstrip()
        if stripped.startswith("#"):
            stripped = stripped.lstrip("#").strip()
        lines.append(stripped)
    return _collapse(" ".join(lines))


def _section(document: str, heading_fragment: str, level: int = 2) -> str:
    """Return one Markdown section, from its heading to the next peer."""
    start = document.index(heading_fragment)
    end = document.find("\n" + "#" * level + " ", start + 1)
    return document[start:] if end == -1 else document[start:end]


# ---------------------------------------------------------------------------
# proxy/config.yaml — a reader of the comment alone must get the answer
# ---------------------------------------------------------------------------


def test_config_comment_states_the_pacing_role_and_names_the_consumer():
    """AC1: the comment says the key paces backlog dispatch, and who consumes it."""
    text = _normalised(CONFIG_PATH)

    assert "backlog dispatcher" in text
    assert "prefill_budget_seconds" in text
    assert PACING_CONSUMER in text
    assert PACING_CONSUMER_FILE in text
    # The direct consequence an operator needs before a sweep.
    assert "make backlog dispatch slower? YES" in text
    assert "the dispatcher defers more often" in text


def test_config_comment_requires_a_sweep_to_measure_both_effects():
    """AC1: a sweep must account for the request and dispatch sides."""
    text = _normalised(CONFIG_PATH)

    assert "sweep must therefore account for BOTH effects" in text
    assert "dispatch-side" in text or "backlog-dispatch volume" in text
    assert "silently starve a work queue" in text


def test_config_names_the_admission_bound_and_labels_pace_here_refuse_there():
    """AC2: the count is the pace number; the deadline is the refusal bound."""
    text = _normalised(CONFIG_PATH)

    assert "NOT the proxy's admission refusal bound" in text
    assert "local_prefill_deadline_seconds" in text
    assert "prefill_admission_budget_seconds" in text
    # The ordering block is readable without knowing the two fields' names.
    assert "PACE here" in text
    assert "REFUSE here" in text


def test_config_ordering_block_states_the_shipped_values():
    """AC2: every ordering number in the comment is the shipped value."""
    server = _server_config()
    text = _normalised(CONFIG_PATH)

    for key, default in ORDERING_KEYS:
        value = float(server.get(key, default))
        assert f"{key} ({value:g})" in text, (
            f"config.yaml's ordering block does not state the shipped "
            f"{key}={value:g} (a comment drift, not a config error)"
        )


# ---------------------------------------------------------------------------
# docs/llama-router.md — the documented contract
# ---------------------------------------------------------------------------


def test_router_doc_has_the_dispatch_pacing_vs_admission_section():
    """AC3: the section exists and covers both roles."""
    doc = ROUTER_DOC.read_text(encoding="utf-8")

    assert "## Dispatch pacing vs admission" in doc
    section = _collapse(_section(doc, "## Dispatch pacing vs admission"))
    assert "queue-wait budget" in section
    assert "admission bound" in section
    assert "guardrail ordering" in section


def test_router_doc_names_the_backlog_consumer_and_the_coupling():
    """AC3/AC5: the doc names who paces on the number and what a sweep does."""
    doc = ROUTER_DOC.read_text(encoding="utf-8")
    section = _collapse(_section(doc, "## Dispatch pacing vs admission"))

    assert PACING_CONSUMER in section
    assert PACING_CONSUMER_FILE in section
    assert "deferReason=prefill-eta" in section
    assert "makes backlog dispatch slower" in section
    # The observed divergence the disambiguation exists to make visible.
    assert "starve a work queue" in section


def test_router_doc_states_the_end_state_and_deprecation_path():
    """AC4: intended end state, and the fate of ``prefill_budget_seconds``."""
    doc = ROUTER_DOC.read_text(encoding="utf-8")
    section = _collapse(_section(doc, "## Dispatch pacing vs admission"))

    assert "single authority on dispatch admission" in section
    assert "POST /llama/local/reserve" in section
    assert "dry_run" in section
    assert "admission_bound_s" in section
    assert "deprecated, not removed" in section
    # The explicit answer to AC4's second half: the name and meaning survive.
    assert "keeps its current name and meaning" in section
    assert "never promoted to the admission bound" in section


def test_router_doc_states_the_fail_open_rules():
    """AC3: an absent number never blocks dispatch and never means refuse."""
    doc = ROUTER_DOC.read_text(encoding="utf-8")
    parent = _section(doc, "## Dispatch pacing vs admission")
    fail_open = _collapse(_section(parent, "### Fail-open rules", level=3))

    assert "never a fabricated `0`" in fail_open
    assert 'never means "refuse"' in fail_open
    assert "unknown or absent `kind`" in fail_open
    assert "free_slots: null" in fail_open


def test_router_doc_shipped_numbers_match_the_resolvers():
    """The table's numbers are what the guard resolves, not stale literals."""
    config = _shipped_config()
    pace = float(prefill_eta.wait_budget_seconds(config))
    admission = float(prefill_eta.admission_budget_seconds(config))
    assert pace > 0.0 and admission > 0.0

    section = _section(ROUTER_DOC.read_text(encoding="utf-8"), "## Dispatch pacing vs admission")

    assert f"| {int(pace)} s |" in section, (
        f"the pacing budget row must state the resolver's {int(pace)} s"
    )
    assert f"| {int(admission)} s |" in section, (
        f"the admission-bound row must state the resolver's {int(admission)} s"
    )
