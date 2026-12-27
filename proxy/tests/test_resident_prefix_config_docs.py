"""Documentation-drift tests for the residency-aware admission knobs.

LP-0MVN1IQTF0037WTG AC8. The three new knobs decide whether a large prompt may
be served locally, so a doc/config drift here is not cosmetic: a knob documented
in one place and shipped under another name (or shipped without a documented
``0``-disables semantics) is how a "safe rollback" turns into an outage.

Covered:

- ``proxy/config.yaml`` declares all three knobs with the values the readers
  resolve, and the readers agree with the shipped file (no accidental
  defaulting);
- the ``0``-disables semantics are real *for the shipped reader*, not just
  claimed in a comment: the ladder admits on the disabled path;
- the tenancy default really is the slot count;
- the three design documents describe the five-rung ladder in order and state
  the "read the cached snapshot, never a synchronous ``/slots`` call"
  constraint with its ``LP-0MUXTW4MD003TVIC`` rationale;
- every knob named in those documents exists in ``proxy/config.yaml`` under
  ``server:`` and every new knob is named in at least one of them (no
  documented-but-absent or shipped-but-undocumented knob).

These assertions describe the *shipped* documentation, not a temporary
experiment, so they stay valid after any retuning of the defaults.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml
from proxy.provider import (
    MEASUREMENT_VOCABULARY,
    RESIDENCY_CAUSE_VOCABULARY,
    RESIDENCY_SOURCE_MEASURED,
    RESIDENCY_SOURCE_MEASURED_LAST_DISPATCH,
    RESIDENCY_SOURCE_NON_RESIDENT,
    RESIDENCY_SOURCE_SESSION_SLOT,
    RESIDENCY_SOURCE_UNKNOWN,
    SKIP_REASON_UNMEASURED_COLD,
    THRESHOLD_APPLIED_VOCABULARY,
    _effective_resident_prefix_min_ratio,
    _unmeasured_residency_cold_enabled,
)
from proxy.router_helpers import (
    DEFAULT_TENANCY_IDLE_SECONDS,
    resolve_session_tenants,
    resolve_tenancy_idle_seconds,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "proxy" / "config.yaml"
ROUTING_DOC = REPO_ROOT / "proxy" / "docs" / "routing.md"
CACHED_RATIO_DOC = REPO_ROOT / "docs" / "dev" / "cached-ratio-prefix-credit.md"
SLOT_DESIGN_DOC = REPO_ROOT / "docs" / "dev" / "slot-management-design.md"

NEW_KNOBS = (
    "local_resident_prefix_min_ratio",
    "local_session_tenants",
    "local_session_tenancy_idle_seconds",
)

#: Single rollback switch for the unmeasured-cold enforcement
#: (LP-0MW81DJZ60049X5W), documented beside the residency knobs above.
UNMEASURED_COLD_KEY = "local_unmeasured_residency_cold_enabled"

DOC_PATHS = (ROUTING_DOC, CACHED_RATIO_DOC, SLOT_DESIGN_DOC)


def _server_config() -> dict:
    with open(CONFIG_PATH) as handle:
        config = yaml.safe_load(handle) or {}
    return config["server"]


# ---------------------------------------------------------------------------
# Shipped config vs. the readers that consume it
# ---------------------------------------------------------------------------

def test_config_declares_every_new_knob():
    server = _server_config()

    assert isinstance(server["local_resident_prefix_min_ratio"], (int, float))
    # ``local_session_tenants`` ships **absent** on purpose: the bound is
    # derived from the resolved slot pool (LP-0MW3GKX7F006VSJ0), so it cannot
    # drift. An explicit override is still honoured by the reader, but the
    # shipped file must not carry a literal that a pool change would leave
    # behind.
    assert "local_session_tenants" not in server
    assert isinstance(server["local_session_tenancy_idle_seconds"], (int, float))


def test_ratio_reader_agrees_with_the_shipped_value():
    server = _server_config()

    assert _effective_resident_prefix_min_ratio({"server": server}) == pytest.approx(
        float(server["local_resident_prefix_min_ratio"])
    )


def test_ratio_zero_disables_the_gate_in_the_reader():
    """The documented ``0`` rollback is the reader's behaviour, not a comment."""
    assert _effective_resident_prefix_min_ratio(
        {"server": {"local_resident_prefix_min_ratio": 0}}
    ) == 0.0


def test_unmeasured_cold_rollback_is_documented_and_shipped_enabled():
    """AC1/AC3 (LP-0MW81DJZ60049X5W): the rollback ships documented and ON.

    The unmeasured-cold enforcement's single rollback switch must be visible in
    the shipped config (an operator reads ``proxy/config.yaml``, not the
    source), its documented default must be the intended post-rollout
    behaviour, and the reader must agree with the shipped value.
    """
    server = _server_config()
    text = CONFIG_PATH.read_text()

    assert server[UNMEASURED_COLD_KEY] is True
    assert _unmeasured_residency_cold_enabled({"server": server}) is True
    # The documented rollback is the reader's behaviour, not just a comment.
    assert (
        _unmeasured_residency_cold_enabled(
            {"server": {UNMEASURED_COLD_KEY: False}}
        )
        is False
    )
    # The rollback statement sits in the knob's own comment block, so an
    # operator looking at the key sees how to undo it (AC1).
    index = text.index(f"{UNMEASURED_COLD_KEY}:")
    block = text[max(0, index - 4000):index].lower()
    assert "rollback" in block
    assert "predicted" in block


def test_tenancy_default_is_the_shipped_slot_count():
    server = _server_config()

    assert resolve_session_tenants({"server": server}) == int(
        server["session_slot_pool_size"]
    )
    assert resolve_session_tenants({"server": {"local_session_tenants": 0}}) == 0


def test_tenant_bound_cannot_drift_from_the_slot_pool():
    """Parent AC2: the shipped bound can never diverge from the pool.

    If the config still spells out an explicit tenant count, it must equal
    ``session_slot_pool_size``; a future slot-count change that forgets to
    update it then fails here loudly instead of silently shrinking the bound.
    Once the config derives the bound from the pool (the preferred fix) the
    explicit key is gone and only the resolved-equality assertion remains.
    """
    server = _server_config()
    pool = int(server["session_slot_pool_size"])

    assert resolve_session_tenants({"server": server}) == pool
    text = CONFIG_PATH.read_text(encoding="utf-8")
    if "local_session_tenants" in server:
        assert int(server["local_session_tenants"]) == pool, (
            "local_session_tenants must equal session_slot_pool_size "
            "(\"N tenants, N slots\")"
        )
    else:
        # The shipped fix: the key is gone and the bound resolves to the pool.
        # The commented override that stays in the file is documentation; keep
        # *it* equal to the pool too, so an operator who uncomments the example
        # cannot pin a stale bound after a slot-count change.
        example = re.search(
            r"^\s*#\s*local_session_tenants:\s*(\d+)\s*$", text, re.MULTILINE
        )
        assert example is not None, (
            "config.yaml must keep a commented `# local_session_tenants: N` "
            "override example beside the derived default"
        )
        assert int(example.group(1)) == pool, (
            "the commented local_session_tenants example must equal "
            "session_slot_pool_size (\"N tenants, N slots\")"
        )


def test_tenancy_idle_reader_agrees_with_the_shipped_value():
    server = _server_config()

    assert resolve_tenancy_idle_seconds({"server": server}) == pytest.approx(
        float(server["local_session_tenancy_idle_seconds"])
    )


def test_tenancy_idle_default_is_the_shipped_hold():
    """A missing knob falls back to the shipped hold, never the 30 s lease.

    The fallback is :data:`DEFAULT_TENANCY_IDLE_SECONDS`, not the
    ``local_dispatch_lease_timeout_seconds`` base (30 s): a missing or renamed
    key must not silently restore the old 30 s hold this slice replaced.
    """
    assert (
        resolve_tenancy_idle_seconds({"server": {}})
        == DEFAULT_TENANCY_IDLE_SECONDS
    )
    assert (
        resolve_tenancy_idle_seconds(
            {"server": {"local_dispatch_lease_timeout_seconds": 30}}
        )
        == DEFAULT_TENANCY_IDLE_SECONDS
    )
    assert DEFAULT_TENANCY_IDLE_SECONDS == 180.0


# ---------------------------------------------------------------------------
# The tenancy hold covers a think-gap (LP-0MW3GKVKG000X1YZ, parent AC1)
# ---------------------------------------------------------------------------

class _ConfigOnlyServer:
    """Minimal ``srv`` for the bound readers (they only read ``.config``)."""

    def __init__(self, server: dict):
        self.config = {"server": server}


def test_tenancy_idle_hold_covers_a_think_gap_and_stays_bounded():
    """AC1/AC3 (LP-0MW3GKVKG000X1YZ): the shipped hold is 180 s and bounded.

    The hold must be the producer-confirmed **180 s**: long enough to cover a
    typical agent think-gap (the old 30 s lost the resident prefix) yet never
    outliving the 180 s ``local_dispatch_no_progress_timeout_seconds`` watchdog
    and staying far inside the 900 s lifetime ceiling. The reader and its
    fallback default must agree with the shipped value, so a missing or renamed
    key cannot silently fall back to the old 30 s.
    """
    from proxy import router_helpers as rh

    server = _server_config()
    hold = float(server["local_session_tenancy_idle_seconds"])

    assert hold == 180.0
    # The reader agrees with the shipped value (no silent defaulting).
    assert resolve_tenancy_idle_seconds({"server": server}) == pytest.approx(hold)
    # The fallback constant matches the shipped behaviour too.
    assert DEFAULT_TENANCY_IDLE_SECONDS == pytest.approx(hold)

    srv = _ConfigOnlyServer(server)
    watchdog = rh._get_no_progress_timeout_seconds(srv)
    ceiling = rh._get_max_prefill_seconds(srv)

    # Never outlives the no-progress watchdog that reclaims a wedged lease.
    assert hold <= watchdog
    assert watchdog == 180.0
    # Stays far inside the 900 s hard lifetime ceiling.
    assert hold * 2 <= ceiling


# ---------------------------------------------------------------------------
# Design docs describe the shipped ladder
# ---------------------------------------------------------------------------

def _routing_section() -> str:
    text = ROUTING_DOC.read_text(encoding="utf-8")
    marker = "## Residency-aware admission ladder"
    assert marker in text, "routing.md must document the admission ladder"
    return text.split(marker, 1)[1].split("\n## ", 1)[0]


def test_routing_doc_describes_the_five_rungs_in_order():
    section = _routing_section()

    positions = [
        section.index("Hard context cap"),
        section.index("Resident-prefix gate"),
        section.index("Session tenancy"),
        section.index("Live-priced cold check"),
        section.index("Idle-exempt override"),
    ]
    assert positions == sorted(positions), "rungs must be documented in ladder order"


def test_routing_doc_states_the_cached_snapshot_constraint():
    section = _routing_section()

    assert "never issue a synchronous `/slots` call" in section.lower()
    assert "LP-0MUXTW4MD003TVIC" in section
    assert "_last_slot_details_cache" in section
    assert "Fail-open" in section or "fail-open" in section


def test_routing_doc_names_every_new_knob_and_the_skip_reasons():
    section = _routing_section()

    for knob in NEW_KNOBS:
        assert knob in section, f"{knob} missing from the ladder docs"
    for reason in (
        "resident_prefix_insufficient",
        "tenant_limit",
        "large_context_bypass",
        "context_too_large",
    ):
        assert reason in section, f"skip reason {reason} undocumented"


def test_slot_design_doc_records_the_shipped_approach():
    text = SLOT_DESIGN_DOC.read_text(encoding="utf-8")

    assert "## 6. Shipped" in text
    for token in ("proxy/residency.py", "local_session_tenants", "local_eviction"):
        assert token in text
    assert "LP-0MUXTW4MD003TVIC" in text


def test_prefix_credit_doc_scopes_the_prediction():
    """The prediction's remaining role (fail-open + sub-threshold) is documented."""
    text = CACHED_RATIO_DOC.read_text(encoding="utf-8")

    assert "Where the prediction still matters" in text
    assert "residency_source=unknown" in text
    assert "local_resident_prefix_min_ratio" in text


# ---------------------------------------------------------------------------
# Consistency: docs <-> shipped config
# ---------------------------------------------------------------------------

def _documented_knobs(text: str) -> set[str]:
    """Extract *config knob* references from prose and YAML fences.

    Only two shapes count: an explicit ``server.<knob>`` reference, and a
    ``<knob>:`` key written inside a fenced YAML block. That keeps log-event
    names (``local_admission_guard``) and internal state (``local_active``) out
    of the check — they are documented behaviour, not config knobs.
    """
    knobs = set(re.findall(r"server\.([a-z0-9_]+)", text))
    in_yaml = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_yaml = line.strip().lower().startswith("```yaml")
            continue
        if in_yaml:
            match = re.match(r"^\s{2,}([a-z][a-z0-9_]*):", line)
            if match:
                knobs.add(match.group(1))
    return knobs


def _config_known_knobs() -> set[str]:
    """Every ``local_*`` knob name the shipped config refers to.

    Includes knobs documented as commented-out defaults (``# local_…: …``) —
    those are shipped documentation even when the key is left at its code
    default.
    """
    return set(re.findall(r"\b(local_[a-z0-9_]+)\b", CONFIG_PATH.read_text()))


def test_no_documented_but_absent_local_knob():
    known = _config_known_knobs()
    documented: set[str] = set()
    for path in DOC_PATHS:
        documented |= _documented_knobs(path.read_text(encoding="utf-8"))
    documented = {k for k in documented if k.startswith("local_")}

    missing = sorted(k for k in documented if k not in known)
    assert missing == [], f"documented but absent from config.yaml: {missing}"


def test_every_new_knob_is_documented_somewhere():
    text = "\n".join(path.read_text(encoding="utf-8") for path in DOC_PATHS)

    undocumented = [knob for knob in NEW_KNOBS if knob not in text]
    assert undocumented == [], f"shipped but undocumented: {undocumented}"


def test_config_comments_explain_defaults_and_zero_semantics():
    """Each knob's block names its default and its disable/fallback semantics."""
    text = CONFIG_PATH.read_text(encoding="utf-8")

    for knob in NEW_KNOBS:
        index = text.index(f"{knob}:")
        block = text[max(0, index - 2500):index]
        assert "`0`" in block or " 0 " in block or "0 disables" in block, (
            f"{knob} must document its 0-disables/fallback semantics"
        )
        assert "default" in block.lower(), f"{knob} must document its default"


def test_tenancy_idle_comment_records_the_think_gap_rationale():
    """AC1: the shipped hold's comment records the value and its rationale.

    The comment is the operator's only in-config explanation for why 180 s is
    safe, so it must name the producer confirmation, the think-gap it covers,
    the watchdog it may not outlive, the lease ceiling, and the fact that the
    value is tunable without a restart.
    """
    text = CONFIG_PATH.read_text(encoding="utf-8")
    index = text.index("local_session_tenancy_idle_seconds:")
    block = text[max(0, index - 2000):index].lower()

    for needle in (
        "producer-confirmed",
        "think-gap",
        "no_progress_timeout",
        "900 s",
        "without a restart",
    ):
        assert needle in block, f"config comment must record {needle!r}"


# ---------------------------------------------------------------------------
# Persistence cooldown knobs (LP-0MW3GKZDW000WSKV)
# ---------------------------------------------------------------------------

#: The two circuit-breaker knobs that bound slot save/restore retries. The
#: shipped values and their missing/zero fallback semantics must stay
#: documented in ``proxy/config.yaml``, because the reader applies the same
#: ``or <default>`` fallback for a missing key and for an explicit 0.
PERSISTENCE_COOLDOWN_KNOBS = (
    "session_slot_max_consecutive_failures",
    "session_slot_failure_cooldown_seconds",
)


def test_persistence_cooldown_knobs_are_shipped_and_documented():
    """AC1: the persistence cooldown knobs ship with comment blocks that
    state the value, the rationale and the missing/zero fallback.

    A knob documented in one place and shipped under another name is how a
    "recover the slot cache" story turns into an outage, so the shipped keys
    must exist, their comments must name the shipped value, and the
    ``0``-does-not-disable fallback must be explicit rather than implied.
    """
    from proxy.session import _slot_in_failure_cooldown  # reader under test

    server = _server_config()
    text = CONFIG_PATH.read_text(encoding="utf-8")

    # A future retuning that drops a key or renames it fails here loudly.
    for knob in PERSISTENCE_COOLDOWN_KNOBS:
        assert knob in server, f"{knob} must ship in proxy/config.yaml"
        assert knob in text, f"{knob} must be commented beside its value"

    # Every knob's own comment block states the shipped value and the
    # missing/zero fallback semantics (reader ``or <default>``).
    for knob in PERSISTENCE_COOLDOWN_KNOBS:
        index = text.index(f"{knob}:")
        block = text[max(0, index - 2500):index].lower()
        assert "shipped value" in block, (
            f"{knob} comment must name the shipped value"
        )
        assert "fall back" in block or "does not disable" in block, (
            f"{knob} comment must state the fallback behaviour"
        )

    # The documented semantics are the reader's behaviour, not just a comment:
    # a missing key and an explicit ``0`` both resolve to the shipped default,
    # never to "breaker disabled". Resolution must not raise, and the breaker
    # stays inert below the documented consecutive-failure threshold (no prior
    # failures recorded for the slot).
    for server in ({},
                   {"session_slot_max_consecutive_failures": 0},
                   {"session_slot_failure_cooldown_seconds": 0}):
        assert _slot_in_failure_cooldown(1, server) is False


# ---------------------------------------------------------------------------
# Staged rollout documentation (LP-0MVN4LC7N005XH7P)
# ---------------------------------------------------------------------------

ROLLOUT_DOC = REPO_ROOT / "docs" / "dev" / "resident-prefix-rollout.md"


def test_rollout_doc_documents_every_knob_and_both_rollback_switches():
    """The operator's rollout/rollback runbook stays in step with the knobs."""
    text = ROLLOUT_DOC.read_text(encoding="utf-8")

    for knob in NEW_KNOBS:
        assert knob in text, f"{knob} missing from the rollout doc"
    # Both documented 0-disables rollbacks.
    assert "local_resident_prefix_min_ratio: 0" in text
    assert "local_session_tenants: 0" in text
    # The observation contract: absence of the report section is a finding.
    assert "## Residency-aware admission" in text
    # Out-of-scope knobs the rollout must not disturb.
    for knob in (
        "local_prefill_deadline_seconds",
        "local_max_concurrent_prefills",
        "session_slot_pool_size",
    ):
        assert knob in text, f"{knob} must be named as unchanged"


def test_rollout_doc_knob_table_agrees_with_the_shipped_hold():
    """Parent AC1/AC4: the rollout runbook row names the value config ships."""
    text = ROLLOUT_DOC.read_text(encoding="utf-8")
    rows = [
        line
        for line in text.splitlines()
        if line.startswith("| `local_session_tenancy_idle_seconds`")
    ]

    assert len(rows) == 1, "the rollout doc must carry exactly one tenancy row"
    shipped = float(_server_config()["local_session_tenancy_idle_seconds"])
    cells = [cell.strip() for cell in rows[0].strip("|").split("|")]
    assert cells[1].split("(")[0].strip().strip("`") == f"{shipped:g}", (
        f"rollout doc ships {cells[1]!r} but config.yaml ships {shipped:g}"
    )


def test_rollout_doc_does_not_promise_out_of_scope_changes():
    """No slot-count increase ships here (evaluated separately)."""
    text = ROLLOUT_DOC.read_text(encoding="utf-8")

    assert "LP-0MVN3KPEC007WWL5" in text
    assert "deliberately does not change" in text


# ---------------------------------------------------------------------------
# Measurement provenance documentation (LP-0MVT2QW9P0054LX2)
# ---------------------------------------------------------------------------

RESIDENCY_SOURCES = (
    RESIDENCY_SOURCE_MEASURED,
    RESIDENCY_SOURCE_MEASURED_LAST_DISPATCH,
    RESIDENCY_SOURCE_SESSION_SLOT,
    RESIDENCY_SOURCE_NON_RESIDENT,
    RESIDENCY_SOURCE_UNKNOWN,
)


def _observability_grammar_line() -> str:
    """The ``routing_resident_prefix`` grammar line from ``routing.md``."""
    for line in ROUTING_DOC.read_text(encoding="utf-8").splitlines():
        if line.startswith("`routing_resident_prefix "):
            return line
    raise AssertionError("routing.md must show the routing_resident_prefix grammar")


def test_routing_grammar_line_matches_the_shipped_vocabularies():
    """The logged grammar cannot drift from the constants that produce it."""
    line = _observability_grammar_line()

    assert " measurement=" in line
    # Additive field: after the source it qualifies, before the thresholds.
    assert (
        line.index("residency_source=")
        < line.index("measurement=")
        < line.index("min_ratio=")
    )
    for value in MEASUREMENT_VOCABULARY:
        assert value in line, f"measurement={value} missing from the grammar"
    for value in RESIDENCY_CAUSE_VOCABULARY:
        assert value in line, f"residency_cause={value} missing from the grammar"
    for source in RESIDENCY_SOURCES:
        assert source in line, f"residency_source={source} missing from the grammar"


def test_measurement_vocabulary_is_documented_where_operators_look():
    """Every shipped unmeasured reason is documented, not just the grammar."""
    for path in (ROUTING_DOC, ROLLOUT_DOC):
        text = path.read_text(encoding="utf-8")
        missing = [value for value in MEASUREMENT_VOCABULARY if value not in text]
        assert missing == [], f"{path.name} does not document {missing}"


def test_threshold_applied_fields_are_documented_as_an_additive_suffix():
    """``threshold_applied``/``threshold_value`` (LP-0MW81DHPH00650NY).

    The fields explain *which* threshold decided a >38k admission, so the
    operator-facing grammar must show them — and must show them **after**
    ``session=``, because appending is what keeps the existing positional
    consumers of the line working (parent AC3).
    """
    line = _observability_grammar_line()

    assert "threshold_applied=" in line
    assert "threshold_value=" in line
    assert (
        line.index(" session=")
        < line.index("threshold_applied=")
        < line.index("threshold_value=")
    )
    for value in THRESHOLD_APPLIED_VOCABULARY:
        assert value in line, f"threshold_applied={value} missing from the grammar"


def test_rollout_doc_explains_what_to_read_and_the_residual_gap():
    """The runbook says what to grep and which limitation is expected."""
    text = ROLLOUT_DOC.read_text(encoding="utf-8")

    assert "## What to read" in text
    assert "measurement=" in text
    # The residual limitation: buffered dispatches emit no prompt_progress.
    assert "no `prompt_progress`" in text
    assert "unavailable:no_prior_measurement" in text
    # The capture rollback relabels resident decisions, intentionally.
    assert "local_measured_cache_abort_enabled: 0" in text
    assert "unavailable:capture_disabled" in text
    assert "not a regression" in text


def test_slot_design_doc_records_the_measured_last_dispatch_rung():
    """The design doc places the new rung and states its invalidation rule."""
    text = SLOT_DESIGN_DOC.read_text(encoding="utf-8")
    section = text.split("## 6. Shipped", 1)[1]

    assert "measured_prefill" in section
    assert RESIDENCY_SOURCE_MEASURED_LAST_DISPATCH in section
    # Between the live-snapshot rung and the ownership-only rung.
    assert (
        section.index(RESIDENCY_SOURCE_MEASURED)
        < section.index(RESIDENCY_SOURCE_MEASURED_LAST_DISPATCH)
        < section.index(RESIDENCY_SOURCE_SESSION_SLOT)
    )
    # Candidate-first admission (LP-0MW959P9S005DJY7) superseded the old
    # "slot release/reassignment" trigger: the measurement now survives the turn
    # boundary, so what invalidates it is a change of hands (a different session
    # taking the slot), eviction, session invalidation and a model switch.
    for event in (
        "eviction",
        "different",
        "session invalidation",
        "model switch",
    ):
        assert event in section, f"invalidation trigger {event!r} undocumented"
    # The rule that replaced it: a plain release must NOT invalidate.
    assert "A plain slot release" in section, (
        "the design doc must state that a plain slot release keeps the measurement"
    )
    assert "**keeps** it" in section
    # Accuracy: the value is an upper bound, never a promise.
    assert "upper bound" in section
    assert "decode" in section


# ---------------------------------------------------------------------------
# Unmeasured is cold: the rule, its thresholds and its rollback
# (LP-0MW81DUBK005QRFQ; rule LP-0MW81DFML006O5KL, rollback LP-0MW81DJZ60049X5W)
# ---------------------------------------------------------------------------

ROUTER_DOC = REPO_ROOT / "docs" / "llama-router.md"
README_DOC = REPO_ROOT / "proxy" / "README.md"

#: The skip reason the enforcement emits (``provider.SKIP_REASON_UNMEASURED_COLD``).
UNMEASURED_COLD_DENIAL = SKIP_REASON_UNMEASURED_COLD

ALL_RULE_DOCS = (ROUTING_DOC, ROUTER_DOC, README_DOC, ROLLOUT_DOC, CACHED_RATIO_DOC)

#: Phrases that described the retired fail-open path. They must not come back:
#: re-introducing one would tell an operator that an unmeasured prompt is still
#: admitted on the predicted ratio, which is exactly the 2026-11-07 failure.
RETIRED_FAIL_OPEN_CLAIMS = (
    "degrades to the predicted ratio rather than denying local on absent data",
    "degrade to the predicted-ratio decision",
    "→ today's predicted-ratio decision",
)


def _threshold_forms(value: int) -> tuple[str, ...]:
    """The ways a token count is written in the docs (plain, comma, spaced)."""
    grouped = f"{value:,}"
    return (str(value), grouped, grouped.replace(",", " "))


def _documents_threshold(text: str, value: int) -> bool:
    return any(form in text for form in _threshold_forms(value))


def _shipped_thresholds() -> tuple[int, int]:
    """The cold/warm token thresholds as the shipped config declares them."""
    server = _server_config()
    return (
        int(server["local_large_context_cold_cache_threshold"]),
        int(server["local_large_context_warm_cache_threshold"]),
    )


def test_config_documents_the_unmeasured_cold_rule_its_thresholds_and_rollback():
    """AC1: the operator-facing config states the rule beside the flag."""
    text = CONFIG_PATH.read_text(encoding="utf-8")
    index = text.index(f"{UNMEASURED_COLD_KEY}:")
    block = text[max(0, index - 4000):index]

    assert UNMEASURED_COLD_DENIAL in block, (
        "the flag's comment block must name the skip reason it produces"
    )
    assert "residency_source=unknown" in block, (
        "the comment must state which residency basis counts as unmeasured"
    )
    assert "local_large_context_cold_cache_threshold" in block, (
        "the comment must tie the rule to the cold threshold it applies"
    )
    assert "ROLLBACK" in block and "byte-for-byte" in block, (
        "the comment must state the rollback and that it is byte-for-byte"
    )


def test_routing_doc_documents_the_unmeasured_cold_rule_and_rollback():
    section = _routing_section()

    assert UNMEASURED_COLD_DENIAL in section
    assert UNMEASURED_COLD_KEY in section
    assert "residency_source=unknown" in section
    # The rule is stated against both shipped thresholds, so an operator can
    # see which number governs a measured vs unmeasured prompt.
    for value in _shipped_thresholds():
        assert _documents_threshold(section, value), (
            f"the ladder docs must state the {value}-token threshold"
        )
    # Not idle-overridable, and the final local override is named.
    assert "IDLE_OVERRIDABLE_SKIP_REASONS" in section
    assert "local_last_resort" in section


def test_routing_doc_exit_table_carries_the_unmeasured_cold_denial():
    """The client-visible exit token is documented, and as a refusal."""
    text = ROUTING_DOC.read_text(encoding="utf-8")
    rows: list[list[str]] = []
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) < 4:
            continue
        token = re.search(r"`([^`]+)`", cells[1])
        if token and token.group(1) == UNMEASURED_COLD_DENIAL:
            rows.append(cells)

    assert len(rows) == 1, (
        "routing.md's exit→token table must carry exactly one row for "
        f"{UNMEASURED_COLD_DENIAL}; got {len(rows)}"
    )
    cells = rows[0]
    assert cells[2].strip("*` ") == "refusing", (
        "the unmeasured-cold denial is never idle-overridable, so its exit row "
        f"must be a refusal; got {cells[2]!r}"
    )
    assert f"reason={UNMEASURED_COLD_DENIAL}" in cells[3], (
        "the exit row must show the routing_skip_local line it produces"
    )


def test_router_doc_documents_the_unmeasured_cold_rule_and_rollback():
    """docs/llama-router.md is the operator's cold/warm entry point."""
    text = ROUTER_DOC.read_text(encoding="utf-8")

    assert UNMEASURED_COLD_DENIAL in text
    assert UNMEASURED_COLD_KEY in text
    assert "residency_source=unknown" in text
    for value in _shipped_thresholds():
        assert _documents_threshold(text, value), (
            f"llama-router.md must state the {value}-token threshold"
        )
    # The rollback is stated as a value the operator can set, not just named.
    assert f"{UNMEASURED_COLD_KEY}:" in text.replace("`", ""), (
        "the rollback must be shown as a settable key, not only mentioned"
    )
    assert "admit_predicted" in text and "skip_predicted" in text, (
        "the rollback must state the decision values it restores"
    )


def test_readme_documents_the_unmeasured_cold_rule_and_rollback():
    """README is where the cold/warm thresholds are explained to operators."""
    text = README_DOC.read_text(encoding="utf-8")

    assert UNMEASURED_COLD_DENIAL in text
    assert UNMEASURED_COLD_KEY in text
    assert "residency_source=unknown" in text
    for value in _shipped_thresholds():
        assert _documents_threshold(text, value), (
            f"proxy/README.md must state the {value}-token threshold"
        )


def test_rollout_doc_documents_the_unmeasured_cold_rule_and_rollback():
    """The rollout runbook is what an operator reads while the rule is armed."""
    text = ROLLOUT_DOC.read_text(encoding="utf-8")

    assert UNMEASURED_COLD_DENIAL in text
    assert UNMEASURED_COLD_KEY in text
    # It must not still claim the gate fail-opens on an unmeasured basis.
    assert "the gate fails open" not in text


def test_no_doc_reintroduces_a_retired_fail_open_claim():
    """The fail-open wording the enforcement retired cannot drift back in."""
    stale: list[str] = []
    for path in ALL_RULE_DOCS:
        text = path.read_text(encoding="utf-8")
        for claim in RETIRED_FAIL_OPEN_CLAIMS:
            if claim in text:
                stale.append(f"{path.relative_to(REPO_ROOT)}: {claim!r}")

    assert stale == [], (
        "these passages still describe the retired fail-open path "
        f"(LP-0MW81DFML006O5KL): {stale}"
    )


def test_admission_overhead_is_documented_as_an_additive_field():
    """``admission_overhead_ms`` (LP-0MW959R5S009WDM8, parent AC4).

    The figure is the operator's only view of the latency candidate-first
    admission added, so the grammar must show it — and must show it appended,
    after the threshold pair, because appending is what keeps every existing
    positional consumer of the line working. The budget the figure is held to
    (p95 ≤ 50 ms) is stated where an operator looks for it, not only in code.
    """
    from proxy import provider

    line = _observability_grammar_line()

    assert f" {provider.ADMISSION_OVERHEAD_FIELD}=" in line
    assert line.index("threshold_value=") < line.index("admission_overhead_ms=")
    assert "none" in line.split("admission_overhead_ms=")[1]

    text = ROUTING_DOC.read_text(encoding="utf-8")
    assert "p95" in text and "50 ms" in text, (
        "routing.md must state the admission-overhead budget next to the field"
    )
    assert "prefill_thrash_replay_harness" in text, (
        "routing.md must name the replay that aggregates the figure"
    )


def test_priced_new_tokens_is_the_documented_tail_of_the_decision_line():
    """``new_tokens=`` (LP-0MW959SE30012HJJ, parent AC6c).

    The priced uncached-token count is the field a wrong price is reconstructed
    from, so the operator-facing grammar must show it after ``slot_candidate=``,
    because appending is what keeps every positional consumer of the pre-change
    line working. What each rung reports (live price, predicted price, or
    ``none``) is stated too, so the field cannot be read as a fabricated ``0``
    for an unpriced refusal. Since LP-0MXB3EN05005IIVL the refusal-only
    ``residency_cause=`` follows ``new_tokens=``, and the two decision-time
    provenance fields (LP-0MXBECMTA006JU7R) are the final tail, so the deployed
    ``new_tokens`` token keeps its position.
    """
    line = _observability_grammar_line()

    assert " new_tokens=<n|none>" in line
    # The additive fields keep their append order; ``residency_cause=`` follows
    # the priced count, and the provenance fields are appended last.
    assert line.index("admission_overhead_ms=") < line.index("slot_candidate=")
    assert line.index("slot_candidate=") < line.index("new_tokens=")
    assert line.index("new_tokens=") < line.index("residency_cause=")
    assert line.index("residency_cause=") < line.index("residency_snapshot_age_s=")
    assert line.index("residency_snapshot_age_s=") < line.index(
        "residency_refresh_outcome="
    )
    assert line.rstrip("`.").endswith(
        "residency_refresh_outcome=<fresh|aged|absent|poll_failed|poll_timeout|poll_skipped>"
    )

    text = ROUTING_DOC.read_text(encoding="utf-8")
    assert "estimated_tokens - min(n_past_actual, estimated_tokens)" in text, (
        "routing.md must state the live-prefix price the measured rung reports"
    )
    assert "no rung priced the prompt" in text, (
        "routing.md must explain the ``none`` value rather than leave it bare"
    )


def test_routing_doc_documents_the_candidate_first_ordering():
    """Candidate-first ordering and the new ``no_slot`` meaning (AC6c).

    An operator reading ``measurement=unavailable:no_slot`` must not conclude
    "the probe ran too early" any more: the candidate is assigned *before* the
    verdict, so the value now means the pool is exhausted. The release contract
    is stated beside it, because an acquired-and-refused candidate that is not
    released fabricates occupancy for the next request.
    """
    text = ROUTING_DOC.read_text(encoding="utf-8")

    assert "### Candidate-first ordering" in text
    assert "acquire_slot_candidate" in text and "release_slot_candidate" in text
    assert "candidate_released reason=" in text
    assert "now means the pool is exhausted" in text
    # The ordering itself, in order: assign before measuring before pricing.
    section = text.split("### Candidate-first ordering", 1)[1]
    assert section.index("**Assign**") < section.index("**Measure**") < section.index(
        "**Price**"
    )
    assert section.index("**Price**") < section.index("**Release**")


def test_design_doc_records_the_audit_line_and_the_group_hand_off():
    """``docs/dev/slot-management-design.md`` §11/§12 (AC6d, AC8a, AC9b).

    The shipped behaviour must be discoverable from the design record: the
    ordering change, the measurement ladder and the clean-release contract (as
    the audit line's field table), plus the group hand-off — the single proxy
    restart and the dated-title re-anchoring are owned by the validation item,
    so this group's items restart nothing themselves.
    """
    text = SLOT_DESIGN_DOC.read_text(encoding="utf-8")

    assert "## 11. The decision line is the audit trail" in text
    assert "new_tokens=" in text
    assert "LP-0MW959SE30012HJJ" in text
    # The hand-off: who restarts, and who re-anchors the dated titles.
    assert "## 12. Group hand-off" in text
    hand_off = text.split("## 12. Group hand-off", 1)[1]
    assert "LP-0MW7V0S6A006DKZ4" in hand_off
    assert "/skill:start-proxy --restart" in hand_off
    assert "no independent restart" in hand_off.lower()
    assert "re-anchors" in hand_off and "**12**" in hand_off, (
        "the hand-off must record the dated-title re-anchoring and its count"
    )
