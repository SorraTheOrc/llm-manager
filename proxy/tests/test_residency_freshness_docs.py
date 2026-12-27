"""Documentation pin: the two residency-snapshot freshness ceilings, the single
writer and its failure modes, the provenance vocabulary and the attribution
command (LP-0MXBECPK70033O2U, parent LP-0MX5CMQY1005FDLM AC5).

Why these are facts and not formatting checks
---------------------------------------------
Two different ceilings age the *same* ``/slots`` snapshot, and a maintainer
reading only one of them will "align" the other — either loosening the 5 s
residency measurement cap (letting admission trust an old measurement) or
tightening the ~300 s status-surface cap (turning a transiently stale status
surface into a hard local outage). The docs therefore have to state both
ceilings, where each lives, why they differ, who advances the stamp and what
leaves it unadvanced. The provenance fields and the standalone attribution
command are the operator's only way to attribute a residual ``stale_view`` /
``no_prior_measurement`` share, so they are pinned too.

The assertions compare the prose against the shipped constants and
vocabularies (not a wording snapshot), so a retuned default fails here.
"""

from __future__ import annotations

import re
from pathlib import Path

from proxy.observability import (
    RESIDENCY_REFRESH_OUTCOME_ABSENT,
    RESIDENCY_REFRESH_OUTCOME_VOCABULARY,
    STATUS_POLL_CADENCE_SECONDS,
)
from proxy.provider import MEASUREMENT_VOCABULARY
from proxy.residency import RESIDENCY_SNAPSHOT_MAX_AGE_SECONDS

from proxy import observability

RESIDENCY_SNAPSHOT_AGE_FIELD = "residency_snapshot_age_s"
RESIDENCY_REFRESH_OUTCOME_FIELD = "residency_refresh_outcome"

REPO_ROOT = Path(__file__).resolve().parents[2]
ROUTING_DOC = REPO_ROOT / "proxy" / "docs" / "routing.md"
OPERATOR_DOC = REPO_ROOT / "docs" / "local-slots-observability.md"
README = REPO_ROOT / "proxy" / "README.md"
USAGE_REFERENCE = (
    REPO_ROOT / ".pi" / "skills" / "proxy-usage-analysis" / "REFERENCE.md"
)
RESIDENCY_SOURCE = REPO_ROOT / "proxy" / "proxy" / "residency.py"
OBSERVABILITY_SOURCE = REPO_ROOT / "proxy" / "proxy" / "observability.py"
PROVIDER_SOURCE = REPO_ROOT / "proxy" / "proxy" / "provider.py"

DOC_ITEM = "LP-0MXBECPK70033O2U"
FIX_ITEM = "LP-0MXBECO6U003HK6O"


def _text(path: Path) -> str:
    assert path.exists(), f"{path} is missing"
    return path.read_text(encoding="utf-8")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def _table_row(text: str, prefix: str) -> str:
    return next(
        line for line in text.splitlines() if line.startswith(prefix)
    )


class TestBothFreshnessCeilings:
    def test_residency_ceiling_names_default_and_defining_symbol(self):
        text = _norm(_text(OPERATOR_DOC))
        assert "RESIDENCY_SNAPSHOT_MAX_AGE_SECONDS" in text
        assert "residency.py" in text
        assert f"{RESIDENCY_SNAPSHOT_MAX_AGE_SECONDS:.1f} s" in text

    def test_status_surface_ceiling_names_default_and_defining_symbol(self):
        default = observability.local_slots_max_snapshot_age_seconds({})
        assert default == max(120.0, 10.0 * STATUS_POLL_CADENCE_SECONDS)
        text = _norm(_text(OPERATOR_DOC))
        assert "local_slots_max_snapshot_age_seconds" in text
        assert "observability.py" in text
        assert f"{default:.0f} s" in text or str(int(default)) in text

    def test_states_why_the_two_ceilings_differ(self):
        low = _norm(_text(OPERATOR_DOC)).lower()
        # one gates the measurement admission may trust, the other what the
        # status surface may present as live; the residency one fails open.
        assert "measurement" in low and "present" in low
        assert "fail open" in low or "fail-open" in low
        assert "why they differ" in low or "differ" in low

    def test_readme_carries_the_one_line_cross_reference(self):
        text = _text(README)
        assert "local-slots-observability.md" in text
        assert "RESIDENCY_SNAPSHOT_MAX_AGE_SECONDS" in text


class TestSingleWriterAndFailureModes:
    def test_names_the_single_writer_and_stamp(self):
        text = _norm(_text(OPERATOR_DOC))
        assert "_periodic_broadcast_loop" in text
        assert "_resolve_slot_details_for_enrichment" in text
        assert "_last_slot_details_cache" in text
        assert "_last_slot_details_at" in text
        low = text.lower()
        assert "single writer" in low or "sole writer" in low

    def test_documents_the_four_failure_modes_and_outcome_vocabulary(self):
        text = _norm(_text(OPERATOR_DOC))
        low = text.lower()
        assert "timeout" in low
        assert "empty response" in low
        assert "skip sentinel" in low
        assert "not running" in low or "connection error" in low
        for outcome in RESIDENCY_REFRESH_OUTCOME_VOCABULARY:
            assert outcome in text, f"refresh outcome {outcome} is not documented"

    def test_states_the_shipped_decided_behaviour(self):
        text = _norm(_text(OPERATOR_DOC))
        low = text.lower()
        assert FIX_ITEM in text
        assert "refresh" in low
        assert "proposal" not in text.split(FIX_ITEM, 1)[1][:400].lower()


class TestRoutingVocabularyAndStaleViewRow:
    def test_provenance_fields_are_in_the_vocabulary_table_with_none_semantics(self):
        text = _text(ROUTING_DOC)
        age_row = _norm(_table_row(text, f"| `{RESIDENCY_SNAPSHOT_AGE_FIELD}=`"))
        assert "`none`" in age_row
        assert "never `0.000`" in age_row or "not `0.000`" in age_row
        assert "local_resident_prefix_min_ratio: 0" in age_row
        outcome_row = _norm(
            _table_row(text, f"| `{RESIDENCY_REFRESH_OUTCOME_FIELD}=`")
        )
        for outcome in RESIDENCY_REFRESH_OUTCOME_VOCABULARY:
            assert outcome in outcome_row, f"{outcome} missing from the table row"
        assert "RESIDENCY_REFRESH_OUTCOME_VOCABULARY" in outcome_row
        assert RESIDENCY_REFRESH_OUTCOME_ABSENT in outcome_row

    def test_measurement_table_names_the_stale_view_mechanisms(self):
        text = _text(ROUTING_DOC)
        assert "unavailable:stale_view" in MEASUREMENT_VOCABULARY
        row = _norm(_table_row(text, "| `unavailable:stale_view`"))
        low = row.lower()
        # the two competing mechanisms: the deliberate age ceiling vs a
        # stalled refresh path, plus the shipped fix.
        assert "ceiling" in low
        assert "refresh" in low
        assert FIX_ITEM in row

    def test_decided_behaviour_is_described_as_shipped(self):
        text = _norm(_text(ROUTING_DOC))
        section = text.split(f"Refresh-path robustness (`{FIX_ITEM}`)", 1)[1]
        low = section[:1200].lower()
        assert "proposal" not in low
        assert "now" in low or "shipped" in low
        assert "_slots_poll_attempt_timeout" in section


class TestAttributionCommandDocumented:
    def test_reference_documents_input_dir_output_and_table_reading(self):
        text = _norm(_text(USAGE_REFERENCE))
        assert "attribute_residency_residuals.py" in text
        assert "--log-dir" in text
        assert "--start" in text and "--until" in text
        assert "--json" in text
        assert "proxy.log" in text
        assert "Markdown summary" in text
        low = text.lower()
        assert "age band" in low
        assert "hypothesis verdict" in low
        assert "stale_view" in text and "no_prior_measurement" in text


class TestCodeCommentsCiteTheDecidedPolicy:
    def test_three_modules_cite_the_documentation_item_and_policy(self):
        for path, label in (
            (RESIDENCY_SOURCE, "residency.py"),
            (OBSERVABILITY_SOURCE, "observability.py"),
            (PROVIDER_SOURCE, "provider.py"),
        ):
            src = _text(path)
            assert DOC_ITEM in src, f"{label} does not cite {DOC_ITEM}"
            assert FIX_ITEM in src, f"{label} does not cite {FIX_ITEM}"
        residency_src = _text(RESIDENCY_SOURCE)
        assert "stricter" in residency_src.lower()
        observability_src = _text(OBSERVABILITY_SOURCE)
        assert "presentation" in observability_src.lower()
