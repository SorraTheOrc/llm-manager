"""Documentation pins for warm-prompt calibration (LP-0MWLZGIS10067MEF).

Parent: **LP-0MWL0VHOY0065EI8** — a warm 99 %-cached follow-up priced near the
cold rate, AC7 (documentation).

The implementation is pinned by ``test_prefill_eta_intercept_fit.py``,
``test_prefill_eta_warm_fit.py`` and ``test_admission_priced_components.py``.
This module pins the **shipped behaviour ↔ operator documentation** axis
instead:

* ``proxy/docs/routing.md`` states the three-coefficient model
  (``base_prefill_ms`` intercept plus the two token rates) in the guard
  formula and the calibration section, and explains why
  ``MAX_CODED_MS_PER_TOKEN`` was revised down;
* the documented warm bound (the 22.6 s failure mode, the measured 436 ms,
  the ~0.52 s post-fix price and the small bound for a fully cached prompt)
  agrees with the shipped constants, so a constant change fails here rather
  than silently invalidating the prose;
* the decision line's priced components (``coded_tokens``,
  ``coded_ms_per_token``, ``prefill_ms_per_token``, ``base_prefill_ms``) and
  their reconciliation against ``eta_prefill_s`` are documented on all
  documented surfaces (routing doc, ``prefill_eta`` docstrings,
  ``proxy/README.md``, ``docs/llama-router.md``);
* the pre-change "two-coefficient least-squares fit" claim survives nowhere —
  the only remaining "two-coefficient" wording describes the deliberate
  legacy **fallback**, never the shipped fit;
* the cold-prompt conservative-pricing documentation (Q410,
  LP-0MVKUKF65008D5UN) is untouched in substance.

Pattern: ``test_contention_queue_docs.py`` / ``test_prefill_liveness_docs.py``
(shipped-fact documentation pins).
"""

from __future__ import annotations

import re
from pathlib import Path

from proxy import prefill_eta

PROXY_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROXY_ROOT.parent
ROUTING_DOC = PROXY_ROOT / "docs" / "routing.md"
PROXY_README = PROXY_ROOT / "README.md"
ROUTER_NOTE = REPO_ROOT / "docs" / "llama-router.md"
PREFILL_ETA = PROXY_ROOT / "proxy" / "prefill_eta.py"

GUARD_ANCHOR = (
    "prefill-eta-admission-guard-lp-0mvguv5e005uwbq-lp-0mviq0f8t002fs42"
)

#: The pre-change claim, verbatim. It is false of the shipped fit, so it must
#: not survive in any documented surface.
STALE_FIT_CLAIM = "two-coefficient least-squares fit produces the per-bucket"

#: The four priced components the decision log exposes (parent AC6).
PRICED_COMPONENTS = (
    "coded_tokens",
    "coded_ms_per_token",
    "prefill_ms_per_token",
    "base_prefill_ms",
)


def _flat(path: Path) -> str:
    """File text with runs of whitespace collapsed (re-wrap insensitive)."""
    return " ".join(path.read_text(encoding="utf-8").split())


def _routing() -> str:
    return _flat(ROUTING_DOC)


def _spaced_int(value: float) -> str:
    """``2000`` -> ``'2 000'``, the thousands separator the docs use."""
    return f"{int(value):,}".replace(",", " ")


def test_guard_formula_carries_the_intercept() -> None:
    """The guard formula block prices the fixed overhead as its own term."""
    doc = _routing()

    assert (
        "eta_prefill = base_prefill_ms / 1000 "
        "+ coded_tokens * coded_ms_per_token / 1000 "
        "+ new_tokens * prefill_ms_per_token / 1000"
    ) in doc, "the guard formula must include the per-request fixed overhead"
    assert (
        "base_prefill_ms = per-request fixed prefill overhead (the fitted "
        "intercept)"
    ) in doc


def test_calibration_section_documents_the_three_coefficient_model() -> None:
    """The calibration section names the fit, its intercept and its fallback."""
    doc = _routing()

    assert "three-coefficient least-squares fit" in doc
    assert (
        "eta_ms = base_prefill_ms + coded_tokens * coded_ms_per_token "
        "+ new_tokens * prefill_ms_per_token"
    ) in doc
    assert "per-request fixed overhead" in doc
    # The degenerate-window fallback is what keeps cold pricing unchanged.
    assert "through-origin two-coefficient fit" in doc
    assert "base_prefill_ms: 0.0" in doc


def test_revised_ceiling_is_documented_with_its_reason() -> None:
    """``MAX_CODED_MS_PER_TOKEN`` and why it moved are both documented."""
    doc = _routing()

    assert "MAX_CODED_MS_PER_TOKEN" in doc
    assert f"moved from 3.0 to {prefill_eta.MAX_CODED_MS_PER_TOKEN} ms/token" in doc
    assert "MIN_CODED_MS_PER_TOKEN" in doc
    assert f"{prefill_eta.MIN_CODED_MS_PER_TOKEN} ms/token" in doc
    assert "intercept now owns that term" in doc


def test_warm_bound_numbers_match_the_shipped_constants() -> None:
    """The documented prices and clamps agree with the shipped constants."""
    doc = _routing()

    # The failure mode the fix targets, and the measurement it contradicted.
    assert "49 new tokens behind a 7.9 k prompt" in doc
    assert "eta_prefill_s=22.6" in doc
    assert "measured 436 ms" in doc
    # The post-fix price: the conservatism factor of that measurement.
    assert "~0.52 s" in doc
    assert "inside the **2 s** documented bound for a fully cached prompt" in doc
    assert (
        "`MAX_BASE_PREFILL_MS` intercept ceiling is "
        f"{_spaced_int(prefill_eta.MAX_BASE_PREFILL_MS)} ms"
    ) in doc
    assert f"DEFAULT_BASE_PREFILL_MS` ({_spaced_int(int(prefill_eta.DEFAULT_BASE_PREFILL_MS))} ms)" in doc
    # And the constants still are what the prose says they are.
    assert prefill_eta.MAX_BASE_PREFILL_MS == 2_000.0
    assert prefill_eta.DEFAULT_BASE_PREFILL_MS == 150.0
    assert prefill_eta.CONSERVATISM_FACTOR == 1.2
    assert prefill_eta.MAX_CODED_MS_PER_TOKEN == 0.5


def test_percentile_uplift_is_documented_as_token_terms_only() -> None:
    """The uplift/intercept interaction is stated, not left implicit."""
    doc = _routing()
    module_doc = _flat(PREFILL_ETA)

    assert "Conservative percentile uplift applies to the token terms only" in doc
    assert "never `base_prefill_ms`" in doc
    assert "token terms only" in module_doc
    assert "never inflated" in module_doc


def test_decision_log_components_are_documented_and_shipped() -> None:
    """Every documented priced component is emitted on the decision line."""
    doc = _routing()
    source = _flat(PREFILL_ETA)

    for field in PRICED_COMPONENTS:
        assert f"`{field}`" in doc, f"{field} must be documented"
        # The shipped log format carries the field, so the doc cannot drift
        # from the line an operator actually reads.
        assert f"{field}=" in source, f"{field} must be emitted by the guard"

    assert "eta_prefill_s × 1000" in doc
    assert "matches to within its ±50 ms rounding" in doc
    assert "all four components are `0.0` on a decision that never costed" in doc


def test_prefill_eta_docstrings_describe_the_intercept_model() -> None:
    """Module and public docstrings state the intercept and its uplift rule."""
    module_doc = (prefill_eta.__doc__ or "").lower()
    coefficients_doc = (prefill_eta.coefficients.__doc__ or "").lower()
    estimate_doc = (prefill_eta.estimate_prefill_seconds.__doc__ or "").lower()
    fit_doc = (prefill_eta._fit.__doc__ or "").lower()

    assert "intercept" in module_doc
    assert "fixed overhead" in module_doc
    assert "two-coefficient" in module_doc, "the legacy fallback must be named"

    assert "base_prefill_ms" in coefficients_doc
    assert "intercept" in coefficients_doc
    assert "through-origin" in coefficients_doc

    assert "base_prefill_ms" in estimate_doc
    assert "fixed overhead" in estimate_doc

    assert "base_prefill_ms" in fit_doc
    assert "centring" in fit_doc
    assert "through-origin" in fit_doc


def test_readme_and_router_note_summarise_the_new_model() -> None:
    """README's guard summary and the router note carry the intercept model."""
    readme = _flat(PROXY_README)
    router_note = _flat(ROUTER_NOTE)

    assert "base_prefill_ms" in readme
    assert "coded_ms_per_token" in readme
    assert "prefill_ms_per_token" in readme
    assert "22.6 s" in readme
    assert GUARD_ANCHOR in readme, "README must link the full model + rollback"

    assert "base_prefill_ms" in router_note
    assert "through-origin fit" in router_note
    assert GUARD_ANCHOR in router_note


def test_stale_two_coefficient_claim_survives_nowhere() -> None:
    """The pre-change two-coefficient *claim* is gone from every surface."""
    surfaces = [
        ROUTING_DOC,
        PROXY_README,
        ROUTER_NOTE,
        PREFILL_ETA,
        *sorted((PROXY_ROOT / "docs").glob("**/*.md")),
        *sorted((PROXY_ROOT / "proxy").glob("**/*.py")),
    ]
    stale = [
        path
        for path in surfaces
        if STALE_FIT_CLAIM in _flat(path)
    ]
    assert not stale, f"stale two-coefficient fit claim in {stale}"

    # The remaining "two-coefficient" wording describes the legacy fallback.
    routing = _routing()
    occurrences = [m.start() for m in re.finditer("two-coefficient", routing)]
    assert occurrences, "the fallback must be documented"
    for start in occurrences:
        window = routing[max(0, start - 120) : start + 120]
        assert (
            "through-origin" in window
            or "fallback" in window
            or "legacy" in window
        ), f"two-coefficient wording at {start} does not describe the fallback"


def test_cold_pricing_documentation_is_unchanged_in_substance() -> None:
    """The Q410 cold-window conservative pricing stays documented."""
    doc = _routing()

    assert "local_admission_guard_eta_percentile" in doc
    assert "cold_samples" in doc
    assert "rate_bucket=cold" in doc
    # Conservative pricing is still a percentile, with its documented rollback.
    assert "percentile" in doc.lower()
    assert "local_admission_guard_eta_percentile: 0" in doc
