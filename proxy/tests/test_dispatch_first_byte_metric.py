"""AC2 re-scope metric helpers: warm-cache classification + queue-wait split.

Covers the LP-0MV6CFMU9005WU2E instrumentation for the re-scoped AC2 of
LP-0MU1S617L002Q9PR: the ``dispatch_first_byte_ms`` log line for local
dispatches is segmented so warm-cache dispatches are identifiable
(``cache_state=warm|cold`` from the routing ``cached_ratio``) and the
single-slot queue wait is separated (``queue_wait_ms``) from service time
(``dispatch_to_first_byte_ms``).

Classification is fail-open and evidence-based: an absent ratio, a missing
( model, session ) cache entry, or a non-numeric value is ``unknown`` — never
``cold`` — because a predicted placeholder is not a measurement
(LP-0MXHNAWEG000Y9OE). The cache-ratio **provenance** contract
(LP-0MXHNASKA004FDEX) is pinned in the ``Cache-ratio provenance`` section
below: an unseeded, unmeasured dispatch is ``unknown`` with basis
``unavailable``, a seeded prediction is labelled ``predicted`` and a measured
window ratio is labelled ``measured``.
"""

from __future__ import annotations

import proxy.provider as provider
import pytest
from proxy.router_helpers import (
    _WARM_CACHE_RATIO_THRESHOLD,
    _classify_cache_state,
    _lookup_dispatch_cache_state,
)

from proxy import prefill_eta
from proxy import router_helpers as helpers


@pytest.fixture(autouse=True)
def reset_cached_ratio():
    provider._last_cached_ratio.clear()
    provider._cached_ratio_source.clear()
    prefill_eta.reset()
    yield
    prefill_eta.reset()


# ===================================================================
# AC1 — warm/cold classification is deterministic and fail-open
# ===================================================================


def test_warm_threshold_is_realistic_and_documented():
    assert _WARM_CACHE_RATIO_THRESHOLD == 0.5


@pytest.mark.parametrize(
    "ratio,expected",
    [
        (1.0, "warm"),
        (0.9, "warm"),
        (0.5, "warm"),
        (0.499999, "cold"),
        (0.1, "cold"),
        (0.0, "cold"),
    ],
)
def test_classify_cache_state_threshold(ratio, expected):
    assert _classify_cache_state(ratio) == expected


def test_classify_cache_state_fail_open():
    """Non-numeric / missing values are UNKNOWN — never warm, never cold.

    A missing value is an absence of evidence, so it must not be readable as a
    measured cold cache (LP-0MXHNAWEG000Y9OE).
    """
    assert _classify_cache_state(None) == "unknown"
    assert _classify_cache_state("n/a") == "unknown"
    assert _classify_cache_state(float("nan")) == "unknown"


# ===================================================================
# AC2 — lookup surfaces the routing cached_ratio per (model, session)
# ===================================================================


def test_lookup_warm_uses_provider_ratio():
    provider._last_cached_ratio[("Qwen3", "sess-1")] = 0.93
    state, ratio = _lookup_dispatch_cache_state("Qwen3", "sess-1")
    assert state == "warm"
    assert ratio == pytest.approx(0.93)


def test_lookup_unknown_when_ratio_absent():
    """No seeded ratio ⇒ ``unknown``; the priced ratio stays the 0.0 fallback."""
    state, ratio = _lookup_dispatch_cache_state("Qwen3", "sess-absent")
    assert state == "unknown"
    assert ratio == pytest.approx(0.0)


def test_lookup_unknown_when_session_unknown():
    """No session id (or provider rejecting a falsy session) => unknown, never
    cold and never an exception in the logging path."""
    state, ratio = _lookup_dispatch_cache_state("Qwen3", None)
    assert state == "unknown"
    assert ratio == pytest.approx(0.0)

    state, ratio = _lookup_dispatch_cache_state("Qwen3", "unknown")
    assert state == "unknown"
    assert ratio == pytest.approx(0.0)


def test_lookup_fail_open_on_provider_error(monkeypatch):
    """Even if the provider lookup explodes, the metric path still resolves
    to unknown/0.0 instead of raising into the streaming loop: a failed
    lookup is an absence of evidence, not a cold measurement."""
    def _boom(_m, _s):
        raise RuntimeError("boom")

    monkeypatch.setattr(provider, "_get_cached_ratio", _boom)
    state, ratio = _lookup_dispatch_cache_state("Qwen3", "sess-2")
    assert state == "unknown"
    assert ratio == pytest.approx(0.0)


# ===================================================================
# Cache-ratio provenance — LP-0MXHNASKA004FDEX (parent AC1/AC4)
# ===================================================================
#
# Test-first contract for the dispatch line's cache fields, pinned before the
# stamp changes so the behaviour is driven by the contract rather than by a
# single ad-hoc assertion:
#
# * a dispatch whose routing ratio was never seeded **and** that carries no
#   measurement is ``cache_state=unknown`` — never ``cold`` — and its line
#   says ``cache_ratio_basis=unavailable``. A predicted ``0.0`` placeholder is
#   not evidence of a cold cache (parent LP-0MXHMKB22000800T);
# * a seeded numeric ratio keeps today's ``warm|restored|cold`` classification
#   and is labelled ``cache_ratio_basis=predicted``;
# * a measured window ratio outranks the prediction, so the same dispatch is
#   labelled ``cache_ratio_basis=measured``;
# * none of it is a priced input (parent AC4): the ratio handed to the
#   prefill-ETA / residency pricing paths and the calibration sample recorded
#   for the dispatch stay byte-identical to the pre-change behaviour.
#
# The cells below were pinned ``pytest.mark.xfail(strict=True)`` by the
# test-only slice (LP-0MXHNASKA004FDEX) so the tree stayed green before this
# implementation landed; that strict marker would now XPASS-fail, so the
# deliverable stamp (LP-0MXHNAWEG000Y9OE) removes it. The superseded ``cold``
# assertions above (``test_classify_cache_state_fail_open``,
# ``test_lookup_unknown_when_ratio_absent``,
# ``test_lookup_unknown_when_session_unknown``,
# ``test_lookup_fail_open_on_provider_error``) now assert ``unknown``.

MODEL = "Qwen3"


def test_seeded_predicted_zero_is_unknown_never_cold():
    """Parent AC1: a seeded predicted 0.0 is not evidence of a cold cache."""
    provider.set_cached_ratio(MODEL, "sess-predicted-zero", 0.0, source="save")
    state, ratio = _lookup_dispatch_cache_state(MODEL, "sess-predicted-zero")
    assert state == "unknown"
    assert ratio == 0.0
    assert helpers._dispatch_cache_ratio_basis(state, "predicted") == "unavailable"
    # A genuinely measured 0.0 stays cold evidence.
    provider.set_cached_ratio(MODEL, "sess-measured-zero", 0.0, source="usage")
    measured_state, _ = _lookup_dispatch_cache_state(MODEL, "sess-measured-zero")
    assert measured_state == "cold"


@pytest.mark.parametrize(
    "seeded,expected",
    [
        (0.93, "warm"),
        (0.5, "warm"),
        (0.2, "cold"),
        (0.001, "cold"),
    ],
)
def test_lookup_keeps_the_classification_of_a_seeded_ratio(seeded, expected):
    """A real numeric ratio still classifies ``warm|cold`` as today."""
    provider._last_cached_ratio[(MODEL, "sess-seeded")] = seeded
    state, ratio = _lookup_dispatch_cache_state(MODEL, "sess-seeded")
    assert state == expected
    assert ratio == pytest.approx(seeded)


def test_lookup_keeps_the_restored_label_for_a_snapshot_seeded_ratio():
    """A snapshot-seeded ratio stays ``restored`` (it is a prediction)."""
    provider.set_cached_ratio(MODEL, "sess-restored", 0.93, source="restored")
    state, ratio = _lookup_dispatch_cache_state(MODEL, "sess-restored")
    assert state == "restored"
    assert ratio == pytest.approx(0.93)


@pytest.mark.parametrize(
    "cache_state,window_ratio_basis,expected",
    [
        # No seeded ratio and no measurement: the pair the parent item demands.
        ("unknown", "predicted", "unavailable"),
        ("unknown", None, "unavailable"),
        # A seeded prediction is labelled predicted…
        ("cold", "predicted", "predicted"),
        ("warm", "predicted", "predicted"),
        ("restored", "predicted", "predicted"),
        # …and a measured window ratio always outranks it.
        ("cold", "measured", "measured"),
        ("warm", "measured", "measured"),
        ("unknown", "measured", "measured"),
    ],
)
def test_cache_ratio_basis_names_the_provenance(
    cache_state, window_ratio_basis, expected
):
    """``cache_ratio_basis`` says whether the cache fields are evidence."""
    assert (
        helpers._dispatch_cache_ratio_basis(cache_state, window_ratio_basis)
        == expected
    )


def test_an_unseeded_unmeasured_dispatch_is_unknown_and_unavailable():
    """The two helpers compose to the line the fix must emit."""
    state, ratio = _lookup_dispatch_cache_state(MODEL, "sess-absent")
    # ``resolve_window_ratio`` returns basis ``predicted`` when no measurement
    # exists, so this is exactly what the stamp sees on a real dispatch.
    _priced, window_basis = prefill_eta.resolve_window_ratio(ratio, None)
    assert (state, helpers._dispatch_cache_ratio_basis(state, window_basis)) == (
        "unknown",
        "unavailable",
    )


def test_predicted_basis_prices_identically_to_the_pre_change_path():
    """Parent AC4: the provenance marker is never a priced input.

    Same priced ratio, same prefill-ETA/residency fallbacks and the same
    recorded calibration sample as the pre-change call — the observability
    change cannot re-price a dispatch and so cannot double-count with
    LP-0MWRQ6LSV009DVP4.
    """
    provider.set_cached_ratio(MODEL, "sess-priced", 0.35, source="usage")
    state, ratio = _lookup_dispatch_cache_state(MODEL, "sess-priced")
    window_ratio, window_basis = prefill_eta.resolve_window_ratio(ratio, None)
    basis = helpers._dispatch_cache_ratio_basis(state, window_basis)
    assert basis == "predicted"

    # 1. The priced ratio is the routing prediction, byte for byte.
    assert ratio == pytest.approx(provider._get_cached_ratio(MODEL, "sess-priced"))
    assert window_ratio == pytest.approx(ratio)

    # 2. The residency/measured rung keeps its precedence and its fallback.
    assert prefill_eta.resolve_window_ratio(ratio, 0.99) == (0.99, "measured")
    assert prefill_eta.resolve_window_ratio(ratio, None) == (ratio, "predicted")

    # 3. The recorded calibration sample is identical: the marker is metadata.
    prefill_eta.record_dispatch_sample(MODEL, 10_000, window_ratio, 250.0)
    prefill_eta.record_dispatch_sample(
        MODEL, 10_000, window_ratio, 250.0, ratio_basis=basis
    )
    window = prefill_eta._samples[(MODEL, prefill_eta.bucket_for(10_000))]
    stamped, pre_change = list(window)[-2:]
    assert stamped == pre_change


def test_measured_basis_is_what_the_priced_window_reads():
    """A measurement still prices (and is recorded) as the measurement."""
    measured = 0.9996
    provider._last_cached_ratio[(MODEL, "sess-measured")] = 0.0
    state, ratio = _lookup_dispatch_cache_state(MODEL, "sess-measured")
    window_ratio, window_basis = prefill_eta.resolve_window_ratio(ratio, measured)
    assert helpers._dispatch_cache_ratio_basis(state, window_basis) == "measured"
    assert window_ratio == pytest.approx(measured)
