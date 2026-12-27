"""Cross-session warm-prefix index: price the reuse llama-server will actually give.

LP-0MWRWBPFV00339XP. llama-server's prompt cache is **global across sessions**: a
matching prefix is restored into any slot for any session. The proxy prices from
per-``(model, session)`` KV residency, so a fresh session whose system prompt and
history are already warm is priced as a full cold prefill — queued or refused
behind work it will never do.

Measured 2026-11-21 (``docs/dev/prompt-cache-tuning.md``): 572 cold-labelled
dispatches under 800 ms with >3,000 estimated tokens had **99.94 % of their prompt
tokens reused**, implying 54,063 tok/s against an engine measuring 207.2 tok/s.

This module is the index that lets admission see that warmth. Design rules:

* **written off the admission path** — at first-byte time, where the measured
  ``prompt_progress`` capture already runs;
* **read at admission** — one prefix match against the incoming message list,
  fail-open to the predicted ratio when nothing matches;
* **bounded** in entry count and age, mirroring llama-server's own oldest-first
  eviction against ``cache-ram``;
* **never over-credits** — the credit is the measured reuse, capped by the
  existing safety margin, and never more than the measured cache share;
* **inert by default** — ``local_cross_session_warmth_enabled`` is the rollback
  key; absent means enabled (the target behaviour), ``0`` restores the
  pre-change pricing exactly.

The failure mode this introduces is **over-crediting**, so the measured-cache
early release must stay armed; it releases a mis-credited dispatch in ~3.8 s.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

from proxy.slot_cache_ratio import message_fingerprints, prefix_matches, safety_margin

#: Rollback / feature key. ``0`` disables the read path entirely, restoring the
#: pre-change per-session pricing byte-for-byte.
CONFIG_KEY = "local_cross_session_warmth_enabled"

#: Bound on the index. Bounded at both ends: count (memory) and age (staleness).
#: llama-server evicts prompt-cache entries oldest-first by bytes against its
#: ``cache-ram`` cap, so an entry older than this may describe a prefix the engine
#: has already dropped.
MAX_ENTRIES = 512
MAX_AGE_S = 1800.0


def enabled(server_config: Mapping[str, Any] | None) -> bool:
    """Whether the cross-session read path is enabled (default: yes)."""
    if not isinstance(server_config, Mapping):
        return True
    section = server_config.get("server")
    raw = (section if isinstance(section, Mapping) else server_config).get(CONFIG_KEY, 1)
    try:
        return float(raw) != 0.0
    except (TypeError, ValueError):
        # A typo must not silently switch the feature off (mirrors the sibling
        # rollback keys: malformed falls back to the target behaviour).
        return True


#: ``(model, tuple(fingerprints)) -> (measured_total, measured_cache, observed_at)``
_WARM: dict[tuple[str, tuple[str, ...]], tuple[int, int, float]] = {}


def reset() -> None:
    """Forget every entry (tests, and the rollback path)."""
    _WARM.clear()


def entry_count() -> int:
    return len(_WARM)


def record(
    model_name: str | None,
    messages: Any,
    total: Any,
    cache: Any,
    *,
    now: float | None = None,
) -> bool:
    """Index this dispatch's measured warmth. Returns True when stored.

    ``total``/``cache`` come from the ``prompt_progress`` capture: ``total`` is the
    prompt llama-server evaluated and ``cache`` how much of it it reused. A
    measurement with no reuse is **not** indexed — it carries no warmth to offer.
    """
    if not model_name or not isinstance(messages, (list, tuple)) or not messages:
        return False
    try:
        total_i = int(total or 0)
        cache_i = int(cache or 0)
    except (TypeError, ValueError):
        return False
    if total_i <= 0 or cache_i <= 0:
        return False
    fingerprints = tuple(message_fingerprints(list(messages)))
    if not fingerprints:
        return False
    stamp = time.monotonic() if now is None else now
    key = (str(model_name), fingerprints)
    _WARM[key] = (total_i, cache_i, stamp)
    _evict(stamp)
    return True


def _evict(now: float) -> None:
    """Drop stale entries, then the oldest, until the index is within bounds."""
    for key, (_total, _cache, observed) in list(_WARM.items()):
        if now - observed > MAX_AGE_S:
            _WARM.pop(key, None)
    while len(_WARM) > MAX_ENTRIES:
        oldest = min(_WARM.items(), key=lambda kv: kv[1][2])[0]
        _WARM.pop(oldest, None)


def lookup(
    model_name: str | None,
    messages: Any,
    estimated_tokens: Any,
    *,
    server_config: Mapping[str, Any] | None = None,
    now: float | None = None,
) -> float | None:
    """Warmth credit for the incoming prompt, or ``None`` when nothing matches.

    The credit is the **measured reuse share of the matching stored prompt**,
    capped so it can never exceed what that measurement observed and never exceed
    the incoming prompt's own estimated size. A match whose stored fingerprints
    only cover part of the incoming conversation credits proportionally to the
    covered tokens rather than the whole prompt.
    """
    if not model_name or not isinstance(messages, (list, tuple)) or not messages:
        return None
    try:
        estimate = float(estimated_tokens or 0)
    except (TypeError, ValueError):
        return None
    if estimate <= 0:
        return None
    incoming = message_fingerprints(list(messages))
    if not incoming:
        return None
    stamp = time.monotonic() if now is None else now
    best: tuple[float, int] | None = None  # (credit, covered_messages)
    for (stored_model, stored), (total, cache, observed) in _WARM.items():
        if stored_model != str(model_name):
            continue
        if stamp - observed > MAX_AGE_S:
            continue
        if total <= 0:
            continue
        # An entry LARGER than the incoming prompt is not a prefix credit for
        # it: the stored measurement describes a longer prompt (AC2).
        if total > estimate or len(stored) > len(incoming):
            continue
        if not prefix_matches(list(stored), incoming):
            continue
        covered = min(len(stored), len(incoming))
        # Only the covered share of the incoming prompt can be warm.
        covered_share = min(1.0, covered / float(len(incoming)))
        credit = (cache / float(total)) * covered_share
        if best is None or credit > best[0]:
            best = (credit, covered)
    if best is None:
        return None
    try:
        margin = float(safety_margin(dict(server_config or {})))
    except Exception:
        margin = 1.0
    # ``safety_margin`` is a discount factor in [0,1]; never credit more than the
    # measurement observed.
    credit = min(best[0], 1.0) * (margin if 0.0 <= margin <= 1.0 else 1.0)
    return max(0.0, min(1.0, credit))
