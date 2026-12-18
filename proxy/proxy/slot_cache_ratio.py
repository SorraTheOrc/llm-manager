"""Persist and restore the routing ``cached_ratio`` from a slot snapshot.

LP-0MVGD9YXH008O304 — the cold-cache routing gate derives

    new_tokens = estimated_tokens * (1 - cached_ratio)

where ``cached_ratio`` used to come *only* from ``provider._last_cached_ratio``,
an in-memory dict written solely from ``prompt_tokens_details.cached_tokens`` on
a previous local response.  Two consequences:

* a session whose KV prefix is sitting in a **persisted slot snapshot** was
  scored cold (82.8 % of routing decisions reported ``cached_ratio=0.00``), so
  every session above the economic cold threshold was permanently bypassed
  (``large_context_bypass``) even though llama-server could reuse the prefix;
* the dict is lost on every proxy restart, resetting the whole fleet to cold
  even though the KV snapshots survive on disk.

This module closes both gaps with a small **sidecar** written next to the slot
snapshot file (``slot_<session>.bin`` → ``slot_<session>.bin.ratio.json``):

* after a successful ``slot_save`` the proxy records how many prompt tokens are
  now in the saved KV cache (measured from the upstream ``usage`` block) plus a
  fingerprint of the request's message list;
* at routing time — including the first request after a proxy restart — the
  sidecar is read back, validated, and used to seed the routing ratio.

Correctness guards (registered in the intake's AC2/AC3):

* **prefix match** — the recorded message fingerprints must be a prefix of the
  incoming message list, so a changed system prompt or truncated history never
  earns credit;
* **cap** — the credited ratio is ``min(1.0, cached_tokens / estimated_tokens)``
  multiplied by a safety margin (``<= 1.0``), so restoration can never
  over-credit the measured value;
* **fail-open** — a missing/corrupt/expired sidecar, or any error, degrades to
  today's ``cached_ratio = 0`` behaviour rather than breaking dispatch.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger("llama-proxy.provider")

SIDECAR_SUFFIX = ".ratio.json"
"""Suffix appended to the slot snapshot filename (``slot_x.bin`` → ``slot_x.bin.ratio.json``)."""

SIDECAR_VERSION = 1
"""Schema version of the sidecar payload; unknown versions are ignored."""

DEFAULT_SAFETY_MARGIN = 0.9
"""Fraction of the measured cached tokens credited by default.

llama.cpp can invalidate its own checkpoints (``forcing full prompt
re-processing`` is expected on this hybrid-architecture Qwen per
``AGENTS.md``), so a restored snapshot is not a guarantee of a zero-cost
prefix.  Crediting 90 % of the measurement keeps the routing decision honest
when a few checkpoints are dropped.
"""

DEFAULT_TTL_SECONDS = 86400.0
"""Sidecar age beyond which the snapshot is no longer credited (24 h)."""

SOURCE_RESTORED = "restored"
"""Ratio-source label recorded when seeding from a slot snapshot."""

OUTCOME_FOUND = "found"
"""A valid sidecar seeded a credit (paired with the ``slot_ratio_restored`` line)."""

OUTCOME_MISSING_SNAPSHOT = "missing_snapshot"
"""A sidecar exists but its ``slot_<session>.bin`` snapshot does not."""

OUTCOME_MISSING_SIDECAR = "missing_sidecar"
"""A snapshot exists but no ``.ratio.json`` sidecar was written for it."""

OUTCOME_EXPIRED = "expired"
"""The sidecar is older than ``session_slot_ratio_ttl_seconds``."""

OUTCOME_MODEL_MISMATCH = "model_mismatch"
"""The sidecar was written for a different ``llama_model``."""

OUTCOME_PREFIX_MISMATCH = "prefix_mismatch"
"""The stored message fingerprints are not a prefix of the incoming messages."""

OUTCOME_EMPTY_RATIO = "empty_ratio"
"""The sidecar produced a zero credit (no cached or no estimated tokens)."""

SEED_OUTCOMES = (
    OUTCOME_FOUND,
    OUTCOME_MISSING_SNAPSHOT,
    OUTCOME_MISSING_SIDECAR,
    OUTCOME_EXPIRED,
    OUTCOME_MODEL_MISMATCH,
    OUTCOME_PREFIX_MISMATCH,
    OUTCOME_EMPTY_RATIO,
)
"""The documented ``slot_ratio_seed outcome=…`` vocabulary (LP-0MVJYZWWW005XGW7).

Every seed attempt for a session that *could* have a snapshot reports exactly
one of these at INFO, so the real failure mode of the restored-prefix feature
is measurable from logs. Sessions with no snapshot at all stay silent.
"""


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------


def sidecar_path(slot_filename: str | Path) -> Path:
    """Return the sidecar path for *slot_filename*."""
    return Path(str(slot_filename) + SIDECAR_SUFFIX)


def _config_float(server_config: dict | None, key: str, default: float) -> float:
    """Read a non-negative float from *server_config*, falling back to *default*."""
    if not isinstance(server_config, dict):
        return default
    raw = server_config.get(key, default)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return default
    if value < 0:
        return default
    return value


def safety_margin(server_config: dict | None) -> float:
    """Return the configured safety margin, clamped to ``[0.0, 1.0]``."""
    configured = _config_float(
        server_config, "session_slot_ratio_safety_margin", DEFAULT_SAFETY_MARGIN
    )
    return min(1.0, configured)


def ttl_seconds(server_config: dict | None) -> float:
    """Return the configured sidecar TTL in seconds (0 disables expiry)."""
    return _config_float(
        server_config, "session_slot_ratio_ttl_seconds", DEFAULT_TTL_SECONDS
    )


FULL_COVERAGE_KEY = "local_residency_sidecar_full_coverage_enabled"
"""Rollback key for the sidecar writer coverage (LP-0MXB3EIRL00627QL).

``false`` restores the pre-change writer coverage byte-for-byte: an eviction or
router save whose routing-credit prefix was corrected to zero (or never
recorded) writes no sidecar and logs ``slot_sidecar_write_skipped
reason=no_trustworthy_count`` exactly as before. A missing or malformed value
keeps the default (``true``) so a typo never silently disables the coverage.
"""


def full_coverage_enabled(server_config: dict | None) -> bool:
    """Whether the full sidecar-writer coverage is enabled.

    Reads :data:`FULL_COVERAGE_KEY`. Defaults to ``true`` when the key is
    absent, blank or malformed; ``false`` / ``0`` / ``off`` / ``no`` (any
    case, string or number) disables it. Mirrors the rollback convention used
    by ``local_unmeasured_residency_cold_enabled``.
    """
    if not isinstance(server_config, dict):
        return True
    raw = server_config.get(FULL_COVERAGE_KEY, True)
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        return raw != 0
    if isinstance(raw, str):
        value = raw.strip().lower()
        if value in {"false", "0", "off", "no"}:
            return False
        if value in {"true", "1", "on", "yes"}:
            return True
        return True
    return True


# ---------------------------------------------------------------------------
# Prompt prefix fingerprints
# ---------------------------------------------------------------------------


def _content_text(message: Any) -> str:
    """Return a stable text form of a message's ``content`` field.

    Plain strings pass through; multimodal part lists are JSON-serialised with
    sorted keys so the fingerprint is deterministic across processes.
    """
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    try:
        return json.dumps(content, sort_keys=True, separators=(",", ":"), default=str)
    except (TypeError, ValueError):
        return str(content)


def message_fingerprints(messages: Any) -> list[str]:
    """Return one SHA-256 hex digest per message (role + content).

    Message-level granularity keeps the check tokenizer-free: a stored digest
    list that is a prefix of the incoming list proves the conversation prefix
    is unchanged, which is exactly the condition under which llama-server can
    reuse the slot's KV prefix.
    """
    if not isinstance(messages, (list, tuple)):
        return []
    fingerprints: list[str] = []
    for message in messages:
        role = ""
        if isinstance(message, dict):
            role = str(message.get("role") or "")
        digest = hashlib.sha256()
        digest.update(role.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(_content_text(message).encode("utf-8"))
        fingerprints.append(digest.hexdigest())
    return fingerprints


def message_bytes(message: Any) -> int:
    """Return the UTF-8 byte size of one message's ``role`` + ``content``.

    The same fields, in the same order, that :func:`message_fingerprints`
    digests, so the size measured here covers exactly the content whose
    reuse the fingerprint prefix proves.  A non-dict message (or one with no
    content) measures its role only.
    """
    role = ""
    if isinstance(message, dict):
        role = str(message.get("role") or "")
    return len(role.encode("utf-8")) + 1 + len(_content_text(message).encode("utf-8"))


def appended_content_bytes(messages: Any, stored_fingerprints: Any) -> int:
    """Return the byte size of the content appended after a known prefix.

    *stored_fingerprints* is the recorded prefix's fingerprint list (see
    :func:`message_fingerprints`).  Every incoming message past the overlap
    with that prefix is *appended* content: it cannot be served from the KV
    prefix the previous dispatch measured, so it is real prefill work.

    * ``stored_fingerprints`` empty/absent → the whole prompt is appended
      (there is no known prefix boundary);
    * incoming shorter than the stored prefix (truncated history) → nothing is
      appended;
    * a non-list ``messages`` → ``0`` (fail-open, never a raise: this is a
      metric path).
    """
    if not isinstance(messages, (list, tuple)):
        return 0
    overlap = 0
    if isinstance(stored_fingerprints, (list, tuple)) and stored_fingerprints:
        overlap = min(len(stored_fingerprints), len(messages))
    return sum(message_bytes(message) for message in messages[overlap:])


def prefix_matches(stored: Any, incoming: Any) -> bool:
    """True when *stored* fingerprints cover a prefix of *incoming*.

    A changed system prompt (first element differs) or a history truncated from
    the front fails the check and earns no credit (AC2).  An incoming list
    shorter than the stored one is accepted when the overlapping elements
    match — the caller's token cap keeps the credit proportionate.
    """
    if not isinstance(stored, (list, tuple)) or not isinstance(incoming, (list, tuple)):
        return False
    if not stored or not incoming:
        return False
    overlap = min(len(stored), len(incoming))
    if overlap <= 0:
        return False
    return list(stored[:overlap]) == list(incoming[:overlap])


# ---------------------------------------------------------------------------
# Sidecar I/O
# ---------------------------------------------------------------------------


def write_slot_ratio_sidecar(
    slot_filename: str | Path,
    *,
    session_id: str | None,
    model: str | None,
    cached_tokens: int,
    prompt_tokens: int,
    messages: Any = None,
    fingerprints: list[str] | None = None,
    saved_at: datetime | None = None,
) -> bool:
    """Persist the post-save cache state next to the slot snapshot.

    ``cached_tokens`` is the measured number of tokens now resident in the
    saved KV cache (the served request's ``prompt_tokens``), so a later request
    whose message list extends this one can be credited for them.

    Callers that already hold the message fingerprints can pass them as
    *fingerprints* instead of *messages* — the eviction save path has no
    request body, only the session's recorded prefix (LP-0MVK0E80C009HUQC).

    Writes atomically (temp file + replace) and never raises: a sidecar failure
    must not fail the request or the slot save.
    """
    if not slot_filename or not session_id or not model:
        return False
    try:
        payload = {
            "version": SIDECAR_VERSION,
            "session_id": session_id,
            "model": model,
            "cached_tokens": int(cached_tokens),
            "prompt_tokens": int(prompt_tokens),
            "messages": (
                list(fingerprints)
                if fingerprints is not None
                else message_fingerprints(messages)
            ),
            "saved_at": (saved_at or datetime.now(UTC)).isoformat(),
        }
        # A sidecar must never outlive its snapshot (LP-0MX6995CP004YE7G). A
        # retire can land between llama-server writing the ``.bin`` and this
        # write (the sidecar is written after the save response, ~1 s later), and
        # then the pair is half-removed. Checked twice: before writing, and again
        # after the atomic replace, because the retire can land inside the write
        # as well.
        snapshot = Path(str(slot_filename))
        if not _snapshot_present(snapshot):
            logger.info(
                "slot_sidecar_write_skipped reason=snapshot_absent source=writer "
                "session=%s slot=%s",
                _short_session(session_id),
                _slot_basename(slot_filename),
            )
            return False
        path = sidecar_path(slot_filename)
        tmp_path = path.with_name(path.name + ".tmp")
        tmp_path.write_text(json.dumps(payload), encoding="utf-8")
        tmp_path.replace(path)
        if not _snapshot_present(snapshot):
            # Retired while we were writing: remove the orphan immediately rather
            # than leaving it for the daily cleanup.
            try:
                path.unlink(missing_ok=True)
            except Exception:
                pass
            logger.info(
                "slot_sidecar_orphaned_removed reason=snapshot_retired_during_write "
                "session=%s slot=%s",
                _short_session(session_id),
                _slot_basename(slot_filename),
            )
            return False
        return True
    except Exception:
        logger.debug("slot ratio sidecar write failed", exc_info=True)
        return False


def _snapshot_present(snapshot: Path) -> bool:
    """True when the snapshot file still exists (never raises)."""
    try:
        return snapshot.exists()
    except Exception:
        return False


def read_slot_ratio_sidecar(slot_filename: str | Path) -> dict | None:
    """Read and structurally validate the sidecar for *slot_filename*.

    Returns ``None`` when the sidecar is absent, unreadable, corrupt, or of an
    unknown schema version.
    """
    if not slot_filename:
        return None
    try:
        path = sidecar_path(slot_filename)
        if not path.exists():
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        logger.debug("slot ratio sidecar read failed", exc_info=True)
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("version") != SIDECAR_VERSION:
        return None
    if not isinstance(payload.get("messages"), list):
        return None
    try:
        payload["cached_tokens"] = int(payload.get("cached_tokens") or 0)
    except (TypeError, ValueError):
        return None
    return payload


def delete_slot_ratio_sidecar(slot_filename: str | Path | None) -> None:
    """Remove the sidecar for *slot_filename* (best effort)."""
    if not slot_filename:
        return
    try:
        sidecar_path(slot_filename).unlink(missing_ok=True)
    except Exception:
        logger.debug("slot ratio sidecar delete failed", exc_info=True)


# ---------------------------------------------------------------------------
# Ratio seeding
# ---------------------------------------------------------------------------


def message_coverage_cap(
    meta: dict | None, incoming_messages: int | None
) -> float | None:
    """The most reuse this snapshot can support, from its **message coverage**.

    ``stored_messages / incoming_messages`` — a snapshot holding 9 of 66 messages
    cannot serve 90 % of the prompt, whatever ``cached_tokens`` claims, because
    the KV it restores stops where the stored conversation stops
    (LP-0MXN6C33G006WO59).

    Returns ``None`` when the bound is unknowable (no usable count on either
    side), which leaves the caller's ratio unchanged rather than inventing a cap.
    """
    if not isinstance(meta, dict):
        return None
    try:
        stored = int(meta.get("stored_messages") or len(meta.get("messages") or []))
        incoming = int(incoming_messages or 0)
    except (TypeError, ValueError):
        return None
    if stored <= 0 or incoming <= 0:
        return None
    return min(1.0, stored / incoming)


def ratio_from_sidecar(
    meta: dict | None,
    estimated_tokens: int | float | None,
    margin: float = DEFAULT_SAFETY_MARGIN,
    incoming_messages: int | None = None,
) -> float:
    """Return the credited ratio for *meta*, capped by the measurement.

    ``ratio = min(1.0, cached_tokens / estimated_tokens) * margin`` — the
    measured fraction is the ceiling (AC3) and the margin can only reduce it.
    Returns ``0.0`` for missing/invalid measurements.

    When *incoming_messages* is supplied the ratio is additionally capped by the
    snapshot's **message coverage** (:func:`message_coverage_cap`), so a partial
    snapshot cannot promise reuse it cannot deliver. Measured 2026-12-14: the
    predicted ratio p50 was 0.76 on a coverage p50 of 0.62, with 62 % of seeds
    over-predicting — the cap is what makes a restored-slot credit safe to trust.
    """
    if not isinstance(meta, dict):
        return 0.0
    try:
        cached = float(meta.get("cached_tokens") or 0)
        estimate = float(estimated_tokens or 0)
    except (TypeError, ValueError):
        return 0.0
    if cached <= 0 or estimate <= 0:
        return 0.0
    measured = min(1.0, cached / estimate)
    try:
        clamped_margin = min(1.0, max(0.0, float(margin)))
    except (TypeError, ValueError):
        clamped_margin = DEFAULT_SAFETY_MARGIN
    ratio = min(1.0, measured * clamped_margin)
    coverage = message_coverage_cap(meta, incoming_messages)
    if coverage is not None:
        ratio = min(ratio, coverage)
    return ratio


def _parse_saved_at(saved_at: Any) -> datetime | None:
    """Parse an ISO-8601 ``saved_at`` value, returning ``None`` when unusable."""
    if not isinstance(saved_at, str) or not saved_at:
        return None
    try:
        saved = datetime.fromisoformat(saved_at)
    except (TypeError, ValueError):
        return None
    if saved.tzinfo is None:
        saved = saved.replace(tzinfo=UTC)
    return saved


def _reference_now(now: datetime | None) -> datetime:
    """Return *now* as an aware UTC timestamp (defaulting to the current time)."""
    reference = now or datetime.now(UTC)
    if reference.tzinfo is None:
        reference = reference.replace(tzinfo=UTC)
    return reference


def _age_seconds(saved_at: Any, now: datetime | None = None) -> int:
    """Return the sidecar age in whole seconds (``0`` when unparseable)."""
    saved = _parse_saved_at(saved_at)
    if saved is None:
        return 0
    return max(0, int((_reference_now(now) - saved).total_seconds()))


def _is_expired(saved_at: Any, ttl: float, now: datetime | None = None) -> bool:
    """True when *saved_at* (ISO-8601) is older than *ttl* seconds."""
    if ttl <= 0:
        return False
    saved = _parse_saved_at(saved_at)
    if saved is None:
        return True
    return (_reference_now(now) - saved).total_seconds() > ttl


# ---------------------------------------------------------------------------
# Seed-outcome instrumentation (LP-0MVJYZWWW005XGW7)
# ---------------------------------------------------------------------------


def _short_session(session_id: str | None) -> str:
    """Return the 8-character session prefix used by the proxy's log lines."""
    return session_id[:8] if session_id else "unknown"


def log_seed_outcome(
    outcome: str,
    *,
    session_id: str | None,
    model_name: str | None,
    stored_messages: int = 0,
    incoming_messages: int = 0,
    age_s: int = 0,
    cached_ratio: float = 0.0,
    slot: str | None = None,
) -> None:
    """Emit one INFO ``slot_ratio_seed outcome=…`` line for a seed decision.

    Behaviour-neutral: this only observes the seed path. The vocabulary is
    documented in ``proxy/docs/routing.md`` so reporting tools can sum outcomes
    with a single ``grep -c`` per outcome.
    """
    # ``slot=`` is the basename of the resolved snapshot, appended LAST so every
    # existing field order and parser keeps matching (LP-0MVTFITHI00948Y5).
    suffix = f" slot={_slot_basename(slot)}" if slot else ""
    logger.info(
        "slot_ratio_seed outcome=%s session=%s model=%s stored_messages=%d "
        "incoming_messages=%d age_s=%d cached_ratio=%.2f%s",
        outcome,
        _short_session(session_id),
        model_name,
        int(stored_messages),
        int(incoming_messages),
        int(age_s),
        float(cached_ratio),
        suffix,
    )


def _slot_basename(slot: Any) -> str:
    """Basename of a snapshot path, for logging. Never raises."""
    try:
        return Path(str(slot)).name
    except Exception:
        return str(slot)


def _adopt_engine_snapshot(
    slot_filename: str | Path,
    *,
    model_name: str | None,
    session_id: str | None,
    messages: Any,
    server_config: dict | None,
    now: float | None = None,
) -> dict | None:
    """Write (and return) a sidecar for an engine-written snapshot, or ``None``.

    LP-0MXKZGJVS00182TC. llama-server writes ``slot_<session>.bin`` itself when
    ``--slot-save-path`` is configured, so those files never got a sidecar and
    could never be seeded. This pairs one **at seed time**, using a count the
    proxy already trusts:

    1. the session's recorded prompt prefix (``provider.get_recorded_prompt_prefix``),
       accepted only when its message fingerprints still prefix-match the
       incoming conversation — the same rule the sidecar writer uses;
    2. otherwise nothing.

    Hard constraints, because this runs on the routing path:

    - **never invent a token count** — no trustworthy record means no sidecar;
    - **bounded** — one attempt per seed, no retry;
    - **fail-open** — any error returns ``None`` and the caller behaves exactly
      as before;
    - **idempotent** — a sidecar that already exists is never rewritten.

    Every skip is logged as ``slot_sidecar_adopt_skipped`` with its reason, so an
    unpaired snapshot stays attributable.
    """

    def _skip(reason: str) -> None:
        logger.info(
            "slot_sidecar_adopt_skipped reason=%s session=%s model=%s slot=%s",
            reason,
            _short_session(session_id),
            model_name or "unknown",
            _slot_basename(slot_filename),
        )

    if not session_id or not model_name:
        _skip("no_session_identity")
        return None
    try:
        if sidecar_path(slot_filename).exists():
            # Already paired (another seed won the race, or the proxy saved it):
            # never rewrite, just read it.
            return read_slot_ratio_sidecar(slot_filename)
        from proxy.provider import (
            get_recorded_prompt_prefix,
            get_sidecar_prefix_measurement,
        )

        # Candidate measured counts, most trusted first. The *routing* prefix
        # may have been corrected to zero by the divergence ceiling
        # (`_apply_divergence_ceiling`) even though the dispatch measured the
        # whole prompt into the slot; the uncapped sidecar measurement keeps
        # the measured prompt and its fingerprints (LP-0MXB3EIRL00627QL). With
        # ``local_residency_sidecar_full_coverage_enabled`` on, use it as the
        # fallback so an engine-written snapshot is not stranded as
        # ``missing_sidecar`` (this item, AC1).
        candidates: list[tuple[int, Any, str]] = []
        recorded = get_recorded_prompt_prefix(model_name, session_id)
        if recorded:
            try:
                rec_tokens = int(recorded[0] or 0)
            except (TypeError, ValueError):
                rec_tokens = 0
            if rec_tokens > 0:
                candidates.append((rec_tokens, recorded[1], "recorded"))
        try:
            if full_coverage_enabled(server_config):
                uncapped = get_sidecar_prefix_measurement(model_name, session_id)
                if uncapped:
                    try:
                        uncapped_tokens = int(uncapped[0] or 0)
                    except (TypeError, ValueError):
                        uncapped_tokens = 0
                    if uncapped_tokens > 0 and uncapped != (
                        recorded[0] if recorded else None,
                        recorded[1] if recorded else None,
                    ):
                        candidates.append(
                            (uncapped_tokens, uncapped[1], "sidecar")
                        )
        except Exception:
            pass
        if not candidates:
            _skip("no_trustworthy_count")
            return None
        incoming_fingerprints = message_fingerprints(messages)
        chosen = None
        mismatch = False
        for tokens, fingerprints, _label in candidates:
            if not prefix_matches(fingerprints, incoming_fingerprints):
                mismatch = True
                continue
            chosen = (tokens, fingerprints)
            break
        if chosen is None:
            _skip("prefix_mismatch" if mismatch else "no_trustworthy_count")
            return None
        tokens, fingerprints = chosen
        written = write_slot_ratio_sidecar(
            slot_filename,
            session_id=session_id,
            model=model_name,
            cached_tokens=tokens,
            prompt_tokens=tokens,
            fingerprints=fingerprints,
            saved_at=None if now is None else datetime.fromtimestamp(now, UTC),
        )
        if not written:
            _skip("write_failed")
            return None
        logger.info(
            "slot_sidecar_adopted session=%s model=%s cached_tokens=%d slot=%s",
            _short_session(session_id),
            model_name,
            tokens,
            _slot_basename(slot_filename),
        )
        return read_slot_ratio_sidecar(slot_filename)
    except Exception:
        _skip("exception")
        return None


def _message_count(messages: Any) -> int:
    """Return the number of messages in *messages* (``0`` when not a list)."""
    if isinstance(messages, (list, tuple)):
        return len(messages)
    return 0


def _log_orphan_sidecar(
    candidates: list[str],
    *,
    session_id: str | None,
    model_name: str | None,
    incoming_messages: int,
    now: datetime | None,
) -> None:
    """Log ``missing_snapshot`` when a sidecar exists without its snapshot.

    Sessions with neither a snapshot nor a sidecar stay silent: they are the
    common case and logging them would flood the routing log.
    """
    for candidate in candidates:
        try:
            if not sidecar_path(candidate).exists():
                continue
        except Exception:
            continue
        meta = read_slot_ratio_sidecar(candidate)
        log_seed_outcome(
            OUTCOME_MISSING_SNAPSHOT,
            session_id=session_id,
            model_name=model_name,
            stored_messages=_message_count(meta.get("messages")) if meta else 0,
            incoming_messages=incoming_messages,
            age_s=_age_seconds(meta.get("saved_at"), now) if meta else 0,
            cached_ratio=0.0,
            # The snapshot is gone but its sidecar remains: name that candidate,
            # which is the "orphan sidecar" shape (LP-0MX6995CP004YE7G).
            slot=candidate,
        )
        return


def _candidate_slot_filenames(
    slot_path: str | Path, session_id: str, endpoint: str | None
) -> list[str]:
    """Return the snapshot filenames a session could own, most specific first.

    The first candidate is llama-server's real save location: the cache root
    plus ``slot_<session>.bin`` (the server accepts only a bare filename and
    writes it under ``--slot-save-path``). A legacy ``{host}-{port}``
    subdirectory is appended when an endpoint is known so snapshots written by
    the pre-fix layout are still found (LP-0MVVI8TEU006KTOZ, superseding the
    subdirectory assumption of LP-0MRPILSMW004T4H8 / LP-0MVK0E80C009HUQC).
    """
    try:
        from proxy.session import _endpoint_host_port, _slot_filename_for_session
    except Exception:
        return []
    candidates: list[str] = []
    # The snapshot lives in llama-server's own ``--slot-save-path`` (the cache
    # root): it accepts only a bare filename, so the endpoint dimension never
    # reached the on-disk path (LP-0MVVI8TEU006KTOZ). The endpoint
    # subdirectory is kept only as a legacy fallback for snapshots written by
    # the older layout so they are still discovered and retired.
    try:
        candidates.append(_slot_filename_for_session(session_id, Path(slot_path)))
    except Exception:
        return candidates
    if endpoint:
        try:
            host, port = _endpoint_host_port(endpoint)
            legacy = _slot_filename_for_session(
                session_id, Path(slot_path) / f"{host}-{port}"
            )
            if legacy not in candidates:
                candidates.append(legacy)
        except Exception:
            pass
    return candidates


def seed_cached_ratio(
    server_config: dict | None,
    body_json: Any,
    model_name: str | None,
    session_id: str | None,
    estimated_tokens: int | None,
    endpoint: str | None = None,
    now: datetime | None = None,
) -> str | None:
    """Seed the routing ratio from the persisted slot snapshot.

    Returns the ratio-source label (``"restored"``) when a credit was applied,
    otherwise ``None`` — meaning the caller keeps today's behaviour
    (``cached_ratio`` unchanged, typically 0.0 for a cold session).

    Validation order (each failure degrades to ``None``):

    1. slot persistence configured (``session_slot_save_path``) and the
       snapshot file exists;
    2. a readable, versioned sidecar exists;
    3. the sidecar's model matches the local provider's ``llama_model``;
    4. the sidecar is not older than ``session_slot_ratio_ttl_seconds``;
    5. the sidecar's message fingerprints prefix-match the incoming messages
       (AC2 — changed system prompt / truncated history earns nothing).

    Every decision for a session that *could* have a snapshot is recorded at
    INFO as ``slot_ratio_seed outcome=…`` (LP-0MVJYZWWW005XGW7): the seed path
    made zero contact for 54.4 h and the failure mode was unobservable while
    the only diagnostic was DEBUG. The logging is behaviour-neutral — no
    branch, threshold or credited value changed.
    """
    if not session_id or not model_name or not isinstance(server_config, dict):
        return None
    slot_path = server_config.get("session_slot_save_path")
    if not slot_path:
        return None

    messages = body_json.get("messages") if isinstance(body_json, dict) else None
    incoming_messages = _message_count(messages)

    candidates = _candidate_slot_filenames(slot_path, session_id, endpoint)
    slot_filename = None
    for candidate in candidates:
        try:
            if Path(candidate).exists():
                slot_filename = candidate
                break
        except Exception:
            continue
    if not slot_filename:
        _log_orphan_sidecar(
            candidates,
            session_id=session_id,
            model_name=model_name,
            incoming_messages=incoming_messages,
            now=now,
        )
        return None

    meta = read_slot_ratio_sidecar(slot_filename)
    if meta is None:
        # ADOPTION (LP-0MXKZGJVS00182TC). A snapshot with no sidecar was written
        # by llama-server's own checkpoint machinery (`save_slot_ch` with
        # `--slot-save-path`), not by the proxy's save call, so nothing ever
        # paired it. Measured 2026-12-12: 7 of 7 proxy-written snapshots had a
        # sidecar and 0 of 5 engine-written ones did — the loss is exactly the
        # files the proxy never wrote.
        #
        # Pair it now **only** from a trustworthy count the proxy already holds
        # for this session, prefix-matched against the incoming conversation. Any
        # failure, mismatch or absent record leaves today's behaviour untouched
        # and records why, so the unpaired file stays attributable.
        adopted = _adopt_engine_snapshot(
            slot_filename,
            model_name=model_name,
            session_id=session_id,
            messages=messages,
            server_config=server_config,
            now=now,
        )
        if adopted is None:
            log_seed_outcome(
                OUTCOME_MISSING_SIDECAR,
                session_id=session_id,
                model_name=model_name,
                incoming_messages=incoming_messages,
                slot=slot_filename,
            )
            return None
        meta = adopted

    stored_messages = _message_count(meta.get("messages"))

    stored_messages = _message_count(meta.get("messages"))
    age_s = _age_seconds(meta.get("saved_at"), now)
    stored_model = meta.get("model")
    if stored_model and str(stored_model) != str(model_name):
        log_seed_outcome(
            OUTCOME_MODEL_MISMATCH,
            session_id=session_id,
            model_name=model_name,
            stored_messages=stored_messages,
            incoming_messages=incoming_messages,
            age_s=age_s,
            slot=slot_filename,
        )
        return None
    if _is_expired(meta.get("saved_at"), ttl_seconds(server_config), now):
        log_seed_outcome(
            OUTCOME_EXPIRED,
            session_id=session_id,
            model_name=model_name,
            stored_messages=stored_messages,
            incoming_messages=incoming_messages,
            age_s=age_s,
            slot=slot_filename,
        )
        return None

    if not prefix_matches(meta.get("messages"), message_fingerprints(messages)):
        log_seed_outcome(
            OUTCOME_PREFIX_MISMATCH,
            session_id=session_id,
            model_name=model_name,
            stored_messages=stored_messages,
            incoming_messages=incoming_messages,
            age_s=age_s,
            slot=slot_filename,
        )
        return None

    # Coverage-bounded credit (LP-0MXN6C33G006WO59): the sidecar's token count is
    # a measurement of *its* prompt, but the snapshot only holds the messages it
    # stored — so the promise is capped at what the restored KV can actually
    # serve. Measured 2026-12-14: ratio p50 0.76 against coverage p50 0.62, with
    # 739 of 1 199 seeds (62 %) promising more than their coverage.
    margin = safety_margin(server_config)
    uncapped_ratio = ratio_from_sidecar(meta, estimated_tokens, margin)
    ratio = ratio_from_sidecar(
        meta, estimated_tokens, margin, incoming_messages=incoming_messages
    )
    if ratio <= 0.0:
        log_seed_outcome(
            OUTCOME_EMPTY_RATIO,
            session_id=session_id,
            model_name=model_name,
            stored_messages=stored_messages,
            incoming_messages=incoming_messages,
            age_s=age_s,
            slot=slot_filename,
        )
        return None

    try:
        from proxy.provider import set_cached_ratio

        set_cached_ratio(
            model_name,
            session_id,
            ratio,
            source=SOURCE_RESTORED,
        )
    except Exception:
        logger.debug("slot ratio seeding failed", exc_info=True)
        return None
    log_seed_outcome(
        OUTCOME_FOUND,
        session_id=session_id,
        model_name=model_name,
        stored_messages=stored_messages,
        incoming_messages=incoming_messages,
        age_s=age_s,
        cached_ratio=ratio,
        slot=slot_filename,
    )
    if uncapped_ratio > ratio + 1e-9:
        # One countable line per corrected seed, so the size of the over-credit
        # class is measured rather than inferred from the aggregate ratio.
        coverage = message_coverage_cap(meta, incoming_messages)
        logger.info(
            "slot_ratio_seed_capped session=%s model=%s stored_messages=%d "
            "incoming_messages=%d coverage=%.4f uncapped_ratio=%.4f "
            "cached_ratio=%.4f slot=%s",
            session_id[:8] if session_id else "unknown",
            model_name,
            stored_messages,
            incoming_messages,
            coverage if coverage is not None else 0.0,
            uncapped_ratio,
            ratio,
            slot_filename,
        )
    logger.info(
        "slot_ratio_restored session=%s model=%s cached_tokens=%d "
        "estimated_tokens=%s cached_ratio=%.3f",
        session_id[:8] if session_id else "unknown",
        model_name,
        int(meta.get("cached_tokens") or 0),
        estimated_tokens,
        ratio,
    )
    return SOURCE_RESTORED
