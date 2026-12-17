"""
Web UI Module

Handles HTML endpoints and Web UI for the proxy server.
Uses lazy server import (_srv()) to avoid circular imports.
"""

import asyncio
import json
import math
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastapi import HTTPException
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, StreamingResponse

from proxy import quota_state
from proxy.lifecycle import _extract_router_model_ids
from proxy.observability import _query_slots_detail
from proxy.prompt_resolver import compose_messages, resolve_system_prompt
from proxy.provider import (
    format_active_status,
    format_available_times,
    format_budget_status,
    get_local_model_name_from_providers,
    get_model_type,
    get_remote_endpoint,
)
from proxy.router_helpers import _get_per_model_queries
from proxy.session_recorder import MAX_SESSION_DROPDOWN_COUNT


# ---------------------------------------------------------------------------
# Lazy server import
# ---------------------------------------------------------------------------
def _srv():
    import proxy.server as _m
    return _m


def _has_fallback_providers(model_cfg):
    """Check if a model config has providers that need fallback routing.

    Returns ``True`` when there are multiple providers or at least one
    remote provider — scenarios where ``proxy_with_fallback`` is needed
    to cascade through alternatives.  A single local provider does NOT
    need fallback; direct ``proxy_to_local`` preserves the original
    response (e.g., a transient 503) instead of converting it to the
    generic "All providers exhausted" error.
    """
    providers = model_cfg.get("providers") or []
    if not isinstance(providers, list):
        return False
    if len(providers) > 1:
        return True
    first = providers[0] if providers else {}
    return isinstance(first, dict) and first.get("type") == "remote"


def _model_can_route_remote(model_cfg) -> bool:
    """Return True when *model_cfg*'s chain contains a remote provider.

    This mirrors the dispatch path's provider selection: both
    ``_dispatch_local_model_load`` and ``proxy_with_fallback`` iterate the
    model's ``providers`` list and can only ever reach a remote provider when
    that list contains one.  A purely local chain (single local provider or
    multiple local backends) has no remote escape hatch, so a request for it
    can only be served by the local backend.

    Used by the startup ramp gate (LP-0MUAY9AMS002O2ZO) so the gate is driven
    by the same provider-chain structure the router dispatches on — the two
    cannot diverge: no remote provider in the chain means no remote dispatch.
    """
    if not isinstance(model_cfg, dict):
        return False
    providers = model_cfg.get("providers") or []
    if not isinstance(providers, list):
        return False
    return any(
        isinstance(p, dict) and p.get("type") == "remote" for p in providers
    )


def _current_priority_window() -> str:
    """Human-readable cheap-window state for the UI indicator.

    "active" when the request would route as low (during the configured
    cheap window); "off" otherwise. Replaces the retired operating-mode
    indicator (LP-0MVDT94F0003VHUA AC4 — the mode indicator was removed).
    """
    try:
        from proxy import server as _srv

        cfg = getattr(_srv, "config", None)
        server_cfg = cfg.get("server", {}) if isinstance(cfg, dict) else {}
        from proxy.priority import in_cheap_window

        return "active" if in_cheap_window(server_cfg) else "off"
    except Exception:
        return "off"


def _quota_cell_text(provider_cfg: dict, config) -> str:
    """Home-page quota text for one provider entry (never raises).

    Degrades to an empty string when the quota surface is unavailable or the
    entry has no polled state, so the home page can never be broken by quota
    observability (LP-0MVF7KQED005TG9Z AC2b).
    """
    try:
        return quota_state.format_quota_status(
            provider_cfg, config if isinstance(config, dict) else None
        )
    except Exception:  # pragma: no cover - defensive
        return ""


def _quota_status_payload(config):
    """The ``quota`` section for ``/events``, or ``None`` when unavailable.

    A quota-surface failure must never break the SSE status stream, so any
    error degrades to ``None`` (the same "absent state" shape a pre-poll
    process already produces).
    """
    try:
        return quota_state.quota_status_payload(
            config if isinstance(config, dict) else None
        )
    except Exception:  # pragma: no cover - defensive
        return None


def _build_home_model_rows(srv) -> str:
    """Build the Home tab model endpoint table rows.

    Returns an HTML string with one table row per provider entry in the
    fallback chain (not one row per model config key).  The table shows:
    - Model (1st col): the config key (rowspans across providers in chain)
    - Type: provider type (local/remote)
    - Primary Endpoint: the endpoint URL for this specific provider
    - Model (4th col): the provider-level model name (llama_model for
      local, endpoint model for remote)
    """
    rows = ""
    model_type_labels = {"local": "Local", "remote": "Remote"}
    model_type_badges = {"local": "badge-type-local", "remote": "badge-type-remote"}
    for name, cfg in srv.config.get("models", {}).items():
        providers = cfg.get("providers") or []
        provider_count = 0
        for p in providers:
            if isinstance(p, dict):
                provider_count += 1

        if provider_count == 0:
            continue

        # Type badge for this config key (first row only)
        model_type = get_model_type(cfg) or "unknown"
        type_label = model_type_labels.get(model_type, model_type.title())
        type_badge_class = model_type_badges.get(model_type, "badge-type-unknown")

        rowspan_attr = f' rowspan="{provider_count}"' if provider_count > 1 else ""

        for idx, p in enumerate(providers):
            if not isinstance(p, dict):
                continue

            endpoint = p.get("endpoint") or p.get("llama_model", "") or "-"
            provider_model_name = p.get("model") or p.get("llama_model") or p.get("name", "") or "-"
            is_first = idx == 0

            # Build the endpoint display
            endpoint_display = (
                f'<span class="provider-endpoint">{endpoint}</span>'
            )

            # Model name (4th col): primary at top, fallbacks below with indent
            if is_first:
                model_display = (
                    f'<span class="provider-model primary-model">{provider_model_name}</span>'
                )
            else:
                model_display = (
                    f'<span class="provider-model fallback-model">'
                    f'  <span class="fallback-indicator">↳ fallback:</span> {provider_model_name}'
                    f'</span>'
                )

            # Active times + status (via shared provider helpers — single source of truth)
            active_times = format_available_times(p)
            active_status = format_active_status(p)
            if active_status == "Active":
                status_cell = '<span class="badge-active">Active</span>'
            else:
                status_cell = '<span class="badge-inactive">Inactive</span>'
            active_times_cell = f'<span class="active-times">{active_times}</span>'
            # Remaining request budget for gated (free-tier) entries
            # (LP-0MVDQ1GMO00801PL) — empty for ungated providers.
            budget_status = format_budget_status(p)
            if budget_status:
                active_times_cell += (
                    f' <span class="provider-budget">{budget_status}</span>'
                )
            # Derived quota state (LP-0MVF7KQED005TG9Z): remaining allowance,
            # reset countdown and surge state next to availability / budget.
            # Empty when the entry has never been polled, so a disabled
            # feature or a pre-poll process renders exactly as before.
            quota_status = _quota_cell_text(p, srv.config)
            if quota_status:
                active_times_cell += (
                    f' <span class="provider-quota">{quota_status}</span>'
                )

            if is_first:
                rows += f"""
        <tr>
            <td{rowspan_attr}><code>{name}</code></td>
            <td{rowspan_attr}><span class="badge-type {type_badge_class}">{type_label}</span></td>
            <td>{endpoint_display}</td>
            <td>{model_display}</td>
            <td>{active_times_cell}</td>
            <td>{status_cell}</td>
        </tr>"""
            else:
                rows += f"""
        <tr>
            <td>{endpoint_display}</td>
            <td>{model_display}</td>
            <td>{active_times_cell}</td>
            <td>{status_cell}</td>
        </tr>"""
    return rows


async def index(request: Request):
    """Serve the index page with API documentation."""
    # Build models table rows and quick link buttons for local models
    srv = _srv()
    models_rows = ""
    model_buttons = ""
    model_options = ""
    for name, cfg in srv.config.get("models", {}).items():
        model_type = get_model_type(cfg) or "unknown"
        aliases = ", ".join(cfg.get("aliases", [])) or "—"
        endpoint = get_remote_endpoint(cfg) if model_type == "remote" else "Local llama-server"
        type_badge = '<span class="badge badge-local">Local</span>' if model_type == "local" else ('<span class="badge badge-remote">Remote</span>' if model_type == "remote" else '<span class="badge badge-unknown">Unknown</span>')

        # Build model dropdown options
        # Consider both the config key (name) and the underlying llama_model when
        # deciding which option is selected so UIs that compare against the
        # resolved llama-server id still show the correct active model.
        selected = ""
        try:
            lm = get_local_model_name_from_providers(cfg)
            if not lm:
                lm = name
            if name == srv.current_model or lm == srv.current_model:
                selected = "selected"
        except Exception:
            selected = "selected" if name == srv.current_model else ""
        type_label = "Local" if model_type == "local" else "Remote"
        model_options += f'<option value="{name}" {selected}>{name} ({type_label})</option>'

        # Add switch button for local models that aren't currently loaded
        action_cell = ""
        if model_type == "local":
            llama_model = get_local_model_name_from_providers(cfg)
            if not llama_model:
                llama_model = name
            # Consider model active when either the user-visible name or the
            # resolved llama_model matches the current_model state.
            if llama_model != srv.current_model and name != srv.current_model:
                action_cell = f'<button class="btn-switch" onclick="switchModel(\'{name}\')">Load Model</button>'
                model_buttons += f'<button class="btn-switch btn-model" onclick="switchModel(\'{name}\')">Load {name}</button>'
            else:
                action_cell = '<span class="badge badge-active">Active</span>'

        models_rows += f"""
        <tr>
            <td><code>{name}</code></td>
            <td>{type_badge}</td>
            <td><code>{aliases}</code></td>
            <td>{endpoint}</td>
            <td>{action_cell}</td>
        </tr>"""

    # Build list of local model names for JavaScript
    import json
    local_model_names = [name for name, cfg in srv.config.get("models", {}).items() if get_model_type(cfg) == "local"]
    local_model_names_json = json.dumps(local_model_names)

    router_mode = srv.config.get("server", {}).get("llama_router_mode", False)
    router_models = None
    if router_mode:
        router_models = await srv.router_list_models()

    # Prefer configured provider host when present (e.g. Tailscale mapping)
    providers_cfg = srv.config.get('providers') if isinstance(srv.config.get('providers'), dict) else {}
    proxy_cfg = providers_cfg.get('Proxy') if providers_cfg else None
    provider_host = None
    if isinstance(proxy_cfg, dict):
        provider_host = proxy_cfg.get('host') or proxy_cfg.get('url') or proxy_cfg.get('base')
    provider_host_html = f'<div class="status-item"><strong>Provider:</strong> <code id="providerHost">{provider_host}</code></div>' if provider_host else ''
    # Base URL from incoming request (includes scheme and host:port)
    base = provider_host.rstrip('/') if provider_host else str(request.base_url).rstrip('/')

    # Load template from external file
    _templates_dir = Path(__file__).parent.parent / "templates"
    html_content = (_templates_dir / "index.html").read_text(encoding="utf-8")

    # Substitute placeholders
    html_content = html_content.replace('__PROVIDER_HOST_HTML__', provider_host_html)
    html_content = html_content.replace('__CURRENT_MODEL_DISPLAY__', srv.current_model or 'None')
    html_content = html_content.replace('__CURRENT_MODE__', _current_priority_window())
    html_content = html_content.replace('__ROUTER_MODE_STR__', 'true' if router_mode else 'false')
    html_content = html_content.replace('__ROUTER_MODE_DISPLAY__', 'flex' if router_mode else 'none')
    html_content = html_content.replace('__ROUTER_MODE_LABEL__', 'Enabled' if router_mode else 'Disabled')
    html_content = html_content.replace('__LLAMA_STATUS_DISPLAY__', 'Running' if srv.llama_process and srv.llama_process.poll() is None else 'Stopped')
    html_content = html_content.replace('__MODEL_BUTTONS__', model_buttons)
    html_content = html_content.replace('__MODELS_ROWS__', models_rows)
    html_content = html_content.replace('__HOME_MODEL_ROWS__', _build_home_model_rows(srv))
    html_content = html_content.replace('__MODEL_OPTIONS__', model_options)
    html_content = html_content.replace('__CURRENT_MODEL_JS__', srv.current_model or 'None')
    html_content = html_content.replace('__LOCAL_MODEL_NAMES_JSON__', local_model_names_json)
    html_content = html_content.replace('__BASE__', base)
    html_content = html_content.replace('__LLAMA_SERVER_VERSION__', srv.llama_server_version)
    html_content = html_content.replace('__ROCM_VERSION__', srv.rocm_version)

    # Inject router script
    router_script = f'<script>window.__ROUTER_MODE = {json.dumps(router_mode)}; window.__ROUTER_MODELS = {json.dumps(router_models)};</script>'
    html_content = html_content.replace('__ROUTER_SCRIPT__', router_script)

    # (removed: per-provider model endpoint JSON – no longer needed)

    return HTMLResponse(content=html_content)









# Budget for assembling the initial ``/events`` payload
# (LP-0MVK1YDW900757Q9).
#
# The initial payload awaits ``query_llama_status()`` (which fans out to
# llama-server and is otherwise unbounded), ``router_list_models()``,
# ``_get_per_model_queries()`` and the 5 s ``_query_slots_detail()``. All of it
# used to run *before* the keepalive loop, so a stalled backend produced a
# stream that yielded zero bytes forever: the TCP connection stayed up, the
# browser ``EventSource`` never reconnected and the UI looked frozen
# (LP-0MVJML600003CQ6Y, AC4).
#
# Bounding the whole assembly caps the first frame at roughly the existing 5 s
# ``/slots`` detail timeout — comfortably below the 30 s keepalive interval in
# the loop below — so a client always sees a frame (payload or ``: keepalive``)
# within this bound.
_INITIAL_STATUS_TIMEOUT = 5.0


async def status_events():
    """Server-Sent Events endpoint for real-time status updates."""
    srv = _srv()
    queue: asyncio.Queue = asyncio.Queue(maxsize=10)
    srv.sse_clients.add(queue)

    async def _initial_payload() -> str:
        """Build the first ``status`` payload.

        Bounded by the caller (``_INITIAL_STATUS_TIMEOUT``) so a slow or
        degraded backend can never leave the stream silent.
        """
        llama_status = await srv.query_llama_status()
        total_sent = srv.token_counts.get("total_sent", 0)
        total_recv = srv.token_counts.get("total_recv", 0)

        loaded_models = None
        if llama_status.get("router_mode"):
            router_models = await srv.router_list_models()
            loaded_models = _extract_router_model_ids(router_models)

        per_model_queries = await _get_per_model_queries(srv)

        # --- Per-slot data query (best-effort) ---
        slot_details = []
        # LP-0MXBECMTA006JU7R: the refresh attempt's outcome (timeout / empty /
        # skip sentinel / success) is recorded below, so a decision line can
        # report why its snapshot was not refreshed.
        detail_status: dict = {}
        refresh_skipped = False
        if llama_status.get("llama_server_running"):
            try:
                server_cfg = srv.config.get("server", {})
                llama_port = int(server_cfg.get("llama_server_port", 8080) or 8080)
                model_name = srv.current_model or None
                # LP-0MVP7525P008RXMF AC2: the SSE initial payload's per-slot
                # detail query must target the discovered child port too — it
                # previously built the URL from server.llama_server_port with
                # no discovery at all, so page-loads during a giant prefill hit
                # the router and its 500 echo.
                # LP-0MVWBXEAI008YZ7B AC: the resolver's (None, None) skip
                # sentinel — the model is definitively not loaded, so the
                # initial payload issues **no** /slots request and the "slots"
                # field degrades to the empty list.
                try:
                    from proxy.router_helpers import _resolve_local_slots_target

                    _, llama_port = _resolve_local_slots_target(
                        srv, model=model_name, router_port=llama_port
                    )
                except Exception:
                    pass
                # 5s timeout: llama-server may be slow to respond
                # to /slots when busy generating tokens.
                if llama_port is None:
                    slot_details = []
                    refresh_skipped = True
                else:
                    slot_details = await _query_slots_detail(
                        llama_port, timeout=5.0, model=model_name,
                        status_out=detail_status,
                    )
            except Exception:
                slot_details = []
        # Preserve last known slot data when query fails or llama-server
        # is too busy to respond (ReadTimeout during token generation).
        # Use the shared module-level cache from _periodic_broadcast_loop()
        # so that a page-reload during a busy generation still shows real data.
        # Read llama-server log for supplemental progress data so the
        # initial SSE payload shows real token counts even when /slots
        # endpoint is unresponsive during busy generation.
        from proxy.observability import (
            _enrich_slot_details_with_progress,
            _record_slots_refresh_result,
            _resolve_slot_details_for_enrichment,
            _update_slot_progress_from_log,
        )
        if llama_status.get("llama_server_running"):
            _record_slots_refresh_result(
                slot_details,
                status_out=detail_status,
                skipped=refresh_skipped,
            )
        _update_slot_progress_from_log()
        # Enrich a detached copy so the shared fallback cache keeps the
        # pristine /slots values (LP-0MVECWYWK000U3E1, AC2).
        slot_details = _resolve_slot_details_for_enrichment(slot_details)
        _enrich_slot_details_with_progress(slot_details, srv=srv)

        return json.dumps({
            "type": "status",
            "current_model": srv.current_model,
            "loaded_models": loaded_models,
            "llama_server_running": llama_status["llama_server_running"],
            "n_ctx": llama_status["n_ctx"],
            "kv_cache_tokens": llama_status["kv_cache_tokens"],
            "total_sent": total_sent,
            "total_recv": total_recv,
            "per_model_queries": per_model_queries,
            "slots": slot_details,
            # Derived per-account quota state (LP-0MVF7KQED005TG9Z):
            # null when the feature is disabled or nothing has been
            # polled yet, so the payload degrades cleanly (AC2b).
            "quota": _quota_status_payload(srv.config),
        })

    async def event_generator():
        try:
            try:
                initial_status = await asyncio.wait_for(
                    _initial_payload(), timeout=_INITIAL_STATUS_TIMEOUT,
                )
                yield f"data: {initial_status}\n\n"
            except TimeoutError:
                # Degraded backend: never leave the stream silent. A keepalive
                # comment keeps the browser ``EventSource`` connected (comments
                # carry no payload, so the UI keeps its current view) and the
                # generator then enters the loop below, where
                # ``_periodic_broadcast_loop()`` pushes the full status payload
                # as soon as the backend answers again (LP-0MVK1YDW900757Q9 AC1).
                yield ": keepalive\n\n"

            while True:
                try:
                    message = await asyncio.wait_for(queue.get(), timeout=30.0)
                    yield message
                except TimeoutError:
                    # keepalive comment
                    yield ": keepalive\n\n"
        finally:
            srv.sse_clients.discard(queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )






def _read_last_n_lines(log_path: Path, n: int) -> tuple[str, int]:
    """Read the last *n* lines of *log_path*.

    Returns ``(text, end_offset)`` where ``end_offset`` is the file size at the
    moment of the read.  Following from ``end_offset`` guarantees no appended
    line is skipped, even one written between the read and the next poll.
    """
    with open(log_path, "rb") as f:
        f.seek(0, 2)
        end_offset = f.tell()
        filesize = end_offset
        block_size = 1024
        data = b""
        # Read backwards until we have enough lines or hit BOF
        while filesize > 0 and data.count(b"\n") <= n:
            read_size = min(block_size, filesize)
            f.seek(filesize - read_size)
            chunk = f.read(read_size)
            data = chunk + data
            filesize -= read_size
        lines_bytes = data.splitlines()[-n:]
        return b"\n".join(lines_bytes).decode("utf-8", errors="replace"), end_offset


def _sse_headers() -> dict:
    return {
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    }


async def _sse_tail_logs(
    srv,
    sources: list[str],
    lines: int,
    slot: int | None = None,
    session: str | None = None,
):
    """Yield SSE ``data:`` chunks tailing one or more log sources.

    ``sources`` is a list of ``"proxy"`` / ``"llama"`` names.  When ``slot`` is
    provided every streamed line is filtered to that slot (via
    :mod:`proxy.slot_log_filter`) and each message carries a ``slot`` field, so
    a single connection can serve one slot's proxy **and** llama panes.

    The follow loop polls each file for appended data regardless of whether a
    counts/tokens update was forwarded this iteration.  The update fast path
    must not starve the file checks: during active generation the counts queue
    is continuously non-empty, and the previous ``continue`` meant no log lines
    were ever streamed (LP-0MUJZHTCN006IZRW).
    """
    from proxy.slot_log_filter import filter_log_lines_for_slot, line_matches_slot

    def _filter_initial(text: str, source: str) -> str:
        if slot is None:
            return text
        kept = filter_log_lines_for_slot(
            text.splitlines() if text else [],
            slot,
            session_id=session,
            source=source,
        )
        return "\n".join(kept)

    _local_counts_queue = None
    try:
        # Each entry is [source, log_path, last_pos]
        entries: list[list] = []
        for source in sources:
            log_path = srv._resolve_log_path(source)
            if not log_path.exists():
                err = {"error": "log_not_found", "path": str(log_path), "source": source}
                if slot is not None:
                    err["slot"] = slot
                yield f"data: {json.dumps(err)}\n\n"
                continue

            initial, end_offset = await asyncio.to_thread(_read_last_n_lines, log_path, lines)
            initial = _filter_initial(initial, source)
            msg = {"initial": initial, "source": source}
            if slot is not None:
                msg["slot"] = slot
            yield f"data: {json.dumps(msg)}\n\n"
            # Follow from the exact end offset of the initial read, so a line
            # appended in between is still streamed.
            entries.append([source, log_path, end_offset])

        if not entries:
            return

        # Register for counts updates
        counts_queue: asyncio.Queue | None = None
        try:
            counts_queue = asyncio.Queue(maxsize=10)
            srv.log_tail_clients.add(counts_queue)
        except Exception:
            counts_queue = None
        _local_counts_queue = counts_queue

        while True:
            # Wait briefly for any counts/tokens updates to arrive on the queue.
            try:
                update = None
                if _local_counts_queue is not None:
                    try:
                        update = await asyncio.wait_for(_local_counts_queue.get(), timeout=0.25)
                    except TimeoutError:
                        update = None
                else:
                    await asyncio.sleep(0.25)
            except asyncio.CancelledError:
                break

            if update is not None:
                # Forward counts/tokens promptly, then fall through to the file
                # checks below — do NOT `continue` (that starves the tail).
                try:
                    yield f"data: {json.dumps(update)}\n\n"
                except Exception:
                    pass

            sent_any = False
            for entry in entries:
                source, log_path, last_pos = entry
                try:
                    cur_stat = log_path.stat()
                except FileNotFoundError:
                    # File disappeared; notify and exit (the client's
                    # EventSource reconnects and re-reads the initial block).
                    yield f"data: {json.dumps({'info': 'log_rotated_or_removed', 'source': source})}\n\n"
                    return

                cur_size = cur_stat.st_size
                if cur_size < last_pos:
                    # File truncated/rotated
                    last_pos = 0

                if cur_size > last_pos:
                    try:
                        with open(log_path, encoding="utf-8", errors="replace") as f:
                            f.seek(last_pos)
                            new = f.read()
                    except OSError:
                        continue
                    last_pos = cur_size
                    entry[2] = last_pos
                    for line in new.splitlines():
                        if slot is not None and not line_matches_slot(line, slot, session_id=session, source=source):
                            continue
                        msg = {"line": line, "source": source}
                        if slot is not None:
                            msg["slot"] = slot
                        yield f"data: {json.dumps(msg)}\n\n"
                        sent_any = True

            if not sent_any:
                # No new file data; send keepalive
                yield ": keepalive\n\n"
    finally:
        # Cleanup
        try:
            if _local_counts_queue is not None:
                srv.log_tail_clients.discard(_local_counts_queue)
        except Exception:
            pass


async def tail_logs(
    request: Request,
    lines: int = 100,
    source: str = "proxy",
    slot: int | None = None,
    session: str | None = None,
):
    """Stream a log file as Server-Sent Events (SSE).

    Query params:
    - lines: number of previous lines to include initially (default 100)
    - source: which log to tail: 'proxy' (default) or 'llama' for llama-server.log
    - slot: optional llama-server slot id. When provided, only lines relevant
      to that slot are streamed (llama lines matched by their `id <N> |`
      marker, proxy lines matched by `session=<uuid>` with a `slot=<n>`
      fallback) — see proxy.slot_log_filter.  The unfiltered behaviour is
      unchanged when this param is omitted (LP-0MSHET5SI000LYSK).
    - session: optional dispatch session id used to attribute proxy.log lines
      for the given slot.

    Sends an initial SSE message with key `initial` containing the last
    `lines` lines, then streams new lines as they are appended with key
    `line`. Includes a `source` field to identify which log the data belongs to.
    """
    srv = _srv()
    if source not in ("proxy", "llama"):
        source = "proxy"
    return StreamingResponse(
        _sse_tail_logs(srv, [source], lines, slot=slot, session=session),
        media_type="text/event-stream",
        headers=_sse_headers(),
    )


async def tail_slot_logs(
    request: Request,
    lines: int = 100,
    slot: int = 0,
    session: str | None = None,
):
    """Stream **both** proxy.log and llama-server.log for one slot.

    One SSE connection carries the slot's proxy pane *and* its llama pane
    (messages tagged with ``source``), so the Slots tab uses a single connection
    per slot instead of two.  This keeps the page within the browser's
    per-origin HTTP/1.1 connection budget (LP-0MUJZHTCN006IZRW).
    """
    srv = _srv()
    return StreamingResponse(
        _sse_tail_logs(srv, ["proxy", "llama"], lines, slot=slot, session=session),
        media_type="text/event-stream",
        headers=_sse_headers(),
    )





async def view_logs(request: Request):
    """Simple web UI to view both proxy and llama-server logs using SSE from /logs/tail."""
    srv = _srv()
    _base = str(request.base_url).rstrip('/')
    async def get_counts_html():
        items = []
        async with srv.counts_lock:
            for k, v in srv.request_counts.items():
                items.append((k, v))
        items.sort(key=lambda x: (-x[1], x[0]))
        rows = '\n'.join([f'<div class="line">{k}: <strong>{v}</strong></div>' for k, v in items])
        if not rows:
            rows = '<div class="muted">No requests recorded yet.</div>'
        return rows

    _counts_html = await get_counts_html()
    async def get_tokens_html():
        items = []
        async with srv.token_lock:
            for k, v in srv.token_counts.items():
                items.append((k, v))
        totals = []
        for k, v in items:
            if k.startswith('total_'):
                totals.append((k, v))
        other = [(k, v) for k, v in items if not k.startswith('total_')]
        other.sort(key=lambda x: (-x[1], x[0]))
        rows = ''
        for k, v in totals:
            rows += f'<div class="line">{k}: <strong>{v}</strong></div>'
        for k, v in other:
            rows += f'<div class="line">{k}: <strong>{v}</strong></div>'
        if not rows:
            rows = '<div class="muted">No token stats yet.</div>'
        return rows

    _tokens_html = await get_tokens_html()

    # Load template from external file
    _templates_dir = Path(__file__).parent.parent / "templates"
    html = (_templates_dir / "view_logs.html").read_text(encoding="utf-8")

    # Prepare JSON snapshot for client-side rendering
    # Use shallow copies under locks
    async with srv.counts_lock:
        counts_snapshot = dict(srv.request_counts)
    async with srv.token_lock:
        tokens_snapshot = dict(srv.token_counts)

    initial_stats_json = json.dumps({"counts": counts_snapshot, "tokens": tokens_snapshot})

    # Replace placeholders with empty containers; client will render using INITIAL_STATS
    html = html.replace('{counts_html}', '')
    html = html.replace('{tokens_html}', '')

    # Inject version info placeholders
    html = html.replace('__LLAMA_SERVER_VERSION__', srv.llama_server_version)
    html = html.replace('__ROCM_VERSION__', srv.rocm_version)

    # Inject initial stats script before </body>
    log_viewer_script = f'<script>window.__INITIAL_STATS = {initial_stats_json};</script>'
    html = html.replace('__LOG_VIEWER_SCRIPT__', log_viewer_script)

    return HTMLResponse(content=html)


async def prompt_log_recent(request: Request, limit: int | None = None):
    """Return the recent prompt-log window (newest first) for the Prompt Log tab.

    Reads a bounded tail of ``prompt-log.jsonl`` (never the whole file) so a
    long-running log cannot stall the UI. A missing/empty file, a disabled
    prompt log and read failures all render as an empty/disabled payload
    rather than an error (LP-0MVP79OBP002G6Z1 AC3/AC4/AC5).
    """
    from proxy import prompt_log

    return JSONResponse(
        content=prompt_log.recent_payload(limit=limit),
        headers={"Cache-Control": "no-store"},
    )


# ---------------------------------------------------------------------------
# Shared local-model dispatch orchestration
# ---------------------------------------------------------------------------


async def _dispatch_local_model_load(
    request: Request,
    srv,
    model_cfg: dict,
    model_name: str,
    endpoint_path: str,
    *,
    enable_grace_window: bool = False,
    grace_window_seconds: float = 0.75,
):
    """Shared local-model load orchestration for embeddings and chat handlers.

    Handles the decision flow common to both endpoints:
    1. Active model fast path
    2. Router loaded-check fast path
    3. Background load scheduling
    4. Grace window (optional, used by chat but not embeddings)
    5. Session/slot restore detection (scheduler reenter + slot file)
    6. Remote provider fallback
    7. Final model_loading response

    Args:
        request: The incoming request.
        srv: The server module (from _srv()).
        model_cfg: The model configuration dict.
        model_name: The resolved model name from the request body.
        endpoint_path: The endpoint path (e.g. "v1/embeddings", "v1/chat/completions").
        enable_grace_window: Whether to enable the router-mode grace window.
        grace_window_seconds: Maximum seconds to wait for model in grace window.

    Returns:
        A Response (either direct proxy response or model_loading 503).
    """
    server_config = srv.config.get("server", {})
    router_mode = server_config.get("llama_router_mode", False)

    llama_model = get_local_model_name_from_providers(model_cfg)
    if not isinstance(llama_model, str) or not llama_model:
        raise HTTPException(
            status_code=500,
            detail=f"Local model configuration missing llama_model for: {model_name}",
        )
    llama_model_str: str = llama_model

    # If model already active and process running, proceed immediately
    if srv.current_model == llama_model_str and srv.llama_process is not None and (srv.llama_process.poll() is None):
        if _has_fallback_providers(model_cfg):
            from proxy.provider import proxy_with_fallback
            return await proxy_with_fallback(request, endpoint_path, model_cfg, srv.config)
        return await srv.proxy_to_local(request, endpoint_path)

    # Try a fast router-mode check: model may already be loaded in router
    if router_mode:
        try:
            if await srv.router_is_model_loaded(llama_model_str):
                srv.logger.info(f"Router reports model {llama_model_str} already loaded; serving request immediately")
                srv.current_model = llama_model_str
                if _has_fallback_providers(model_cfg):
                    from proxy.provider import proxy_with_fallback
                    return await proxy_with_fallback(request, endpoint_path, model_cfg, srv.config)
                return await srv.proxy_to_local(request, endpoint_path)
        except Exception:
            srv.logger.debug("Fast router check failed; scheduling background load")

    # Schedule background load
    target_model: str = model_name if isinstance(model_name, str) and model_name else llama_model_str
    scheduled = srv.schedule_background_load(target_model)
    srv.logger.info(f"Scheduled background load for request: model={target_model} scheduled={scheduled}")

    # In router mode, allow a short grace window for transient model-state lag
    if enable_grace_window and router_mode:
        grace_seconds = float(server_config.get("model_loading_local_grace_seconds", grace_window_seconds) or grace_window_seconds)
        grace_seconds = max(0.0, grace_seconds)
        if grace_seconds > 0:
            loop = asyncio.get_running_loop()
            deadline = loop.time() + grace_seconds
            while loop.time() < deadline:
                try:
                    model_ready = await srv.router_is_model_loaded(llama_model_str)
                    if not model_ready:
                        try:
                            model_ready = await srv.router_load_model(llama_model_str)
                        except Exception:
                            model_ready = False

                    if model_ready:
                        srv.logger.info(
                            f"Router model {llama_model_str} became available during grace window; serving locally",
                        )
                        srv.current_model = llama_model_str
                        if _has_fallback_providers(model_cfg):
                            from proxy.provider import proxy_with_fallback
                            return await proxy_with_fallback(request, endpoint_path, model_cfg, srv.config)
                        return await srv.proxy_to_local(request, endpoint_path)
                except Exception:
                    srv.logger.debug("Grace-window router check failed; retrying", exc_info=True)
                await asyncio.sleep(0.1)

    # Session restore detection
    try:
        from proxy.session import _build_slot_context, _resolve_session_id_header
        session_id_header, _ = _resolve_session_id_header(request.headers)
        slot_id, slot_filename, _ = _build_slot_context(srv.config.get("server", {}), session_id_header)
        if slot_filename and slot_filename != "" and Path(slot_filename).exists():
            return srv._model_loading_response(
                requested_model=model_name if isinstance(model_name, str) else None,
                target_model=target_model,
                scheduled=scheduled,
                endpoint=f"/{endpoint_path}",
            )
    except Exception:
        srv.logger.debug("Session/slot detection failed; will attempt remote fallback before returning model_loading", exc_info=True)

    # Try configured remote providers first
    try:
        providers = model_cfg.get("providers") or []
        remote_providers = [p for p in providers if isinstance(p, dict) and p.get("type") == "remote"]
        if remote_providers:
            remote_cfg = {"providers": remote_providers}
            from proxy.provider import proxy_with_remote_fallback
            try:
                resp = await proxy_with_remote_fallback(request, endpoint_path, remote_cfg, srv.config)
                if resp.status_code >= 400:
                    srv.logger.warning(
                        f"Remote fallback returned error for model={model_name} status={resp.status_code}; "
                        "returning model_loading response",
                    )
                    return srv._model_loading_response(
                        requested_model=model_name if isinstance(model_name, str) else None,
                        target_model=target_model,
                        scheduled=scheduled,
                        endpoint=f"/{endpoint_path}",
                    )
                return resp
            except Exception:
                srv.logger.exception("Remote fallback attempt raised exception; returning model_loading response")
                return srv._model_loading_response(
                    requested_model=model_name if isinstance(model_name, str) else None,
                    target_model=target_model,
                    scheduled=scheduled,
                    endpoint=f"/{endpoint_path}",
                )
    except Exception:
        srv.logger.exception("Failed while attempting remote fallback; returning model_loading response")

    return srv._model_loading_response(
        requested_model=model_name if isinstance(model_name, str) else None,
        target_model=target_model,
        scheduled=scheduled,
        endpoint=f"/{endpoint_path}",
    )


async def create_embeddings(request: Request):
    """
    Dedicated endpoint for embeddings requests.
    Validates the request and routes to the appropriate backend.

    The OpenAI embeddings API expects:
    - model: string (required)
    - input: string or array of strings (required)
    - encoding_format: string (optional, "float" or "base64")
    - dimensions: integer (optional)
    - user: string (optional)
    """
    srv = _srv()
    # Parse request body
    body = await request.body()
    if not body:
        raise HTTPException(
            status_code=400,
            detail="Request body is required"
        )

    try:
        body_json = json.loads(body)
    except json.JSONDecodeError:
        raise HTTPException(
            status_code=400,
            detail="Invalid JSON in request body"
        )

    # Validate required fields
    if "input" not in body_json:
        raise HTTPException(
            status_code=400,
            detail="'input' field is required for embeddings requests"
        )

    input_value = body_json["input"]
    if not isinstance(input_value, (str, list)):
        raise HTTPException(
            status_code=400,
            detail="'input' must be a string or an array of strings"
        )

    if isinstance(input_value, list):
        if len(input_value) == 0:
            raise HTTPException(
                status_code=400,
                detail="'input' array must not be empty"
            )
        if not all(isinstance(item, (str, int, list)) for item in input_value):
            raise HTTPException(
                status_code=400,
                detail="'input' array elements must be strings, integers, or arrays"
            )

    # Resolve model
    model_name = body_json.get("model")
    if not model_name and srv.current_model:
        model_name = srv.current_model

    model_cfg = srv.get_model_config(model_name) if model_name else None

    if model_cfg is None:
        # Check if default remote is enabled
        default_remote = srv.config.get("default_remote", {})
        if default_remote.get("enabled", False):
            return await srv.proxy_to_remote(request, "v1/embeddings", default_remote)

        # If we have a current model loaded, try local
        if srv.current_model:
            return await srv.proxy_to_local(request, "v1/embeddings")

        raise HTTPException(
            status_code=400,
            detail=f"Unknown model: {model_name}. No default remote configured."
        )

    if get_model_type(model_cfg) == "local":
        return await _dispatch_local_model_load(request, srv, model_cfg, model_name, "v1/embeddings")

    elif get_model_type(model_cfg) == "remote":
        providers = model_cfg.get("providers")
        if providers:
            from proxy.provider import proxy_with_remote_fallback
            return await proxy_with_remote_fallback(request, "v1/embeddings", model_cfg, srv.config)
        return await srv.proxy_to_remote(request, "v1/embeddings", model_cfg)

    raise HTTPException(
        status_code=500,
        detail=f"Invalid model configuration for: {model_name}"
    )



async def _evaluate_boundary_compaction_before_remote(
    srv,
    request: Request,
    provider_cfg: dict,
    body_json: dict,
) -> None:
    """Run the local→remote boundary hook before a direct remote dispatch.

    ``proxy/provider.py``'s two fallback cycles cover most remote traffic,
    but this module also dispatches remote directly (unknown-model
    ``default_remote`` and a remote model with no ``providers`` list) — the
    third/fourth call sites the boundary hook's design note anticipates
    (LP-0MVTDUBR00038ZRL). They go through the same helper, so the trigger,
    the slot-pinned summarisation, the lease release and the structured event
    are shared rather than duplicated.

    Fail-open: a missing session id, a non-chat body or any error leaves the
    dispatch untouched.
    """
    try:
        from proxy.provider import _evaluate_boundary_compaction_for_remote
        from proxy.session import _resolve_session_id_header

        session_id, _ = _resolve_session_id_header(
            getattr(request, "headers", {}) or {}
        )
        if not session_id:
            return
        await _evaluate_boundary_compaction_for_remote(
            request,
            str(provider_cfg.get("name") or "remote"),
            provider_cfg,
            body_json if isinstance(body_json, dict) else {},
            session_id,
            srv.config,
        )
    except Exception:
        # Boundary compaction must never block a remote dispatch.
        try:
            srv.logger.debug(
                "boundary compaction hook failed; dispatching unchanged",
                exc_info=True,
            )
        except Exception:
            pass


async def _do_proxy_openai_api(
    request: Request,
    path: str,
    body: bytes,
    srv,
):
    """Inner implementation of proxy_openai_api.

    Extracted so that request coalescing can wrap just the outer call
    without interfering with the processing logic.
    """
    if path == "chat/completions":
        try:
            import random as _random_mod

            # --- Early body parse for ramp gate routing check (LP-0MUAY9AMS002O2ZO) ---
            # Parse the body before the ramp gate so we can determine whether
            # the request would actually be dispatched locally.  Requests bound
            # for remote providers should pass through the ramp unblocked (AC1).
            _ramp_body_json: dict = {}
            _ramp_model_name: str | None = None
            if body:
                try:
                    _parsed_ramp_body = json.loads(body)
                    if isinstance(_parsed_ramp_body, dict):
                        _ramp_body_json = _parsed_ramp_body
                        _ramp_model_name = _ramp_body_json.get("model")
                except (json.JSONDecodeError, ValueError, TypeError):
                    pass
            # Fall back to the currently loaded model when the request omits one.
            if not _ramp_model_name and srv.current_model:
                _ramp_model_name = srv.current_model
            _ramp_model_cfg = (
                srv.get_model_config(_ramp_model_name) if _ramp_model_name else None
            )

            # --- Startup ramp (LP-0MU9ZXFQS0023DXT, LP-0MUAY98ZR002JBAA,
            # refined LP-0MUAY9AMS002O2ZO) ---
            # After any proxy restart, competing herdr/agent workers
            # reconnect simultaneously, creating a thundering-herd.
            # Gate new requests with 503 + random Retry-After until either
            # (a) local backends are ready (``backend_ready`` becomes True)
            # or (b) ``startup_ramp.max_seconds`` elapses (safety ceiling).
            # ``max_seconds`` defaults to 30 s — a short safety cap; the
            # gate normally clears much earlier when backends are ready.
            #
            # LP-0MU9Z7O8M0053Y0K: the 503 body advertises the ramp end as
            # ``ramp_ends_at`` (ISO-8601 UTC, the guaranteed ceiling =
            # process start + ``max_seconds``) and
            # ``ramp_remaining_seconds`` (whole seconds remaining), and the
            # ``message`` states both.  ``ramp_ends_at`` is an upper bound,
            # not a prediction of the early-clear instant, which is
            # unknowable while ``backend_ready`` is False; ``retry_after``
            # and the ``Retry-After`` header keep their jittered semantics.
            #
            # LP-0MUAY9AMS002O2ZO: only block requests that would
            # actually dispatch locally — if the model has remote
            # providers in its fallback chain the request will
            # naturally escalate to a remote provider when local
            # dispatch fails during ramp, so blocking it adds pure
            # latency with no protective benefit.
            from proxy import startup_ramp as _ramp_mod
            ramp_cfg = _ramp_mod._startup_ramp_config
            if ramp_cfg and ramp_cfg.get("enabled") and ramp_cfg.get("max_seconds", 0) > 0:
                elapsed = srv.PROXY_START_TIME and (
                    time.monotonic() - srv.PROXY_START_TIME
                )
                if elapsed is not None and elapsed < ramp_cfg["max_seconds"]:
                    if srv.backend_ready:
                        # Backends are ready — clear the gate immediately.
                        pass  # fall through to normal handling
                    else:
                        # Determine whether this request could reach a remote
                        # provider.  Driven by the same provider-chain
                        # structure the dispatch path selects from (AC3).
                        _model_type = (
                            get_model_type(_ramp_model_cfg) if _ramp_model_cfg else None
                        )
                        _legacy_remote = (
                            isinstance(_ramp_model_cfg, dict)
                            and _ramp_model_cfg.get("type") == "remote"
                        )
                        # Decide whether to apply the ramp gate, mirroring the
                        # dispatch-path resolution in the body of this function.
                        if _model_type == "remote" or _legacy_remote:
                            # Remote dispatch path: never local-bound.
                            _should_gate = False
                        elif _model_type == "local":
                            # Local model: gate only if no remote fallback.
                            _should_gate = not _model_can_route_remote(_ramp_model_cfg)
                        elif _ramp_model_cfg is None:
                            # Dispatch path: ``model_cfg is None`` →
                            # default_remote when enabled, else
                            # current_model (local) or a 400.
                            _dr = srv.config.get("default_remote", {}) or {}
                            _should_gate = not _dr.get("enabled", False)
                        else:
                            # Invalid/unknown config (no resolvable provider
                            # type): dispatch will raise; let the error
                            # surface instead of masking it behind a ramp 503.
                            _should_gate = False

                        if _should_gate:
                            jitter_min = ramp_cfg.get("jitter_min", 5.0)
                            jitter_max = ramp_cfg.get("jitter_max", 15.0)
                            retry_after = _random_mod.uniform(jitter_min, jitter_max)
                            remaining = ramp_cfg["max_seconds"] - elapsed
                            # LP-0MU9Z7O8M0053Y0K: advertise when the ramp
                            # ends.  ``ramp_ends_at`` is the guaranteed
                            # ceiling (process start + ``max_seconds``), not
                            # the early-clear instant, which is unknowable
                            # while ``backend_ready`` is False.  Both fields
                            # derive from the same rounded integer
                            # (``ceil``, clamped at 0) so they stay
                            # internally consistent.
                            ramp_remaining_seconds = max(0, math.ceil(remaining))
                            ramp_ends_at = (
                                datetime.now(UTC)
                                + timedelta(seconds=ramp_remaining_seconds)
                            ).strftime("%Y-%m-%dT%H:%M:%SZ")
                            srv.logger.info(
                                "Startup ramp: deferring chat request "
                                "(elapsed=%.1fs, remaining=%.1fs, "
                                "ramp_ends_at=%s, ramp_remaining_seconds=%ds, "
                                "backend_ready=False, retry_after=%.0fs)",
                                elapsed,
                                remaining,
                                ramp_ends_at,
                                ramp_remaining_seconds,
                                retry_after,
                            )
                            return JSONResponse(
                                status_code=503,
                                content={
                                    "error": {
                                        "type": "startup_ramp",
                                        "code": "startup_ramp",
                                        "message": (
                                            "Server is starting up; the ramp "
                                            f"ends at {ramp_ends_at} "
                                            f"(about {ramp_remaining_seconds}s)."
                                        ),
                                    },
                                    "status": 503,
                                    "retry_after": int(retry_after + 3),  # +margin
                                    "ramp_ends_at": ramp_ends_at,
                                    "ramp_remaining_seconds": ramp_remaining_seconds,
                                },
                                headers={
                                    "Retry-After": str(int(retry_after + 3)),
                                    "Cache-Control": "no-store",
                                },
                            )

            # --- Priority plumbing (AC1/AC6): compute the effective
            # priority now (cheap-window capped), stamp it on the request so
            # every decision point below (chain selection, queue entry,
            # economic bypass, compaction) uses the same value, and log it
            # for observability. The response header is attached by
            # proxy_openai_api after the response is built.
            try:
                from proxy.priority import (
                    priority_from_headers,
                    set_request_priority,
                )

                server_cfg = (
                    srv.config.get("server", {})
                    if isinstance(srv.config, dict) else {}
                )
                _priority = priority_from_headers(request.headers, server_cfg)
                set_request_priority(request, _priority)
                srv.logger.info(
                    "priority_decision priority=%s header=%s",
                    _priority,
                    request.headers.get("X-Priority") or "(none)",
                )
            except Exception:
                srv.logger.debug(
                    "priority computation failed; routing as medium",
                    exc_info=True,
                )

        except Exception:
            # Never let the ramp gate break request handling.
            srv.logger.debug(
                "Startup ramp gate failed; serving request normally",
                exc_info=True,
            )

    # Get the request body to determine the model
    body_json = {}
    model_name = None

    if body:
        try:
            body_json = json.loads(body)
            model_name = body_json.get("model")
        except json.JSONDecodeError:
            pass

    # If no model specified, use the currently loaded model
    if not model_name and srv.current_model:
        model_name = srv.current_model

    # Get model configuration
    model_cfg = srv.get_model_config(model_name) if model_name else None

    # Grandfathering was removed with the mode axis (LP-0MVDT94F0003VHUA
    # AC4): sessions never need cross-restart grandfathering because no
    # routing policy change ever restarts the proxy.

    # Apply system prompt if configured
    if model_cfg is not None and "messages" in body_json and isinstance(body_json.get("messages"), list):
        prompt_result = resolve_system_prompt(model_name, model_cfg) if model_name else None
        if prompt_result is not None and body_json["messages"]:
            original_count = len(body_json["messages"])
            body_json["messages"] = compose_messages(body_json["messages"], prompt_result)
            new_body = json.dumps(body_json).encode("utf-8")
            request._body = new_body
            body = new_body
            srv.logger.info(
                "Applied system_prompt mode=%s to %s messages (was %d, now %d)",
                prompt_result["mode"], model_name, original_count, len(body_json["messages"]),
            )

    if model_cfg is None:
        # Check if default remote is enabled
        default_remote = srv.config.get("default_remote", {})
        if default_remote.get("enabled", False):
            await _evaluate_boundary_compaction_before_remote(
                srv, request, default_remote, body_json
            )
            return await srv.proxy_to_remote(request, f"v1/{path}", default_remote)

        # If we have a current model loaded, use that
        if srv.current_model:
            return await srv.proxy_to_local(request, f"v1/{path}")

        raise HTTPException(
            status_code=400,
            detail=f"Unknown model: {model_name}. No default remote configured."
        )

    if get_model_type(model_cfg) == "local":
        return await _dispatch_local_model_load(
            request, srv, model_cfg, model_name, f"v1/{path}",
            enable_grace_window=True,
        )

    elif get_model_type(model_cfg) == "remote":
        providers = model_cfg.get("providers")
        if providers:
            from proxy.provider import proxy_with_remote_fallback
            return await proxy_with_remote_fallback(request, f"v1/{path}", model_cfg, srv.config)
        await _evaluate_boundary_compaction_before_remote(
            srv, request, model_cfg, body_json
        )
        return await srv.proxy_to_remote(request, f"v1/{path}", model_cfg)

    raise HTTPException(
        status_code=500,
        detail=f"Invalid model configuration for: {model_name}"
    )


async def switch_model(model_name: str):
    """Manually switch to a different model."""
    srv = _srv()
    model_cfg = srv.get_model_config(model_name)

    if model_cfg is None:
        raise HTTPException(status_code=404, detail=f"Unknown model: {model_name}")

    if get_model_type(model_cfg) != "local":
        raise HTTPException(
            status_code=400,
            detail=f"Model {model_name} is not a local model"
        )

    srv.logger.info(f"Admin switch-model requested: {model_name}; current_model before: {srv.current_model}; llama_running: {srv.llama_process is not None and srv.llama_process.poll() is None}")
    if await srv.ensure_model_loaded(model_name):
        srv.logger.info(f"Admin switch-model succeeded: requested={model_name} current_model after: {srv.current_model}")
        return {
            "status": "success",
            "message": f"Switched to model: {model_name}",
            "current_model": srv.current_model,
            "llama_server_running": srv.llama_process is not None and srv.llama_process.poll() is None,
            "last_start_failure": srv.last_start_failure,
        }
    else:
        # Return the last captured start failure when available to aid UI debugging
        detail_msg = f"Failed to switch to model: {model_name}"
        if srv.last_start_failure:
            detail_msg = detail_msg + "\n\nLast start failure:\n" + srv.last_start_failure
        srv.logger.error(f"Admin switch-model failed: {model_name}; reason: {detail_msg}")
        raise HTTPException(
            status_code=500,
            detail=detail_msg
        )


# ═══════════════════════════════════════════════════════════════════════════
# Admin endpoint for session recordings
# ═══════════════════════════════════════════════════════════════════════════


async def proxy_openai_api(request: Request, path: str):
    """
    Main proxy endpoint for OpenAI API requests.
    Routes to local llama-server or remote API based on model.

    Duplicate in-flight requests are coalesced via ``RequestCoalescer``
    to prevent retry cascades when the Pi client retries a request that
    is still being processed.
    """
    from proxy.request_coalescer import get_coalescer

    # Read the body early so the coalescer has the hash key.
    srv = _srv()
    body = await request.body()

    # Wrap the rest of the processing in an inner coroutine so we can
    # pass it to the coalescer for deduplication.
    async def _process_request():
        return await _do_proxy_openai_api(request, path, body, srv)

    try:
        response = await get_coalescer().coalesce_or_execute(path, body, _process_request)
    except Exception as exc:
        # Record the prompt-log entry for pre-routing rejections (unknown
        # model, invalid config) that surface as exceptions (LP-0MVP79OBP002G6Z1
        # AC1/AC2) before re-raising.
        _record_prompt_log(request, path, body, exc=exc)
        raise

    # Observability (AC6): record the effective priority on the response so
    # clients and operators can verify which tier actually routed the request
    # (the cheap-window low-capping is visible here: the header shows the
    # effective priority, not the client's claim). Best-effort on any
    # response object exposing mutable headers.
    _attach_priority_applied_header(response, request, srv)

    # Prompt log (LP-0MVP79OBP002G6Z1): exactly one entry per handled HTTP
    # request, appended once routing resolved (the routed model is read from
    # the response headers). Lives OUTSIDE the coalescer so a coalesced
    # duplicate HTTP request also produces its own entry.
    _record_prompt_log(request, path, body, response=response)

    return response


def _record_prompt_log(
    request: Request,
    path: str,
    body: bytes,
    *,
    response=None,
    exc: BaseException | None = None,
) -> None:
    """Best-effort prompt-log record for one handled request (AC1).

    Never raises and never blocks: ``prompt_log.record_exchange`` only
    enqueues; append failures are counted/logged rate-limited inside the
    module (AC3).
    """
    try:
        from proxy import prompt_log

        prompt_log.record_exchange(
            headers=getattr(request, "headers", None) or {},
            path=path,
            body=body,
            response=response,
            exc=exc,
        )
    except Exception:  # pragma: no cover - defensive: never fail a request
        pass


def _attach_priority_applied_header(response, request, srv) -> None:
    """Attach the ``X-Priority-Applied`` response header (AC6).

    Reads the request's stamped effective priority (recomputing from the
    headers when absent) and writes it onto *response*'s headers. For a
    ``StreamingResponse`` the headers dict is still mutable until the
    response starts streaming, so the header is attached here at the
    top-level endpoint for all response kinds. Best-effort: any failure is
    logged and never breaks the response.
    """
    try:
        from proxy.priority import (
            PRIORITY_APPLIED_HEADER,
            request_priority,
        )

        server_cfg = (
            srv.config.get("server", {}) if isinstance(srv.config, dict) else {}
        )
        applied = request_priority(request, server_cfg)
        headers = getattr(response, "headers", None)
        if headers is not None:
            headers[PRIORITY_APPLIED_HEADER] = applied
    except Exception:
        try:
            srv.logger.debug(
                "Failed to attach X-Priority-Applied header", exc_info=True
            )
        except Exception:
            pass


def _get_recorder():
    """Resolve the global SessionRecorder instance from the server module."""
    srv = _srv()
    if not hasattr(srv, "session_recorder") or srv.session_recorder is None:
        from proxy.session_recorder import SessionRecorder
        srv.session_recorder = SessionRecorder.from_config(srv.config)
    return srv.session_recorder


async def list_session_recordings(session_id: str) -> JSONResponse:
    """Return a list of recording files for a given session.

    Args:
        session_id: The session identifier to look up recordings for.

    Returns:
        JSONResponse with status 200 and a JSON array of recording metadata,
        or status 404 with a descriptive message if the session has no
        recordings.
    """
    recorder = _get_recorder()
    recordings = recorder.get_recordings_list(session_id)
    if not recordings:
        return JSONResponse(
            status_code=404,
            content={
                "error": "No recordings found for this session",
                "session_id": session_id,
            },
        )
    return JSONResponse(
        status_code=200,
        content={
            "session_id": session_id,
            "recordings": recordings,
        },
    )


async def get_session_recording(session_id: str, filename: str) -> JSONResponse:
    """Return the content of a specific recording file.

    Args:
        session_id: The session identifier.
        filename: The base filename of the recording (e.g.,
            ``"2026-07-06T10:00:00.000000-request.json"``).

    Returns:
        JSONResponse with status 200 and the recording content,
        or status 404 if the file is not found.
    """
    recorder = _get_recorder()
    content = recorder.get_recording(session_id, filename)
    if content is None:
        return JSONResponse(
            status_code=404,
            content={
                "error": "Recording not found",
                "session_id": session_id,
                "filename": filename,
            },
        )
    return JSONResponse(
        status_code=200,
        content=content,
    )


async def list_all_sessions(request: Request = None) -> JSONResponse:
    """Return all session IDs that have recordings, optionally filtered by model.

    Query params:
        model: Optional model name to filter sessions by.

    Returns recording-based sessions merged with live session-manager sessions.
    """
    model_filter = None
    if request is not None:
        model_filter = request.query_params.get("model")

    # Helper: merge recording sessions with live session-manager sessions
    async def _merge_live_and_recording_sessions(rec_sessions):
        live_sessions = []
        try:
            srv = _srv()
            if hasattr(srv, "session_manager") and srv.session_manager is not None:
                live_sessions = await srv.session_manager.list_sessions()
        except Exception:
            pass

        seen = set()
        merged = []
        # Live sessions first (mark as active)
        for s in live_sessions:
            sid = s.get("session_id", "")
            if sid:
                seen.add(sid)
                s["active"] = True
                merged.append(s)
        # Recording-only sessions (not already in live list, mark as inactive)
        for s in rec_sessions:
            sid = s.get("session_id", "")
            if sid and sid not in seen:
                seen.add(sid)
                merged.append({
                    "session_id": sid,
                    "response_time": s.get("response_time", ""),
                    "last_activity": s.get("last_activity", s.get("response_time", "")),
                    "model": s.get("model", ""),
                    "provider": s.get("provider", ""),
                    "preview_text": s.get("preview_text", ""),
                    "active": False,
                })
        return merged

    recorder = _get_recorder()
    rec_sessions = recorder.list_sessions_by_model(model_filter) if model_filter else recorder.list_sessions()
    merged = await _merge_live_and_recording_sessions(rec_sessions)

    # Also include recording sessions not already merged from the live list
    seen_live = {s.get("session_id", "") for s in merged}
    for s in rec_sessions:
        sid = s.get("session_id", "")
        if sid and sid not in seen_live:
            seen_live.add(sid)
            s["active"] = s.get("active", False)
            merged.append(s)

    # Sort all sessions by last_activity descending — the most recently updated
    # session appears at the top regardless of active/inactive status.
    merged.sort(key=lambda s: s.get("last_activity", s.get("response_time", "")), reverse=True)

    # Limit to MAX_SESSION_DROPDOWN_COUNT most recently updated sessions to
    # prevent the web UI dropdown from being overwhelmed by hundreds of stale
    # sessions. This is the definitive limit point — it ensures the API response
    # never exceeds this count regardless of how many live or recorded sessions exist.
    merged = merged[:MAX_SESSION_DROPDOWN_COUNT]

    result = {"sessions": merged, "count": len(merged)}
    if model_filter:
        result["model"] = model_filter

    return JSONResponse(status_code=200, content=result)


def list_session_recording_routes(app):
    """Register session recording admin routes on a FastAPI application.

    Args:
        app: A FastAPI application instance.
    """
    app.add_api_route(
        "/admin/sessions",
        list_all_sessions,
        methods=["GET"],
        summary="List all sessions with recordings (filter by ?model=<name>)",
    )
    app.add_api_route(
        "/admin/sessions/{session_id}/recordings",
        list_session_recordings,
        methods=["GET"],
        summary="List recordings for a session",
    )
    app.add_api_route(
        "/admin/sessions/{session_id}/recordings/{filename:path}",
        get_session_recording,
        methods=["GET"],
        summary="Get a specific recording file",
    )

