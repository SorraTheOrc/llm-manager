"""
Prometheus metrics helpers for the proxy server.

This module exposes a small set of metrics required by LP-0MNA7G5JB004P5O6:
- llm_process_rss_bytes (gauge)
- llm_model_rss_bytes{model="..."} (gauge)
- llm_model_load_events_total{model="...",event="load|unload"} (counter)
- llm_models_loaded (gauge)

Extended by LP-0MQ1HDY1N00502S7:
- proxy_http_errors_total{endpoint="...",status="...",reason="..."} (counter)

Extended by LP-0MVP7525P008RXMF (child-port discovery observability):
- llama_slots_child_port_fallbacks_total{reason="..."} (counter) — proxy /slots
  queries that fell back to the router port because no model child port could
  be discovered (the previously silent regression that made the rank-1
  direct-polling fix inert).

Extended by LP-0MVWBXEAI008YZ7B (unloaded-model /slots skip, slice 3 of
LP-0MVVCY3HQ0009F0K):
- llama_slots_child_port_skipped_total{reason="..."} (counter) — proxy-initiated
  /slots polls that were deliberately **skipped** because the router
  definitively reports the model as not loaded (a skipped poll is thereby
  distinguishable in /metrics from a poll that was never attempted, so the
  unloaded-model noise origin is verifiable post-deploy).

Extended by LP-0MW8VPH2Q007XPHQ (measured prefill progress, parent
LP-0MW7V2DK400365ER):
- proxy_prefill_progress_unobservable_total{reason="..."} (counter) — lease
  polls where no numeric prefill progress could be observed from any source
  (per-slot /slots, the log-derived tail, or the aggregate /status). Turns the
  previously log-only ``prefill_progress_unobservable`` warning into a
  countable rate.

Extended by LP-0MVT1O0VG00905EL (slot occupancy, parent LP-0MVNWUEY8008XM6W):
- llama_slots_total (gauge) — slots reported by the last successful sample
- llama_slots_busy (gauge) — slots with ``is_processing`` true
- llama_slot_busy{slot="<id>"} (gauge, 1 = processing) — per-slot state
- llama_slots_in_flight_tasks (gauge) — slots processing a task that has an
  assigned ``id_task`` (falls back to the ``is_processing`` count on builds that
  publish no ``id_task``)
- llama_slots_sample_timestamp_seconds (gauge) — heartbeat, so the *age* of the
  last successful sample is queryable and a stalled sampler is not mistaken for
  idle slots

Extended by LP-0MVWPK2VH008YWBD (prefix-reuse and slot-steal observability for
slot thrash, E7 of ``docs/dev/single-slot-impact.md``):
- llama_prefix_cache_reuse_total{outcome="reused|cold"} (counter) — one
  increment per served local stream, classified from the measured
  ``prompt_tokens_details.cached_tokens`` (``reused`` = at least one prompt
  token served from the prefix cache, ``cold`` = none). This is the *cause*
  half of E7 that used to be inferable only from a rising prefill-seconds
  ratio.
- llama_slot_steal_total{reason="..."} (counter) — slot steals/evictions, i.e.
  a resident KV prefix discarded when the slot changes hands, labelled with the
  same eviction reason the save/restore path already uses
  (``proxy.admission_events.EVICTION_REASONS``). Both counters carry only a
  closed-vocabulary label, so a restarted backend cannot leave a ghost series
  (contrast ``llama_slot_busy{slot}``, whose label set is reconciled on every
  publish). ``reset_slot_occupancy_gauges()`` also clears their label tracking
  so the restart lifecycle is exercised by tests.

Extended by LP-0MXVV1OMS007LDKR (sustained slice-staleness alerting):
- llama_slots_stale (gauge, 1 = stale) — the age-derived ``slots_stale``
  condition published on ``/llama/local/status`` and ``/health``, so a
  sustained stale slot surface can be alerted on past the freshness ceiling.

Extended by LP-0MVF7KQED005TG9Z (quota observability surface):
- quota_rolling_percent{account,entry} (gauge)
- quota_weekly_percent{account,entry} (gauge)
- quota_monthly_percent{account,entry} (gauge)
- quota_effective_headroom{account,entry} (gauge)
- quota_seconds_to_reset{account,entry} (gauge)
- quota_resets_at_timestamp_seconds{account,entry} (gauge)
- quota_surge_active{account,entry} (gauge, 1 = active)
- quota_exhausted{account,entry} (gauge, 1 = exhausted)
- quota_last_poll_timestamp_seconds{account,entry} (gauge)
- quota_poll_failures_total{account,reason} (counter)

Extended by LP-0MVZ810NG008A3EW AC3 (pre-OOM host pressure):
- llama_host_mem_available_ratio (gauge) — ``MemAvailable / MemTotal``
- llama_host_gtt_used_ratio_of_ram (gauge) — GPU-backed GTT as a fraction of
  *physical RAM* (not of the GTT pool, which is larger than RAM on this APU)
- llama_host_memory_sample_timestamp_seconds (gauge) — heartbeat; a host that
  cannot be measured must not read as an exhausted one
- llama_oom_score_adj (gauge) — this process's OOM killer ranking knob

The implementation is best-effort: when router-mode exposes multiple models in a
single process we estimate per-model RSS by dividing the process RSS equally
across loaded models (documented). If prometheus_client is not installed the
functions are no-ops and generate_metrics() returns an explanatory payload.

Quota labels never carry an API key **value**: ``account`` is the account key
derived from the provider entry's ``api_key_env`` name (e.g.
``OPENCODE_2_API_KEY``) and ``entry`` is the configured provider entry name.

Extended by LP-0MVWPJW2700966ZU (contention-queue observability, uncovered gap
E6 of LP-0MVTV6GA8002P7QU):
- proxy_contention_queue_depth (gauge) — requests currently waiting in the
  bounded local contention queue
- proxy_contention_queue_wait_seconds (histogram) — elapsed wait per completed
  queue wait, admitted and timed-out alike
- proxy_contention_queue_loss_total{reason="..."} (counter) — requests the
  queue dropped (depth cap / wait-budget expiry) by canonical fall-through
  reason (``fallback_after_queue`` / ``local_lease_active``)

Extended by LP-0MW3GKZDW000WSKV (surface and bound slot save/restore
failures, AC5 of LP-0MVZ9TQX4000DPTS): a failed ``slot_save``/``slot_restore``
must never silently degrade into a full cold re-prefill, so the failure is
counted — not only logged:
- llama_slot_persistence_attempts_total{action="save|restore",outcome="success|failure"} (counter)
  — one increment per slot save/restore HTTP attempt actually issued
- llama_slot_persistence_failures_total{action="save|restore",cause="..."} (counter)
  — failures by the cause the failure log line already carries: the exception
  class name (``ReadTimeout``, ``PoolTimeout``, ...) or ``http_<status>``
- llama_slot_persistence_cooldown_skips_total{slot="<id>"} (counter) — one
  increment per save/restore suppressed by the per-slot failure circuit
  breaker, so a slot stuck in cooldown is visible without raising the log
  level

Extended by LP-0MXQ2SNLK007S65X (bounded stale-active reconciliation):
- llama_local_dispatch_reconciliations_total{reason="..."} (counter) — active
  local dispatch records the sweep released for holding no live streaming
  token (``active_no_streaming_token``) or that a fresh ``/slots`` snapshot
  proved physically free (``slots_prove_free``, LP-0MXQ2WXYP0005OA1), so the
  reconciliation class is measurable separately from ``decode_stalled``.
"""

from collections.abc import Iterable

_enabled = False
Gauge = None
Counter = None
Histogram = None
generate_latest = None
CONTENT_TYPE_LATEST = "text/plain; version=0.0.4; charset=utf-8"
try:
    import prometheus_client as _pc
    Gauge = getattr(_pc, 'Gauge', None)
    Counter = getattr(_pc, 'Counter', None)
    Histogram = getattr(_pc, 'Histogram', None)
    generate_latest = getattr(_pc, 'generate_latest', None)
    CONTENT_TYPE_LATEST = getattr(_pc, 'CONTENT_TYPE_LATEST', CONTENT_TYPE_LATEST)
    # Consider metrics enabled when we can create basic metrics
    if Gauge is not None and Counter is not None and generate_latest is not None:
        _enabled = True
except Exception:
    _enabled = False

# Metric objects (initialized only if prometheus_client is available)
llama_process_rss_bytes = None
llama_model_rss_bytes = None
llama_model_load_events_total = None
llama_models_loaded = None
proxy_http_errors_total = None
# Token-rate observation metrics
llama_token_rate_gauge = None
llama_token_rate_histogram = None
# /slots query failure metric (LP-0MSVP7XJ6008QPKX): count of llama-server
# /slots query failures by reason, so a sustained /slots outage (e.g. a
# stuck model reload after cheap-mode restart) surfaces as an alert instead
# of silently wedging orchestrators (herdr downtime worker) into fail-closed
# busy via total_slots=0.
llama_slots_query_failures_total = None
# Child-port discovery fallback (LP-0MVP7525P008RXMF AC3): every proxy-initiated
# /slots query is routed to the discovered model-child port when one is known; a
# fallback to the router port means the child could not be discovered for this
# pid/model and the poll will traverse the router (re-introducing the cancel-500
# path during giant prefills). Counted by reason so a regression was previously
# hidden by `except Exception: pass` (weeks of silent router 500s) now surfaces
# as an alert/trend instead.
llama_slots_child_port_fallbacks_total = None
# Unloaded-model skip (LP-0MVWBXEAI008YZ7B AC6): a proxy-initiated /slots poll
# for a model the router's /models snapshot definitively reports as not loaded
# is skipped before any request and signal. Counted by reason so "skipped" is
# observable (llama_slots_child_port_skipped_total) without polluting the
# genuine child-port-discovery regression signal
# (llama_slots_child_port_fallbacks_total).
llama_slots_child_port_skipped_total = None
# Prefill-progress unobservable (LP-0MW8VPH2Q007XPHQ AC2, parent AC11). One
# increment per lease poll where no numeric prefill progress could be observed
# from any source (per-slot /slots, log-derived tail, aggregate /status). This
# turns the previously log-only ``prefill_progress_unobservable`` warning into
# a countable rate, so a persistently blind progress source is visible in
# /metrics instead of only in the log.
prefill_progress_unobservable_total = None
# Slot occupancy (LP-0MVT1O0VG00905EL). Power/VRAM/GTT already reach Prometheus
# through node_exporter, but nothing published llama-server *workload*, so "the
# GPU drew 115 W" could not be attributed to llama-server. These gauges carry
# the workload half; the per-slot label set is cleaned up on every publish so a
# restarted backend leaves no ghost ``slot=`` series.
llama_slots_total = None
llama_slots_busy = None
llama_slot_busy = None
llama_slots_in_flight_tasks = None
llama_slots_sample_timestamp_seconds = None
# Sustained stale-slot-surface alerting (LP-0MXVV1OMS007LDKR): the age-derived
# ``slots_stale`` flag from /llama/local/status and /health, published as a
# gauge so an alert can fire when it stays true past the snapshot ceiling.
llama_slots_stale = None
# Prefix-cache reuse outcomes (LP-0MVWPK2VH008YWBD). One increment per served
# local stream, so a single-slot regime (every session on slot 0) shows up as a
# collapse in the ``reused`` share instead of being inferred from a rising
# prefill-seconds ratio.
llama_prefix_cache_reuse_total = None
# Slot steals/evictions (LP-0MVWPK2VH008YWBD): a resident KV prefix discarded
# when a slot changes hands, labelled with the eviction reason the save/restore
# path already uses. Together with the reuse counter this separates "more
# re-prefill because of thrash" from "more re-prefill because prompts grew".
llama_slot_steal_total = None
# Slot persistence attempts/failures/cooldown skips (LP-0MW3GKZDW000WSKV):
# the save/restore failure surface. Attempts carry the outcome so a success is
# distinguishable from a failure; failures carry the cause the log line already
# uses (exception class name or ``http_<status>``); cooldown skips count each
# save/restore suppressed by the per-slot circuit breaker so a degradation to
# full cold re-prefill is measurable on /metrics, not only visible in a
# warning line.
llama_slot_persistence_attempts_total = None
llama_slot_persistence_failures_total = None
llama_slot_persistence_cooldown_skips_total = None
# Remote-stream watchdog terminations (LP-0MSVP7ZML003XZTJ): a remote
# stream terminated by the max-duration or activity-timeout watchdog (a
# "connected but idle" upstream that never goes silent). Counts by reason
# so a runaway stream — e.g. a pi-agent pane held for 13+ hours — surfaces
# as an alert instead of silently holding proxy state (local_active_query,
# slots) indefinitely.
llama_remote_stream_terminated_total = None
# Quota observability surface (LP-0MVF7KQED005TG9Z): per-account derived quota
# state from the proactive poller, so "how much is left, when does it reset, is
# surge active" is answerable from /metrics instead of from the logs. Labels are
# the account key (the ``api_key_env`` NAME, never the key value) plus the
# configured provider entry name.
quota_rolling_percent = None
quota_weekly_percent = None
quota_monthly_percent = None
quota_effective_headroom = None
quota_seconds_to_reset = None
quota_resets_at_timestamp_seconds = None
quota_surge_active = None
quota_exhausted = None
quota_last_poll_timestamp_seconds = None
#: Counts failed quota polls by reason, so a dead /v1/usage endpoint surfaces as
#: an alert instead of only a rate-limited WARN.
quota_poll_failures_total = None

# Host memory pressure (LP-0MVZ810NG008A3EW AC3). The 2026-11-02 global OOM left
# no in-process record: ``ps`` RSS cannot see GPU-backed (GTT) memory and the
# only surviving evidence was a kernel log line. These gauges publish the two
# numbers that would have warned first — ``MemAvailable`` and GTT-as-a-fraction-
# of-physical-RAM — plus a heartbeat so a stale sample is distinguishable from a
# genuinely idle host (a missing sample must never read as "0 available").
llama_host_mem_available_ratio = None
llama_host_gtt_used_ratio_of_ram = None
llama_host_memory_sample_timestamp_seconds = None
#: The proxy process's own OOM killer ranking knob (``/proc/self/oom_score_adj``),
#: so the protection is verifiable from a scrape instead of from ps.
llama_oom_score_adj = None

# Contention-queue observability (LP-0MVWPJW2700966ZU, uncovered gap E6 of
# LP-0MVTV6GA8002P7QU). ``docs/dev/single-slot-impact.md`` §6 recorded that the
# bounded local contention queue was only visible after the fact, from the
# nightly usage-analysis report (``queue_wait_ms`` / ``fallback_after_queue``),
# so a queue filling up at one slot could not alert. These three series make
# depth, wait and loss live:
#
# - ``proxy_contention_queue_depth`` (gauge) — waiters currently queued
# - ``proxy_contention_queue_wait_seconds`` (histogram) — elapsed wait per
#   completed wait, including timed-out waits (so the loss latency is in the
#   distribution, not only the wins)
# - ``proxy_contention_queue_loss_total{reason}`` (counter) — requests the
#   queue dropped (depth cap or wait-budget expiry), labelled with the
#   canonical fall-through reason token (``fallback_after_queue`` /
#   ``local_lease_active``)
#
# Observability only: no queue behaviour, cap or config value changes.
proxy_contention_queue_depth = None
proxy_contention_queue_wait_seconds = None
proxy_contention_queue_loss_total = None

# Post-acceptance local evictions (LP-0MVN4LCED00661MX, parent AC7): an accepted
# local dispatch released before producing a first byte is a defect signal, so
# it is counted by reason and alertable (>0 for a within-budget prompt). The
# 2026-10-24 thrash window produced 125 such evictions that were invisible in
# aggregate metrics.
llama_local_evictions_after_acceptance_total = None

# Bounded reconciliation of active local dispatch records that hold no live
# streaming token (LP-0MXQ2SNLK007S65X): a finished-but-unreleased lease the
# sweep releases after one interval instead of waiting for the ~180 s
# no-progress/decode watchdog. Counted by reason so the reconciliation class is
# alertable and distinguishable from ``decode_stalled``.
llama_local_dispatch_reconciliations_total = None

#: Label names shared by every quota gauge.
_QUOTA_GAUGE_LABELS = ['account', 'entry']

if _enabled:
    try:
        llama_process_rss_bytes = Gauge(
            'llama_process_rss_bytes', 'Resident Set Size (RSS) in bytes for the llama-server process'
        )
        llama_model_rss_bytes = Gauge(
            'llama_model_rss_bytes', 'Estimated RSS bytes attributed to a specific model', ['model']
        )
        llama_model_load_events_total = Counter(
            'llama_model_load_events_total', 'Total model load/unload events', ['model', 'event']
        )
        llama_models_loaded = Gauge(
            'llama_models_loaded', 'Number of models currently loaded in the llama-server'
        )
        proxy_http_errors_total = Counter(
            'proxy_http_errors_total',
            'Total HTTP errors by endpoint, status class, and reason',
            ['endpoint', 'status', 'reason']
        )
        llama_local_evictions_after_acceptance_total = Counter(
            'llama_local_evictions_after_acceptance_total',
            'Accepted local dispatches evicted before their first byte, by reason',
            ['reason'],
        )
        llama_local_dispatch_reconciliations_total = Counter(
            'llama_local_dispatch_reconciliations_total',
            'Active local dispatch records reconciled for holding no live '
            'streaming token, by reason',
            ['reason'],
        )
        # Contention-queue observability (LP-0MVWPJW2700966ZU). One unlabelled
        # depth gauge and one unlabelled wait histogram keep cardinality flat;
        # the loss counter is the only labelled series and its ``reason``
        # values come from the canonical fall-through vocabulary. The histogram
        # buckets span a sub-100 ms win through the shipped 30 s wait budget
        # (and the clamped ceiling), so a queue whose waits creep past the
        # budget is visible before it starts dropping requests.
        proxy_contention_queue_depth = Gauge(
            'proxy_contention_queue_depth',
            'Requests currently waiting in the bounded local contention queue',
        )
        if Histogram is not None:
            try:
                proxy_contention_queue_wait_seconds = Histogram(
                    'proxy_contention_queue_wait_seconds',
                    'Elapsed wait of a request in the bounded local contention '
                    'queue (observed for admitted and timed-out waits alike)',
                    buckets=(
                        0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0,
                        10.0, 20.0, 30.0, 60.0, 120.0,
                    ),
                )
            except Exception:
                proxy_contention_queue_wait_seconds = None
        proxy_contention_queue_loss_total = Counter(
            'proxy_contention_queue_loss_total',
            'Requests dropped by the local contention queue (depth cap or wait '
            'budget expiry) by canonical fall-through reason',
            ['reason'],
        )
        # Token-rate metrics: gauge for current tokens/sec, histogram for distribution
        llama_token_rate_gauge = Gauge(
            'llama_token_rate_gauge', 'Observed token generation rate (tokens/sec) per session', ['session_id']
        )
        if Histogram is not None:
            try:
                llama_token_rate_histogram = Histogram(
                    'llama_token_rate_histogram', 'Histogram of token generation rates (tokens/sec) per session', ['session_id']
                )
            except Exception:
                # If histogram creation fails, leave it as None but keep metrics enabled
                llama_token_rate_histogram = None
        else:
            llama_token_rate_histogram = None
        llama_slots_query_failures_total = Counter(
            'llama_slots_query_failures_total',
            'Total llama-server /slots query failures by reason',
            ['reason'],
        )
        llama_slots_child_port_fallbacks_total = Counter(
            'llama_slots_child_port_fallbacks_total',
            'Proxy /slots queries falling back to the router port because no '
            'model child port could be discovered, by reason',
            ['reason'],
        )
        llama_slots_child_port_skipped_total = Counter(
            'llama_slots_child_port_skipped_total',
            'Proxy /slots polls skipped without a request because the router '
            'definitively reports the model as not loaded, by reason',
            ['reason'],
        )
        # Prefill-progress unobservable (LP-0MW8VPH2Q007XPHQ AC2). Labelled by
        # reason so "why was it blind" stays attributable while the total stays
        # a single named counter; the co-occurring throttled warning carries
        # the human context.
        prefill_progress_unobservable_total = Counter(
            'proxy_prefill_progress_unobservable_total',
            'Lease polls where no numeric prefill progress could be observed '
            'from any source (per-slot, log tail, aggregate), by reason',
            ['reason'],
        )
        # Slot occupancy (LP-0MVT1O0VG00905EL). Deliberately no ``slot=`` label
        # on the aggregate gauges: one series each keeps the cardinality flat
        # while the per-slot state stays available on llama_slot_busy.
        llama_slots_total = Gauge(
            'llama_slots_total',
            'llama-server slots reported by the last successful /slots sample',
        )
        llama_slots_busy = Gauge(
            'llama_slots_busy',
            'llama-server slots processing a task in the last successful /slots '
            'sample',
        )
        llama_slot_busy = Gauge(
            'llama_slot_busy',
            'Per-slot busy state from the last successful /slots sample '
            '(1 = processing a task)',
            ['slot'],
        )
        llama_slots_in_flight_tasks = Gauge(
            'llama_slots_in_flight_tasks',
            'llama-server slots processing a task with an assigned id in the last '
            'successful /slots sample (count of is_processing AND id_task >= 0 '
            'when the build publishes id_task, else the count of is_processing '
            'slots — an idle slot keeps the previous task id, so a bare '
            'id_task >= 0 test overstates in-flight work)',
        )
        llama_slots_sample_timestamp_seconds = Gauge(
            'llama_slots_sample_timestamp_seconds',
            'Unix timestamp of the last *successful* /slots occupancy sample '
            '(its age makes a stalled sampler visible; a failed query does not '
            'advance it)',
        )
        llama_slots_stale = Gauge(
            'llama_slots_stale',
            '1 when the published slot surface is stale (undatable snapshot or '
            'age past the freshness ceiling), 0 when fresh',
        )
        # Prefix-cache reuse and slot steals (LP-0MVWPK2VH008YWBD). Defined next
        # to the slot gauges on purpose: the same lifecycle owns them, and both
        # carry only a closed-vocabulary label so a restarted backend cannot
        # leave a ghost series.
        llama_prefix_cache_reuse_total = Counter(
            'llama_prefix_cache_reuse_total',
            'Served local streams by measured prefix-cache reuse outcome '
            '(reused = at least one prompt token served from the prefix cache, '
            'cold = none)',
            ['outcome'],
        )
        llama_slot_steal_total = Counter(
            'llama_slot_steal_total',
            'Slot steals/evictions: a resident KV prefix discarded when the '
            'slot changes hands, by the eviction reason the save/restore path '
            'uses',
            ['reason'],
        )
        # Slot persistence failure surface (LP-0MW3GKZDW000WSKV). Defined next
        # to the steal counter on purpose: the same save/restore lifecycle
        # owns both. ``action`` stays a closed "save|restore" vocabulary while
        # the failure ``cause`` is open (exception class name or
        # ``http_<status>``), matching the failure log line exactly so the
        # counter and the log speak the same language.
        llama_slot_persistence_attempts_total = Counter(
            'llama_slot_persistence_attempts_total',
            'Slot save/restore HTTP attempts by action and outcome (success/'
            'failure)',
            ['action', 'outcome'],
        )
        llama_slot_persistence_failures_total = Counter(
            'llama_slot_persistence_failures_total',
            'Slot save/restore failures by action and cause (exception class '
            'name or http_<status>)',
            ['action', 'cause'],
        )
        llama_slot_persistence_cooldown_skips_total = Counter(
            'llama_slot_persistence_cooldown_skips_total',
            'Slot save/restore calls suppressed by the per-slot failure '
            'circuit breaker cooldown, by slot',
            ['slot'],
        )
        llama_remote_stream_terminated_total = Counter(
            'llama_remote_stream_terminated_total',
            'Remote streams terminated by the duration/activity watchdog by reason',
            ['reason'],
        )
        # Quota observability surface (LP-0MVF7KQED005TG9Z). One series per
        # (account, entry): the account is the api_key_env NAME (never the key
        # value) and the entry is the configured provider entry name.
        quota_rolling_percent = Gauge(
            'quota_rolling_percent',
            'Rolling-window quota percentage consumed, per account and entry',
            _QUOTA_GAUGE_LABELS,
        )
        quota_weekly_percent = Gauge(
            'quota_weekly_percent',
            'Weekly-window quota percentage consumed, per account and entry',
            _QUOTA_GAUGE_LABELS,
        )
        quota_monthly_percent = Gauge(
            'quota_monthly_percent',
            'Monthly-window quota percentage consumed, per account and entry',
            _QUOTA_GAUGE_LABELS,
        )
        quota_effective_headroom = Gauge(
            'quota_effective_headroom',
            'Remaining quota percentage across the binding (minimum) window',
            _QUOTA_GAUGE_LABELS,
        )
        quota_seconds_to_reset = Gauge(
            'quota_seconds_to_reset',
            'Seconds until the account monthly allowance resets',
            _QUOTA_GAUGE_LABELS,
        )
        quota_resets_at_timestamp_seconds = Gauge(
            'quota_resets_at_timestamp_seconds',
            'Unix timestamp of the account monthly allowance reset',
            _QUOTA_GAUGE_LABELS,
        )
        quota_surge_active = Gauge(
            'quota_surge_active',
            'Whether quota-driven surge is active for the account (1 = active)',
            _QUOTA_GAUGE_LABELS,
        )
        quota_exhausted = Gauge(
            'quota_exhausted',
            'Whether the account quota is exhausted (1 = exhausted)',
            _QUOTA_GAUGE_LABELS,
        )
        quota_last_poll_timestamp_seconds = Gauge(
            'quota_last_poll_timestamp_seconds',
            'Unix timestamp of the last successful /v1/usage poll for the account',
            _QUOTA_GAUGE_LABELS,
        )
        quota_poll_failures_total = Counter(
            'quota_poll_failures_total',
            'Total /v1/usage poll failures by account and reason',
            ['account', 'reason'],
        )
        # Host memory pressure (LP-0MVZ810NG008A3EW AC3). Ratios, not bytes: the
        # alert threshold is a fraction of physical RAM, and GTT must be compared
        # with RAM (its pool is *larger* than RAM on this APU, so a
        # pool-relative series lags the danger by tens of GiB).
        llama_host_mem_available_ratio = Gauge(
            'llama_host_mem_available_ratio',
            'MemAvailable as a fraction of MemTotal on the proxy host '
            '(0-1; published only when measurable)',
        )
        llama_host_gtt_used_ratio_of_ram = Gauge(
            'llama_host_gtt_used_ratio_of_ram',
            'GPU GTT (system RAM mapped for the GPU) in use as a fraction of '
            'physical RAM (0-1; published only when the amdgpu sysfs attributes '
            'are readable)',
        )
        llama_host_memory_sample_timestamp_seconds = Gauge(
            'llama_host_memory_sample_timestamp_seconds',
            'Unix timestamp of the last successful host memory sample (its age '
            'keeps an unmeasurable host from looking like an exhausted one)',
        )
        llama_oom_score_adj = Gauge(
            'llama_oom_score_adj',
            'The proxy process oom_score_adj (negative means the OOM killer '
            'prefers the model backend)',
        )
    except Exception:  # pragma: no cover - defensive
        _enabled = False


def update_metrics(process_rss: int | None, loaded_models: Iterable[str] | None):
    """Update gauges for process RSS and per-model RSS.

    - process_rss: integer bytes or None
    - loaded_models: iterable of model ids or None

    Behavior:
    - Set llama_process_rss_bytes to process_rss if available
    - Set llama_models_loaded to count of loaded_models (or 1 if current_model present and loaded_models None)
    - When multiple models are loaded in a single process, per-model RSS is estimated
      by dividing process_rss equally across models if process_rss is set.
    """
    if not _enabled:
        return
    try:
        # Process RSS
        if process_rss is None:
            llama_process_rss_bytes.set(0)
        else:
            llama_process_rss_bytes.set(int(process_rss))

        models = list(loaded_models) if loaded_models is not None else []
        count = len(models)
        if count <= 0:
            # No explicit list — leave models gauge at 0
            llama_models_loaded.set(0)
            return
        llama_models_loaded.set(count)

        # Estimate per-model RSS if we have a process RSS; otherwise set 0
        if process_rss is None or process_rss <= 0:
            # zero-out previous values
            for m in models:
                llama_model_rss_bytes.labels(model=m).set(0)
        else:
            # Heuristic: divide the process RSS equally between loaded models
            try:
                per = int(process_rss // count)
            except Exception:
                per = 0
            for m in models:
                llama_model_rss_bytes.labels(model=m).set(per)
    except Exception:
        # Best-effort: do not propagate metric errors
        return


def record_model_loaded(model: str):
    """Record a load event for the model."""
    if not _enabled or not model:
        return
    try:
        llama_model_load_events_total.labels(model=model, event='load').inc()
    except Exception:
        pass


def record_model_unloaded(model: str):
    """Record an unload event for the model."""
    if not _enabled or not model:
        return
    try:
        llama_model_load_events_total.labels(model=model, event='unload').inc()
    except Exception:
        pass


def record_http_error(endpoint: str, status: str, reason: str):
    """Increment proxy_http_errors_total with the given label values.

    Args:
        endpoint: The API endpoint path, e.g. "v1/chat/completions".
        status: The HTTP status class, e.g. "5xx".
        reason: A short identifier for the error cause, e.g. "backend_error".

    This is a best-effort no-op when prometheus_client is not installed
    or the counter is unavailable.
    """
    if not _enabled or proxy_http_errors_total is None:
        return
    try:
        proxy_http_errors_total.labels(endpoint=endpoint, status=status, reason=reason).inc()
    except Exception:
        pass


def record_local_eviction_after_acceptance(reason: str):
    """Increment llama_local_evictions_after_acceptance_total{reason}.

    Args:
        reason: One of the six post-acceptance release reasons
            (``prefill_deadline``, ``no_progress_watchdog``, ``idle_timeout``,
            ``orphan_cleanup``, ``lease_evicted``, ``slot_assignment_freed``).

    Best-effort no-op when prometheus_client is unavailable, matching the
    other recorders in this module.
    """
    if not _enabled or llama_local_evictions_after_acceptance_total is None:
        return
    try:
        llama_local_evictions_after_acceptance_total.labels(reason=reason).inc()
    except Exception:
        pass


def record_local_dispatch_reconciliation(
    reason: str = 'active_no_streaming_token',
):
    """Increment llama_local_dispatch_reconciliations_total{reason}.

    LP-0MXQ2SNLK007S65X: one increment per active local dispatch record the
    sweep releases for holding no live streaming token; extended by
    LP-0MXQ2WXYP0005OA1 for records a fresh ``/slots`` snapshot proved
    physically free (``slots_prove_free``). Best-effort no-op when
    prometheus_client is unavailable, matching the other recorders here.
    """
    if not _enabled or llama_local_dispatch_reconciliations_total is None:
        return
    try:
        llama_local_dispatch_reconciliations_total.labels(reason=reason).inc()
    except Exception:
        pass


def record_contention_queue_depth(depth: int):
    """Set ``proxy_contention_queue_depth`` to the current waiter count.

    Called on every mutation of the contention queue's waiter set (enqueue and
    dequeue), so a scrape never reads a value stale by more than one admission
    decision (LP-0MVWPJW2700966ZU AC2). Best-effort no-op when
    prometheus_client is unavailable.
    """
    if not _enabled or proxy_contention_queue_depth is None:
        return
    try:
        proxy_contention_queue_depth.set(max(0, int(depth)))
    except Exception:
        pass


def observe_contention_queue_wait(seconds: float):
    """Observe one completed contention-queue wait on the histogram.

    Observed for admitted **and** timed-out waits, so the loss latency (the
    budget that was spent before the fall-through) is part of the distribution
    rather than only the successful wins. Best-effort no-op when
    prometheus_client is unavailable.
    """
    if not _enabled or proxy_contention_queue_wait_seconds is None:
        return
    try:
        proxy_contention_queue_wait_seconds.observe(max(0.0, float(seconds)))
    except Exception:
        pass


def record_contention_queue_loss(reason: str):
    """Increment ``proxy_contention_queue_loss_total{reason}``.

    Args:
        reason: The canonical fall-through reason token recorded by the
            router/provider for this loss — ``fallback_after_queue`` (the wait
            budget expired or the depth cap refused to enqueue) or
            ``local_lease_active`` (a lease-protected slot did not free within
            the budget). Never a free-form cause string: the label values are
            the vocabulary the usage-analysis report already uses, so a live
            alert and the nightly report speak the same language.

    Best-effort no-op when prometheus_client is unavailable.
    """
    if not _enabled or proxy_contention_queue_loss_total is None:
        return
    try:
        proxy_contention_queue_loss_total.labels(reason=reason).inc()
    except Exception:
        pass


def record_slots_query_failure(reason: str):
    """Increment llama_slots_query_failures_total with the given reason.

    Args:
        reason: A short identifier for the /slots failure cause, e.g.
            "http_500", "http_400", "timeout", "connection_error",
            "invalid_payload".

    LP-0MSVP7XJ6008QPKX: a sustained /slots failure during a model reload
    (cheap-mode restart) previously surfaced as total_slots=0 with no
    signal; this counter feeds a Prometheus alert on the failure rate.

    Best-effort no-op when prometheus_client is unavailable.
    """
    if not _enabled or llama_slots_query_failures_total is None:
        return
    try:
        llama_slots_query_failures_total.labels(reason=reason).inc()
    except Exception:
        pass


def record_slots_stale(stale: bool) -> None:
    """Publish the age-derived ``slots_stale`` flag as a gauge.

    Best-effort no-op when prometheus_client is unavailable. A missing gauge
    read must never break the status or health handler.
    """
    if not _enabled or llama_slots_stale is None:
        return
    try:
        llama_slots_stale.set(1.0 if stale else 0.0)
    except Exception:
        pass


def record_slots_child_port_fallback(reason: str):
    """Increment ``llama_slots_child_port_fallbacks_total`` for a fallback.

    Args:
        reason: Why the child port could not be discovered —
            ``no_child_port_router_mode`` (router mode active but no child
            port discovered: a real regression) or
            ``no_child_port_single_server`` (single-server mode, where the
            router port *is* the model instance and a fallback is expected).

    LP-0MVP7525P008RXMF AC3: before this counter the discovery helper
    swallowed every failure (`except Exception: pass`), so the rank-1 fix
    (LP-0MTIHZ8M5005ZAU8) was inert for weeks — every /slots poll silently
    traversed the router and kept producing router 500s. This counter makes
    the fallback observable in `/metrics` and alertable.

    Best-effort no-op when prometheus_client is unavailable.
    """
    if not _enabled or llama_slots_child_port_fallbacks_total is None:
        return
    try:
        llama_slots_child_port_fallbacks_total.labels(reason=reason).inc()
    except Exception:
        pass


def record_slots_child_port_skipped(reason: str):
    """Increment ``llama_slots_child_port_skipped_total`` for a skipped poll.

    Args:
        reason: Why the poll was skipped without issuing a ``/slots`` request
            — ``model_not_loaded`` (the router's cached ``/models`` snapshot
            definitively reports the model as not loaded, so the poll would
            only reproduce the definitive-400 noise).

    LP-0MVWBXEAI008YZ7B AC1/AC6: before this counter, a skipped unloaded-model
    poll was indistinguishable from a poll that was never attempted, so the
    unloaded-model fallback noise (parent AC1/AC2) could not be verified
    post-deploy. This counter makes the deliberate skip observable in
    ``/metrics`` without touching ``llama_slots_child_port_fallbacks_total``
    (which stays reserved for the genuine loaded-model discovery regression).

    Best-effort no-op when prometheus_client is unavailable.
    """
    if not _enabled or llama_slots_child_port_skipped_total is None:
        return
    try:
        llama_slots_child_port_skipped_total.labels(reason=reason).inc()
    except Exception:
        pass


def record_prefill_progress_unobservable(reason: str = "no_source"):
    """Increment ``proxy_prefill_progress_unobservable_total{reason}``.

    LP-0MW8VPH2Q007XPHQ AC2 (parent AC11): called once per lease poll where
    no numeric prefill progress could be observed from any source (per-slot
    ``/slots``, the log-derived tail, or the aggregate ``/status``). The
    existing throttled ``prefill_progress_unobservable`` WARNING still fires
    (at most once per ``_PREFILL_WARN_INTERVAL``), so operators get both a
    countable \"how often is progress blind?\" rate and the log context. The
    increment is deliberately NOT throttled: the count is the signal.

    Args:
        reason: Why progress was unobservable — ``no_source`` when every
            source returned nothing usable. A label keeps the counter
            aggregatable while still attributable.

    Best-effort no-op when prometheus_client is unavailable.
    """
    if not _enabled or prefill_progress_unobservable_total is None:
        return
    try:
        prefill_progress_unobservable_total.labels(reason=reason).inc()
    except Exception:
        pass


#: Per-slot label values currently published on ``llama_slot_busy``.
#:
#: A Prometheus labelled gauge keeps a child series for every label value it has
#: ever been given, so a llama-server restart that drops a slot would leave a
#: ghost ``slot="3"`` reporting its final value forever. Tracking the published
#: values lets :func:`record_slot_occupancy` remove the ones that disappeared.
_slot_busy_labelvalues: set[str] = set()

# ---------------------------------------------------------------------------
# Prefix-cache reuse outcomes and slot steals (LP-0MVWPK2VH008YWBD)
# ---------------------------------------------------------------------------
#
# E7 of ``docs/dev/single-slot-impact.md``: at one slot every session maps to
# slot 0, so each session switch evicts the previous prefix (the 95 % steal rate
# the report demands be re-measured). Before these counters the *cause* of a
# rising ``prefill_slot_seconds`` per served turn was invisible — a decode-side
# or prompt-size change could mimic it. The counters carry only a closed
# vocabulary so a restarted backend cannot leave a ghost series.

PREFIX_CACHE_REUSE_REUSED = "reused"
"""A served local stream used at least one prompt token from the prefix cache."""

PREFIX_CACHE_REUSE_COLD = "cold"
"""A served local stream reused no prompt tokens (a full re-prefill)."""

PREFIX_CACHE_REUSE_OUTCOMES: tuple[str, ...] = (
    PREFIX_CACHE_REUSE_REUSED,
    PREFIX_CACHE_REUSE_COLD,
)
"""The closed ``outcome`` label vocabulary of ``llama_prefix_cache_reuse_total``."""

#: ``outcome`` values already published on the reuse counter, so a restart/test
#: lifecycle reset can retire them and the counter's label set is provably
#: cleaned up (AC3).
_prefix_reuse_labelvalues: set[str] = set()

#: ``reason`` values already published on the steal counter, for the same
#: restart-lifecycle cleanup.
_slot_steal_labelvalues: set[str] = set()


def classify_prefix_cache_reuse(
    cached_tokens: int | float | None, prompt_tokens: int | float | None
) -> str | None:
    """Return the reuse outcome for a measured local stream, or ``None``.

    ``outcome`` is ``"reused"`` when the served stream reported at least one
    ``prompt_tokens_details.cached_tokens``, else ``"cold"``. ``None`` means the
    stream carried no usable prompt measurement (missing/zero prompt tokens), so
    the caller must not count it — an unmeasured stream is not evidence of a
    cold prefix (that would bias the reuse ratio toward thrash).
    """
    try:
        prompt = int(prompt_tokens or 0)
    except (TypeError, ValueError):
        return None
    if prompt <= 0:
        return None
    try:
        cached = int(cached_tokens or 0)
    except (TypeError, ValueError):
        cached = 0
    return PREFIX_CACHE_REUSE_REUSED if cached > 0 else PREFIX_CACHE_REUSE_COLD


def record_prefix_cache_reuse(
    cached_tokens: int | float | None, prompt_tokens: int | float | None
) -> str | None:
    """Count one served local stream's prefix-cache reuse outcome.

    Args:
        cached_tokens: ``prompt_tokens_details.cached_tokens`` from the local
            response's measured ``usage`` block.
        prompt_tokens: The response's ``prompt_tokens``.

    Returns:
        The recorded outcome (``"reused"``/``"cold"``), or ``None`` when the
        stream was unmeasured (nothing counted). Best-effort no-op when
        prometheus_client is unavailable, matching the other recorders here.
    """
    outcome = classify_prefix_cache_reuse(cached_tokens, prompt_tokens)
    if outcome is None:
        return None
    _prefix_reuse_labelvalues.add(outcome)
    if not _enabled or llama_prefix_cache_reuse_total is None:
        return outcome
    try:
        llama_prefix_cache_reuse_total.labels(outcome=outcome).inc()
    except Exception:
        pass
    return outcome


def record_slot_steal(reason: str) -> None:
    """Count one slot steal/eviction under its eviction ``reason``.

    A steal is a resident KV prefix discarded when a slot changes hands. Every
    tenancy/lease reclaim funnels through ``router_helpers._record_local_eviction``
    (the same chokepoint that plans the KV snapshot save), and its ``reason`` is
    already the vocabulary the save/restore path receives, so the live counter
    and the ``local_eviction`` log records speak the same language.

    Best-effort no-op when prometheus_client is unavailable. An empty reason is
    recorded as ``"unknown"`` so a caller bug is visible rather than dropped.
    """
    label = str(reason or "unknown")
    _slot_steal_labelvalues.add(label)
    if not _enabled or llama_slot_steal_total is None:
        return
    try:
        llama_slot_steal_total.labels(reason=label).inc()
    except Exception:
        pass


SLOT_PERSISTENCE_OUTCOME_SUCCESS = "success"
"""The ``outcome`` label value for a completed save/restore HTTP call."""

SLOT_PERSISTENCE_OUTCOME_FAILURE = "failure"
"""The ``outcome`` label value for a failed save/restore HTTP call."""


def record_slot_persistence_attempt(action: str, outcome: str) -> None:
    """Count one slot save/restore HTTP attempt by ``action`` and ``outcome``.

    Recorded from the single live chokepoint that actually issues the call
    (``session._call_slot_endpoint``), so every save/restore attempt issued
    by the router or the eviction path is counted once — never only from
    tests. Best-effort no-op when prometheus_client is unavailable; a
    non-canonical ``action``/``outcome`` is recorded verbatim so a caller bug
    is visible rather than dropped.
    """
    if not _enabled or llama_slot_persistence_attempts_total is None:
        return
    try:
        llama_slot_persistence_attempts_total.labels(
            action=str(action), outcome=str(outcome)
        ).inc()
    except Exception:
        pass


def record_slot_persistence_failure(action: str, cause: str) -> None:
    """Count one slot save/restore failure by ``action`` and ``cause``.

    ``cause`` is exactly what the failure log line already carries: the
    exception class name for a raised exception (``ReadTimeout``,
    ``PoolTimeout``, ...) or ``http_<status>`` for a non-200 response. Keeping
    the counter's cause identical to the log's cause means the two evidence
    sources line up without a translation layer. Best-effort no-op when
    prometheus_client is unavailable.
    """
    if not _enabled or llama_slot_persistence_failures_total is None:
        return
    try:
        llama_slot_persistence_failures_total.labels(
            action=str(action), cause=str(cause)
        ).inc()
    except Exception:
        pass


def record_slot_persistence_cooldown_skip(slot_id: int) -> None:
    """Count one save/restore suppressed by the per-slot circuit breaker.

    Recorded from ``session._slot_in_failure_cooldown`` when it returns True,
    i.e. the single gate every save/restore decision passes through, so a
    slot stuck in cooldown is visible in /metrics (a rising per-slot counter)
    without raising the log level. Best-effort no-op when prometheus_client
    is unavailable.
    """
    if not _enabled or llama_slot_persistence_cooldown_skips_total is None:
        return
    try:
        llama_slot_persistence_cooldown_skips_total.labels(
            slot=str(int(slot_id))
        ).inc()
    except Exception:
        pass




def summarise_slot_occupancy(payload: list, *, sampled_at: float) -> dict:
    """Derive the slot-occupancy snapshot from one ``/slots`` payload.

    Args:
        payload: The parsed ``/slots`` list — one entry per slot, as returned by
            the coalesced fetch path (``observability._fetch_slots_payload``).
            **Must** be a list: a non-list body is a caller bug (usually a
            failure that was not classified as one), and turning it into
            "zero slots" is exactly the trap this metric exists to avoid.
        sampled_at: Unix timestamp of the successful sample, published verbatim
            as ``llama_slots_sample_timestamp_seconds``.

    Returns:
        ``{"total_slots": int, "busy_slots": int, "in_flight_tasks": int,
        "slots": [{"slot_id": int, "busy": bool}], "sampled_at": float}``.

    ``busy_slots`` counts ``is_processing`` entries. ``in_flight_tasks`` counts
    entries that are *both* processing and report an assigned task
    (``is_processing`` **and** ``id_task >= 0``); when the build publishes no
    ``id_task`` at all it falls back to the ``is_processing`` count, which is the
    only per-slot liveness signal such a build exposes.

    The conjunction is not pedantry — it was measured on this host (2026-10-31):
    the deployed llama.cpp build **does** publish ``id_task`` for the Qwen child,
    but an *idle* slot keeps the id of the last task it ran (observed slot 1 with
    ``is_processing: false, id_task: 20026`` next to a processing slot with
    ``id_task: 24207``). Counting ``id_task >= 0`` alone therefore reported two
    in-flight tasks while only one slot was working. The sentinel
    ``id_task: -1`` and any idle slot are excluded either way.

    Raises:
        TypeError: when *payload* is not a list.
    """
    if not isinstance(payload, list):
        raise TypeError(
            f"slot occupancy needs a /slots list payload, got {type(payload).__name__}"
        )

    slots: list[dict] = []
    busy_slots = 0
    in_flight = 0
    publishes_id_task = any(
        isinstance(entry, dict) and "id_task" in entry for entry in payload
    )
    for index, entry in enumerate(payload):
        if not isinstance(entry, dict):
            continue
        busy = bool(entry.get("is_processing", False))
        slots.append({"slot_id": entry.get("id", index), "busy": busy})
        if busy:
            busy_slots += 1
        if publishes_id_task:
            id_task = entry.get("id_task")
            if busy and isinstance(id_task, int) and id_task >= 0:
                in_flight += 1
        elif busy:
            in_flight += 1

    return {
        "total_slots": len(slots),
        "busy_slots": busy_slots,
        "in_flight_tasks": in_flight,
        "slots": slots,
        "sampled_at": float(sampled_at),
    }


def record_slot_occupancy(snapshot: dict | None) -> bool:
    """Publish one slot-occupancy snapshot onto the Prometheus gauges.

    Args:
        snapshot: A :func:`summarise_slot_occupancy` result, or ``None`` when
            the sample failed (``/slots`` error, timeout, unparseable body).

    Returns:
        ``True`` when the snapshot was published, ``False`` when nothing was
        written (``None`` snapshot, metrics disabled, or the client library is
        absent).

    **A failed sample writes no gauge at all.** That is the core requirement
    (LP-0MVT1O0VG00905EL): reporting ``llama_slots_busy 0`` for a query that
    never answered would look exactly like an idle GPU, so on failure every
    series keeps its previous value — including the heartbeat
    ``llama_slots_sample_timestamp_seconds``, whose age is what makes the gap
    queryable. The failure itself stays visible through
    ``llama_slots_query_failures_total{reason=...}``, which the sampler
    increments before it calls this function.

    Per-slot series for slots absent from the new snapshot are removed, so a
    restarted llama-server cannot leave ghost ``slot=`` label values behind.

    Best-effort and never raises: a metrics failure must not break the sampler.
    """
    if not _enabled or not isinstance(snapshot, dict):
        return False
    gauges = (
        llama_slots_total,
        llama_slots_busy,
        llama_slot_busy,
        llama_slots_in_flight_tasks,
        llama_slots_sample_timestamp_seconds,
    )
    if any(gauge is None for gauge in gauges):
        return False
    try:
        llama_slots_total.set(int(snapshot.get("total_slots") or 0))
        llama_slots_busy.set(int(snapshot.get("busy_slots") or 0))
        llama_slots_in_flight_tasks.set(int(snapshot.get("in_flight_tasks") or 0))
        llama_slots_sample_timestamp_seconds.set(
            float(snapshot.get("sampled_at") or 0.0)
        )

        current: set[str] = set()
        for slot in snapshot.get("slots") or []:
            if not isinstance(slot, dict):
                continue
            label = str(slot.get("slot_id"))
            current.add(label)
            llama_slot_busy.labels(slot=label).set(1.0 if slot.get("busy") else 0.0)

        for stale in _slot_busy_labelvalues - current:
            try:
                llama_slot_busy.remove(stale)
            except Exception:
                # Already gone (or never registered) — nothing to clean up.
                pass
        _slot_busy_labelvalues.clear()
        _slot_busy_labelvalues.update(current)
        return True
    except Exception:
        # Best-effort: never propagate metric errors into the sampler.
        return False


def reset_slot_occupancy_gauges() -> None:
    """Clear the slot-occupancy gauges and their per-slot label tracking.

    The published label set is process-global, so a test that publishes slots
    0..3 would otherwise look like a slot disappearance to the next case.
    Mirrors ``observability.reset_slots_poll_cache()``; nothing in production
    calls it — the proxy only ever publishes forward for its lifetime.

    LP-0MVWPK2VH008YWBD AC2/AC3: the prefix-reuse and slot-steal counters share
    the slot-metrics lifecycle, so their tracked label sets are cleared here too
    and every published series is removed. That makes "the label set is cleaned
    up on restart" directly assertable instead of an unverified claim.
    """
    global _slot_busy_labelvalues, _prefix_reuse_labelvalues, _slot_steal_labelvalues
    tracked = _slot_busy_labelvalues
    tracked_reuse = _prefix_reuse_labelvalues
    tracked_steal = _slot_steal_labelvalues
    _slot_busy_labelvalues = set()
    _prefix_reuse_labelvalues = set()
    _slot_steal_labelvalues = set()
    if not _enabled:
        return
    if llama_slot_busy is not None:
        for label in tracked:
            try:
                llama_slot_busy.remove(label)
            except Exception:
                pass
    if llama_prefix_cache_reuse_total is not None:
        for label in tracked_reuse:
            try:
                llama_prefix_cache_reuse_total.remove(label)
            except Exception:
                pass
    if llama_slot_steal_total is not None:
        for label in tracked_steal:
            try:
                llama_slot_steal_total.remove(label)
            except Exception:
                pass
    for gauge in (
        llama_slots_total,
        llama_slots_busy,
        llama_slots_in_flight_tasks,
        llama_slots_sample_timestamp_seconds,
        llama_slots_stale,
    ):
        if gauge is None:
            continue
        try:
            gauge.set(0.0)
        except Exception:
            pass


def record_remote_stream_terminated(reason: str):
    """Increment llama_remote_stream_terminated_total with the given reason.

    Args:
        reason: A short identifier for the watchdog termination, e.g.
            "stream_max_duration", "stream_activity_timeout".

    LP-0MSVP7ZML003XZTJ: a remote stream that never terminates (connected
    but idle) previously held proxy state indefinitely; this counter feeds
    a Prometheus alert so runaway streams surface.

    Best-effort no-op when prometheus_client is unavailable.
    """
    if not _enabled or llama_remote_stream_terminated_total is None:
        return
    try:
        llama_remote_stream_terminated_total.labels(reason=reason).inc()
    except Exception:
        pass


def record_quota_poll_failure(account: str, reason: str):
    """Increment ``quota_poll_failures_total`` for a failed ``/v1/usage`` poll.

    Args:
        account: The account key (the provider entry's ``api_key_env`` NAME —
            never the API key value).
        reason: A short, stable failure identifier, e.g. ``QuotaPollError``,
            ``HTTPStatusError``, ``ReadTimeout``.

    The previous gauges are deliberately left untouched: a failed poll is a
    fail-open event that keeps the last known-good quota values
    (LP-0MVF7KEG7007C8MF) and only increments the failure counter.

    Best-effort no-op when prometheus_client is unavailable.
    """
    if not _enabled or quota_poll_failures_total is None:
        return
    try:
        quota_poll_failures_total.labels(account=account, reason=reason).inc()
    except Exception:
        pass


def _quota_gauge_value(observation: dict, *path, default: float = 0.0) -> float:
    """Read a numeric field from a nested observation dict, never raising."""
    node = observation
    for key in path:
        if not isinstance(node, dict):
            return default
        node = node.get(key)
    try:
        return float(node)
    except (TypeError, ValueError):
        return default


def record_quota_state(observation: dict):
    """Publish one account's derived quota state on the Prometheus gauges.

    Args:
        observation: A single-account observation as returned by
            :func:`proxy.quota_state.snapshot_observation` (the same fields the
            ``/events`` payload and the home page render): ``account``,
            ``entry``, the three window dicts (``percent``), ``resetsAt`` /
            ``resets_at_timestamp_seconds``, ``seconds_to_reset``,
            ``effective_headroom``, ``surge_active``, ``exhausted`` and
            ``last_poll_timestamp_seconds``.

    Best-effort: a missing field defaults to ``0`` and any metric error is
    swallowed, so a metrics failure can never break the poller or routing.
    """
    if not _enabled or not isinstance(observation, dict):
        return
    gauges = (
        quota_rolling_percent,
        quota_weekly_percent,
        quota_monthly_percent,
        quota_effective_headroom,
        quota_seconds_to_reset,
        quota_resets_at_timestamp_seconds,
        quota_surge_active,
        quota_exhausted,
        quota_last_poll_timestamp_seconds,
    )
    if any(gauge is None for gauge in gauges):
        return
    account = str(observation.get('account') or 'unknown')
    entry = str(observation.get('entry') or account)
    labels = {'account': account, 'entry': entry}
    try:
        quota_rolling_percent.labels(**labels).set(
            _quota_gauge_value(observation, 'rolling', 'percent')
        )
        quota_weekly_percent.labels(**labels).set(
            _quota_gauge_value(observation, 'weekly', 'percent')
        )
        quota_monthly_percent.labels(**labels).set(
            _quota_gauge_value(observation, 'monthly', 'percent')
        )
        quota_effective_headroom.labels(**labels).set(
            _quota_gauge_value(observation, 'effective_headroom')
        )
        quota_seconds_to_reset.labels(**labels).set(
            _quota_gauge_value(observation, 'seconds_to_reset')
        )
        quota_resets_at_timestamp_seconds.labels(**labels).set(
            _quota_gauge_value(observation, 'resets_at_timestamp_seconds')
        )
        quota_surge_active.labels(**labels).set(
            1.0 if observation.get('surge_active') else 0.0
        )
        quota_exhausted.labels(**labels).set(
            1.0 if observation.get('exhausted') else 0.0
        )
        quota_last_poll_timestamp_seconds.labels(**labels).set(
            _quota_gauge_value(observation, 'last_poll_timestamp_seconds')
        )
    except Exception:
        # Best-effort: never propagate metric errors into the poller.
        return


def record_host_pressure(snapshot, sampled_at: float, *, oom_score_adj: int | None = None):
    """Publish one host memory-pressure sample (LP-0MVZ810NG008A3EW AC3).

    Args:
        snapshot: A ``proxy.host_pressure.MemorySnapshot``.
        sampled_at: Unix timestamp of the sample.
        oom_score_adj: The proxy's current ``oom_score_adj``, when known.

    Only series that could actually be measured are written, and the heartbeat
    advances only when at least one of them was — a host without ``amdgpu``
    sysfs must not look like a host with zero free memory. Best-effort: metric
    errors never propagate.
    """
    if not _enabled:
        return
    try:
        published = False
        available_ratio = getattr(snapshot, "available_fraction", None)
        if available_ratio is not None and llama_host_mem_available_ratio is not None:
            llama_host_mem_available_ratio.set(available_ratio)
            published = True
        gtt_ratio = getattr(snapshot, "gtt_host_fraction", None)
        if gtt_ratio is not None and llama_host_gtt_used_ratio_of_ram is not None:
            llama_host_gtt_used_ratio_of_ram.set(gtt_ratio)
            published = True
        if published and llama_host_memory_sample_timestamp_seconds is not None:
            llama_host_memory_sample_timestamp_seconds.set(float(sampled_at))
        if oom_score_adj is not None and llama_oom_score_adj is not None:
            llama_oom_score_adj.set(int(oom_score_adj))
    except Exception:
        # Best-effort: never propagate metric errors into a sampler loop.
        return


def generate_metrics_payload() -> tuple[bytes, str]:
    """Return the Prometheus exposition payload bytes and content-type.

    If prometheus_client is unavailable, return a short plaintext message and
    text/plain content type.
    """
    if not _enabled:
        body = b"Prometheus client library not installed; metrics disabled\n"
        return body, CONTENT_TYPE_LATEST
    try:
        payload = generate_latest()
        return payload, CONTENT_TYPE_LATEST
    except Exception:
        return b"failed to generate metrics\n", CONTENT_TYPE_LATEST
