# Proxy Usage Analysis — reference

Substantive reference material for the `proxy-usage-analysis` skill: log
inputs, report outputs, the report interpretation guide, and known
limitations. The skill itself is a thin, CLI-focused wrapper — see
[SKILL.md](SKILL.md) for invocation, options, and the daily cron.

> **Slot geometry.** The report's slot figures follow the live
> `server.session_slot_pool_size` (shipped value 2; there is no fixed 2-slot
> assumption anywhere in the analysis). What changes — and what does not —
> when that value goes to 1 is analysed in
> [`docs/dev/single-slot-impact.md`](../../../docs/dev/single-slot-impact.md)
> (LP-0MVTF26NP003KXKJ), which includes this report's own metric catalogue in
> its inventory (§3.5) and its metrics-gap list (§6).

## Inputs

- Log source (read-only): `/var/log/llama-proxy/proxy.log` plus rotated
  siblings. Two rotation mechanisms produce two naming patterns —
  in-process rotation (`proxy.log.YYYY-MM-DD_HH`, dot) and logrotate safety
  net (`proxy.log-YYYY-MM-DD_HH`, dash) — and either may be gzipped (`.gz`).
  The script discovers all of them and decompresses `.gz` transparently; the
  log directory should contain both types.
- llama-server log source (read-only): `/var/log/llama-proxy/llama-server.log`
  plus its rotations — numbered in-process rotations
  (`llama-server.N.log`) and logrotate daily archives
  (`llama-server.log-YYYY-MM-DD[.gz]`) — used for the Decode speed /
  Prompt eval speed sections (see [How it works](#how-it-works) step 9).
- Config (reference only, for slot schedule + thresholds):
  `proxy/config.yaml` in the llm project (auto-discovered by walking up from
  the current directory, or pass `--config`). The persisted operating-mode
  axis was removed (LP-0MVDT94F0003VHUA AC4), so the single unified
  `proxy/config.yaml` is read, and its `server.priority_window`
  (`enabled` / `start` / `end`, local time) is the fast/cheap schedule when a
  window's logs carry no mode-schedule evidence, so the standard/low session
  bucketing and recommendations match the config the running proxy actually
  uses (LP-0MVKSXXIR006OBI2).

## Outputs

Written to `--output-dir` (default `~/proxy-usage-reports`). On every
non-`--quiet` run the CLI summary prints the **complete absolute path** to
each artifact, **starting with the report** (plus the absolute archive path
when previous outputs were moved aside):

```text
Outputs written to:
  /home/user/proxy-usage-reports/report.md
  /home/user/proxy-usage-reports/standard_sessions.csv
  /home/user/proxy-usage-reports/low_priority_sessions.csv
  /home/user/proxy-usage-reports/errors.csv
  /home/user/proxy-usage-reports/errors.json
```

- `report.md` — the aggregate report (primary deliverable, listed first). It
  opens with the **Performance metrics summary** scorecard and its
  **Performance metric details** block (see [Performance metrics
  scorecard](#performance-metrics-scorecard-lp-0mw0fu5z6006a4p3)). Its header
  carries one `- Discord delivery:` bullet recording how the report was
  delivered (see [Discord delivery](#discord-delivery-lp-0mw2bd6g8001e960-lp-0mxbw7hz1003wxd6)).
- `performance_metrics_state.yaml` — the live performance-metric history: the
  measurements behind each scorecard target, rewritten once per run (see
  [Live state](#live-state-output-dirperformance_metrics_stateyaml)). It is
  not one of the archived artifacts, so the archive step never moves it.
- `standard_sessions.csv` — one row per **standard** session (sessions
  whose start fell outside the cheap priority window). One row per session,
  covering ALL sessions in the
  window (local-only and fallback).
- `low_priority_sessions.csv` — one row per **low** session (sessions whose
  start fell inside the cheap priority window; produced only when the window
  contains low-priority periods,
  hours).
- `errors.csv` — one row per **error event** in the window (stream finish
  errors, stream errors, `slot_save` failures, `backend_retry` timeouts,
  upstream HTTP errors), with error type, root cause, timestamp,
  provider/model, session, config entry, error detail, HTTP status, retry
  attempt/signal, source log file, and the raw evidence line.
- `errors.json` — aggregated error counts by type plus a **provider/model
  breakdown** (nested `{error_type: {provider: {model: count}}}`; providers or
  models not derivable from the log line are keyed `(unknown)`) plus a
  **root-cause breakdown** for stream errors (`by_root_cause`, nested
  `{error_type: {root_cause: count}}`; see the root-cause taxonomy below)
  plus **upstream HTTP error breakdown by status** (`{status: count}` and
  `{status: {provider: count}}`) plus the window bounds.
- `--json` summary field `compaction` — machine-readable compaction summary
  (same as in the report): `"compaction": {"events": N, "compact_events":
  N, "backstop_events": N, "churn_events": N, "sessions_with_compaction":
  N, "by_action": {action: count}, "by_reason": {...}, "bucket_counts":
  {mode: count}, "bucket_dry_live": {mode: {label: count}}, "dry_run":
  {dry_run/live}, "avg_pre_tokens": i, "avg_post_tokens": i,
  "avg_tokens_saved": n, "stayed_local": N, "fell_back": N,
  "would_have_avoided": N, "would_still_fallback": N, "avoided": N,
  "backstop_sessions": N} — so `python3 scripts/analyze_proxy_usage.py … --json | jq .compaction` is usable without parsing Markdown.
- `--json` summary field `hold_cycle_routing_skip_events` — number of
  hold-cycle routing-skip re-emissions (`chain_hold_cycle>0`) in the
  window, excluded from every demand/local-skip counter
  (LP-0MUIEO6IP0030CT3): `jq .hold_cycle_routing_skip_events`.
- `--json` summary field `local_turn_coverage` — the deterministic local-turn
  coverage behind the report's `## Local model usage by session` section
  (LP-0MVM93DE6009JGBU): `{"sessions_in_window": N,
  "sessions_with_local": M, "percentiles": [{"label": "P10",
  "local_turns": f, "remote_turns": f, "local_turn_pct": f,
  "context_at_fallback": i|null}, …], "total": {"local_turns": N,
  "remote_turns": N, "local_turn_pct": f, "context_at_fallback": i|null,
  "answered_turns": N, "unanswered_turns": N, "context_samples": N},
  "reasons": [{"reason": r, "sessions": N,
  "pct_of_sessions_with_local": f}, …], "sessions": [{…per-session row
  with `reason`, `context_at_fallback` and `context_at_fallback_source`…}],
  "notes": {"sessions_with_fallback": N,
  "declined_before_local_turn": N, "context_fallback_sessions": N,
  "context_fallback_before_local_turn": N, "provider_budget_exhausted_sessions": N}}`.
  A `% local turns` of 100 means the session never used remote; a null
  `context_at_fallback` means the logs carried no token evidence (the report
  renders `n/a`, never an estimate).
- `--json` summary field `context_at_fallback_by_percentile` — the banded
  context-at-fallback view behind the report's
  `## Context size at fallback by percentile band` section
  (LP-0MVZ6EAZR001DX5E): `{"sessions_in_window": N,
  "sessions_with_local": M, "sessions_included": N,
  "sessions_excluded_no_context": N, "sessions_without_final_turn_tokens": N,
  "bands": [{"label": "P0–P10", "lower_decile": 0, "upper_decile": 10,
  "lower_bound": i|null, "upper_bound": i|null, "sessions": N,
  "avg_context_at_fallback": i|null, "avg_final_turn_new_tokens": i|null,
  "final_turn_new_tokens_samples": N, "final_turn_new_tokens_missing": N,
  "reasons": [{"reason": r, "sessions": N,
  "pct_of_band_sessions": f}, …at most two…],
  "other": {"sessions": N, "pct_of_band_sessions": f}}, …ten bands…]}`.
  A null average is an empty band (never a fabricated 0); an empty window keeps
  the key with `"bands": []` and zero cohort counts.
- `--json` summary field `engine_cross_check` — the engine cross-check
  (LP-0MVNWULLI006ZYXX): proxy-inferred phase slot-time vs llama-server's own
  summed per-task eval durations. `{"unit": "slot-seconds",
  "engine_metric": "sum of per-task eval durations (slot-seconds, not
  wall-clock)", "metric_caveat": str, "interpretation": str,
  "window_approximation": str, "threshold_pct": f,
  "threshold_enabled": bool, "status": "ok"|"partial"|"unavailable",
  "prefill": {"phase", "proxy_slot_seconds", "proxy_samples",
  "proxy_streams", "engine_seconds", "engine_samples", "delta_seconds",
  "delta_pct", "available", "reason", "divergent"}, "decode": {…same…},
  "available_phases": [phase], "divergent_phases": [phase],
  "engine_unavailable_reasons": [str]}`. `delta` is proxy − engine and
  `delta_pct` is of the engine figure; an unavailable phase carries `null`
  deltas plus a named `reason` — never `0`/`100`. Additive: every pre-existing
  key is unchanged.
- `--json` summary field `provider_context_skips` — provider context-ceiling
  skips (LP-0MVMBM1Y3001TPRT): `{"total": N, "share_of_skips": f,
  "standard": N, "low": N, "by_provider": {provider: count},
  "by_limit": {limit: count}}`. `share_of_skips` uses **all** skip events
  (`routing_skip_local` + provider-context) as its denominator; an event whose
  line carried no `limit` is keyed `(unknown)` rather than dropped.
- **Prefill-regression keys** (LP-0MVOAQDB4002D56G, certifying the cold-prefill
  admission budget of LP-0MVN3KMGI009BZ0D). Five additive keys, so the 24 h
  AC4 certification no longer needs a hand-written log scan; the report renders
  them in a **Prefill admission regression** section whenever any is non-zero.
  - `prefill_deadline_events` — `prefill_deadline_exceeded` WARNING lines
    (an admitted local prefill cancelled at the deadline).
  - `prefill_deadline_events_by_class` — `{"user": N, "audit": M}`. A
    session id beginning `audit-` is agent **audit** traffic (gate sweeps,
    herdr child sessions); every other session — including an unattributed
    one — is **user** traffic. Audit runs are real inference but are not the
    workload the budget is priced for, so the deadline-rate criterion is gated
    on `user`.
  - `prefill_budget_refusals` — `local_admission_guard` events with
    `decision=reject reason=prefill_budget_exceeded` (over-budget prompts
    refused before any dispatch; other reject reasons are not counted here and
    remain visible in `local_admission_reject`).
  - `wasted_prefill_tokens` — sum of `new_tokens` over
    `local_eviction_after_acceptance` events whose `reason` is
    `prefill_deadline`: tokens the GPU computed for a dispatch then abandoned
    before its first byte. Other eviction reasons are excluded. The summed
    `new_tokens` are the **admission-time** values the routing decision priced
    and the dispatch record stored verbatim (LP-0MVODJ3P6000AIUM AC5): the
    budget's own numbers, never a recompute at eviction time. Records without
    an admission snapshot contribute 0 (explicit `unknown` marker), so the
    figure cannot over-account a re-priced prompt. In particular
    `measured_cache_deficit` (below) is **excluded**: that dispatch was
    released early, so its tokens are not a deadline cancellation and would
    over-state this figure.

- **Measured-cache evictions (Option D, LP-0MVR7IN0O000DPXN / guardian
  LP-0MVR7K74S001PBNI).** A dispatch whose *measured* `prompt_progress`
  (`total`/`cache`) shows a re-prefill far above the admission-priced
  `new_tokens` is released **before** the 120 s deadline and logged
  `local_eviction_after_acceptance ... reason=measured_cache_deficit` with the
  measured/priced token fields. It is attributable as its own reason, distinct
  from `prefill_deadline`:
  - parsed verbatim (never folded into the tenancy `local_eviction` kind nor
    into the deadline class);
  - counted in `local_evictions_after_acceptance_by_reason` under the
    `measured_cache_deficit` key, so a post-deploy window can compare it with
    the residual `prefill_deadline` count;
  - listed as its own row in the report's **Post-acceptance evictions**
    breakdown; the event's admission-priced `new_tokens` stays readable on the
    event (and in the raw log line) for the wasted-token comparison, while
    `wasted_prefill_tokens` continues to mean deadline cancellations only.
  - Chain-end outcomes (LP-0MW0KZR7A003UFQK): two **distinct** event kinds and
    two report rows. `chain_hold` is `Chain exhausted for model=<p>; holding
    <N>s before restarting cycle ...` (the bounded hold: real latency).
    `chain_planned_unavailable` is `... reason=deterministic_residual_chain
    hold=skipped retry_after=<s> ...` (the fail-fast refusal of a chain that
    provably cannot serve: **no** hold latency). The parser keeps them apart
    (`LogEvent.hold` is `taken` vs `skipped`), `aggregation` keeps two event
    lists (`chain_hold_events`, `chain_planned_unavailable_events`) and the
    report's **Chain-end outcomes** section states explicitly that a
    fail-fast refusal is never counted as hold latency. Before this split the
    fail-fast shape was invisible: it consumed the whole
    `chain_hold_seconds x chain_hold_max_cycles` budget and only the hold line
    remained (measured 2026-11-03 08:41 — three 300 s holds on a chain where
    every provider was deterministically skipped hours-to-days away).
  - `provider_exhausted_errors` — `All providers exhausted` lines
    (client-visible chain failures); `upstream_status_503_errors` —
    `upstream_http_error` events with `status == 503` (provider-side 5xx).
    The two are separate on purpose: a provider can return 503 while another
    still serves the request.
- **Contention-prediction keys (LP-0MVGR2OXT0096OGK).** Three additive keys
  measure whether the payload's `lease_state` / `prefill_eta_seconds` signals
  predict real local contention; the report renders the same figures in a
  **Local contention prediction vs reality** section (M1/M2/M3).
  - `denial_attribution` — M1: each `local_dispatch_denied` (which carries no
    `lease_state`) is joined to its decision-block `local_admission_guard`
    `reject` record (nearest within `join_window_seconds`, ±60 s, inclusive) and
    the pool state at denial time is derived from the guard's measured
    `busy_slots` / `in_flight_prefills` fields: **`idle_leased`** (no slot
    decoding, no prefill in flight — the idle-lease false-busy case),
    **`prefill_bound`** (≥1 prefill running; serialised prefills make it the
    gating resource), **`saturated`** (slots decoding, no prefill), or
    **`unknown`** (legacy guard line without the fields). Entries: `denials`,
    `attributed`, `unattributed` (no guard in the 60 s block — never guessed),
    `by_verdict`, `by_guard_reason`, `idle_leased_share_pct`, `per_hour`
    (per absolute hour: `denials`, the four verdict columns,
    `unattributed`, `busy_seconds`, `busy_pct`), `capacity_hint` (the payload's
    own claim over `status_request` polls), and `verdict`
    (`matches_reality` / `does_not_match_reality` / `inconclusive`: the signal
    does not match when ≥50% of attributed denials fired with the pool measured
    idle).
  - `prefill_eta_error` — M3: two comparisons, because a cache-cold bound and
    a per-request estimate answer different questions
    (LP-0MVSD5RJW008F1IB). The pre-existing keys keep their names and shapes
    for trend continuity; `comparison` (`bound_vs_served_remainder`) states
    which comparison `verdict` describes.
    - **bound vs served remainder** — predicted `prefill_eta_seconds` (from
      `status_request` polls) vs observed llama-server `prompt eval time`
      durations, quantile-matched: `predicted` / `observed` (`samples`, `p50`,
      `p90`), `error_p50` / `error_p90` (predicted − observed, seconds),
      `relative_error_p50_pct` / `relative_error_p90_pct`, `tolerance_pct`
      (25, reported for continuity but **not** applied to this comparison),
      `bound` (`verdict`, `holds`, `predicted_p50`, `observed_p90`,
      `observed_samples`, `min_samples` 30, `margin_seconds`) and `verdict` =
      `bound_holds` when the served p90 ≤ the published p50, `bound_violated`
      otherwise, `inconclusive` below 30 observed dispatches. The old
      two-sided `over_predicts` / `under_predicts` wording is **gone** for this
      comparison: a cross-population comparison cannot score calibration.
    - **matched per-dispatch accuracy** — `matched`: predicted = the ETA the
      admission guard priced for that dispatch (`eta_prefill_s`), observed =
      the same dispatch's `dispatch_to_first_byte_ms`, joined on `session=`.
      Entries: `pairs`, `dispatches`, `unmatched_dispatches`,
      `admitted_pairs` / `observe_pairs` (mutually exclusive: an ordinary
      admitted dispatch, or an observe-policy would-be refusal — note the
      log's `enforced` token means "the refusal was applied", so `policy=`
      decides the split), `enforced_refusals` (guard records dropped because
      the refusal really fired: that request never dispatched, so it cannot be
      the owner of a first byte), `predicted_p50` / `predicted_p90`,
      `observed_p50` / `observed_p90`, `relative_error_p50_pct` /
      `relative_error_p90_pct` (percentiles of the per-pair relative error),
      `tolerance_pct` (25) and `verdict` (`matches_reality` within tolerance,
      `over_predicts` / `under_predicts`, `inconclusive` with no pairs). Only
      matched pairs are scored; a dispatch whose guard logged no priced ETA
      (inert/uncalibrated, or an inactive observe-mode decision) is counted as
      unmatched and never folded in.
    - **measured-basis coverage** — `basis_split`
      (LP-0MWRQ6LSV009DVP4 AC3): the measured-vs-predicted split of
      ETA-priced admissions, sourced from each `local_admission_guard` line's
      additive `eta_pricing_basis=` field. Entries: `measured`, `predicted`,
      `credited` (admitted guard records whose ratio came from a cross-session
      warm-prefix measurement: `cache_ratio_source=measured_prefix`, a bucket
      distinct from `measured` per-session residency and from `predicted`; a
      line without the additive field never lands here),
      `unknown` (lines that predate the field — never relabelled `predicted`),
      `total`, `measured_share_pct` = `measured / (measured + predicted)`
      (`null` when neither basis was observed, so an empty window renders
      `n/a`, not `0`) and `credited_share_pct` = `credited /
      (measured + predicted + credited)` (`null` when none classified). Only
      **admitted** guard records with a positive `eta_prefill_s` are counted
      (enforced refusals never dispatched). The pre-change 2026-11-21 baseline
      was `2.3 %` measured (103 of 4 457 residency decisions, ladder-gated).
    - **absolute error p50/p90** — `accuracy`: `samples` (matched pairs),
      `p50_pct` (the same figure as `prefill_eta_accuracy`) and `p90_pct`
      (LP-0MWRQ6LSV009DVP4 AC4), both the **absolute** relative error
      `|predicted − observed| / observed × 100`. The 2026-11-21 pre-change
      baseline p50 was `863.4 %` (predicted p50 34.95 s vs observed p50
      3.44 s).
  - `prefill_eta_accuracy` — the guard's priced prefill ETA vs the dispatch's
    observed first byte over matched pairs, **median absolute relative error**
    (see `performance_metric_inputs`). Its `local_admission_guard` line now
    carries `eta_pricing_basis=measured|predicted` and `eta_pricing_ratio=`, so
    the report can state the basis the ETA was priced on and the basis split
    above can be derived. Both fields are absent on pre-change lines.
  - `status_capacity_hint` — the same `capacity_hint` distribution as a
    top-level key (`{idle: n, prefill_bound: n, saturated: n}`), so
    `jq .status_capacity_hint` answers "what did the payload claim while the
    denials happened?" without parsing Markdown.
- **Local capacity signals key (LP-0MVU8O4EL005IYP9).** One additive key
  mirrors the **Local capacity signals** section, so automation reads exactly
  what the Markdown shows. The pre-existing count-only keys are **unchanged**
  by it: `status_capacity_hint` (the payload's own claim over the denial
  window) and `denial_attribution.capacity_hint` keep their current meaning,
  and the new block below is an addition beside them, not a replacement.
  - `capacity_signals.slots_stale` — `{status_polls, count, denominator, rate,
    target, passed}`: the status-poll count, the polls with
    `slots_stale=true`, the denominator (polls that carry the `slots_stale`
    field — schema-1 polls are excluded, never counted as fresh), the rate,
    the configured target (`--stale-rate-target`, default `0.05`) and the
    strict `rate < target` verdict. `passed` is `null` when the window has no
    status polls: the Markdown section is omitted then, so a consumer must not
    read a silent `true` as an all-clear. The derivation and the target check
    are shared with `scripts/capacity_signal_verification.py`
    (`scripts/lib/capacity_signals.py`), and status polls use the reference
    tool's half-open `[window_start, window_end)` window while every other
    section keeps its historical closed interval.
  - `capacity_signals.capacity_hint` (LP-0MVU8O9OC005YQU1) — `{status_polls,
    counts, shares}`: the `capacity_hint` histogram over status polls and each
    token's share of them. Every token keeps its own row — a new claim name, a
    case variant or `unknown` for an unreadable value is never dropped or
    re-bucketed — so a vocabulary change is visible in the JSON the night it
    lands.
  - `capacity_signals.saturated_without_live_work` (LP-0MVU8O9OC005YQU1) —
    `{saturated, count, rate_of_polls, rate_of_saturated}`: the
    `capacity_hint=saturated` polls that report no live local work
    (`local_in_flight_requests > 0` authoritative at schema 3, else the
    `local_active_query` / `active_query` fallback), with its share of all
    polls and of `saturated` polls. The rule and the tallies are the shared
    `scripts/lib/capacity_signals.py` implementation, so this key and
    `scripts/capacity_signal_verification.py` publish identical figures.
  - `capacity_signals.targets` / `capacity_signals.all_targets_met` — one
    entry per capacity target (`name`, `target`, `observed`, `passed`), the
    list the section's one-line verdict names, and the aggregate outcome
    (`null` when the window has no status polls, matching
    `slots_stale.passed`).
  - `capacity_signals.coverage` (LP-0MVU8O9OC005YQU1) — `{covered,
    window_start_gap_seconds, window_end_gap_seconds, max_gap_seconds}`: the
    span of the observed polls against the report window. When the retained
    logs do not reach both edges (1 h tolerance) the section labels the
    figures a **partial** measurement instead of letting a truncated
    retention window read as a complete night.
- **Contended-pricing split keys (LP-0MVS9YKHL007UBBZ, parent
  LP-0MVS8T6F4006DGG3).** Two additive keys split the same
  `local_admission_reject` / `local_admission_admit` verdicts, so a regression
  to the optimistic rate is visible in the standard report instead of
  requiring ad-hoc log archaeology. Both are **omitted-when-empty** maps (a
  bucket/band with no verdict is absent, never zero-filled):
  - `local_admission_by_rate_bucket` — `{rate_bucket: {"admit": n, "reject":
    n}}` over the `rate_bucket=` the prefill ETA was calibrated from:
    `contended` (priced against the contended window), `solitary` (the history
    this parser always saw), `solitary_fallback` (the contended window was
    uncalibrated, so the solitary window was used — the deliberately
    residual-optimistic case) and `unknown` (a pre-change line with no
    `rate_bucket` field at all). A high `solitary_fallback` share is the
    signal that the contended window still needs samples.
  - `local_admission_by_token_band` — `{band: {"admit": n, "reject": n,
    "converted": n, "unconverted": n, "conversion_share": f|null}}` over the
    **admission-conversion harness's** bands
    (`scripts/prefill_admission_conversion.py`: `<8k`, `8k-20k`, `20k-32k`,
    `32k-64k`, `>=64k`, plus `unknown` for a line with no priced
    `new_tokens`), so the report's conversion numbers are directly comparable
    with the harness's baseline/post-change measurement. `converted` /
    `unconverted` are **session-level**: a session with `decision=admit` is
    converted when a **local** first byte (`dispatch_first_byte_ms`) follows
    it; a remote first byte never converts a local admission, and a band with
    no admitted session reports `conversion_share: null` rather than `0.0`.
  The parsed `local_admission_guard` fields behind these keys —
  `rate_bucket`, `contended_samples`, `eta_occupancy_s` and the priced
  `new_tokens` — are likewise additive: a pre-change line leaves every one of
  them `None` and parses exactly as before.
- `report.md` — the aggregate report: a single **Session summary** table
  (sessions, requests, local/remote split, classifications, fallback events,
  dispatch denials, context sizes — each with **Total / Fast / Cheap**
  columns), a **Total tokens** section (Input / Output / Total counts and
  % share, with fast/cheap and by-model breakdowns; see [Total
  tokens](#interpreting-the-report) below), fallback-reason and routing-skip breakdowns, a **Provider context
  skips** section (`routing_skip_provider_context` events rendered only when
  the window has them: count, % of all skip events, Standard/Low split,
  provider/type breakdown and the `limit` ceiling each provider hit, plus the
  median/p90/max estimated prompt that was blocked), per-model
  breakdown, **Error analysis** (when the window has error events) with a
  taxonomy table that includes a **Status** column (upstream HTTP errors are
  split into one row per status code), a **Provider/model breakdown** table
  (error type × provider × model × count), and an
  **Upstream HTTP error breakdown by status** table (status × count ×
  provider breakdown),
  **Mode timeline & restarts** (when the window contains mode transitions
  or restart markers): one row per mode-switch / restart event with the
  attribution (source / actor / reason) when present in the logs, plus the
  applied/requested operating mode (mode-switch rows show the applied mode;
  restart rows show the restart kind and, when logged, the requested mode).
  Events without markers fall back to `unknown` display values so historical
  logs degrade gracefully; source values render as the canonical
  `scheduler` / `worker` / `api` / `manual` labels (LP-0MVC144KS001PDR4).
  **Summary by hour** (rendered after the scorecard and its detail block,
  before the Session summary and always — regardless of local traffic): one
  row per
  **absolute wall-clock hour** of the report window (partial first/last hours
  truncated to the window edges, idle hours included) with a **GPU computing
  (attributable)** column — the per-hour `gpu:computing_workload:bool` share
  (power ≥ 90 W **and** ≥ 1 busy local slot), produced only by
  `scripts/gpu_utilisation.py` and identical to the scorecard's `gpu_busy`
  measure, so the two tables can never disagree; an hour with no observed
  instants reads `unknown`, never a fabricated `0 %` (LP-0MWG7KQVZ008DBZM) —
  plus seven per-hour **activity** columns
  counted by each event's own timestamp within the bucket: `Requests started`
  (all `Stream started` events), `Local attempts` (`Stream started` with
  `provider=local`), `Local served` (`Stream finished` with
  `provider=local`), `Fallbacks` (`Fallback triggered` events), and
  `Local-skip` (`routing_skip_local` events); a **Totals** row gives the
  window-level attributable share plus the sum of each activity column over
  the window. A window-edge bucket shorter than a minute renders **no row**
  — its `HH:MM-HH:MM` label would collapse (e.g. `05:00-05:00` for the
  one-second tail of the daily `05:00:01 → 05:00:01` window) and read as a
  meaningless `0 %` hour — but its activity is still counted in the **Totals**
  row and the window-level state (LP-0MX1QGIMP008RTS6).
  **Chain-hold de-duplication (LP-0MUIEO6IP0030CT3):** the `Local-skip`
  columns count only genuine demand — a held request re-emitted across
  chain-hold cycles (`chain_hold_cycle>0`, LP-0MU5AIAAY003KVM0) is counted
  once (its cycle-0 occurrence), and the re-emissions are surfaced separately
  in a **Hold-cycle re-emissions** section (per-session breakdown) plus a
  header line (`hold-cycle re-emissions (excluded from demand)`). The
  `routing_skip_local reasons` table and its `% of skips` percentages use the
  same de-duplicated counts, and the `--json` summary exposes the re-emission
  volume as `hold_cycle_routing_skip_events`. Historically, local-skip
  totals for windows containing held requests were inflated (one held
  request counted N+1 times); the intended count drop is therefore an
  accuracy fix, not lost data.
  Absolute-hour buckets keep the two edge partials of a rolling window
  distinct, so no duration is double-counted and no row exceeds 100%
  (the previous hour-of-day keying could collide them and emit impossible
  >100% rows, LP-0MTYAZFGN003BYQS); the `--json` summary exposes the same
  per-hour activity as `hourly_activity`, plus `hourly_busy` and
  `hourly_session_classification`, all keyed by absolute hour, and the
  per-hour attributable share as `gpu_busy.hourly`. Each
  `hourly_activity` entry (LP-0MVKUKG3F0035I85) carries `state` (the
  `+`-joined availability label), `states` (the ordered tuple), and the raw
  evidence counters `local_dispatch_attempts`, `local_denials`,
  `lease_active_fallbacks` alongside `local_served`, so a machine consumer
  can audit the availability verdict instead of trusting it, **Local model
  utilization** (busy time %, idle time, streams served, avg
  stream duration, total compute, avg/peak concurrency,
  fast/cheap split, plus the attributable **GPU computing — attributable**
  row when GPU telemetry is reachable — see
  [GPU computing from power](#gpu-computing-from-power-prometheus) — when the
  window has local traffic) followed by
  **Local contention prediction vs reality** (LP-0MVGR2OXT0096OGK, when the
  window has a denial or status poll): M1 per-hour denial attribution by
  derived pool state plus the guard-reason and `capacity_hint` splits; M2 the
  window's denials-per-hour and busy fraction compared with the pre-change
  baseline (2,641 denials / 24 h at 29.3% busy); M3 the quantile-matched
  *bound vs served remainder* comparison at p50/p90 with the one-sided
  `bound_holds` / `bound_violated` verdict, and M3b the *matched per-dispatch*
  accuracy (guard ETA → that dispatch's first byte); and one explicit
  matches/does-not-match-reality verdict for the denial signal and one for the
  cache-cold bound), then
  **Local capacity signals** (LP-0MVU8O4EL005IYP9, omitted when the window has
  no status polls): the `slots_stale` stale-poll rate for the window — status
  polls, polls with `slots_stale=true`, the schema-aware denominator, the rate,
  the configurable target (`--stale-rate-target`, default < 5 %) and an
  explicit met/unmet outcome, with the excluded schema-1 poll count stated —
  plus (LP-0MVU8O9OC005YQU1) the `capacity_hint` distribution with counts and
  shares (an unexpected token keeps its own row), the
  `saturated`-without-live-work count with its share of polls and of
  `saturated` polls, a one-line verdict naming each missed target, and the
  retained-log coverage caveat that labels a truncated window **partial** —
  derived by the same implementation as
  `scripts/capacity_signal_verification.py` and exposed as
  `--json`'s `capacity_signals` block (`slots_stale`, `capacity_hint`,
  `saturated_without_live_work`, `targets`, `coverage`,
  `all_targets_met`), then
  **Admission verdicts by rate bucket and prompt band** (LP-0MVS9YKHL007UBBZ,
  when the window has any `local_admission_guard` decision): the admit/reject
  verdicts split by the pricing `rate_bucket` (`contended` / `solitary` /
  `solitary_fallback` / `unknown`) and by the conversion harness's new-token
  bands, with per-band admission → local first-byte conversion counts
  (buckets/bands with no verdict are omitted), then
  **Prefill vs decode** (phase slot-time split: prefill dispatch → first byte
  vs decode first byte → finish, each as slot-seconds and % of combined phase
  slot time summing to 100%, with p10/p50/p90/max per phase and unknown-stream
  counts; the `--json` summary exposes it as `local_busy.prefill_vs_decode`),
  **Engine cross-check** (LP-0MVNWULLI006ZYXX: the proxy-inferred prefill /
  decode slot-seconds compared against llama-server's own summed per-task eval
  durations — `prompt eval time` and `eval time` — with the absolute delta and
  the delta as a percentage of the engine figure, the explicit slot-seconds
  (not wall-clock, not comparable with `busy_seconds`) caveat, the window
  boundedness caveat, and an `Unavailable — <phase>: <reason>` note when the
  engine or proxy samples are missing; a phase above
  `local_engine_cross_check_threshold_pct` raises a warning recommendation and
  the `--json` summary exposes it as the additive top-level
  `engine_cross_check` key),
  **Time to first
  token** (p10 / median / p90 of dispatch → first-token latency, split into
  **Total / Fast / Cheap** rows using the same three-tier fast/cheap bucketing
  (mode timeline → `server.priority_window` → slot schedule) as
  the other breakdowns, from local `dispatch_first_byte_ms=` and remote
  `ttft_seconds=` log lines; the `--json` summary exposes the same split under
  `ttft` with `total` / `fast` / `cheap` sub-objects), **Decode speed** and
  **Prompt eval speed** sections (median / p90 / p10 tok/s from llama-server
  eval-timing lines, split Total / Fast / Cheap), and highlighted
  recommendations. Percentages in the Total/Fast/Cheap columns are
  **category-relative**: the Total cell is the share of the overall metric,
  the Fast cell the share of the fast-only total for that metric, and the
  Cheap cell the share of the cheap-only total (e.g. a Fallback-reasons Fast
  cell `3173 (60.3%)` means 60.3% of *fast* fallbacks; a Cheap cell
  `353 (32.8%)` means 32.8% of *cheap* fallbacks), so fast and cheap are
  directly comparable within each column. Rows that predate the category
  split (Session summary Sessions/Requests/Dispatch denied, the `% of
  fallbacks` / `% of skips` columns, and recommendation evidence's
  within-group fast/cheap split) intentionally stay share-of-total or
  share-of-group. Each recommendation's evidence cites the total plus the
  fast/cheap split.

CSV columns: session id, start/end time, duration, number of messages,
start/avg/max context size, avg/max response size, initial model assignment
(provider + model), time of move to a remote model (empty if never fell
back), fallback reason (empty if never fell back), bucket, slots, ctx size
(per-period context of the profile active for that session), local/remote
request counts, local turns answered/unanswered, per-session `% local turns`,
context size at fallback with its provenance
(`routing_skip` / `remote_stream` / `session_context`, empty when no token
evidence exists), dispatch denials, decode tok/s (derived from local
completion tokens ÷ local active span; empty when not derivable).

### Local-turn coverage (`## Local model usage by session`)

Since LP-0MVM93DE6009JGBU the report carries a per-session local-usage
section — which sessions actually used the local model, how many turns it
answered, what share of each session's turns were local, and why each session
moved to remote. It is rendered from data the pipeline already collects (no
new log source):

```text
## Local model usage by session

| Percentile | # turns local | # turns remote | % local turns | Context size at fallback |
| P10 | … |
| P50 | … |
| P90 | … |
| Total | … |

### Fallback reason distribution
| Reason | Sessions | % of sessions-with-local |

### Per-session coverage
| Session ID | # turns local | # turns remote | % local turns |
  Reason for remote fallback | Context size at fallback |
```

Operational definitions:

- **Covered session** — at least one local `Stream started` inside the
  window. A local turn counts as *answered* when a local, non-error
  `Stream finished` pairs with it (FIFO, the busy/TTFT pairing convention); a
  routed-but-unanswered turn (error, abort, log gap) is counted and flagged
  in the local column — never dropped.
- **`% local turns`** = `local / (local + remote) × 100` per session, so a
  session that never used remote reads 100 %. The summary rows are
  P10/P50/P90 (linear interpolation) over the covered sessions; the total row
  sums the turn columns, recomputes the share from those sums and shows the
  mean context-at-fallback of the sessions with token data.
- **Fallback reason** — the session's own attributed reason
  (`fallback_reason`), else its attribution state: `no_remote_fallback` (never
  used remote) or `unattributed` (no own evidence). A reason is never
  inherited from a neighbouring session (LP-0MVMBMSWR0036RES).
- **Context size at fallback** — the session's `routing_skip_local
  estimated_tokens` at/before its recorded fallback, else the first remote
  `Stream finished` prompt tokens, else its own `start_context_size` /
  `max_context_size`. Sessions with no token evidence render `n/a` plus a
  named limitation; the report never fabricates an estimate.

Sorting: the summary percentile rows ascend (P10 → P90); the per-session table
is sorted by `# turns local` **descending** (more local turns is the goal),
then by session id. When no session used local, the section renders the named
line `No session in the window used the local model.` instead of empty tables.
The same derivation is exposed as the `local_turn_coverage` `--json` key, so
Markdown and machine-readable views cannot disagree.

### Context size at fallback by percentile band

Since LP-0MVZ6EAZR001DX5E the report bands the same cohort so one read answers
*does the dominant reason for falling back change as context grows, and does
the uncached work per turn grow with it?*. The section sits **immediately
after** `## Local model usage by session` and **before** `## Fallback reasons`:

```text
## Context size at fallback by percentile band

| Band | Sessions | Avg total context size | Avg final-turn new tokens |
| P0–P10 (1,024–3,347) | … |

### Top two fallback reasons per band
| Band | Sessions | Most common reason | Second most common | Other |
```

Operational definitions:

- **Cohort** — the `## Local model usage by session` cohort (a session with
  ≥1 local turn) **restricted to sessions with token evidence at their
  fallback** (the same derivation that section's `Context size at fallback`
  column prints: `routing_skip_local estimated_tokens`, else the first remote
  `Stream finished` prompt tokens, else the session's own measured context).
  Because both sections call `local_turn_rows()` and
  `_fallback_reason_label()`, they cannot disagree about a session's
  context-at-fallback figure or its fallback reason. The section states the
  cohort size, how many sessions are included in the banded figures and how
  many are **excluded** for missing token evidence — an excluded session is
  counted, never rendered as 0.
- **Bands** — ten **disjoint** deciles `P0–P10` … `P90–P100` cut at the P10,
  P20 … P90 **percentiles** of the included sessions, computed with the
  report's usual `linear interpolation` convention (`_percentile`), so the
  bands and the sibling section's P10/P50/P90 row agree. Membership rule: a
  session whose context size is **exactly on a cut belongs to the higher
  band**, while the cohort minimum always anchors `P0–P10` (the one exception,
  so a cohort clustered at its minimum still reads as the smallest contexts)
  and the maximum belongs to `P90–P100`. Each band row carries its session count, the arithmetic mean of
  its members' context size at fallback, and the arithmetic mean of their
  final-turn new tokens.
- **Final-turn new tokens** — the new (uncached) prompt tokens of the
  session's **final turn**, derived once in `aggregation.py`
  (`SessionStats.final_turn_new_tokens` + `final_turn_new_tokens_source`) from
  that turn's own admission/routing line: its measured `new_tokens=`
  (`measured_new_tokens`, on `local_admission_guard` / `routing_skip_local`),
  else `estimated_tokens= × (1 − cached_ratio=)` (`estimated_uncached`) when
  the line carries both. A session whose final turn carries no such evidence is
  **excluded from that column's mean and tallied as `n/a`** — never imputed
  as 0, and an earlier turn's figure is never borrowed.
- **Top-two fallback reasons per band** — the two most common reasons among
  that band's sessions (deterministic tie-break: higher count, then
  alphabetical), each as a count and a percentage **of that band's sessions**,
  plus an explicit `other` remainder. Percentages are rounded to one decimal
  and the remainder is the **rounded remainder of 100 %**, not an
  independently rounded share, so every populated band row sums to exactly
  100 % (a three-way band renders `33.3 + 33.3 + 33.4`, never
  `33.3 + 33.3 + 33.3 = 99.9`). Reasons are categorical: counts and shares
  only, no percentiles.
- **Empty and sparse windows** — an empty band renders `-` (no fabricated
  mean, no 0). When the cohort is empty (no local turns at all) the whole
  section is **omitted**, so the unattended 05:00 cron exits 0 on an empty
  window; `--json` then still carries the
  `context_at_fallback_by_percentile` key with `"bands": []` and zero cohort
  counts. Purely additive: no LLM call, no network call, no interactive
  prompt, and no existing section, column, JSON key or CSV column changes.

The machine-readable projection is the `context_at_fallback_by_percentile`
`--json` key (shape documented in the outputs list above), so the Markdown
table and `jq` cannot drift. The section is documented **only** in `SKILL.md`
(the operator-facing summary) and in this subsection (plus the key's shape in
the outputs list above) — the repository keeps no wiki or docs-site copy of
the usage report, so there is no third surface to keep in sync.

### Archival

Before writing fresh outputs, the script moves any existing artifacts
(`report.md`, `fast_sessions.csv`, `cheap_sessions.csv`, `errors.csv`,
`errors.json`) into a dated subdirectory named by the **run date**
(`YYYY-MM-DD/`); when that directory already exists (a same-day repeat, or a
manual archive), a `_2`, `_3` … suffix is appended so archives are never
overwritten. Only the skill's own artifacts are moved — anything else in the
output dir (e.g. `cron.log`) stays put, and a pristine output dir is left
touched-free (no empty archive dirs). The CLI prints the archive path on each
run (`Previous outputs archived to …`).

## Discord delivery (LP-0MW2BD6G8001E960, LP-0MXBW7HZ1003WXD6)

Delivery is the last step of a successful run and is **on by default**, so the
unchanged 05:00 cron line ships the report without a new flag. The module is
`scripts/discord_notify.py`; the webhook is resolved by
`--discord-webhook-url`, else `discord.webhook_url` in `.worklog/config.yaml`
(auto-discovered upward from the working directory, then from the repository
root derived from the script path), else `--discord-config PATH`.

**Report delivery.** The channel receives a concise summary digest composed
from the rendered `report.md` (never re-computed), then the report file:

| # | Part | Content |
|---|---|---|
| 1 | `summary` | The summary digest: window and sessions/requests headline, the `## Performance metrics summary` scorecard tally (`Met` / `Unmet` / `Insufficient history`), one bullet per `Unmet` metric with its actual value against target and tolerance, and a single worst-hour line from the `## Summary by hour` table (most fallbacks). No full data sections or raw tables are posted. |
| 2 | `attachment` | The complete `report.md` as a multipart attachment (`files[0]`, named `proxy-usage-report-YYYY-MM-DD.md` from the window start), carried on the **final** message |

Every `payload_json` message body is at most 2000 characters. An oversized
digest is split across sequential messages at line boundaries — never
mid-line — in order and with no content dropped or duplicated. Delivery is
fail-soft: if a later message fails, already-posted messages remain, further
sends stop, the run does not raise and its exit code is unchanged.

**The report records its own delivery.** Exactly one `- Discord delivery:`
bullet is written into the header (replaced in place, never duplicated). The
bullet describes the **on-disk** copy: the attachment is read and posted
*before* the outcome is known, so the copy in the channel carries whatever
bullet the run had at that moment (normally none, or the `not configured` /
`disabled` note), and the final `sent` / `failed` line is written to
`report.md` afterwards.

| Value | Meaning |
|---|---|
| `report sent as N messages (P of P parts) + attachment (…)` | The digest and the attachment were posted (`P` = 2 logical parts; `N` counts digest chunks plus the attachment message) |
| `report sent as N messages (P of T parts) — <reason>` | A later part failed after `N` messages; `P` of `T` logical parts were sent (e.g. `(1 of 2 parts)` when the digest posted and the attachment failed) and earlier messages remain posted |
| `failed — <reason> (0 of T parts sent)` | The first POST raised; nothing was posted |
| `not configured — no \`discord.webhook_url\` in <searched>` | No credential found; nothing was sent |
| `disabled (--no-discord)` | Delivery was switched off for this run |

**The credential is never written down.** The webhook URL carries a token, so
it is excluded from `report.md`, the `--json` summary, `cron.log` and every
error message; only the *source* (config path or flag name) is named, as
`discord_delivery.webhook_source`.

**Every request sends a `DiscordBot (…)` User-Agent.** Discord sits behind
Cloudflare, which answers the default `Python-urllib/x.y` agent with
`HTTP 403 error code: 1010` (browser-signature ban). That failure reads like a
dead webhook, so `discord_notify.USER_AGENT` is part of the request contract
and is pinned by a test — do not remove it while refactoring the headers.

**Failure notification.** `main()` wraps the whole run: an unexpected
exception is announced (`⚠️ proxy-usage-analysis failed on <host>` with the
window and the cron log path) and then **re-raised**, while the soft error
paths (invalid window → exit 2, missing archive directory or unreadable log
directory → exit 1) announce and return their original code. The notifier is
fail-soft by construction — it runs on the error path, so it never raises,
never masks the original failure and never changes the exit code.

**`--json` block.** `discord_delivery` is additive:

```json
"discord_delivery": {
  "configured": true,
  "sent": true,
  "note": "report sent as 2 messages (2 of 2 parts) + attachment (`proxy-usage-report-2026-11-03.md`) at 05:00:12",
  "error": null,
  "report_path": "/home/user/proxy-usage-reports/report.md",
  "attachment_name": "proxy-usage-report-2026-11-03.md",
  "webhook_source": "`/home/user/projects/llm/.worklog/config.yaml`",
  "parts": 2
}
```

`parts` is the number of logical parts actually sent — the summary digest and
the attachment, so `2` on a complete delivery, `1` if only the digest posted,
and `0` when nothing was sent. The other keys keep their original meaning.

**Tests never post.** `tests/conftest.py` replaces the network seam
(`discord_notify._post_multipart`) for the whole suite, so a test reaches
Discord only by injecting its own `poster`; the delivery contract is pinned in
`tests/test_discord_notify.py`.

## Performance metrics scorecard (LP-0MW0FU5Z6006A4P3)

Every report opens with the scorecard: the fourteen metrics the proxy is held to,
one row each, with a best recorded baseline, an evidence-based target, this
window's actual value and a direction-aware result. It is the report's
**first** `##` section after the header bullets — `## Summary by hour` and
every data section follow it — and it is rendered by
`scripts/reporting.py` from the registry in `scripts/performance_metrics.py`,
which is the single source of truth for metric identity, order, unit,
direction and data source. No metric name, order or number is hard-coded in
the renderer.

```text
## Performance metrics summary

| Metric | Baseline | Target | Tolerance | Actual | Result |
|---|---|---|---|---|---|
| GPU computing — attributable (power ≥ 90 W and a busy local slot) | 18.4 % (2026-11-03) | n/a | ±10 % | 18.4 % | Insufficient history |
| Fallback rate | 87.9 % of requests (2026-11-03) | n/a | ±10 % | 87.9 % of requests | Insufficient history |
| Decode speed | 32.1 tok/s (2026-11-03) | n/a | ±10 % | 32.1 tok/s | Insufficient history |
…one row per registered metric, in registry order…
```

(The excerpt above is a real run — 2026-11-03 11:10 → 2026-11-04 11:10, one
recorded window — so `Target` reads `n/a` and every result is
`Insufficient history`: three recorded windows are needed before a target
exists.)

### Reading the summary table

- **Baseline** — the best value recorded inside the rolling 28-day window
  with the date it was measured (best per the metric's direction). `n/a` when
  nothing is recorded in the window yet.
- **Target** — the mean of the measurements recorded in the **rolling 28-day
  window** ending at the report window date (`TARGET_WINDOW_DAYS = 28`). `n/a`
  below three measurements in the window, because there is no evidence base
  to average. Measurements older than the window are kept in the state file
  as history but never move a current baseline or target, so retired proxy
  behaviour ages out instead of anchoring the scorecard. The cell carries a
  **trend indicator** (arrow and signed delta) against the previous
  calculation — the same rolling window anchored one day earlier: `↑` up,
  `↓` down, `→` unchanged, omitted when either target is unavailable;
  `--json` exposes the same figure as `target_trend` (`direction`, `delta`,
  `previous_target`).
- **Tolerance** — the relative band around the target the verdict was judged
  against, rendered as `±10 %` for the default. It is a *relative* band
  (`tolerance × target`) because the metrics carry different units, and a
  relative band is the only unit-free reading of "within 10 % of the target".
  A metric may override it with `tolerance_pct` in the committed defaults
  file; an absent, non-numeric or negative value falls back to the 10 %
  default. An explicit `0` is a deliberate zero-width, one-sided band that is
  rendered `±0 %` and preserved (see
  [Verdict rule](#verdict-rule-tolerance-band)).
- **Actual** — this window's measurement. `n/a` (never `0`) when the window
  cannot be measured: no GPU sample, no llama-server eval lines, no matched
  ETA pairs, and so on. A genuine measured zero renders as `0.0 <unit>`.
- **Result** — `Met` / `Unmet` / `Insufficient history`. The comparison is
  direction-aware and **inside the tolerance band**: `Met` means the actual is
  within the tolerance band of the target (any actual better than the target
  is also `Met`), not that the target was beaten exactly. Fewer than three
  recorded measurements always reports `Insufficient history`, never a false
  Met/Unmet; a metric with no measurable actual also reports `Insufficient
  history` (its actual is `n/a`).
- **Retention rules.** All measurements are stored (they are the evidence
  behind the target). The rolling 28-day window selects the measurements that
  count, at most one per window, so a re-run of the same window replaces that
  window's value rather than appending a duplicate; the retained best three
  remain *derived* per direction for the baseline and cross-era check.
  Higher-is-better keeps the largest values, lower-is-better the smallest.
- **Configuration era.** Each measurement records the slot geometry it was
  taken under, `slots=<slot count>,ctx=<per-slot context>` (the total
  `server.local_model_ctx_size` split equally across
  `server.session_slot_pool_size` slots). When a metric's rolling-window
  measurements span more than one fingerprint the section prints a **cross-era note**
  naming the metric and every era involved: such a target averages unlike
  geometries and the comparison is indicative rather than like-for-like.
  Measurements with an unknown era (backfilled from archived reports, which
  do not record their configuration) carry an empty fingerprint and are
  ignored by that check, so a missing era never manufactures a false warning.
- **Ordering guarantee.** The table has exactly one row per registered metric
  and the detail block exactly one subsection per metric, both in registry
  order — the integration tests assert both, so a metric cannot be added to
  one surface and forgotten in the other.

### Verdict rule (tolerance band)

`Met` means the actual is **within the tolerance band of the target**, not
that it beat the target exactly, so a normal run-to-run wobble (a decode
median 0.3 tok/s under target, a p90 first token a few milliseconds over) is
not reported as a regression. The band is relative and direction-aware
(`target × tolerance_pct / 100`):

| Direction | `Met` when |
|---|---|
| Higher is better | `actual >= target × (1 − tolerance_pct / 100)` |
| Lower is better | `actual <= target × (1 + tolerance_pct / 100)` |

- **Both band edges count as met**, and any actual better than the target is
  met.
- **Default ±10 %** for every metric. The committed defaults file sets
  `tolerance_pct` per metric; an absent, non-numeric or negative value falls
  back to 10 and never fails the run. A value other than 10 carries a one-line
  rationale comment beside it, because widening or tightening a metric's band
  weakens or strengthens its verdict.
- **An explicit `tolerance_pct: 0` is a strict, one-sided band.** It is not
  read as an absent value (a falsy `0` must not restore the 10 % default): the
  band collapses onto the target, so a lower-is-better metric is `Met` only
  when `actual <= target` and a higher-is-better metric only when
  `actual >= target`. The row renders `±0 %` so the choice is visible. The
  committed defaults use it for `fallback_rate` (LP-0MWJOUY4E002FNHP,
  approved option (a)): an over-target window is `Unmet` even when it would
  have sat inside the former ±10 % band.
- **A zero target has a zero-width band.** 10 % of zero is zero, so a
  lower-is-better metric whose target is 0 is `Met` only at an actual of 0.
  This is stated rather than replaced by an invented absolute epsilon.
- **No other rule changes.** History recording (one measurement per window)
  and the verdict band are unchanged; the target maths was later moved to the
  rolling 28-day window (LP-0MYBOOEPT004HZEA).

### Metric definitions

All fourteen metrics, in the order the report renders them. `id` is the registry
key, the `--json` key and the detail-subsection prefix.

| id | Label | Unit | Direction | Data source |
|---|---|---|---|---|
| `gpu_busy` | GPU computing — attributable (power ≥ 90 W and a busy local slot) | % | higher is better | GPU telemetry power and busy-slot samples (gpu:computing_workload:bool, via scripts/gpu_utilisation.py) |
| `fallback_rate` | Fallback rate | % of requests | lower is better | `Fallback triggered` log events |
| `decode_speed` | Decode speed | tok/s | higher is better | `Stream finished` token counts |
| `prompt_eval_speed` | Prompt eval speed | tok/s | higher is better | llama-server prompt eval timing |
| `time_to_first_token` | Time to first token | ms | lower is better | `dispatch_first_byte_ms` and `ttft_seconds` log lines |
| `stream_error_rate` | Stream error rate | % | lower is better | `Stream error` and `Stream finished reason=error` lines |
| `context_pressure` | Context-size pressure | % | lower is better | Per-session peak context (`max_context_size`) versus the effective per-slot context (`local_model_ctx_size` / active slots) |
| `prompt_cache_hit_ratio` | Prompt cache hit ratio | ratio | higher is better | measured cached_ratio / window_cached_ratio and cache_state log fields |
| `contention_denials_per_hour` | Contention denials per hour | denials/h | lower is better | `local_dispatch_denied` log events |
| `prefill_eta_accuracy` | Prefill ETA error | % | lower is better | median absolute relative error between the admission guard's priced prefill ETA and the dispatch's observed first byte (local_admission_guard and dispatch first-byte pairs) |
| `local_tokens_input` | Local tokens input | tokens | higher is better | Local Stream finished prompt token counts (tokens=prompt) |
| `local_tokens_output` | Local tokens output | tokens | higher is better | Local Stream finished completion token counts (tokens=completion) |
| `sessions_started_local_ended_local` | Sessions started and ended locally | % | higher is better | Per-session first-turn and last-turn provider locality (local start, local end) |
| `sessions_started_local_ended_remote` | Sessions started locally, ended remote | % | lower is better | Per-session first-turn and last-turn provider locality (local start, remote end) |

How each value is calculated (`aggregation.performance_metric_inputs` is the
single roll-up that produces exactly these keys):

- **`gpu_busy`** — the attributable GPU-activity share from the single
  producer (`scripts/gpu_utilisation.py`): every expected 15-second instant
  across the window is classified `computing`, `idle` or `unknown` from the
  `gpu:computing_workload:bool` recording rule (power ≥ 90 W **and** ≥ 1 busy
  local slot), with the unobserved share reported as `unknown` (never
  renormalised away, never counted as `idle`, and never added to the
  numerator); corroborated by log-derived local busy time for the same window.
  This is the **one reported GPU-activity measure** the **Local model
  utilization** row and the **Summary by hour** column both render, bucketed
  per hour, so they cannot disagree. It measures *our local model's* GPU work,
  not any arbitrary consumer, and it is **not** slot occupancy: the log-derived
  `local_busy` remains the capacity/contention figure gates quote (see [Which
  busy figure is authoritative for decisions](#which-busy-figure-is-authoritative-for-decisions)).
  `n/a` when Prometheus was unreachable or the window had no observed
  instants.
- **`fallback_rate`** — share of the window's requests that produced
  `Fallback triggered` events, as a percentage; the dominant fallback reason
  is rendered in the **Fallback reasons** section rather than in the table.
  The verdict is **strict**: the committed defaults give it
  `tolerance_pct: 0` (LP-0MWJOUY4E002FNHP), so an over-target window reads
  `Unmet` with no +tolerance band above the target — see [Verdict
  rule](#verdict-rule-tolerance-band).
- **`decode_speed`** — median decode throughput (tok/s) from `Stream finished`
  token counts for local streams in the window (the same figure the **Decode
  speed** section renders).
- **`prompt_eval_speed`** — median prompt-evaluation throughput (tok/s) from
  llama-server prompt eval timing for local requests (the **Prompt eval
  speed** section).
- **`time_to_first_token`** — **local** p90 of dispatch → first byte, in
  milliseconds; remote `ttft_seconds` samples are excluded and events without
  a first-byte field are skipped (the **Time to first token** section).
- **`stream_error_rate`** — share of streams ending in error, from `Stream
  error` and `Stream finished reason=error` lines divided by all streams (the
  **Error analysis** section).
- **`context_pressure`** — share of sessions whose peak context
  (`max_context_size`) is at or above 80 % of their effective per-slot context
  (`local_model_ctx_size` / active slots), the same measure the **Context
  sizes approaching per-slot limits** recommendation applies. Sessions whose
  per-slot limit cannot be resolved are excluded, and a window with no
  measurable session renders `n/a`, never `0`.
- **`prompt_cache_hit_ratio`** — median of the **measured** prompt-cache
  ratio across local dispatches — `window_cached_ratio` when the dispatch
  stamps `window_ratio_basis=measured`, otherwise `cached_ratio` when its
  `cache_ratio_basis=measured` — (a 0–1 ratio, rendered to three decimals).
  A predicted or absent figure never enters the median: a window with no
  measured dispatch renders `n/a` with a stated reason plus the
  measured/unmeasured dispatch counts (`measured_samples` / `unmeasured_samples` /
  `unmeasured_reasons` on `PromptCacheStats`, with `median_na_reason` stating
  the absence), while a genuine measured `0.0` stays `0.0`. The warm/cold share
  comes from the `cache_state` field (`unknown` counts in neither share and
  stays visible in `state_counts`). The underlying data section is **Time to
  first token**, which carries the per-dispatch cache fields and states the
  measured/unmeasured split with its basis breakdown.
  This is a median across **all** prompt sizes — it is not the size-filtered
  figure pre-registered condition (b) needs; use
  `scripts/size_filtered_prefix_reuse.py` for that (see **Prefix-reuse and
  slot-steal Prometheus series**).
- **`contention_denials_per_hour`** — `local_dispatch_denied` events divided
  by the window length in hours (the **Local contention prediction vs
  reality** section's denials-per-hour row). `n/a` for a zero-length window.
- **`prefill_eta_accuracy`** — median **absolute relative error** between the
  admission guard's priced ETA and the observed first byte over matched pairs
  (`median(|predicted − observed| / observed × 100)`, the
  **Local contention prediction vs reality** section's M2 figure), reported
  as-is (LP-0MWJOUZG9008Q4RG): the registry direction is lower-is-better, so a
  smaller error is a better prediction and the best-3 retention keeps the
  *best* (smallest-error) windows. Errors above 100 % are reported above 100 %
  — never clamped to an accuracy percentage. `n/a` when no dispatch pairs
  with a guard record. **Part of the over-prediction is unobservable
  prompt-cache warmth, not calibration error** (LP-0MWRQ6ZID000HZAZ): the ETA
  prices per-session KV residency while llama-server's cross-session prompt
  cache can still serve a dispatch logged as cold, so a large error is not the
  calibration to retune (see the prompt-cache blind spot in
  [Limitations](#limitations); the separate measured-prefix defect is
  LP-0MWRQ6LSV009DVP4).

### Committed defaults: `metrics/performance_metrics.yaml`

Committed, **read-only at runtime**. It carries the per-metric detail copy
(the prose of `## Performance metric details`, so a wording change is a
defaults-file change) and an empty `measurements` list per metric that a
future default history could seed:

```yaml
metrics:
  decode_speed:
    measurements: []          # optional seeded history, one entry per window
    tolerance_pct: 10         # optional relative verdict band (default 10)
    why: "…why the metric matters…"
    calculation: "…how it is calculated and from which data…"
    levers: "…what an operator can change…"
    trade_offs: "…what improving it costs…"
    data_section_anchor: "## Decode speed"   # link target for the data
```

Every field except `measurements` is optional: a field a custom defaults file
omits is reported as `not documented in the committed metrics defaults.`
rather than invented. `tolerance_pct` is the metric's verdict band (default
10, see [Verdict rule](#verdict-rule-tolerance-band)); it is a number, not
prose. An explicit `0` is kept as a deliberate strict zero band, and the
committed defaults declare it for `fallback_rate`. `data_section_anchor` is
the `##` heading of the data
section reporting the metric's figures; the renderer links to it instead of
restating its tables. Loading either file never writes it, and
`config_loader`'s guarded-import YAML pattern keeps PyYAML optional — no new
mandatory dependency.

### Live state: `<output-dir>/performance_metrics_state.yaml`

Written by every reporting run (once, while the report is built — a run that
fails earlier cannot corrupt history mid-report). This is the only mutable
file, and it never lives in the repository, so the nightly run cannot dirty
the working tree:

```yaml
metrics:
  contention_denials_per_hour:
    measurements:
    - date: '2026-11-03'          # measurement date
      fingerprint: slots=2,ctx=131072   # configuration era ('' when unknown)
      value: 9.12                 # measured value, in the registry unit
      window: '2026-11-03'        # window id; one measurement per window
  decode_speed:
    measurements:
    - date: '2026-11-03'
      fingerprint: slots=2,ctx=131072
      value: 32.1
      window: '2026-11-03'
notes:
  gpu_busy:
  - at: '2026-11-15'                    # reset date (YYYY-MM-DD)
    event: definition_change            # the only event kind today
    note: "why the metric was redefined and its history reset"
```

- Every registered metric appears, with its `measurements` list (empty until
  it is measured).
- The window id is the date the analysis window opens (`YYYY-MM-DD`), which is
  also the archived-report directory naming the backfill seeds, so a re-run
  updates that window instead of adding a second measurement for it.
- Loading starts from the committed defaults and lets an existing state file
  override it **per metric**, so the live file always wins where it has
  something to say; a missing file simply leaves that metric empty.
- A metric with no measurable actual is not recorded at all — never as `0`.
- The optional `notes` block records deliberate discontinuities per metric
  id (`at`, `event`, `note`); it is preserved verbatim across the nightly
  load → merge → save cycle, so a recorded reset is never lost or duplicated.

### Definition-change history resets

A baseline and a target are only meaningful over **one** metric definition, so
when a metric's semantics change its recorded history is reset rather than
continued: the measurements of the two definitions are never compared, and the
scorecard reads **Insufficient history** until three post-change windows are
recorded (a reset therefore never fabricates a target). The reset is a
documented discontinuity, not data loss — `performance_metrics.reset_metric_history()`
clears the metric's `measurements` and appends a `definition_change` event in
the state file's `notes` block:

```python
import sys
sys.path.insert(0, ".pi/skills/proxy-usage-analysis/scripts")
import performance_metrics as pm

state_path = "/home/user/proxy-usage-reports/performance_metrics_state.yaml"
state = pm.load_state(state_path)
pm.reset_metric_history(
    state,
    "prefill_eta_accuracy",
    note="why the definition changed and what the new semantics are",
    reset_at="2026-11-17",
)
pm.save_state(state, state_path)   # the only writer of the state file
```

Only the named metric is touched: every other metric keeps its measurements
and its existing notes. Recorded resets in this deployment:

| Metric | Reset | New definition |
|---|---|---|
| `gpu_busy` | 2026-11-15 | attributable `gpu:computing_workload:bool` share (power ≥ 90 W **and** a busy local slot), no longer the power-only `gpu:computing:bool` share (LP-0MWG7KQVZ008DBZM) |
| `context_pressure` | 2026-11-17 | share of sessions whose peak context is at or above **80 % of the effective per-slot context** (the retired measure sampled served per-request prompts against 100 %, which read a structural `0.0 %`; LP-0MWJOV2S7001CVS5) |
| `prefill_eta_accuracy` | 2026-11-17 | the **raw median absolute relative error** (`median(|predicted − observed| / observed × 100)`), registered lower-is-better (the retired `100 − error` accuracy conversion clamped the row to ~0–8 %; LP-0MWJOUZG9008Q4RG, LP-0MWJOV2S7001CVS5) |

`fallback_rate` history is **retained**: only its verdict band changed
(strict, `tolerance_pct: 0`), so its measurements still mean the same thing
and remain comparable across the change (LP-0MWJOUY4E002FNHP).

### Backfilling the history (`--seed-metrics-history`)

A one-off backfill seeds the best-3 history from the archived daily reports,
so the scorecard is useful on its first post-ship run instead of reporting
`Insufficient history` for the first three days:

```bash
python3 .pi/skills/proxy-usage-analysis/scripts/analyze_proxy_usage.py \
    --seed-metrics-history ~/proxy-usage-reports \
    --output-dir ~/proxy-usage-reports
```

`DIR` (default `~/proxy-usage-reports`) holds one subdirectory per archived
run, each with its `report.md`; every such file is parsed and the seed exits
**without** analysing logs. Only the live state file is written — the
committed defaults are read, never modified. Example run over the 269
archived windows in this deployment:

```text
Seeded 333 measurement(s) from 269 archived report window(s); 653 measurement(s) were already present and left untouched.
Metrics with no parseable value in the archive (history accrues from the next run):
  stream_error_rate: not rendered in the archived report
  context_pressure: not rendered in the archived report
  prompt_cache_hit_ratio: not rendered in the archived report
  prefill_eta_accuracy: not rendered in the archived report
Live state file written: /tmp/metrics-seed-check/performance_metrics_state.yaml
```

The rules behind those numbers:

- **`local_tokens_input`** / **`local_tokens_output`** — prompt (input) and
  completion (output) token totals from `Stream finished` lines whose serving
  provider is `local`, summed over the window (`AnalysisResult.local_tokens`);
  `n/a` when the window carries no local token evidence, never a measured `0`.
- **`sessions_started_local_ended_local`** /
  **`sessions_started_local_ended_remote`** — shares of the sessions whose
  **first turn** was served locally (`initial_provider == local`) that ended
  with a local or a remote last turn (`final_provider`, from the session's
  chronologically last stream event, including `Stream started` lines and
  buffered replies, so an unanswered last turn is classified by its started
  provider rather than an intermediate turn). Shares sum to 100 % over
  started-locally sessions; both are `n/a` when no session started locally.
- **Idempotent per window.** A metric already recorded for a window is left
  untouched, so re-running the seed reports `Seeded 0 measurement(s)` and the
  same `already present` count. Several archive directories routinely share
  one window (`2026-08-07/` and `2026-08-07_2/`), which is why the
  `already present` count exceeds the number of windows.
- **Extraction is never guessed.** Only metrics whose figure is actually
  rendered in the archived report are parsed (`fallback_rate`, `decode_speed`,
  `prompt_eval_speed`, `time_to_first_token`, `gpu_busy`,
  `contention_denials_per_hour`, `local_tokens_input`, `local_tokens_output`).
  The two locality shares are not derivable from the archived report and are
  always seeded as skipped. A metric with no rendered figure — or whose
  section did not exist in that report era — is reported as skipped and
  accrues history from the first post-ship run.
- **`time_to_first_token` seeds the local-only p90, never the combined one.**
  An archived report renders two first-token p90s over different populations:
  the `## Time to first token` `| Total |` row is the **combined local +
  remote** p90 (remote `ttft_seconds=` samples dominate its sample count and
  drag it down to single-digit seconds), while the scorecard metric measures
  the **local-only** p90 (`aggregation.ttft_p90_ms(...,
  include_remote=False)`). The seed therefore derives the value from the
  `## Prefill vs decode` `Prefill (dispatch → first byte)` `p90 (s)` column —
  one sample per local stream, the same population as the metric — and never
  falls back to the combined row (LP-0MWBLZ8HP005F6KO). Reports of an era that
  renders no such section (174 of the 269 archived reports) contribute no
  TTFT value and are reported as skipped, never seeded from the combined row.
  Verified over the archive: the 19 windows that render it seed 21,500-55,700
  ms (the metric's own recent actuals are 33,515-52,418 ms), where the
  combined row's best three would have been 558-646 ms.
- **Unknown era.** A backfilled measurement carries an empty configuration
  fingerprint, because an archived report does not record its slot geometry.
  Cross-era flags therefore ignore backfilled entries.
- **Units are normalised to the registry.** A rendered figure whose cell
  carries its own unit is converted to the registry's unit, and a bare number
  is read in the unit its **column header** declares: the `## Prefill vs
  decode` percentile columns are in seconds (`33.5` is 33.5 s, converted to
  milliseconds), while the `## Time to first token` table is in milliseconds
  (`670`, `670ms`) and the middle-era reports suffix their cells (`43.7s`). An
  unrecognised unit is skipped rather than guessed, so a mis-scaled value
  never enters the best-3 history (LP-0MW20RKLE006TG4M).
- The seed writes to `--metrics-state` when given, otherwise to
  `<output-dir>/performance_metrics_state.yaml`; point `--output-dir` at the
  report directory the daily cron writes to so the next run inherits the
  history.

### `--json` block

The machine-readable summary carries the same figures, so an audit never
parses Markdown:

```json
"performance_metrics": {
  "decode_speed": {
    "actual": 33.1,
    "baseline": {"date": "2026-11-03", "value": 32.1},
    "target": null,
    "tolerance_pct": 10.0,
    "verdict": "Insufficient history"
  }
},
"performance_metrics_counts": {"Met": 0, "Unmet": 0, "Insufficient history": 10}
```

The block is keyed by metric id (all fourteen, in registry order) and each entry
carries `baseline` (`value` + `date`, `null` when nothing is recorded),
`target` (`null` below three measurements in the rolling 28-day window),
`target_trend` (`direction`, `delta`, `previous_target`, or `null`),
`tolerance_pct` (the additive
relative band the verdict was judged against, `10.0` by default), `actual`
(`null`, never `0`, when unmeasurable) and `verdict`. It is produced by the same
derivation as the rendered table, so the two views can never disagree, and it
is **read-only**: the single state write happens while the report is built.

The prompt-cache provenance is additionally exposed as an additive top-level
`prompt_cache` block, produced by the same breakdown helper that renders the
scorecard `n/a` reason and the `## Time to first token` provenance line, so the
Markdown and `--json` can never disagree:

```json
"prompt_cache": {
  "measured_samples": 2,
  "unmeasured_samples": 2,
  "unmeasured_reasons": {"predicted": 1, "unavailable": 1},
  "median_cached_ratio": 0.98,
  "median_na_reason": null
}
```

`median_cached_ratio` medians measured ratios only and is `null` for a
prediction-only window, where `median_na_reason` states why it is absent
(e.g. `no measured prompt-cache ratio in the window (0 measured, 3 unmeasured:
predicted 3)`). The block is `null` when the window logged no cache evidence at
all — never a fabricated `0`, so a missing measurement cannot read as a cache
collapse.

## Wasted GPU compute (LP-0MW2SQNHJ0044PV6)

`report.md` carries three wasted-compute renderings, and `--json` carries the
same figures. The analysis is produced by
`scripts/wasted_compute.py`, which drives the committed analyser
`proxy/scripts/analyse_prefill_deadline_residual.py` by path and normalises
its payload — the attribution rules live there, never in the skill.

| Rendering | Anchor in `report.md` |
|---|---|
| Summary table | `## Wasted GPU compute (summary)` — after the scorecard, before `## Summary by hour` |
| Detail section | `## Wasted GPU compute` — after `## Prefill admission regression` |
| Appendix | `## Appendix: wasted GPU compute — definitions and basis` — the last section |

### `--json` block

```json
"wasted_compute": {
  "status": "ok",
  "hours": 5.609,
  "reasons": [
    {"reason": "prefill_deadline", "total": 20, "user": 19, "audit": 1,
     "per_hour": 3.566, "user_per_hour": 3.387}
  ],
  "composite_user_events": 23,
  "composite_user_per_hour": 4.101,
  "rate_target_per_hour": 0.5,
  "rate_ok": false,
  "attribution": {"predicted-warmth": 14, "capacity": 6, "occupancy": 0},
  "occupancy_share": 0.0,
  "capacity_share": 0.3,
  "abandoned_prefill_overlap": {"events": 0, "total": 20,
                                "basis": "measured_stop", "measured_available": true},
  "release_cancel": {"releases_total": 32, "releases_with_observed_cancel": 32,
                     "cancel_to_stop_p50_s": 0.0, "cancel_to_stop_p90_s": 4.489},
  "waste": {"priced_tokens_discarded": 120497,
            "tokens_evaluated_after_cancel": 2048,
            "wasted_tokens": 122545,
            "backend_completed_prefills": 730,
            "client_consumed_local_streams": 389},
  "coverage": {"verdict": "mismatch", "exact": false},
  "proxy_restarts_in_window": 0,
  "backend_restarts_in_window": 0,
  "restart_free": true,
  "verdict": "fail",
  "caveats": ["llama-server log coverage is 'mismatch' (867 backend segments joined against 32 releases): the per-release and backend figures are indicative, not exact"],
  "stall_cost": {
    "hours": 5.609,
    "deadline_seconds": 180.0,
    "composite_user_events": 23,
    "composite_user_stall_seconds": 3065.8,
    "composite_user_stall_seconds_per_hour": 546.6,
    "all_user_events": 180,
    "all_user_events_per_hour": 32.09,
    "all_user_stall_seconds": 6222.0,
    "all_user_stall_seconds_per_hour": 1109.3,
    "reason_count": 8,
    "baseline": {
      "label": "2026-11-16 15:20:47 → 2026-11-17 18:20:00",
      "all_user_events": 90,
      "all_user_events_per_hour": 3.335,
      "all_user_stall_seconds_per_hour": 60.572,
      "composite_user_per_hour": 0.72,
      "composite_user_stall_seconds_per_hour": 30.444,
      "stall_ratio": 18.314,
      "stall_change_pct": 1731.4,
      "event_rate_ratio": 9.622,
      "event_rate_change_pct": 862.2
    }
  }
}
```

Contract:

- **`status`** — `ok`, or `unavailable` with `reason` naming what was missing
  (analyser absent, no `proxy.log*`, analysis failed). The report renders the
  reason; a missing section never fails the run. When a run was not given the
  analysis at all (a library caller), the key is `null`.
- **`composite_user_per_hour`** — `prefill_deadline` + `measured_cache_deficit`
  for non-`audit-` sessions, divided by the analysed window length. Both
  reasons are counted together so a reason conversion cannot read as an
  improvement.
- **`occupancy_share` / `capacity_share`** — shares of `prefill_deadline`
  events by attribution class. Guards: occupancy ≤ 25 %, capacity < 50 %
  (`occupancy_ok` / `capacity_ok` carry the verdicts).
- **`restart_free`** — no proxy restart recorded by the analyser and no
  `backend_restart` eviction. A restart re-prices capacity and discards
  prefills, so `verdict` is `inconclusive` whenever this is `false`. A
  backend restart with no dispatch in flight leaves no eviction event, so the
  flag is a **lower bound** on restarts (stated in the appendix).
- **`waste.priced_tokens_discarded`** — the `new_tokens` priced by each
  `prefill_deadline` event, summed; the analyser reports per-event tokens for
  deadline events only, so an early `measured_cache_deficit` abort (whose loss
  is bounded by design) is not in this sum.
- **`coverage`** — the analyser's `abandoned_prefill_windows.coverage`
  verdict. `exact` only when the backend segments join 1:1 to the window's
  releases; otherwise `coverage.exact` is `false`, the per-release and backend
  figures are **indicative**, and a caveat says so.
- **`verdict`** — `pass` (rate and both guards pass in a restart-free
  window), `fail` (rate over target, occupancy over 25 %, or capacity ≥ 50 %),
  or `inconclusive` (everything passes but the window contains a restart).
- **`stall_cost.all_user_*` / `reason_count`** — the all-abort-reasons
  user-class figures: every post-acceptance eviction reason for non-`audit`
  sessions, priced in `Σ elapsed_s / window_hours`
  (`all_user_stall_seconds_per_hour`) and events/h
  (`all_user_events_per_hour`), with the distinct reason count it spans. The
  composite prices only `prefill_deadline` + `measured_cache_deficit`, so a
  conversion out of those two into e.g. `no_progress_watchdog` can lower the
  composite while the all-reasons user stall rises (the group-2 contrast:
  composite 30.444 → 6.844 s/h, all-reasons user stall 60.572 → 230.556 s/h,
  ×3.81). Both figures are reported, not scored against a new gate.
- **`stall_cost.baseline`** — the named comparison window supplied with
  `--stall-baseline <analyser JSON>` (or the optional config key
  `stall_baseline`), carrying its all-reasons figures and the deltas
  (`stall_ratio` / `stall_change_pct`, `event_rate_ratio` /
  `event_rate_change_pct`); `null` when no baseline was supplied, and the
  rendered delta reads `no baseline` rather than a fabricated zero. The
  scorecard's two all-reasons rows render it as
  `baseline <window>: <base> → <value> (×N, ±P %)`.
- All keys are **additive**; no existing `--json` key changes value or
  meaning.

Thresholds are the producer-agreed criterion on LP-0MVN3KMGI009BZ0D (option
b2) and are repeated in the report appendix alongside the window's caveats.

### All-reasons user-class stall cost and the baseline delta

The scorecard (`## Wasted GPU compute (summary)`) carries two rows beside the
two-reason composite:

| Row | Figure | Why it exists |
|---|---|---|
| `User-class stall, all abort reasons (Σ elapsed s/h)` | user-only `Σ elapsed_s / window_hours` across every abort reason, with event and reason counts | the honest total: a relabelling into an uncounted reason (`no_progress_watchdog`) lowers the composite while this rises |
| `User-class stall event rate, all abort reasons (events/h)` | user-only events/h across every abort reason | shows whether users waited less or the abort merely moved reason |

Both are marked `minimise` with `—` as the verdict — reported, not scored; the
(b2) threshold stays on the composite row only. The *Stall cost* detail section
states the user-only all-reasons total explicitly beside the composite
(`**User-class, every abort reason** ...`), while the existing user+audit
"whole window" line is kept and labelled audit-inclusive.

A comparison window is named with `--stall-baseline <path>` (a prior analyser
JSON such as the committed datasets) or the optional config key
`stall_baseline`. The delta renders as `baseline <window>: <base> → <value>
(×N, ±P %)`; when neither flag nor config names a baseline the cell reads
`no baseline`. When the composite falls against the baseline while the
all-reasons user stall rises, the summary adds a **Relabelling check** line
making clear that the abort moved reason and the run is **not** an
improvement. Nothing new is persisted.

Reproduction against a committed dataset:

```bash
python3 .pi/skills/proxy-usage-analysis/scripts/analyze_proxy_usage.py \
  --log-dir /var/log/llama-proxy \
  --start "2026-11-16 15:20:47" --end "2026-11-17 18:20:00" \
  --stall-baseline docs/dev/prefill-deadline-residual-group2-24h.json \
  --no-discord --json
```

The same figures are in `--json` under `wasted_compute.stall_cost`:
`all_user_events`, `all_user_events_per_hour`, `all_user_stall_seconds`,
`all_user_stall_seconds_per_hour`, `all_user_percentiles`,
`all_user_buckets`, `reason_count` and `baseline`.

## Residency retention effectiveness (LP-0MW3GL0HY000SOMZ)

`report.md` renders a `## Residency retention effectiveness` section
**immediately after `## Residency-aware admission`** in every run — including
a window with no local traffic. It measures whether the residency-retention
change (parent epic **LP-0MVZ9TQX4000DPTS**, AC9) is actually improving
prefix reuse: each AC9 field is reported **this window vs the frozen
pre-change baseline** captured by the test-first slice LP-0MW3GK8MX003LLMH
over `2026-11-01 11:09:07 → 2026-11-02 11:09:07`. The baseline values, their
labels and the per-field interpretation lines live once in
`scripts/residency_baseline.py` — the renderer, the `--json` block and the
tests read the same copy, so the baseline column and the machine-readable
figures can never disagree.

One table row per field:

| Field | Source / derivation | Interpretation rule |
|---|---|---|
| Measured-ratio share | measured decisions ÷ residency decisions (`_residency_measurement_breakdown`) | low share = most denials were not measured (`no_slot` / `stale_view`); a rise is the AC4 measurement-ladder goal |
| Resident admits | `routing_resident_prefix decision=admit` | admitted with a measured prefix at/above `min_ratio`; more = retention helping |
| Evicted denials | `routing_resident_prefix decision=resident_prefix_insufficient` (measured **and** no-slot) | denied because no usable resident prefix; fewer = retention helping |
| Post-acceptance evictions | `local_eviction_after_acceptance` (defect signal) | **>0 is an alert** — see the by-cause table below |
| Within-budget ETA/deadline refusals | `local_admission_guard decision=reject` with reason `eta_exceeds_budget` / `prefill_eta_exceeds_deadline` / `eta_exceeds_budget_direct` / `prefill_eta_exceeds_safety_budget` | within-token-budget prompts refused on ETA/deadline grounds; token-budget refusals excluded; a window with none renders **`none`** explicitly |
| `resident_prefix_insufficient` skips | `routing_skip_local reason=resident_prefix_insufficient` (`routing_skip_reason_counts`) | per skip, not per decision — a **different counter** from evicted denials; never conflated with `tenant_limit` denials or `large_context_bypass` |
| Wasted prefill tokens | `_wasted_prefill_tokens` — the same priced-tokens-discarded definition `wasted_compute.py` reports | tokens computed then discarded by deadline cancellations; fewer = less burned GPU work |
| Local tokens processed | `summary.token_by_model` summed over the `provider="local"` row (by-provider attribution) | measured local input + output; the throughput the retention change must not regress |
| GPU busy | `gpu_busy.busy_pct` (power-based hardware telemetry) | hardware activity share, **not** the log-derived `local_busy` figure; `n/a` when no GPU result was collected |

**Measurement-provenance baseline.** The frozen measured-ratio share is
**0.7 %** (93 of 14,043 residency decisions in the reference window), its
**cause** being capture coverage, not retention health: pre-change the
measurement ladder was not yet the dominant source, so the unmeasured
remainder splits 8,090 `unavailable:no_slot` (58.0 %) and 5,469
`unavailable:stale_view` (39.2 %) — overwhelmingly genuine non-residency plus
an occasionally stale `/slots` view, not an unrecorded field. The interpretation
column reads a *rising* share as the measurement ladder (and the retention
change itself) working; the baseline's low value is expected and does not by
itself signal a regression.

**Measurement validity gate (AC4a).** Below the field table the section prints
the coverage gate explicitly, because a residency verdict is only as good as the
share of decisions that could actually be measured. The gate is judged over
**measurable** decisions only (producer decision 2026-12-02): a decision with no
slot at all (`unavailable:no_slot`) or with no prior measurement to reuse
(`unavailable:no_prior_measurement`) had nothing that could have been measured
and leaves the denominator. Every other unmeasured reason **stays in** it — a
`stale_view` is a freshness defect on a decision that could have been measured,
so excusing it would let a broken `/slots` surface pass the gate.

| Validity check | Value | Gate | Result |
|---|---|---|---|
| Measured-ratio share, **measurable** decisions | `measured_decisions / measurable_decisions` | ≥ `MEASURED_RATIO_GATE` (5 %) | `Met` / `Unmet` |
| Decisions with nothing to measure | `unmeasurable_decisions` of `residency_decisions` | — | excluded from the denominator |
| Measured-ratio share, all decisions | `measured_ratio_share` | — | context only, never gated |

Both denominators are always printed, so the reading is auditable and a silent
re-basing is impossible. On the reference window the gate denominator is
**5,562** of 14,043 decisions (8,090 `no_slot` + 391 `no_prior_measurement`
excluded), giving **1.67 %** (93 of 5,562) against 0.7 % over all decisions —
the two figures are different questions, not a correction.

Below the field table, a **Post-acceptance evictions by cause** table lists
**every baseline cause** (`prefill_deadline`, `measured_cache_deficit`,
`no_progress_watchdog`, `idle_timeout`, `lease_evicted`) with its window count
(`none` when absent) and baseline count, so a regression in reclaim behaviour
names its cause even on a quiet window.

**`no_slot` decisions by cause (LP-0MXHNB0N2002WBOT).** The section also renders
a by-cause table for the `measurement=unavailable:no_slot` population — the
decisions whose session held no slot to measure. The cause is the admission's
**acquisition outcome**, named on the decision line as `no_slot_cause=`:

| Cause | Meaning | Operator reading |
|---|---|---|
| `first_dispatch` | no slot held and the pool was not full (first dispatch of a turn, or no slot bookkeeping) | expected at the start of every turn |
| `pool_exhausted` | every slot of the configured pool was registered as held by another session; the line names the holders and their ages (`no_slot_holders=<session>@slot<id>:<age>s,…`) | starvation/leak — a long or unreleased binding is blocking newcomers |
| `reassigned_in_turn` | a candidate was acquired then released or re-assigned within the same admission | a scheduling race, not a cold pool |

Every cause is named even when the window has none of it (an explicit `none`
rather than a missing row), so a quiet window stays auditable. A line predating
the field is reported separately as unattributed and is never folded into
`first_dispatch`.

**Residual attribution (LP-0MXBECOW0007Q1PJ).** Beside the `no_slot` cause
split the section renders the additive attribution block built from the
classifier (`scripts/attribute_residency_residuals.py`) over the same
unmeasured decisions `_residency_measurement_breakdown` counts:

- a **`stale_view` class** table (`no_snapshot`, `ttl_ceiling`,
  `refresh_stalled`, `child_port_fallback`, `unclassified`) with decisions and
  share, plus the age-band and decision-provenance refresh-outcome breakdowns
  (`residency_snapshot_age_s=` / `residency_refresh_outcome=`, when present);
- a **`no_prior_measurement` class** table (`first_turn_only`,
  `never_streamed`, `no_progress_event`, `cleared_by_reclaim`,
  `capture_disabled`, `unclassified`) with sessions, decisions and share;
- one **dominant residual cause** sentence naming the disposition — `fixed`
  (`refresh_stalled`, LP-0MXBECO6U003HK6O), `accepted` (deliberate ceiling /
  expected first-turn or capture-gap causes) or a linked work item — plus an
  explicit `no_prior_measurement` residual line recording a zero window.

Every class is named with an explicit `none` when empty, and a window with no
residuals prints an explicit `no residual` line rather than an empty table.
The per-class counts sum to the existing per-reason counts for the window.

**Reproducing the attribution standalone (`attribute_residency_residuals.py`, LP-0MXBECPK70033O2U).**
The report's attribution block is produced by a standalone classifier that can
be run over any log corpus:

```bash
python3 .pi/skills/proxy-usage-analysis/scripts/attribute_residency_residuals.py \
    --log-dir ~/proxy-usage-reports/residency-retention-postdeploy-2026-12-01/raw \
    --start '2026-11-30 23:42:00' --until '2026-12-01 23:42:00'
```

- **Input directory (`--log-dir`, default `/var/log/llama-proxy`):** scans
  `<dir>/proxy.log*`, plain and gzipped, rotation-aware. `--start` / `--until`
  bound the window (`YYYY-MM-DD HH:MM:SS`, local time); omitting them scans the
  whole corpus.
- **Output:** a Markdown summary by default, and JSON with `--json`; add
  `--rows` to include the per-observation rows (`stale_view` rows carry `ts`,
  `session`, `class`, `age_band`, `snapshot_age_seconds`, `child_port_fallback`;
  `no_prior_measurement` rows carry `ts`, `session`, `class`).
- **How to read the tables:** the `stale_view` table counts each decision in
  exactly one class (`no_snapshot`, `ttl_ceiling`, `refresh_stalled`,
  `child_port_fallback`, `unclassified`; every class is named even when zero)
  beside its share; the **Age bands** table places those decisions by snapshot
  age (`no_snapshot`, `5-10s`, `10-60s`, `>60s`, `unknown`); the
  `slots_child_port_unavailable` **hypothesis verdict** contrasts coinciding
  child-port fallback decisions against the snapshot-age-ceiling mechanism
  (`ttl_ceiling` + `refresh_stalled`). The `no_prior_measurement` table counts
  each session in exactly one class (`first_turn_only`, `never_streamed`,
  `no_progress_event`, `cleared_by_reclaim`, `capture_disabled`,
  `unclassified`) with sessions, decisions and share. A high `refresh_stalled`
  share is a refresh-path defect (`LP-0MXBECO6U003HK6O` shipped the fix);
  `ttl_ceiling` is the deliberate 5 s residency ceiling; `first_turn_only` is
  expected first-turn traffic.

**Within-budget ETA/deadline refusal decomposition and correlation
(LP-0MXBETWJE003WR8U, parent LP-0MX5CN1ST00631Q7 AC1/AC2/AC4).** The last
block of the section decomposes the `within_budget_refusals` population by
guard reason and correlates it with the residency hold:

- **Decomposition table.** One row per member of
  `WITHIN_BUDGET_ETA_DEADLINE_REASONS` (`eta_exceeds_budget`,
  `prefill_eta_exceeds_deadline`, `eta_exceeds_budget_direct`,
  `prefill_eta_exceeds_safety_budget`) giving the frozen baseline split
  (142 / 139 / 106 / 42, summing to 429, from
  `residency_baseline.WITHIN_BUDGET_REFUSALS_BY_REASON`) beside the window
  count and Δ. The window side is derived from `local_admission_events` by
  `_within_budget_eta_deadline_decomposition` — never hard-coded — and sums to
  the published `within_budget_refusals` total in both windows.
- **Correlation table.** Window vs frozen baseline on five dimensions:
  the decision path (`free_slot`, as a free-slot / queued / unknown share),
  the occupancy term (`eta_occupancy_s` / `occupant_hold_s` means, plus the
  share where occupancy exceeds the prompt's own prefill ETA and the share
  that is zero), the governing bound (`bound_s` vs `deadline_budget_s`, the
  share where the queue bound governs, and the share with
  `gate_occupancy == 0` — the uplift condition), the pricing basis
  (`predicted` / `measured` / `unknown` shares of `eta_pricing_basis`) and the
  pricing ratio (`eta_pricing_ratio` mean and the fully-cold predicted share).
  The baseline window predates the occupancy, bound and pricing-ratio fields,
  so those four baseline cells render `not recorded (pre-change guard lines)`
  rather than a fabricated number; only the decision path is frozen (direct
  free-slot 106 / queued 142 / deadline-reason 181, from the reason-family
  split in the parent's evidence).
- **Driving term and finding.** One line names the driving term from the
  closed vocabulary `occupancy_hold` / `own_prefill_eta` /
  `predicted_vs_measured_ratio`: the candidate with the largest share of
  window refusals (ties broken occupancy → own prefill → pricing ratio), or
  `none` when the window has no refusals or no occupancy/pricing evidence.
  A finding sentence states which term drives the rise.
- **Measured-basis limitation (AC4).** The block closes with an explicit
  limitation quoting the window's measured-basis share of residency decisions
  (all decisions and measurable-only) — on the 2026-11-30 → 12-01 post-deploy
  window **1.84 % of all decisions / 8.58 % of measurable ones** (118 of
  6,425 / 118 of 1,375). The pricing-basis comparison therefore rests
  overwhelmingly on predicted pricing, and any conclusion about
  predicted-vs-measured mispricing is bounded by that measurement coverage.

The underlying guard-line fields `bound_s`, `deadline_budget_s`,
`eta_pricing_ratio` and `gate_occupancy` are parsed additively by
`log_parser` (staying `None` on pre-change lines, never a fabricated default).

Interpretation: a higher measured-ratio share, more resident admits and fewer
evicted denials, refusals and skips all read as retention improving; an
increasing wasted-prefill or post-acceptance-eviction figure is a defect
signal (filed via the skill's triage path), never a trend to watch.

### `--json` block

One additive top-level key:

```json
"residency_effectiveness": {
  "measured_ratio_share": 0.5,
  "residency_decisions": 2,
  "measured_decisions": 1,
  "measurable_decisions": 2,
  "unmeasurable_decisions": 0,
  "unmeasured_reasons": {"unavailable:no_slot": 0},
  "no_slot_causes": null,
  "no_slot_cause_shares": null,
  "slot_pool_exhaustion_share": null,
  "measured_ratio_share_measurable": 0.5,
  "measured_ratio_gate": 0.05,
  "measured_ratio_gate_met": true,
  "resident_admits": 1,
  "evicted_denials": 2,
  "post_acceptance_evictions": 2,
  "post_acceptance_evictions_by_reason": {"prefill_deadline": 1, "lease_evicted": 1},
  "within_budget_refusals": 1,
  "within_budget_decomposition_by_reason": {
    "eta_exceeds_budget": 1, "prefill_eta_exceeds_deadline": 0,
    "eta_exceeds_budget_direct": 0, "prefill_eta_exceeds_safety_budget": 0
  },
  "within_budget_correlation": {
    "decision_path": {"window": {"free_slot_share": 1.0, "queued_share": 0.0, "unknown_share": 0.0}, "baseline": {"direct_free_slot_refusals": 106, "queued_path_refusals": 142, "deadline_reason_refusals": 181, "direct_free_slot_share": 0.247}},
    "occupancy_term": {"window": {"eta_occupancy_s_mean": 0.0, "occupant_hold_s_mean": null, "occupancy_dominant_share": 0.0, "own_prefill_dominant_share": 0.0, "zero_occupancy_share": 1.0}, "baseline": {"recorded": false, "detail": "..."}},
    "governing_bound": {"window": {"queue_bound_governs_share": 1.0, "bound_s_mean": 30.0, "deadline_budget_s_mean": 171.0, "gate_occupancy_zero_share": 0.0}, "baseline": {"recorded": false, "detail": "..."}},
    "pricing_basis": {"window": {"predicted_share": 1.0, "measured_share": 0.0, "unknown_share": 0.0}, "baseline": {"recorded": false, "detail": "..."}},
    "pricing_ratio": {"window": {"eta_pricing_ratio_mean": null, "fully_cold_predicted_share": 0.0}, "baseline": {"recorded": false, "detail": "..."}},
    "driving_term": null,
    "finding": "No driving term could be attributed: ...",
    "limitation": "Only 50.00 % of residency decisions in this window ..."
  },
  "resident_prefix_insufficient_skips": 1,
  "wasted_prefill_tokens": 39500,
  "local_tokens_processed": 30200,
  "local_input_tokens": 30000,
  "local_output_tokens": 200,
  "gpu_busy_share": null,
  "baseline": {
    "measured_ratio_share": 0.007,
    "measured_ratio_share_measurable": 0.016720604099244876,
    "measured_ratio_gate": 0.05,
    "resident_admits": 49,
    "evicted_denials": 8134,
    "post_acceptance_evictions": 254,
    "post_acceptance_evictions_by_reason": {
      "prefill_deadline": 126, "measured_cache_deficit": 99,
      "no_progress_watchdog": 21, "idle_timeout": 6, "lease_evicted": 2},
    "within_budget_refusals": 429,
    "within_budget_decomposition_by_reason": {
      "eta_exceeds_budget": 142, "prefill_eta_exceeds_deadline": 139,
      "eta_exceeds_budget_direct": 106, "prefill_eta_exceeds_safety_budget": 42},
    "resident_prefix_insufficient_skips": 7764,
    "wasted_prefill_tokens": 796993,
    "local_tokens_processed": 37954924,
    "local_input_tokens": 37517955,
    "local_output_tokens": 436969,
    "gpu_busy_share": 66.4
  }
}
```

Contract:

- The top-level fields are the **same figures the rendered section shows**
  (computed by `reporting._residency_effectiveness_metrics`, shared with the
  renderer, so the two views cannot disagree). `measured_ratio_share` is a
  0–1 ratio over **all** decisions; `measured_ratio_share_measurable` is the
  same ratio over the gate's denominator (`measurable_decisions`, which
  excludes `UNMEASURABLE_DECISION_REASONS`), and `measured_ratio_gate_met`
  is `null` when there is nothing measurable and `true`/`false` otherwise; `gpu_busy_share` is a percentage-point number (same unit as
  `gpu_busy.busy_pct`); `gpu_busy_share` is `null` (rendered `n/a`) when no
  GPU result was collected.
- The no-slot attribution keys (`no_slot_causes`, `no_slot_cause_shares`,
  `slot_pool_exhaustion_share`) are additive and aggregate the parsed
  `no_slot_cause=` field over the `unavailable:no_slot` decisions. Shares are
  fractions over the attributed decisions; all three report `null` when the
  window has no attributed no-slot decision (never a missing key).
- The residual-attribution keys (`stale_view_attribution`,
  `no_prior_attribution`, `dominant_residual_cause`) are additive. The first
  two carry `decisions`, `zero`, `by_class` (counts plus shares; sessions for
  the no-prior classes) and, for `stale_view`, `by_age_band` and
  `by_refresh_outcome`. `dominant_residual_cause` is `null` on a zero-residual
  window, otherwise names `residual`, `cause`, `decisions`, `share`,
  `disposition` (`fixed` / `accepted` / `linked`), `disposition_detail`,
  `linked_work_item` and the rendered `sentence`.
- The within-budget decomposition and correlation keys
  (`within_budget_decomposition_by_reason`, `within_budget_correlation`) are
  additive. The decomposition keys every `WITHIN_BUDGET_ETA_DEADLINE_REASONS`
  member (explicit `0` on a quiet window) and sums to
  `within_budget_refusals`. `within_budget_correlation` carries the five
  `{"window": ..., "baseline": ...}` dimensions (`decision_path`,
  `occupancy_term`, `governing_bound`, `pricing_basis`, `pricing_ratio`), the
  named `driving_term` (`occupancy_hold` / `own_prefill_eta` /
  `predicted_vs_measured_ratio` or `null`), the `finding` sentence and the
  measured-basis `limitation`. `baseline.within_budget_decomposition_by_reason`
  is the frozen 429 split (142 / 139 / 106 / 42); the baseline's other
  correlation dimensions are marked `recorded: false` because the baseline
  guard lines predate those fields.
- `baseline` is the frozen pre-change block from `scripts/residency_baseline.py`
  (`BASELINE_VALUES`), so the follow-up measurement item
  (LP-0MVZ9U8E7007AXPL) compares windows without parsing Markdown.
- The key is **additive**: no existing `--json` key is renamed, removed or
  retyped (asserted by `test_summary_json_key_set_is_additive`). The section
  reads one additive log field, `no_slot_cause=` (and, on an exhausted pool,
  `no_slot_holders=`); every other figure derives from already-parsed events.

## Verifying the daily path is agent-free

The daily report is produced solely by the 05:00 cron — the deterministic
CLI is the only trigger and no scheduler dispatch entry (herdr
scheduled prompt) remains. Confirm from the repository root:

```bash
# 1. No scheduler dispatch entry for the skill remains
test ! -e .worklog/scheduled-prompts.json \
  || ! grep -q 'proxy-usage-analysis' .worklog/scheduled-prompts.json

# 2. The cron entry is present and calls only the CLI
crontab -l | grep proxy-usage-analysis

# 3. No agent-orchestration narration remains in the thin skill wrapper
! grep -q 'do NOT ask permission' .pi/skills/proxy-usage-analysis/SKILL.md
```

All three checks must pass. `.worklog/scheduled-prompts.json` is a
gitignored, per-project runtime config (absent ⇒ empty set); removing the
entry is a local runtime edit, not a committed artifact.

## How it works

1. **File discovery** — the live `proxy.log` plus every rotated sibling
   (`proxy.log.YYYY-MM-DD_HH` and `proxy.log-YYYY-MM-DD_HH`, both dot and
   dash naming, plain or `.gz`). All rotated files are included regardless of
   their name-encoded timestamp: in this deployment a rotated file routinely
   holds data well past its encoded rotation time, so a name-based inclusion
   test would silently drop in-window data. Per-line timestamp filtering in
   step 2 is the authoritative window boundary. **Gzip-compressed files are
   decompressed transparently** — reading a `.gz` as plain text yields zero
   parseable lines while still counting the file as scanned, which silently
   discards its entire contents.
2. **Streaming parse** — files are read line by line (never loaded into
   memory; the live log can exceed 700 MB). Only structured prefixes are
   parsed: `Stream started`, `Stream finished`, `Fallback triggered`,
   `routing_skip_local`, `routing_skip_provider_context` (a per-provider
   context-ceiling skip rendered as its own **Provider context skips**
   breakdown in the report; parsed into `provider_context_skip`
   events carrying `provider`, `type`, `reason`, `estimated_tokens`,
   `limit`, `session`, and the source file/line as evidence,
   LP-0MVMBM1Y3001TPRT), `local_dispatch_denied`, `[local] POST` (every
   dispatch attempt at the local llama-server — including attempts that
   never yield a first byte, LP-0MVKUKG3F0035I85), the server-side
   compaction events (`compaction_event`, `compaction_backstop`,
   `compaction_churn` — parsed tamerly with missing fields defaulting to
   None, LP-0MTHCTLAF00147IT), plus the operating-mode lines (`Mode
   scheduler: applied scheduled mode fast|cheap`; manual switches, which
   log `Grandfathering: enabled; other-mode config ...
   (current=fast|cheap)`, LP-0MT1EE315007AKXG), and the error lines (`Stream
   error:`, `slot_save failed`, `backend_retry`, `[remote] upstream error`).
   Restart markers (`Mode-switch restart spawned:`, `restart_services:
   router-mode restart complete`) and the startup attribution line
   (`Proxy restart attribution:`) are parsed into `restart` events
   (LP-0MUQO82LJ008F1FS, LP-0MVC0S6U5003SEDJ). Attribution markers
   (`source=`, `actor=`, `reason=`) appended by LP-0MVAPNC2900145RH to
   restart/mode-switch/startup lines are extracted into structured
   fields; absent markers degrade gracefully to `None`. A `mode=`
   marker on restart lines (the set_mode() spawn carries the mode being
   switched to) is extracted into the event's `mode` field
   (LP-0MVC144KS001PDR4) so the report can surface the requested mode. A
   `chain_hold_cycle=<N>` token on a `routing_skip_local` line is parsed
   into the event's `chain_hold_cycle` field (LP-0MU5AIAAY003KVM0); lines
   without the token (pre-chain-hold rotated logs) parse with
   `chain_hold_cycle=None`, which aggregates as cycle 0 (genuine demand).
   **Per-turn correlation id (`turn=`, LP-0MVMBM467005BT4A).** Every
   structured line one client request emits carries a short correlation id:

   ```text
   Stream started: provider=<p> model=<m> session=<uuid> request=<preview> turn=a1b2c3d4
   Stream finished: reason=<r> tokens=<p>/<c>/<t> session=<uuid> provider=<p> model=<m> turn=a1b2c3d4
   routing_skip_local ... session=<uuid> chain_hold_cycle=<n> turn=a1b2c3d4
   routing_skip_provider_context ... session=<uuid> preference=<pref> turn=a1b2c3d4
   Fallback triggered for model=<path>, from=<a>, to=<b>, reason=<r> session=<uuid> attempt=<n> turn=a1b2c3d4
   routing_hop session=<uuid> from=<a> to=<b> hops=<n> turn=a1b2c3d4
   local_dispatch_denied session=<uuid> owner=<owner> active=<n> cold_start=<bool> turn=a1b2c3d4
   [local] POST <url> body=<preview> session_id=<uuid> session={...} slot=<id> turn=a1b2c3d4
   [remote] POST <url> -> <endpoint> body=<preview> session_id=<uuid> session={...} slot=<id> turn=a1b2c3d4
   dispatch_first_byte_ms=<ms> ... session=<uuid> model=<m> priority=<p> estimated_tokens=<n> turn=a1b2c3d4
   ttft_seconds=<s> session=<uuid> provider=<p> model=<m> turn=a1b2c3d4
   Stream error: session=<uuid> provider=<p> model=<m> error=<type> turn=a1b2c3d4
   ```

   - **Format.** Eight lowercase hex characters (`uuid4().hex[:8]`), emitted as
     the last `key=value` on the line by
     `proxy/turn_id.py::turn_field()`. Short on purpose: it keeps lines
     readable while making a per-session collision negligible.
   - **Stability.** One id per client request, generated at the request's entry
     point (`_run_chain_cycles`, `proxy_to_local`, `proxy_to_remote`, and
     idempotently at `log_request`) and **never** re-generated: it is stable
     across local↔remote fallback hops, chain-hold retry cycles, provider
     reroutes and stream start/finish. Two turns of the same session always get
     different ids.
   - **Parsing.** `log_parser` extracts it into `LogEvent.turn` on
     `stream_started`, `stream_finished`, `stream_finish_error`, `fallback`,
     `routing_skip`, `provider_context_skip`, `dispatch_denied`,
     `local_dispatch` and `ttft` events. Absent on any other kind (and on every
     pre-change rotated line), where it stays `None`.
   - **Exact attribution.** With ids present the joins are exact and no longer
     depend on ordering: `pair_ttft_to_streams()` pairs a
     `dispatch_first_byte_ms=`/`ttft_seconds=` line with the `Stream started`
     line of the same turn, `pair_stream_events()` pairs `Stream started` with
     its own `Stream finished` (busy time, decode/prefill slot-seconds), and the
     shared picker `_pick_turn_first_evidence()` lets `_attribute_fallback()`
     take the fallback/skip evidence carrying the first remote stream's turn
     even when that line was logged after it. Lines **without** ids (rotated
     logs predating the field) keep the historical per-session FIFO and
     at-or-before-the-stream / nearest-session-less-line-within-60s heuristics,
     so historical windows still analyse unchanged.
   Local `dispatch_first_byte_ms=` lines (LP-0MTSSM5SO003PKU0) parse into
   `ttft` events carrying the prefill breakdown: `ttft_ms` (dispatch → first
   byte total), `dispatch_to_first_byte_ms` (total minus queued wait),
   `queue_wait_ms`, `cache_state` and `cached_ratio`, plus `session` and
   `model` (LP-0MVJN025B001I8AL). `log_parser.pair_ttft_to_streams()` pairs
   them FIFO per session (Nth TTFT ↔ Nth `stream_started`, the same
   convention the busy-time calculation uses for start/finish pairs); streams
   without a TTFT line pair with `ttft=None` — unknown prefill, reported
   rather than dropped.
   Unparseable lines are counted and skipped, never fatal.

   **`Fallback triggered` log contract (LP-0MVMBMSWR0036RES).** The proxy
   emits one line per fallback, with the request's resolved session and a
   per-session fallback ordinal trailing the reason:

   ```text
   Fallback triggered for model=<path>, from=<provider>, to=<provider>, reason=<reason>[ limit=<n> remaining=<n> waited=<seconds>] session=<uuid|unknown> attempt=<n>
   ```

   - `session=` is the request's resolved session UUID, or `unknown` when the
     request carried none (the parser degrades `unknown` to "no session").
   - `attempt=` is the session's 1-based fallback ordinal. It keeps increasing
     across requests, so two fallbacks from the same session in the same
     second are distinguishable.
   - `limit=` / `remaining=` / `waited=` are the budget snapshot
     (`provider_budget.BudgetDecision`: `limit_rpm`, `remaining`,
     `waited_seconds`) and are emitted **only** when the reason is
     budget-driven (`provider_budget_exhausted*`). The decision itself is unchanged.
   - All evidence fields trail `reason=`, so pre-change rotated logs (no
     evidence fields) still parse: every evidence field degrades to `None`.
     Consumers that anchored `reason=` to end-of-line were updated in the same
     change.
3. **Session grouping** — a session is identified by its UUID
   (`session=<uuid>`). Per-session context/response sizes use the
   authoritative `tokens=prompt/completion/total` from `Stream finished`
   lines (payloads in logs are truncated and never used for sizes). Local
   streams report real measured usage since LP-0MVMHNVKT003PRIK (see
   [Local token reporting and the cold-cache cap](#local-token-reporting-and-the-cold-cache-cap)),
   and per-model token totals are attributed to the provider/model stamped on
   each `Stream finished` line — the one that actually served that stream —
   rather than to the session's initial provider.
4. **Local model utilization (busy time)** — local `Stream started` /
   `Stream finished` events are collected across the analysis's effective
   margin beyond the window (48h, shared with the mode timeline in step 5;
   see `MODE_TIMELINE_MARGIN`), paired **exactly by `turn=`** where the ids
   are present and per session (FIFO) for pre-change lines, clipped back to
   the window, and merged. **Busy is the union of dispatch → finish
   intervals** (LP-0MVJN9H2I00116FP): each paired stream's interval starts at
   its back-calculated dispatch time (`ttft.ts - ttft_ms/1000`, i.e. the
   prefill line's first-byte timestamp minus its measured duration) and ends
   at its `Stream finished` line, so the prefill (prompt-processing) phase is
   counted alongside decode. A stream with no first-byte line falls back to
   its decode interval (`Stream started` → `Stream finished`) and is
   attributed to the lower bound — busy is never overstated by a fabricated
   prefill. The decode-only union is retained as
   `BusyStats.decode_busy_seconds`, the labelled **lower bound** of the busy
   figure; `busy_seconds` is the labelled **upper bound**
   (`BUSY_DEFINITION = "dispatch_to_finish"`,
   `BUSY_UPPER_BOUND_LABEL`/`BUSY_LOWER_BOUND_LABEL`). All derived figures work
   on the new intervals: total compute is the sum of clipped stream durations
   (slot-seconds), peak concurrency comes from a sweep over interval
   endpoints, and the fast/cheap and hourly splits are attributed from the
   dispatch → finish union (`fast_busy_seconds`, `cheap_busy_seconds`,
   `hourly_busy`); `prefill_busy_seconds` is the wall-clock prefill span
   (upper − lower). The `--json` summary exposes the same fields under
   `local_busy` — the definition marker `"definition": "dispatch_to_finish"`,
   `decode_busy_seconds` (retained decode-only union, the lower bound),
   `prefill_busy_seconds` (prefill span, derivable from the two unions),
   `prefill_extended_streams` (how many of the in-window paired streams
   carried a measured prefill — always ≤ `streams`, because the
   margin-widened collection also carries pairs from earlier windows and
   only pairs whose clipped busy interval is counted are included,
   LP-0MVKN85WO007O00H)
   and the human labels `upper_bound_label` / `lower_bound_label` — so a
   machine consumer never has to infer the busy semantics
   (LP-0MVJNW6SN008AKH3). Every pre-change key is retained unchanged, and the
   phase split stays at `local_busy.prefill_vs_decode`. Busy seconds are attributed to **absolute** hours and
   to fast/cheap periods (slot schedule) by splitting at hour and period
   boundaries. The **Summary by hour** table (after the performance
   scorecard; LP-0MTFO210Q0044TTF, reworked by LP-0MTYAZFGN003BYQS) then
   renders one row per **absolute wall-clock hour** of the report window —
   the first/last
   rows truncated to the window edges and every hour listed even when idle —
   with a busy-% column (busy seconds ÷ window-bounded bucket duration,
   clamped to 100%), a **State** column carrying the hour's local-availability
   classification (LP-0MVKUKG3F0035I85, see below), plus seven per-hour
   activity columns counted by each event's own timestamp in the bucket:
   `Requests started` (all `Stream started`), `Local attempts` (local `Stream
   started`), `Local served` (local `Stream finished`), `Local dispatch`
   (every `[local] POST` dispatch attempt, including attempts that never
   stream), `Lease denials` (`local_dispatch_denied` refusals), `Fallbacks`
   (`Fallback triggered`), and `Local-skip` (`routing_skip_local`); a final
   totals row gives the window-level state plus the window busy totals and
   the sum of each activity column. Counting by event
   timestamp means long-running sessions contribute to every hour they touch,
   not just their first-request hour. It renders regardless of local traffic
   (busy columns read `0s` / `0.0%` when the window has no local streams;
   with no events a "No data" note is shown). Absolute-hour bucket keys keep
   the two edge partials of a window straddling an hour distinct, so no busy
   duration is double-counted and no row exceeds 100% (the previous
   hour-of-day keying collided them). Streams whose start has no paired finish are counted in
   `unfinished_streams` **only when they started inside the window or within
   `BUSY_WINDOW_MARGIN` (1h) before it**; streams started earlier are stale
   pre-window leftovers from earlier windows, tracked separately in
   `pre_window_unfinished`, and streams started after the window end belong
   to the next window (LP-0MSVRRO3L0056N6C).
   **Prefill statistics** (LP-0MVJN45LF009CO2V) are computed in the same pass
   from the local `dispatch_first_byte_ms=` events: `aggregate()` hands the
   margin-widened local TTFT events to `compute_busy_stats(ttft_events=...)`,
   which pairs them FIFO per session to the local streams and reports
   `BusyStats.prefill_stats` (`PrefillStats`). Each stream's prefill interval
   is `[ttft.ts − ttft_ms/1000, ttft.ts]`; the duration comes from
   `dispatch_first_byte_ms`, falling back to the logged
   `dispatch_to_first_byte_ms + queue_wait_ms` split and then to pairing the
   dispatch and first-byte timestamps (a non-positive pairing is not
   evidence). `PrefillStats` exposes one `PrefillSample` per stream (session,
   first-byte timestamp, seconds) plus `p10`/`p50`/`p90`/`max_seconds` and
   `total_seconds`. **Every prefill figure is slot-seconds, not wall-clock**
   (`unit`): `total_seconds` sums the per-stream durations (total prefill
   work), so it is deliberately *not* comparable with the wall-clock union in
   `BusyStats.busy_seconds`. Streams with no first-byte line are unknown
   prefill — excluded from the percentiles but retained in
   `stream_count`, so an aborted request is visible instead of silently
   dropped. A stream is attributed to the window containing its first-byte
   timestamp, and its interval is not clipped: a dispatch before
   `window_start` keeps its full duration and a first byte after
   `window_end` belongs to the next window (no double counting).
   `prefill_stats` is `None` only when the caller supplied no TTFT events.
   The `--json` summary exposes the same statistics as a top-level
   `local_prefill` object — `unit` (`slot-seconds`), `slot_seconds` (window
   total), `count` (measurable samples), `streams` (all local streams
   considered), `unknown_prefill` (streams with no observable prefill) and
   `p10` / `p50` / `p90` / `max_seconds` — with `0`/`null` values (never a
   missing key) when there is local traffic but no measurable prefill, and
   `null` when the window has no local traffic at all (matching `local_busy`)
   (LP-0MVJNW6SN008AKH3).
   **Decode statistics** (LP-0MVJNDOUU0059MMO) are computed in the same pass
   on the same paired local streams, without needing TTFT events:
   `BusyStats.decode_stats` (`DecodeStats`) holds one `DecodeSample` per
   stream whose `Stream started` (first byte) falls in the window, with the
   duration `Stream finished` − `Stream started`. Like prefill it is
   **slot-seconds, not wall-clock** (`unit`), attributed by first-byte
   timestamp and not clipped; a stream with no logged finish is unknown
   decode (excluded from the percentiles, retained in `stream_count`).
   `PrefillStats` and `DecodeStats` share the `SlotSecondsStats` base
   (samples, percentiles, `total_seconds`, `unknown_count`), so the two
   phases are directly additive: the `## Prefill vs decode` section
   (LP-0MVJNDOUU0059MMO) splits local phase slot time into prefill and decode
   as absolute slot-seconds and as a percentage of combined phase slot-time
   that always sums to 100%, with p10/p50/p90/max per phase and an explicit
   slot-seconds-not-wall-clock statement. A window with no prefill samples
   prints a named reason and points at the `## Decode speed` /
   `## Prompt eval speed` eval-timing diagnostic rather than leaving an
   unattributed blank (a window with no local traffic prints a named "no
   local traffic" reason). The same split is in the JSON summary at
   `local_busy.prefill_vs_decode`.
   **Engine cross-check** (LP-0MVNWULLI006ZYXX) validates that split against the
   engine's own accounting: `SpeedStats.engine_seconds` sums the
   Qwen-attributed, in-window `prompt eval time` / `eval time` durations
   (produced inside the same attribution loop as the speed percentiles, so the
   port rules are inherited verbatim) and the `## Engine cross-check` section
   compares them with `PrefillStats.total_seconds` / `DecodeStats.total_seconds`
   — absolute delta and percentage of the engine figure. Both sides are
   **sums of per-task durations (slot-seconds)**, never wall-clock, so neither
   is comparable with `BusyStats.busy_seconds` / `busy_pct` (a merged union)
   and no arithmetic mixes them. A phase with no engine samples (or no proxy
   samples) renders an explicit `Unavailable — <phase>: <reason>` note reusing
   the parser's named diagnostics, with `null` deltas in JSON — never a
   fabricated `0` or `100 %`. A phase whose absolute percentage delta exceeds
   `local_engine_cross_check_threshold_pct` (default 25 %, `0` disables) raises
   a warning recommendation (`medium`, `high` at twice the threshold). The
   JSON summary carries the whole comparison under the additive top-level
   `engine_cross_check` key.
5. **Fast/cheap bucketing** — a session is bucketed by the **profile active
   at its first in-window stream**, from three sources in precedence order
   (LP-0MVKSXXIR006OBI2):
   1. **Mode timeline** (historical windows) — reconstructed from the
      `Mode scheduler: applied scheduled mode <mode>` lines parsed in step 2
      plus the manual-switch marker `Grandfathering: enabled; other-mode
      config ... (current=<mode>)` (a `POST /admin/set-mode` manual switch
      restarts the proxy and logs the actually-active mode this way, without
      an applied-scheduled-mode line; LP-0MT1EE315007AKXG) — so a window
      crossing the 01:00/10:00 mode transitions, or containing a manual
      switch, splits fast vs cheap correctly even when the analysis itself
      runs in fast mode. The mode timeline is built with a 48h margin beyond
      the window (a single streaming pass also serves the busy-time pairing),
      so the nearest prior transition is always available. The bucket label is
      the mode name, and the slots / per-period ctx come from that mode's
      config profile (`config-fast.yaml`: 3 slots @ 131072; `config-cheap.yaml`:
      2 slots @ 262144) — the CSV `slots`/`ctx_size` columns and the report's
      per-slot context figures reflect the profile that was actually active.
      These are ARCHIVED windows: the per-mode profiles are retired
      (LP-0MVDT94F0003VHUA), so current windows use the single
      `session_slot_pool_size` value instead, and a single-slot deployment
      would report 1 slot rather than 2 — the report has no fixed slot count.
      This source **wins** whenever the logs carry the evidence, so archived
      windows keep their historical attribution.
   2. **Priority window** (the current deployment) — the fast/cheap mode
      schedule was retired (LP-0MVDT94F0003VHUA); cheap semantics now come
      from `server.priority_window`, which caps every request to `low`
      priority inside its local-time window. When no mode transitions exist,
      that window is the fast/cheap schedule: traffic inside it is **cheap**,
      traffic outside **fast**. `start`/`end` are inclusive/exclusive local
      times and `start > end` wraps past midnight (e.g. `22:00`–`06:00`,
      split into two cheap segments); `enabled: false` attributes no cheap
      time at all. The profile's slots/ctx still come from the unified
      config, so only the time axis is re-labelled.
   3. **Slot schedule** (legacy fallback) — bucketing from the analysis-time
      config's `slot_schedule` entries by slot count; nothing is hardcoded.
   The report's `## Priority window timeline & restarts` section names which
   source applied, so the attribution is auditable (a retired mode schedule
   with a `server.priority_window` source shows the window bounds; a window
   with mode evidence states that the priority window was not applied).
6. **Total tokens** — a `## Total tokens` section rendered **immediately before**
   `## Fallback reasons` in every run, including zero-traffic windows (shows
   `0` counts with a `_No tokens in window._` note for the by-model table).
   Totals are `Input (prompt) + Output (completion)` summed from the
   authoritative `tokens=prompt/completion/total` on `Stream finished` lines
   (never payload truncation), with a top row for Input / Output / Total
   (absolute + % of grand total), a fast vs cheap sub-table (absolute +
   % of total per bucket; bucketing follows the same three-tier fast/cheap
   logic (mode timeline → `server.priority_window` → slot schedule),
   unattributed streams excluded or documented), and a by-model
   sub-table (one row per `provider/model`, absolute + %, sorted by Total desc;
   unknown provider/model renders as the `(unknown)` placeholder). The section
   also states the **measured-usage coverage** — how many `Stream finished`
   lines carried `tokens=` and how many did not, split by provider — so
   "size unknown" is visible instead of being silently counted as zero
   (`streams_with_usage` / `streams_without_usage` /
   `streams_without_usage_by_provider` in the JSON summary). Terminal lines
   with no usage carry `tokens=missing` (LP-0MVMBM6N400541EH), and the
   per-session counts also appear as the `Streams without usage` column of the
   **Per-session coverage** table in *Local model usage by session* (next to
   the `Context size at fallback` figure whose `n/a` it explains) and as
   `streams_with_usage` / `streams_without_usage` in the per-session CSVs.
7. **Recommendations** — rule-based heuristics, each citing the data that
   supports it (see below). One rule is an invariant rather than a heuristic:
   **no recommendation ever advises raising the local context size**
   (LP-0MW2BD6G8001E960). The context is bounded by the model and the
   hardware, so the large-context rules name prompt compaction, slot-count
   rebalancing within the fixed total, and the by-design remote bypass
   instead; `recommendations.FORBIDDEN_CTX_ADVICE` is the single list
   `tests/test_no_ctx_size_advice.py` pins that to, covering both generated
   advice and the documentation.
8. **Error taxonomy** — error events (`Stream finished: reason=error`,
   `Stream error:`, `slot_save failed`, `backend_retry`, `[remote] upstream
   error`, and the typed deterministic-400 lines `Deterministic client
   error:` / `Session wedged:`) are parsed in the same streaming pass,
   collected per window, and rendered into the report's **Error analysis**
   section (taxonomy table
   **with a Status column** for upstream HTTP errors, plus a
   **Root-cause breakdown** table for stream errors, an
   **Upstream HTTP error breakdown by status** table, and a
   **Provider/model breakdown** table) plus `errors.csv`/`errors.json`.
   Provider/model attribution is best effort: `Stream finished: reason=error`
   and `Stream error:` lines carry `provider=`/`model=` directly; `slot_save
   failed` is always the local llama-server (provider `local`, model not in
   the line); `[remote] upstream error` carries only a target URL so the
   provider is inferred from the endpoint (e.g. `opencode.ai/zen/go` →
   `opencode-go`, `opencode.ai/zen` → `opencode`, `api.deepseek.com` →
   `deepseek`, `models.inference.ai.azure.com` → `github`; unknown endpoints
   fall back to the bare hostname) and the model is unknown; `backend_retry`
   carries neither. The typed deterministic-400 lines carry
   `provider=`/`model=`/`session=` directly and are counted as their own
   categories: a `Deterministic client error:` or `Session wedged:` line
   never increments the provider-exhaustion count, and an `All providers
   exhausted` line never appears in either category
   (LP-0MW959HRZ00231FN AC3). Undetermined values render as `-` in the
   report and `(unknown)` in JSON. Upstream HTTP errors are **broken out by HTTP status
   code** (one taxonomy row per status, one recommendation per status) so
   429 rate-limit events and 402 balance events are never conflated. The
   `errors.json` artifact includes `upstream_by_status` and
   `upstream_by_status_provider` keys. Remediation recommendations
   (recovery-first, informative-error, local context pressure, per-status
   upstream remediation) are generated from these events and link to the
   relevant work items. The **Server-side compaction** section (LP-0MTHCTLAF00147IT) is
   rendered immediately after the Session summary whenever the window has
   compaction telemetry (and otherwise as a "No compactions observed in
   window" note). It covers Total / Fast / Cheap split (using the
   compaction event's own `mode` field, aligned with session bucketing),
   compact vs remote_with_guidance vs backstop action split, dry-run
   (`dry_run=true`) vs live (`dry_run=false`) labelling, token/turn
   economics (avg pre_tokens → post_tokens → tokens saved, avg
   turns_summarized), and fallback-avoidance impact (compacted sessions that
   stayed local vs still fell back, plus an estimate of avoided
   `large_context_bypass`/`context_too_large` fallbacks via the effective
   large-context warm threshold; dry-run estimates are labelled
   "would-have-avoided" to avoid overstating). The `--json` summary
   includes a `compaction` object (see [Outputs](#outputs)).
9. **Decode/prompt-eval speed** — llama-server eval-timing lines
   (`eval time = <ms> ms / <n> tokens (<x> tok/s)` and `prompt eval time =`)
   are streamed from `llama-server.log*`, filtered to the Qwen child port
   (discovered per file from the `name=Qwen on port <port>` spawn line;
   the port changes on every restart). A current llama-server build interposes
   `<sec>.<msec>.<usec> I slot print_timing: id N | task N |` between the
   `[<port>]` prefix and the timing body; that prefix is tolerated (it may
   contain no `=`) while the body still anchors at end of line, so
   `slot print_timing` lines without a timing body and `total time` lines stay
   unparsed (LP-0MXHNBS2S009WCPA). Rotation is recognised in both
   schemes: numbered in-process rotations (`llama-server.N.log`) and the
   logrotate daily archives (`llama-server.log-YYYY-MM-DD`), decompressing
   `.gz` transparently. When rotation splits the Qwen spawn line away from a
   child log, the port is **inferred** from the single, otherwise-unannounced
   port carried by that file's eval lines (ports announced for other models,
   e.g. `name=mxbai-embed on port N`, are excluded); a file whose port stays
   ambiguous is skipped with a named reason. Samples are bucketed Total /
   Fast / Cheap with the same three-tier fast/cheap attribution as the
   session tables (mode timeline → `server.priority_window` → slot schedule)
   and summarised as median / p90 / p10 tok/s. Because llama-server.log lines
   carry no timestamps, each sample is bucketed by its log file's last-write
   time (approximate; documented in the report). An empty window is
   **self-diagnosing**: the section prints
   the log directory scanned, the files scanned, the eval lines matched and
   a named cause — `format drift` (timing-like text present but no supported
   line shape parsed; a sample offending line is quoted), `verbosity/build`
   (no `eval time` lines in the files at all), `rotation` (files outside the
   window), or `attribution failure` (Qwen port undeterminable) — instead of
   an unattributed blank (LP-0MVJNIZRO008S031,
   LP-0MXHNBUPY009OZBO). The same context is in the `--json` summary under
   `decode_speed` / `prompt_eval_speed` (`log_dir`, `files_discovered`,
   `files_outside_window`, `files_unrecognised`, `qwen3_ports`,
   `eval_lines_total`, `eval_lines_matched`, `file_diagnostics`, and
   `empty_window_reasons` when the window is empty). The per-session CSV
   `decode_tok_s` column is derived from proxy.log instead (local completion
   tokens ÷ local active span) and stays empty when not derivable. The same
   attribution loop also sums the per-kind **engine seconds**
   (`SpeedStats.engine_seconds`, from `prompt_eval_seconds` /
   `decode_seconds`) for the `## Engine cross-check` section
   (LP-0MVNWULLI006ZYXX) — the engine's own per-task duration totals, summed
   (never wall-clock) and therefore comparable with the proxy's phase
   slot-seconds but not with `busy_seconds`.

### Local token reporting and the cold-cache cap

Local streams report **measured** usage since LP-0MVMHNVKT003PRIK. Before that
change, 0 of ~225 local `Stream finished` lines in a 24h window carried
`tokens=`, so local prompt sizes were unknown, the per-model token table
attributed local tokens only via sessions whose *initial* provider was local,
and the usage-driven cache-credit path (`update_cached_ratio` /
`record_prompt_prefix` in `proxy/provider.py`) could never fire for local.

The proxy now adds `stream_options: {"include_usage": true}` to local
streaming requests, so llama-server returns its OpenAI-compatible `usage`
block (`prompt_tokens`, `completion_tokens`, `total_tokens`,
`prompt_tokens_details.cached_tokens`). Two log-format details matter when
reading the logs:

- llama-server emits the usage block in a **separate chunk after** the
  `finish_reason` chunk, so the proxy defers the `Stream finished` line by one
  chunk and emits it as
  `Stream finished: reason=<r> tokens=<p>/<c>/<t> session=<uuid> provider=local model=<m>`.
  A stream that never delivers usage (client disconnect, aborted prefill)
  still logs exactly one terminal line, marked `tokens=missing`.
- **`tokens=missing` (LP-0MVMBM6N400541EH).** When a terminal stream reports no
  usage at all, the `Stream finished` line carries `tokens=missing` in the
  position where `tokens=<p>/<c>/<t>` sits — e.g. `Stream finished:
  reason=stop tokens=missing session=<uuid> provider=local model=<m>`. The
  marker is emitted from the same code path as the counted field
  (`proxy/proxy/router_helpers.py`: the deferred-finish flush at `[DONE]` /
  end-of-stream, the immediate finish-chunk emit for providers that never
  report usage, and the buffered `stream=false` reply), so "no data" is
  distinguishable from "zero tokens" instead of the field silently vanishing.
  It never overrides real usage: a present `usage` block still logs
  `tokens=<p>/<c>/<t>` unchanged. Consumers matching
  `tokens=(\d+)/(\d+)/(\d+)` simply do not match the marker (verified for
  `scripts/idle_admit_impact.py`, `scripts/slot-persistence-correlate.py`,
  `proxy/scripts/analyze_context_distribution.py` and
  `proxy/scripts/run_compaction_experiment.py`), and the analyser records it as
  `usage_missing=True` on the stream-finished event. Those streams are counted
  (`streams_without_usage`, window level and per session) and excluded from
  every token/context figure rather than treated as zero — which is why a
  session's `Context size at fallback` can render `n/a`, and the *Per-session
  coverage* table carries its `Streams without usage` count so that `n/a` is
  explained by the logs rather than being an unexplained gap.
- When the client did not ask for usage itself, the usage-only chunk is not
  forwarded, so the client-visible SSE stream is unchanged. Buffered
  (non-streaming) local replies log the same terminal line with an extra
  `stream=false` marker; it carries measured tokens but is **not** paired with
  a `Stream started` (there is none), so it never perturbs busy/decode/first-byte
  statistics.

**Cold-cache cap semantics.** Two independent limits guard local routing
(`_should_skip_local` in `proxy/provider.py`):

- the **cold cap** (`local_large_context_cold_cache_threshold`, 38K by default)
  bounds the **new (uncached) tokens** — `new_tokens = estimated_tokens ×
  (1 − cached_ratio)`. With a measured previous turn, `cached_ratio` reflects
  the reusable prefix, so a 40K-total turn whose only ~10K tokens are new is
  still admitted;
- the **warm cap** (`local_large_context_warm_cache_threshold`) bounds **total
  context** regardless of cache warmth, and the per-entry
  `max_context_tokens` can only tighten it.

Measured usage makes the first limit honest: a turn whose measurement is
missing is priced as fully cold (`cached_ratio = 0.0`), which is what pushed
large-context sessions permanently onto remote providers.

### GPU computing from power (Prometheus)

The **Local model utilization** table's busy figures are derived from proxy logs
(the dispatch → finish slot union) — that is `local_busy`, the capacity and
contention figure. Alongside them, when GPU telemetry is reachable, the report
adds the **GPU computing — attributable (power ≥ 90 W and a busy local slot)**
row and exposes the same data under `--json`'s `gpu_busy` key. This row is the
**one reported GPU-activity measure** of the doctrine in
[monitoring/README.md](../../../monitoring/README.md#one-reported-gpu-activity-measure):
the attributable `gpu:computing_workload:bool` share produced **only** by
`scripts/gpu_utilisation.py` and consumed here, never re-derived. It measures
*our local model's* GPU work — power ≥ 90 W **and** ≥ 1 busy local slot — not
any arbitrary consumer's, and it does **not** depend on the proxy's
stream-lifecycle logging for its numerator. It is not slot occupancy either:
the log-derived `local_busy` remains the capacity/contention figure gates quote
(see
[Which busy figure is authoritative for decisions](#which-busy-figure-is-authoritative-for-decisions)).

Why power rather than `gpu_busy_percent`: on this Strix Halo APU that counter
is a **two-state detector, not a percentage** — its step sits at **~30 W** (it
reads 1–10 % below 30 W and 92–99 % from 30 W upward). That step is *below* the
idle-with-display band (p50 45 W), so idle-with-context and computing both read
~99 % and the counter **inverts** across exactly the band that matters:
re-measured 2026-11-06 on kernel 7.0.0-38 it read 99.2 % at 40–60 W (idle with a
display) against 98.7 % at 90–100 W (computing) (LP-0MW5K7WKZ005VJXA; supersedes
the retired 20 W latch claim of LP-0MS9GA6QL007XTBP and LP-0MVSQQO910077LYL). It
is not a utilisation signal. AMD's own tooling is not an alternative either:
`amd-smi` reports `N/A` for usage/power/clocks/energy on this APU, and
`amdtop`/`rocm-smi` display the very same counter (see
[monitoring/README.md](../../../monitoring/README.md), *Why not `amd-smi`,
`rocm-smi` or `amdtop`?*, which carries the measurement, the pre/post-reboot
comparison and the PromQL recipe that recomputes every band). Power draw
discriminates
cleanly (idle ~10–15 W, computing ≥ 90 W), and the `gpu:computing_workload:bool`
recording rule (power ≥ 90 W **and** `llama_slots_busy ≥ 1`) is evaluated by
Prometheus every **15 s** from the node_exporter hwmon and proxy slot series.
Over the window, `scripts/gpu_utilisation.py` classifies **every expected
instant on a 15 s grid** as `computing`, `idle` or `unknown`: an instant is
observed only when a sentinel proves the sampling pipeline was alive there
(`up{job="llama-proxy"}`, `up{job="node-exporter"}` or a fresh
`llama_slots_sample_timestamp_seconds` heartbeat) **and** the rule has a
sample; the remainder is `unknown`. Absence is never folded into `idle` and
never into the numerator, so a monitoring gap cannot inflate the figure (a
rolling average over only the present samples would). The three shares
therefore cover the window exactly — `computing_seconds + idle_seconds +
unknown_seconds == window_seconds` and the percentages sum to 100 %.

- The figure measures **our local model's GPU work** (power ≥ 90 W **and** a
  busy local slot), not any GPU consumer's; the scope is named in the scorecard
  label and the row's note. The retired power-only `gpu:computing:bool` share is
  no longer reported as a GPU-usage figure anywhere.
- **Per hour as well as per window.** The same computation is bucketed by
  absolute hour in Python (no second PromQL aggregation) and rendered in the
  **Summary by hour** `GPU computing (attributable)` column, so the scorecard
  and the hourly table can never disagree; an hour with no observed instants
  reads `unknown`, never a fabricated `0 %`.
- The 15 s cadence is comfortably finer than the workload timescales (median
decode 2.4 s, worst prefill 108 s), so sub-15-second sampling would add no
accuracy; a short task inside one sample fills the whole instant, so no
surface claims sub-15-second precision.
- The row is **best-effort**: if Prometheus is unreachable the query returns
  `None`, the row is omitted from the report (and every hourly cell reads
  `unknown`), and `--json`'s `gpu_busy` is `null`. A report run never fails
  because monitoring is down. A window with **no observed instants at all**
  keeps that same "no row" behaviour rather than reporting a fabricated
  `0 %`; a partially observed window keeps the row and names its `unknown`
  share.
- The `gpu_busy` block carries `computing_fraction` (0–1), `busy_pct`,
  `busy_seconds`, `idle_pct`, `idle_seconds`, `unknown_pct`, `unknown_seconds`,
  `total_seconds`, a `coverage` block (`expected_samples`, `observed_samples`,
  `computing_samples`, `idle_samples`, `unknown_samples`), the three
  `shares_pct` values, `hourly` (one entry per absolute hour: `attributable_pct`
  is `null` for an unobserved hour, with its own `coverage` block) and
  `smoothed_power` — 1-minute means of the producer's 15 s power series, for
  warm-up/cooldown context.

#### Which busy figure is authoritative for decisions

**Decisions use the log-derived `local_busy` figure** — the
`Busy time — upper bound (dispatch → finish)` row and `--json`'s `local_busy`
key (the dispatch → finish slot union defined under
[How it works](#how-it-works) step 4). Gates, alerts and threshold
comparisons quote *that* number: it is the only figure measuring
**proxy-served** local work (slot occupancy, queued time included), so it is
what "how busy was the local model?" means when deciding whether local
capacity is contended (e.g. the `> 60 %` local-busy gate).

The one reported GPU-activity measure is the attributable
`gpu:computing_workload:bool` share produced **only** by
`scripts/gpu_utilisation.py` (the doctrine in
[monitoring/README.md](../../../monitoring/README.md#one-reported-gpu-activity-measure));
the report's `gpu_busy` row **is** that measure — not a derivation of it — and
`llama_slots_busy` is the rule's input. The two `--json` keys state their scope
in one sentence each:

- `local_busy` — the log-derived `dispatch → finish` slot-union share measuring local capacity/contention (the figure gates and alerts quote), not a GPU measurement.
- `gpu_busy` — the attributable `gpu:computing_workload:bool` share (power ≥ 90 W and a busy local slot) measuring our local model's GPU work, not slot occupancy.

**The attributable share answers the GPU question; `local_busy` answers the
capacity question.** "How much of the window did our slots keep the GPU
computing?" is `gpu_busy`; "was local capacity contended?" is `local_busy`.
Neither is a substitute for the other, and no gate or alert may quote the
attributable share as the busy %.

The two figures legitimately diverge by design — see [Why the two figures
diverge](#why-the-two-figures-diverge) for the causes (single source; not
repeated here).

#### Why the two figures diverge

The log union measures *slot occupancy* (including queued time and excluding
any work the proxy did not log); the attributable share measures when the
*hardware* actually computed on **our** slots. A persistent gap between them
usually means log
gaps, unfinished streams, or gpu work outside the proxy's slot accounting, so
the same window can legitimately report `local_busy` 12.6 % next to an
attributable share on a different scale — and only the former answers whether
local capacity was contended.

## Contention-queue Prometheus series (LP-0MVWPJW2700966ZU)

The nightly report's queue evidence is retrospective: the `queue_wait_ms` split
in the prefill breakdown and the `fallback_after_queue` reason are computed
from the *logs* of a finished window (`docs/dev/single-slot-impact.md` §6,
uncovered gap E6). At a single slot a filled queue is the primary cost centre,
so the proxy also publishes the same three quantities **live** from
`proxy/proxy/metrics.py`, updated at the contention queue's own admit / wait /
drop points:

| Series | Type | Meaning |
|---|---|---|
| `proxy_contention_queue_depth` | gauge | requests currently waiting in the local contention queue |
| `proxy_contention_queue_wait_seconds` | histogram | elapsed wait per completed wait, admitted **and** timed-out |
| `proxy_contention_queue_loss_total{reason}` | counter | requests dropped by the queue (depth cap / wait-budget expiry) by canonical fall-through reason |

The `reason` label reuses the report's canonical vocabulary, so a live alert
and the nightly report speak the same language:

- `fallback_after_queue` — the wait budget expired, or the depth cap refused to
  enqueue the request at the concurrency limit.
- `local_lease_active` — a lease-protected slot did not free within the budget.

The live series and the report are complementary, not redundant: the report
answers *how much queue time did this window accumulate, per session*, while
the counter answers *is a queue dropping requests right now*, which a nightly
window cannot. A missing series reads as no queue activity (the proxy publishes
the gauge to zero on every dequeue). See
[monitoring/README.md](../../../monitoring/README.md) for the PromQL examples.

## Prefix-reuse and slot-steal Prometheus series (LP-0MVWPK2VH008YWBD)

E7 of `docs/dev/single-slot-impact.md` predicts that at one slot every session
maps to slot 0, so each session switch evicts the previous prefix (the recorded
`95 %` steal rate that the same report's §5.8 requires be re-measured). Before
this change no metric recorded the **cause** — prefix reuse vs steal — so the
only evidence of thrash was a rising `prefill_slot_seconds` per served turn,
which a decode-side or prompt-size change could mimic. The proxy now publishes
the cause directly, from `proxy/proxy/metrics.py`:

| Series | Type | Meaning |
|---|---|---|
| `llama_prefix_cache_reuse_total{outcome}` | counter | served local streams by measured prefix-cache reuse outcome (`reused` = at least one `prompt_tokens_details.cached_tokens`; `cold` = none) |
| `llama_slot_steal_total{reason}` | counter | slot steals/evictions — a resident KV prefix discarded when the slot changes hands — by the eviction `reason` the save/restore path already uses (`proxy.admission_events.EVICTION_REASONS`) |

**How a single-slot regime shows up.** Two things move together and only in the
thrashing direction:

- the `reused` share of `llama_prefix_cache_reuse_total` **collapses** — with
  one slot and two interleaving sessions, almost every served stream is `cold`
  because the previous session's prefix was evicted before it could be reused;
- `llama_slot_steal_total` **rises per 100 local turns** — every session switch
  at pool size one is a handover that discards a resident prefix, so the steal
  rate approaches the switch rate rather than staying near zero (the two-slot
  baseline, where each session owns its own slot and steals nothing).

A missing series reads as no activity: the counters are only created when
`prometheus_client` is available, and an unmeasured stream (no usable
`prompt_tokens`) increments nothing — an absent measurement is never counted as
`cold`, so a reporting gap cannot be mistaken for thrash.

### Pre-registered steal threshold (committed with the counters)

The decision rule below is committed in the **same** change that lands the
counters, i.e. before any measurement window is read, so the eventual verdict
cannot be retrofitted to the data. The rule may be tightened after the fact but
**not loosened**. Steal is **real** when either condition holds in the window:

- **(a)** `≥ 5` steal events per 100 local turns; or
- **(b)** measured aggregate prefix reuse `≤ 50 %` for prompts `> 20,000` tokens.

Condition (b) must be **sustained across at least two sessions sharing a pool of
one** in the same window — a single session cannot demonstrate a steal, because
it never evicts another session's prefix.

The reproducible queries (Prometheus, 24 h window):

```promql
# Share of served local streams that reused any prefix (1 = all reused).
sum(increase(llama_prefix_cache_reuse_total{outcome="reused"}[24h]))
  / clamp_min(sum(increase(llama_prefix_cache_reuse_total[24h])), 1)

# Steal/eviction events per 100 local turns (local turns = every counted stream).
100 * sum(increase(llama_slot_steal_total[24h]))
  / clamp_min(sum(increase(llama_prefix_cache_reuse_total[24h])), 1)
```

`./scripts/slot_steal_verdict.py --window-end "2026-12-11 00:00" --json`
computes both figures over one exact 24 h window, prints the per-reason steal
split, and evaluates the two conditions below: its `increase`-based expressions
are the executable form of the queries above, and its pinned constants are
these thresholds (values unchanged, and neither side may be loosened).

The size-filtered ratio for condition (b) (`prompts > 20,000` tokens) is not on
the live counter — it carries no prompt-size label, to keep cardinality flat —
and the nightly report's `prompt_cache_hit_ratio` is **not** it either: that
metric is a median over *every* prompt size. Reproduce the size-filtered figure
in one command:

```bash
./scripts/size_filtered_prefix_reuse.py \
    --since "2026-12-10 00:00" --until "2026-12-11 00:00" --json
```

It filters the per-dispatch `dispatch_first_byte_ms` lines on their
`estimated_tokens` estimate (strict `> 20000` by default; `--inclusive` selects
`>=`), records the aggregate **measured-ratio** reuse
`sum(prompt_tokens × measured_ratio) / sum(prompt_tokens)` — applying the same
`window_cached_ratio` / `cached_ratio` provenance rule as the nightly metric, so
a predicted or unrecorded ratio is excluded rather than read as cold — and
prints the sample count, `sessions_in_cohort` and the per-session breakdown.
`condition_b.status` is `demonstrated` only with at least two sessions in the
cohort, and `n/a` (never `0 %`) for an empty cohort.

The same command cross-checks the whole-window logged stream reuse against
`llama_prefix_cache_reuse_total{outcome="reused"}` over the identical window,
reporting the divergence against a stated tolerance — or an explicit
unavailability reason — and never reconciling the two silently. The report's
`local_eviction` records remain the log-side equivalent of
`llama_slot_steal_total` (same reason vocabulary, same eviction chokepoint).

> **Verdict status.** The verdict itself is recorded on LP-0MVWPK2VH008YWBD once
a pool-of-one window of at least 24 h exists. It cannot be produced from the
shipped two-slot geometry, where a steal is structurally rare.

## Slot save/restore persistence series (LP-0MW3GKZDW000WSKV)

The failure *cause* of a lost warm prefix is split between the steal half above
(who evicted it and why) and this half: did the save/restore itself fail, and
was it actually attempted? Before this change a failing
`slot_save`/`slot_restore` degraded silently into a full cold re-prefill — the
only evidence was a WARNING log line that a nightly report might fold into an
aggregate. The proxy now counts the persistence failure surface from the real
save/restore paths (`proxy/proxy/session.py`: `_call_slot_endpoint` records
every issued attempt and every failure; `_slot_in_failure_cooldown` records
each circuit-breaker skip), from `proxy/proxy/metrics.py`:

| Series | Type | Meaning |
|---|---|---|
| `llama_slot_persistence_attempts_total{action,outcome}` | counter | slot save/restore HTTP attempts actually issued, by `action` (`save`/`restore`) and `outcome` (`success`/`failure`) |
| `llama_slot_persistence_failures_total{action,cause}` | counter | failed save/restore calls by `action` and `cause` — the exception class name (`ReadTimeout`, `PoolTimeout`, ...) or `http_<status>` for a non-200 response, exactly the cause the failure log line already carries |
| `llama_slot_persistence_cooldown_skips_total{slot}` | counter | save/restore calls suppressed by the per-slot circuit breaker (`session_slot_max_consecutive_failures` / `session_slot_failure_cooldown_seconds`), by slot — so a slot stuck in cooldown is visible in `/metrics` without raising the log level |

Reading the surface together:

- a **rising `cooldown_skips_total{slot}`** means the breaker is protecting a
  wedged slot — persistence is deliberately off for that slot until the
  cooldown lapses; it is not a per-request failure, but it *is* the only signal
  that requests are re-prefilling cold while the slot recovers;
- a **rising `failures_total{action,cause}` with no matching cooldown skips**
  means the same cause keeps failing without tripping the breaker (below
  `session_slot_max_consecutive_failures` consecutive failures, or failures
  spread across slots), i.e. the GPU is degrading, not wedged;
- `attempts_total{outcome="failure"}` never exceeds
  `attempts_total{outcome="success"} + attempts_total{outcome="failure"}`
  summed with the skips' complement — an attempt that never happened is a
  cooldown skip, never a "phantom failure".

The counters are only created when `prometheus_client` is available; a missing
series reads as no persistence activity. Per-slot `cooldown_skips_total{slot}`
has one series per slot id that actually tripped — the slot pool is small and
bounded, so cardinality stays flat.

Example PromQL (24 h window):

```promql
# Save failure rate by cause over the window.
sum(rate(llama_slot_persistence_failures_total{action="save"}[24h])) by (cause)

# Share of save attempts that failed (per-slot cooldown aside).
sum(rate(llama_slot_persistence_failures_total[24h]))
  / clamp_min(sum(rate(llama_slot_persistence_attempts_total[24h])), 1)

# Slots currently suppressing persistence (circuit breaker engaged).
sum(increase(llama_slot_persistence_cooldown_skips_total[10m])) by (slot) > 0
```

## Legacy reason normalisation

The parser maps legacy reason spellings to their current names so historical and
current windows report one label (``_normalize_reason`` in
``log_parser.py``):

| Legacy (rotated logs) | Current |
|---|---|
| `warm_cache_bypass` | `context_too_large` |
| `rate_limited` (prefix) | `provider_budget_exhausted` (variant suffixes preserved: `_after_wait`, `_waiters`, `_disconnect`, `_waited`) |

`rate_limited*` was renamed to `provider_budget_exhausted*`
(LP-0MVMBM8YS003Y2JG) because operators and tooling misread it as an upstream
rate-limit rejection; it is the proxy's own pre-flight request-budget skip on a
healthy provider (see [Interpreting the report](#interpreting-the-report)).

## Interpreting the report

- **Residency retention effectiveness** — the `## Residency retention
effectiveness` section (after `## Residency-aware admission`) is the
**scorecard for the residency-retention change**: each field reads this
window against the pre-change baseline (see the dedicated section above). A
rising measured-ratio share, rising resident admits, and falling evicted
denials / within-budget refusals / `resident_prefix_insufficient` skips mean
retention is working; a non-zero post-acceptance-eviction or wasted-prefill
figure is a defect signal, never a trend.
- **Session classification**: local-only vs fell back (local → remote) vs
  remote-only (never used local). A high remote-only share with
  `context_too_large` reasons usually means routing thresholds are too low
  for the context sizes being routed.
- **Fallback reasons**:
  - `local_concurrency_limit` / `local_lease_active` / `slot_exhaustion` →
    slot pool contention → raise `session_slot_pool_size` or the
    `slot_schedule` slot counts (keep llama-server `--parallel` aligned).
  - `large_context_bypass` → prompts exceed the large-context routing
    thresholds / per-slot context. **The context ceiling is fixed by the
    model and the hardware available, so no recommendation advises raising
    it** (LP-0MW2BD6G8001E960): the levers are client-side prompt compaction,
    slot-count versus per-slot-context rebalancing within the fixed total, and
    accepting the remote bypass for genuinely oversized prompts.
  - `context_too_large` (legacy `warm_cache_bypass` in rotated logs) →
    estimated context exceeds the per-slot hard cap → the same fixed-ceiling
    levers; prompts above the ceiling are served remotely by design.
  - `provider_budget_exhausted` (legacy `rate_limited*` in rotated logs
    predating LP-0MVMBM8YS003Y2JG) → the proxy's own per-provider RPM
    budget (`rate_limit_rpm`) was exhausted before dispatch, so the request
    passed to the next provider. It is *pacing, not an upstream 429* → if
    the volume is unwanted, raise that entry's `rate_limit_rpm` or reorder
    the chain (raising the local context size does NOT help, and is not
    possible: the ceiling is fixed by the model and the hardware).
  - `HTTP 4xx/5xx`, `empty_response`, timeouts → remote provider issues
    (credentials, rate limits) — not slot-related.
- **Provider context skips** (`routing_skip_provider_context`): a remote
  entry's `max_context_tokens` ceiling was exceeded by the estimated prompt,
  so that provider was skipped **for this request only** (no cooldown, no
  failure-domain exclusion, no usage-limit reset). Read the dedicated section
  as a chain-cost signal, not an outage: the request was still served, but each
  skip walked the chain further. The `limit` column names the ceiling that was
  hit, so a provider whose limit explains most skips is the one to raise (or
  reorder behind a larger-context entry); a ceiling that is low relative to the
  sessions' peak context overlaps the `context_too_large` /
  `large_context_bypass` advice above (same size problem, remote side). A
  session whose own provider-context skip precedes its first remote stream is
  attributed that skip (`fallback_reason=provider_context_exceeded`) unless it
  also logged a `routing_skip_local` line, which takes precedence.
- **Context pressure**: sessions whose max context approaches
  `local_model_ctx_size / slots` can force `large_context_bypass`. The
  ceiling is fixed by the model and the hardware, so the remedy is prompt
  compaction or slot-count rebalancing, never a larger context.
- **Decode speed / Prompt eval speed**: when these sections are empty, read
  the **Why no eval-timing samples** block rather than assuming a data
  problem: `format drift` means timing-like text is present but matches no
  supported line shape (the log format changed; a sample offending line is
  quoted — this is a parser problem, not missing output),
  `verbosity/build` means the files were read but carry no
  `eval time` lines (llama-server log verbosity or build flags), `rotation`
  means every `llama-server*` file falls outside the window (retention/-
  rotation too aggressive for the window), and `attribution failure` means
  the eval lines exist but no Qwen child port could be determined (an
  ambiguous or non-Qwen port). The block always names the log directory,
  the files scanned and the eval lines matched.
- **Local model utilization**: busy time is the share of the window with at
  least one local slot occupied **from dispatch to finish** (prefill +
  decode, LP-0MVJN9H2I00116FP); the retained decode-only figure is its
  labelled lower bound, and a stream with no first-byte line never inflates
  it. This is the **decision figure** — gates and alerts quote it, not the
  attributable GPU `gpu_busy` row (see [Which busy figure is authoritative for
  decisions](#which-busy-figure-is-authoritative-for-decisions)). The **Prefill vs decode** section then splits the *phase* slot time
  into prefill (dispatch → first byte) and decode (first byte → finish) as
  slot-seconds and as a share of combined phase slot time (always 100%
  together, LP-0MVJNDOUU0059MMO) — read it for where slot time goes (prefill
  rarely dominates at 46% local occupancy, but it does on large cold
  prompts), not for window occupancy: phase slot-seconds sum per-stream
  durations and are not comparable with the wall-clock busy %. **Engine
  cross-check** then validates that phase split against llama-server's own
  per-task eval durations (LP-0MVNWULLI006ZYXX). Read a divergence as a
  *direction*, not a defect: **proxy above engine** means the proxy accounted
  for phase time the engine never (fully) performed (queueing, retries,
  cancelled work), while **engine above proxy** means unattributed local
  traffic (unlogged or partially-logged streams, or eval lines whose proxy
  events fell outside the window). Two caveats always apply: (a) both figures
  are sums of durations (slot-seconds), never wall-clock, so neither is
  comparable with `busy_seconds`/`busy_pct`; and (b) llama-server lines carry
  no timestamps, so a window much shorter than the live `llama-server.log`
  compares an in-window proxy figure against the file's whole span and shows
  engine ≫ proxy as a windowing artefact. Absolute percentage deltas above
  `local_engine_cross_check_threshold_pct` (default 25 %, `0` disables) raise a
  warning recommendation. A low busy % with high fallback volume
  means the router is diverting requests before they reach local (see
  fallback reasons), not that local is underprovisioned. The **Summary by
  hour** table (immediately after the performance scorecard) shows per-hour
  busy % and per-hour
  activity across exactly the report window (idle hours included), so a
  glance at the hourly pattern correlates demand with provider usage and
  shows when local was saturated vs idle; the totals row gives the
  window-wide busy % and the summed activity counts. `context_too_large`
  is the largest lever: despite the legacy name (`warm_cache_bypass`), it
  fires when the *estimated context* exceeds the effective warm-cache
  threshold (the per-slot clamp,
  `local_model_ctx_size // slots - headroom`, inflated by
  `token_estimate_multiplier`), so large-context sessions never reach local.
  Concurrency bursts beyond `session_slot_pool_size` show as
  `local_concurrency_limit` / `local_lease_active` fallbacks. Note the
  slots-vs-context trade-off: more slots shrink per-slot context and *raise*
  bypass volume. The total context is capped by the model and the hardware
  available, so this is a rebalancing decision, never an increase.
- **Hour state (local availability)**: the **State** column of **Summary by
  hour** answers "was the local model *idle*, or *unable to serve*?" — a
  question busy-% cannot answer, because busy is computed only from paired
  `Stream started`/`Stream finished` events, so an hour where work never
  yields a first byte renders as `0s / 0.0%`. The four states are derived
  only from the logs, and a short footnote after the table repeats their
  definitions in every report:

  | State | Meaning | Evidence |
  |---|---|---|
  | `serving` | decode happened | ≥1 local `Stream finished` |
  | `prefill-only-no-decode` | prompts were prefilled, nothing was decoded | ≥1 `[local] POST` and **no** local `Stream finished` |
  | `lease-blocked` | local demand was refused because another session held the dispatch lease | ≥1 `local_dispatch_denied` or `reason=local_lease_active` fallback |
  | `idle` | no local demand at all | no dispatch attempt, no refusal, no local completion |

  The states are **not exclusive** and are `+`-joined in the cell, in the
  fixed order `serving`, `prefill-only-no-decode`, `lease-blocked`; `idle`
  only ever appears alone. The 2026-10-23 02:00-03:00 incident is the canonical
  example: a wedged prefill lease held the gate while the GPU prefilled ~2M
  prompt tokens and decoded nothing, so the hour renders
  `prefill-only-no-decode+lease-blocked | 0s | 0.0%` with `Local dispatch`
  173, `Local served` 0 and `Lease denials` 141 — an outage, not idle. The
  totals row carries the classification of the summed window evidence (the
  window-level verdict, so a single wedged hour is still visible in a 24h
  report). A high `lease-blocked` hour with a low busy % means the gate was
  held (see the `local_lease_active` fallback guidance above);
  `prefill-only-no-decode` without denials means dispatch happened but never
  completed, i.e. cancelled/aborted prefill (check
  `local_prefill_deadline_seconds` versus projected prefill ETA).
- **Total tokens**: Input + Output + Total (prompt + completion summed from
  `tokens=prompt/completion/total` on `Stream finished` lines; streams without
  `tokens=` contribute `0` and are counted in the section's
  **Streams without usage** line, split by provider — a non-zero local entry
  means that stream predates measured local usage or was aborted). Check the
  per-bucket and per-model tables in the **Total tokens** section — all shares
  are of the same grand total, so fast% + cheap% = 100% and model %s sum to
  100%. A large Input / Output disparity can reveal long-prompt sessions
  driving capacity pressure.
- **Fast vs cheap**: a large fallback-rate gap between buckets suggests the
  profile under-serves one period. Read the `## Priority window timeline &
  restarts` note first: it states whether the split came from the mode
  timeline (historical logs), the configured `server.priority_window` (the
  current cheap window), or the legacy slot schedule.
- **Error analysis** (see the **Error analysis** section and `errors.csv`):
  the taxonomy table counts each error type; the **Provider/model breakdown**
  table splits each type by provider and model (e.g. a spike of
  `Stream finished: reason=error` on `opencode-go/deepseek-v4-flash` vs
  `local/Qwen` pinpoints which provider/model to fix). Provider/model
  attribution is best effort (see [How it works](#how-it-works)); values not
  derivable from the log line show as `-` in the report and `(unknown)` in
  `errors.json`.
  - `Stream finished: reason=error` — the client-visible synthetic error
    event. It carries the enriched `error_type`/`error_message`/
    `suggested_action` payload, and each event is classified with a
    **root cause** (see [Root-cause taxonomy](#root-cause-taxonomy)). The
    recovery-first re-route and informative-error fallback are **already
    shipped and live** (LP-0MSETOTWY000SU0Z, LP-0MT60S55M000TK1H), so the
    report's recommendation states the strategy is live and names the
    dominant residual cause instead of prescribing adoption.
  - `Stream finished: reason=client_disconnect` — terminal event logged by
    the proxy when a local stream is aborted because the client disconnected
    mid-stream (in-loop `is_disconnected()` check, GeneratorExit, or the
    disconnect reaper cancelling the in-flight task; LP-0MSVRRTAB0078TMK).
    It parses as a normal `stream_finished` (NOT an error), so the stream
    pairs with its start and its compute time becomes known instead of being
    reported as "aborted or still running".
  - `Stream error:` — proxy-side stream exception (e.g. `NameError`).
  - `slot_save failed` — local llama-server slot persistence
    ReadTimeouts; usually large-context pressure. The fix is prompt
    compaction, not a larger context: the local context is fixed by the model
    and the hardware available (LP-0MW2BD6G8001E960).
  - `backend_retry` — upstream connect/read timeouts during retry backoff;
    transient unless clustered.
  - `upstream error` (HTTP 429) — the mechanism depends on the error type,
    mirroring the proxy's precedence. A `GoUsageLimitError` (or any
    usage-limit error with a computable reset) takes the account-level
    usage-limit reset quarantine (LP-0MSLJPOCC0001ROJ); its duration is
    derived from the message's reset time or `metadata.limitName`
    (daily/weekly/monthly). A `FreeUsageLimitError` with no computable reset
    falls back to the 3-hour per-model cooldown (LP-0MRGU0I91006ODFD).
    Persistent 429s indicate an upstream quota/rate-limit issue; a bucket
    mixing both error types is reported with both mechanisms. The log parser
    extracts only `error.type`, so the report names the mechanism rather than
    echoing the computed period.
  - `upstream error` (HTTP 402) — account balance or subscription issue;
    the proxy cannot recover — top up the account or switch provider.
  - `upstream error` (HTTP 5xx) — server-side upstream error; monitor for
    clustering (provider outage). Other 4xx codes carry the specific error
    message in the `errors.csv` evidence column.
  - `Deterministic client error:` — the typed 400 the proxy returns when a
    byte-identical resend of a history the local provider has already
    rejected arrives again (LP-0MW95BDJQ002DSVI). It is its own taxonomy
    category, **never** provider exhaustion: this history is rejected every
    time, so the fix is client-side compaction, not a provider
    investigation. The evidence column carries the advertised
    `retry_after=<n>s` and the `provider=`/`session=` attribution.
  - `Session wedged:` — the terminal 400 that ends a session which kept
    resending that same rejected history after every backoff window
    (LP-0MW95BE7X00574OL). Also its own category: its presence means a
    client ignored the typed error, and compaction (the error's `hint`) is
    the only way forward.

  <a id="root-cause-taxonomy"></a>
  **Root-cause taxonomy for stream errors (LP-0MUQO82LJ008F1FS / LP-0MUQO862C004UT7T):**

  Every `stream_finish_error` / `stream_error` event is classified with a
  deterministic `root_cause` from log fields plus restart correlation (a
  documented ±120s window around any restart marker: `Mode-switch restart
  spawned:`, `Proxy restart attribution:` (startup attribution, LP-0MVC0S6U5003SEDJ),
  `restart_services: router-mode restart complete`, or a mode-switch line):

  1. **`upstream_stall_after_content`** — the enriched `error_type` is
     `stall_after_content`: the upstream stalled *after* content was delivered,
     so re-route is impossible and the informative error is the correct
     terminal outcome (by design; no proxy-side action).
  2. **`mode_switch_restart`** — a `local` stream error within the correlation
     window of a restart / mode-switch marker: the restart killed the
     in-flight llama-server stream. The bounded drain bounds the window
     (LP-0MUQO862J001VBWU).
  3. **`remote_chain_exhaustion`** — any other remote-provider stream error
     (empty response / stall retries exhausted while siblings were in
     cooldown). Correct handling (enriched error, no re-route after
     content/tool_calls); not a proxy defect. The client-side retry closes
     the loop (LP-0MUQO862N002559W).
  4. **`other`** — no restart correlation and no known enriched type; never
     fabricated. Inspect the `errors.csv` evidence.

  The classification is surfaced as the `root_cause` column in `errors.csv`,
  the `by_root_cause` breakdown in `errors.json`, and the **Root-cause
  breakdown** table in the report. The 2026-09-25 → 2026-09-26 window split
  was **24 / 6 / 1** (stall / restart / remote). The prior LP-0MT60S55M000TK1H
  investigation of 13 `reason=error` events used the same three real classes
  (restart kills, remote chain exhaustion, one genuine ReadTimeout); this
  taxonomy generalises it and adds the deterministic restart correlation.

  **Client visibility:** the enriched `error` object is emitted in the SSE
  event, but `@earendil-works/pi-ai`'s `mapStopReason()` collapses
  `finish_reason: "error"` to the generic `Provider finish_reason: error`
  and drops `type`/`message`/`suggested_action` before the client sees it.
  Tracked upstream as
  [earendil-works/pi#10752](https://github.com/earendil-works/pi/issues/10752);
  until it lands, the ContextHub recovery extension retries the generic
  string (WL-0MUQO8AEE003G1Z2, verified by LP-0MUQO862N002559W).

## Limitations

- **Denial attribution is a timestamp-block join, not a session join
  (LP-0MVGR2OXT0096OGK M1).** `local_dispatch_denied` carries no `lease_state`
  and the guard record frequently logs `session=unknown`, so a denial is
  attributed to the nearest `local_admission_guard` `reject` within ±60 s
  (inclusive). Measured on the 2026-10-27 16:16 → 2026-10-28 15:56 window
  (111 denials, 3,558 guard rejects): the nearest guard is 0–20 ms away for the
  majority, ±30 s covers 68.5%, ±60 s 73.9%, ±120 s 82.9%. 60 s is the widest
  bound that stays inside one contention burst; the remainder is reported as
  `unattributed` rather than borrowed from a stale earlier burst.
- **Prefill ETA is a bound, compared to the served remainder at matched
  quantiles (LP-0MVGR2OXT0096OGK M3, rescoped by LP-0MVSD5RJW008F1IB).**
  llama-server eval-timing lines carry no per-line timestamp (the parser
  assigns one file-mtime timestamp per log file), so a `prefill_eta_seconds`
  poll cannot be paired with the specific `prompt eval` it predicted.
  `prefill_eta_error` therefore compares the p50/p90 of the prediction
  distribution against the p50/p90 of the observed durations. The prediction is
  the cache-cold *reference-prompt* cost while the observation is the *uncached
  remainder* of mostly-warm prompts, so a wide gap is expected by construction
  and is **not evidence of a calibration defect**. The verdict is therefore
  one-sided (`bound_holds` / `bound_violated` / `inconclusive`: does the served
  p90 stay within the published p50 bound?), and the calibration question is
  answered separately by `prefill_eta_error.matched`, which joins the guard's
  priced ETA to the same dispatch's `dispatch_to_first_byte_ms` via `session=`
  and applies the 25 % tolerance. A window with no guard records (inert guard,
  or pre-change logs) reports the matched figure as `inconclusive` with
  `unmatched_dispatches` counted — never as a fabricated match.
- **The ETA prices per-session KV residency, not llama-server's cross-session
  prompt cache (LP-0MWRQ6ZID000HZAZ, parent; blind spot named with
  LP-0MVGDUV5E005UWBQ).** `cached_ratio` is a per-(model, session) ratio — the
  share of the prompt served from the slot's own KV — while llama-server's
  `--cache-ram` prompt cache (shipped cap `40960` MiB) is
  shared *across* sessions. A dispatch logged with `cached_ratio=0.0` can
  therefore still be **warm** and fast to first byte, and the cache is unpriced
  input: warmth is unobservable at admission (there is no synchronous `/slots`
  probe on the hot path — `/slots` was measured held >15 s during a prompt
  batch, LP-0MUXTW4MD003TVIC — so `proxy/proxy/residency.py` prices a *cached*
  snapshot and the guard uses a prediction) and only knowable post hoc
  (`update_cached_ratio` writes turn N's usage, `record_measured_divergence`
  corrects turn N+1). So a large `prefill_eta_accuracy` — 863 % median in the
  2026-11-21 window — is partly over-conservative pricing of warmth the ETA
  could not see, **not** only calibration error; retuning the conservatism
  factor or the percentile knobs cannot recover it. **Distinct from
  LP-0MWRQ6LSV009DVP4**, which is a *measured* resident prefix (`n_past_actual`)
  available in the admission path but not yet wired into the ETA — a fixable
  defect. The two causes must not be conflated when attributing an
  over-prediction.

- **Engine eval timings are summed, never placed in time
  (LP-0MVNWULLI006ZYXX).** llama-server writes no per-line timestamps
  (`grep -cE "[0-9]{2}:[0-9]{2}:[0-9]{2}" llama-server.log` → 0), so the
  `## Engine cross-check` figures are **sums of per-task durations** and cannot
  be turned into a time series, an hour, or a wall-clock union. Two
  consequences follow: the totals are comparable with the proxy's phase
  **slot-seconds** but never with `busy_seconds`/`busy_pct`; and window
  attribution is per file — a whole log file counts if its last write falls in
  the window, so a window shorter than the live `llama-server.log` yields an
  engine total that covers more than the window (engine ≫ proxy, a windowing
  artefact rather than unattributed traffic). Deriving wall-clock GPU busy time
  from these logs is impossible by construction and is out of scope (the
  attributable `gpu_busy` telemetry covers GPU computing).
- **Hold-cycle re-emissions are excluded from local-skip demand counters
  (LP-0MUIEO6IP0030CT3).** A held request re-emitted across chain-hold
  cycles (`chain_hold_cycle>0`) counts once (its cycle-0 occurrence) in the
  `Local-skip` columns, the `routing_skip_local reasons` table, and the
  `--json` counters; the re-emissions appear only in the **Hold-cycle
  re-emissions** section and the `hold_cycle_routing_skip_events` JSON
  field. Local-skip totals for windows containing held requests therefore
  fall versus pre-change reports — this is the intended accuracy fix, not
  lost data.
- **Per-session fallback attribution (LP-0MVMBMSWR0036RES).** Since
  `Fallback triggered` carries `session=`, a session's fallback reason is taken
  from its **own** evidence and never inherited from a neighbouring line. The
  precedence is (1) the session's own `routing_skip_local` line, (2) the
  session's own `routing_skip_provider_context` line (LP-0MVMBM1Y3001TPRT — it
  names the provider and the `limit` that blocked that chain step, so it
  outranks the generic fallback line), (3) the session's own
  `Fallback triggered` line, (4) the nearest **session-less** fallback line
  within 60s before the first remote stream — reachable only for rotated logs
  predating the session stamp — and (5) no own evidence at all. Tiers (1)–(3)
  select turn-first (LP-0MW8U39ZQ007MPQO): an exact `turn=` match wins **over**
  the timestamp, so the session's own line is attributed even when it was
  logged after its first remote stream (the proxy emits `Fallback triggered`
  after the pre-flight consumed that stream, LP-0MW8U39FH005GWHY); evidence
  without a turn id keeps the historical at/before-the-stream rule. The
  reported move time is never later than the first remote stream. A session is
  therefore `unattributed` only when it has **no own evidence** of any kind:
  the state never means its own line merely arrived after the stream — a late
  line carrying the first remote stream's `turn=` is still attributed
  (LP-0MW8U39FH005GWHY). The provenance is exposed as the
  `fallback_attribution` column (`own_skip`,
  `own_provider_skip`, `own_fallback`, `legacy_nearest`, `lease_denied`,
  `unattributed`) plus the `no_remote_fallback` state for sessions that never
  used a remote provider; the report's `Session fallback attribution` line and
  the JSON summary's `fallback_attribution` map count every state. A session
  with no fallback line but `local_dispatch_denied` evidence is labelled
  `lease_denied` (`reason=local_lease_active`) — a lease/concurrency refusal,
  not an inherited spill. Before this change a session with no fallback line of
  its own inherited an unrelated neighbour's `provider_budget_exhausted` within the 60s
  window (11 of 26 clean local-using sessions in the 2026-10-23/24 window were
  mislabelled that way).
- **Per-turn attribution is exact where `turn=` ids exist
  (LP-0MVMBM467005BT4A).** Since the field was introduced, every structured
  line a request emits (routing skips, context skips, fallbacks, routing hops,
  dispatch denials, `[local]`/`[remote]` POST, `Stream started`,
  `Stream finished`, TTFT, error lines) carries the request's 8-hex id, so
  TTFT→stream, start→finish, and skip/fallback→stream joins are made by id and
  cannot mix up two interleaved turns of one session. Log lines written before
  the field existed carry no id, so windows spanning the change fall back to the
  FIFO/nearest-line heuristics for those lines — the report states the pairing
  method in its busy-time note. A turn that logged no id (e.g. a task detached
  from the request context) is likewise paired by the legacy rules.
- Provider context-ceiling skips (`routing_skip_provider_context`) are counted
  per event, not per provider chain: one request that exceeds several entries'
  ceilings logs one line per entry, so the count is *entry* attempts skipped.
  The line records no cooldown and the entry stays eligible for smaller
  requests. Older rotated lines may omit `limit=`; those events still parse and
  their ceiling is reported as `not logged` rather than zero.
- Sessions spanning a slot-schedule transition may observe a brief restart
  interruption (llama-server is restarted immediately at the transition time);
  since LP-0MSF9RUSQ007M346 there is no drain window and no 503 rejection period.
- A session is included when it has at least one `Stream started` inside the
  window; the fast/cheap bucket is keyed by its first in-window stream.
- The mode timeline is reconstructed from `Mode scheduler` lines
  (scheduled) plus the `Grandfathering: enabled; ... (current=<mode>)`
  marker (manual switches, LP-0MT1EE315007AKXG) within a 48h margin of the
  window; sessions starting before the earliest observed transition in the
  available logs fall back to the analysis-time mode (documented in
  LP-0MSPZUD4G007IYGH). A window with no mode evidence buckets from the
  configured `server.priority_window` (local time, wrap-aware, `enabled:
  false` disables it; LP-0MVKSXXIR006OBI2) — the retired mode schedule's
  replacement — and only a window with neither signal keeps the legacy
  slot-schedule bucketing. The report's `## Priority window timeline &
  restarts` section states which of the three sources was used.
- Busy-time pairing reads local `Stream started`/`Stream finished` events
  across the analysis's effective margin (48h, see `MODE_TIMELINE_MARGIN`)
  and clips streams to the window; a stream that started more than
  `BUSY_WINDOW_MARGIN` (1h) before the window start is a pre-window
  leftover and is NOT counted in `unfinished_streams` (tracked separately
  in `pre_window_unfinished`), while streams started inside the window or
  within the 1h margin whose start has no logged finish (aborted/still
  running) are counted in `unfinished_streams` and excluded — busy time is
  a conservative lower bound.
- Log-format drift is tolerated (missing fields default to empty), but a
  major format change may require updating the regexes in `scripts/log_parser.py`.
- Rotated logs may be gzipped. `iter_events` decompresses `.gz` files
  transparently (via `open_log_text`), so discovery never has to distinguish
  plain from compressed siblings. A truncated/corrupt gzip member would raise,
  but the surrounding deployment rewrites complete members only.
- Compaction events are window-filtered by per-line timestamp (`ts`) and
  by the same streaming, per-line margin as session / fallback / error
  events; the bucket (fast/cheap) of each `compaction_event` comes from its
  own `mode` field (the mode active at dispatch), not the analysis-time
  config. Backstop drops (`compaction_backstop` / `backstop_dropped` /
  `backstop_exhausted`) log as `compaction_backstop` lines at WARNING level
  (no `mode` field there) — they surface as the distinct "backstop
  sessions" row and count toward the action breakdown.
- llama-server.log eval-timing lines carry no timestamps, so the speed
  section's window filtering and fast/cheap split are approximate: each
  sample is bucketed by its log file's last-write time. Files whose Qwen
  child port cannot be discovered are counted and skipped (never fatal).
- **The hour availability state uses proxy-log evidence only**
  (LP-0MVKUKG3F0035I85). llama-server writes its prefill/decode evidence
  (`prompt processing progress`, `slot update_slots`, `eval time`) with **no
  per-line timestamp**, so those lines cannot be attributed to an hour
  deterministically — for the 6-hourly rotation a wedge window's GPU evidence
  can only be placed in wall-clock time by an analyst reconstructing a time
  base externally. The proxy's own `[local] POST` dispatch-attempt marker is
  therefore the per-hour "prefill started" signal: it is emitted for every
  attempt (including ones that never produce a first byte) with an exact
  timestamp, and its lack of a following local `Stream finished` is exactly
  the "no decode" half of `prefill-only-no-decode`. Prompt-token volume and
  `eval time` counts remain available at window level in the **Prefill vs
  decode** and **Decode speed** sections; they do not feed the per-hour
  state.
- The per-session CSV `decode_tok_s` is a session-level average over the
  local active span (first→last local stream event); it includes
  inter-request gaps, so it is a conservative lower bound of the true decode
  rate. It is empty for sessions with no local completions.
- **Local-turn coverage (`## Local model usage by session`,
  LP-0MVM93DE6009JGBU).** `% local turns` uses the *routed* turn counts
  (local + remote `Stream started` events inside the window), so a session
  whose local turn started before the window and finished inside it is not
  counted as a local turn. An unanswered local turn (an errored
  `Stream finished`, an aborted request with no terminal line) is counted and
  flagged rather than dropped, so a session can read, e.g.,
  `2 (1 unanswered)`. Context size at fallback is the session's own evidence
  only — its `routing_skip_local estimated_tokens`, else the first remote
  stream's prompt tokens, else its `start_context_size` / `max_context_size`;
  a session whose logs carry no token evidence renders `n/a` with a named
  limitation (3 of 26 local-using sessions in the 2026-10-23/24 reference
  window: `empty_response` / `fallback_after_queue` sessions). The percentile
  summary's context column is computed over the sessions that have a value,
  so its sample count can be smaller than the covered-session count — the
  section states both.
- **`provider_budget_exhausted` is budget pacing, not an upstream 429.** The
  reason comes from `provider_budget.py`'s own per-provider RPM accounting:
  the configured `rate_limit_rpm` window for that provider entry is exhausted,
  so the request passes to the next provider immediately. Upstream HTTP 429
  responses are a different signal and surface as `upstream_http_error
  status=429` events, not as `provider_budget_exhausted` fallbacks. The name
  was renamed from `rate_limited` (LP-0MVMBM8YS003Y2JG) precisely so the two
  can never be conflated; rotated logs carrying the pre-rename spelling are
  normalized to the new one by the parser (see the
  [Legacy reason normalisation](#legacy-reason-normalisation) section), so a window spanning
  the rename still reports one row.
