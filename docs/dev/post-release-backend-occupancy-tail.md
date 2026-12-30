# Post-release backend occupancy tail (LP-0MXQ2WX2L003PVEO)

Measurement report and decision record for the backend occupancy that outlives a
local dispatch release — after a watchdog (`prefill_eta_exceeded`,
`prefill_stalled`, `prefill_max_exceeded`), prefill-deadline (`prefill_deadline`)
or measured-cache-deficit (`measured_cache_deficit`) abort.

**Answer, in one line:** on the current build the post-release tail is **zero**
(0 tokens evaluated after the cancel, 0 progress lines after the cancel,
0.0 s cancel→stop on every measured release), the close-the-socket primitive
after the logical release already achieves it, and llama-server exposes no
separate per-task cancellation API to adopt — so the mechanism is kept and its
residual bound is documented below.

## 1. Method — what is now measured (AC1)

`release_cancel_accounting()` in
`proxy/scripts/analyse_prefill_deadline_residual.py` already joined every proxy
release of an accepted local dispatch (`local_eviction_after_acceptance`) to its
`llama-server.log` task lifecycle. This item adds the **per-interruption-class
tail split** (`tail_by_interruption_class()`):

- every release row carries `interruption_class` (`deadline`, `watchdog`,
  `measured_cache` — any other reason is `other`; the mapping mirrors
  `WATCHDOG_PREFILL_ABORT_REASONS` plus the umbrella `no_progress_watchdog`)
  and `backend_stop_explained`;
- `release_cancel_accounting.tail_by_interruption_class` publishes, for **every**
  class (including an explicit zero row):
  - `releases`, `joined`, `unjoined`, `cancel_observed`,
    `backend_stop_explained`,
    `releases_without_explained_backend_stop {count, share}`;
  - `tail.tokens_evaluated_after_cancel {total, p10, p50, p90, min, max, mean}`
    — counted from the backend's own `prompt processing progress` lines;
  - `tail.progress_lines_after_cancel {…}` — how many progress lines the backend
    still emitted after the cancel;
  - `tail.cancel_to_stop_seconds {…}` — time from the cancel to
    `release: … stop processing` on the observed prompt-eval rate
    (`seconds_basis_tok_s`), **never** a hard-coded constant.

The tail is the second half of AC1: how much backend occupancy a release leaves
behind after the proxy has already freed the logical slot.

**Parser correctness fix found while measuring.** Real `llama-server.log` lines
from parallel slots interleave: task A's `release: … stop processing` line can
land *after* task B's `launch_slot_` line. The lifecycle parser used a single
"current" segment, so 18 of 214 releases (8.4 %) in the first measurement run
looked like "no explained backend stop" although the stop line was present. The
parser now attaches every task-id-bearing progress / cancel / stop line to the
segment named by its task id (`parse_llama_lifecycle`); the phantom unexplained
share dropped to 0.0 % on both windows below.

## 2. Windows and provenance

`llama-server.log` carries no wall-clock timestamp, so backend counts are only
attributable when the window is day-aligned with the backend log rotation.

| Window (UTC) | Proxy corpus | Backend log | Rate basis |
|---|---|---|---|
| `2026-12-28 00:00:00` → `2026-12-29 00:00:00` (24 h) | the `proxy.log*` files covering 2026-12-28 (10 files) | `/var/log/llama-proxy/llama-server.log-2026-12-29.gz` | 456.98 tok/s (`spawn_line`, port 47471, 1 179 eval lines) |
| `2026-12-29 00:00:00` → `2026-12-30 00:00:00` (24 h) | the `proxy.log*` files covering 2026-12-29 (5 files) | `/var/log/llama-proxy/llama-server.log-2026-12-30` | 483.62 tok/s (`inferred`, port 47471, 3 707 eval lines) |

Commands (reproducible; both windows read all proxy logs via `--log-dir`):

```bash
python3 proxy/scripts/analyse_prefill_deadline_residual.py \
  --start "2026-12-28 00:00:00" --end "2026-12-29 00:00:00" \
  --llama-log "/var/log/llama-proxy/llama-server.log-2026-12-29.gz" \
  --output /tmp/tail-2026-12-28.json --json

python3 proxy/scripts/analyse_prefill_deadline_residual.py \
  --start "2026-12-29 00:00:00" --end "2026-12-30 00:00:00" \
  --llama-log "/var/log/llama-proxy/llama-server.log-2026-12-30" \
  --output /tmp/tail-2026-12-29.json --json
```

The compact `release_cancel_accounting` slices for both windows are committed
beside this file: `docs/dev/post-release-backend-occupancy-tail-2026-12-28-29.json`.
Every number in §3 is a field in that file.

## 3. Measured post-release tail — 2-day corpus (AC1)

319 releases across the two day-aligned windows (all joined by explicit
`llama_task_id`; unjoined 0, `measured_available: true`):

| Class | Releases | Cancel observed | Explained backend stop | Tokens after cancel | Progress lines after cancel | cancel→stop s |
|---|---|---|---|---|---|---|
| `watchdog` | 299 | 153 | 299 (100 %) | **0** | **0** | n=153, max **0.0** |
| `measured_cache` | 17 | 6 | 17 (100 %) | **0** | **0** | n=6, max **0.0** |
| `deadline` | 0 | 0 | — | 0 | 0 | — |
| `other` | 3 | 0 | 3 (100 %) | 0 | 0 | — |
| **Total** | **319** | **159** | **319 (100 %)** | **0** | **0** | **max 0.0** |

What this means: when a release observes a backend cancel, the cancelled task
emits **no** further progress tokens and stops in the same log segment — the
tail is **0 tokens** (p90 and max 0) and **0.0 s** on every measured release.
The releases with no observed cancel are slice-stopped (the watchdog cut them
before the next socket write, so llama-server never logged a cancel); they too
show 0 tokens after the release point and an observed stop.

### 3.1 `deadline` class — zero in the recent corpus

`prefill_deadline` evictions do not occur in the 7-day corpus (2026-12-22 →
2026-12-30): the ETA watchdog (`prefill_eta_exceeded`) pre-empts the 180 s
deadline, so the deadline path is no longer a live release source. The class
row is emitted explicitly (`releases: 0`) rather than omitted.

For completeness, the **historical** deadline-class tail recomputed from the
committed `docs/dev/abandoned-prefill-release-cancel-2026-10-29-24h.json` rows
(same tail definitions; that dataset predates the `interruption_class` /
`backend_stop_explained` columns and the interleaved-slot parser fix, and 221
of its 375 releases were unjoined because the eviction lines then carried no
task id):

| Class (2026-10-29 24 h) | Releases | Cancel observed | Unjoined | Tokens after cancel (total / max) | Progress lines after | cancel→stop s (p50 / p90 / max) |
|---|---|---|---|---|---|---|
| `deadline` | 60 | 48 | 33 | 2 048 / 1 024 | 3 | 0.0 / 5.268 / 6.585 |
| `watchdog` (`no_progress_watchdog`) | 60 | 49 | 34 | 6 144 / 1 024 | 13 | 0.0 / 6.585 / 6.585 |
| `measured_cache` | 248 | 197 | 154 | 5 120 / 1 024 | 11 | 0.0 / 6.585 / 6.585 |
| `other` | 7 | 6 | 6 | 0 / 0 | 0 | — |

The 2026-10-29 deadline tail agrees with the mechanism record's H2 finding:
≤ 1 ubatch (1 024 tokens) after a cancel, p90 6.6 s at 155.5 tok/s. The
current 2-day corpus (§3) shows that tail has since been eliminated by the
watchdog path and the write-triggered abort.

## 4. Decision on an explicit cancellation mechanism (AC2)

**Decision: keep the upstream socket close (best-effort `stream_cm.__aexit__`)
as the cancellation primitive; do not add a separate llama-server task-cancel
call, and do not extend the logical lease to wait for backend cleanup.**

Why:

1. **There is no supported llama-server per-task cancellation primitive.**
   llama-server exposes `/slots`, `/completion`, `/v1/*` and health endpoints;
   none accepts a task id to cancel. The documented abort mechanism is the one
   already used: closing the client connection makes llama-server log
   `operator(): http client error: Connection handling canceled` →
   `stop: cancel task, id_task = N` at its next write (during prefill the
   progress write is guaranteed). An unsupported internal endpoint would be a
   private-API dependency with no upstream contract.
2. **The measured residual tail is zero on the current build** (§3: 0 tokens,
   0 progress lines, 0.0 s cancel→stop on all 319 releases over two days). An
   explicit cancellation mechanism would optimise a tail that no longer exists.
3. **The bounds are explicit.**
   - The backend stops at the **next socket write** (one ubatch at most; p90
     ≤ 6.6 s on the historical corpus, measured 0.0 s on the current corpus).
   - The proxy's close await is bounded by
     `server.disconnect_cleanup_timeout` (default 5 s,
     `_abandoned_stream_close_timeout`); a stream that will not close wedges
     nothing — the ghost is annotated via the abandoned-slot registry instead.
   - The abandoned-slot drain bound (`local_abandoned_drain_bound_seconds`,
     default 6.6 s) bounds how long a retry defers behind an unresolved slot.
4. **The logical release stays immediate** — see §5. Extending the lease to
   await backend cleanup would re-create the slot-wedge this release path was
   built to remove.

Revisit condition: a future window whose `tail_by_interruption_class` shows a
non-zero `tokens_evaluated_after_cancel` total or a `cancel_to_stop_seconds`
p90 above the ubatch bound. The analyzer now reports exactly those fields per
class, so the decision is re-openable from a single command rather than a
re-derivation.

## 5. Ordering: logical release before backend cancellation (AC4)

Both release paths free the logical lease **first**, then close the upstream
stream:

- **Deadline / measured-cache path** — `_release_unserved_dispatch`
  (`proxy/proxy/router_helpers.py`): deletes the dispatch record, logs
  `lease_released session=… reason=…`, pops the prefill marker and emits the
  eviction snapshot **before** awaiting `stream_cm.__aexit__`
  (bounded by `disconnect_cleanup_timeout`), then records the abandoned slot
  identity and frees the slot assignment.
- **Watchdog path** — `_cleanup_stale_local_dispatch`: removes the record and
  logs `lease_released` under the records lock; the stream close runs later in
  the deferred loop outside the lock.

Pinned by regression tests:

- `proxy/tests/test_lease_truthfulness.py::test_deadline_release_removes_lease_before_closing_upstream_stream`
  — an observing stream context manager asserts the record, the marker and the
  `lease_released reason=prefill_deadline` log line are already in place when
  `__aexit__` runs.
- `proxy/tests/test_watchdog_upstream_cancellation.py::test_watchdog_removes_lease_before_closing_upstream_stream`
  — the same ordering assertion for the deferred watchdog close.

## 6. Regression tests for the measurement and classification (AC3)

`proxy/tests/test_abandoned_prefill_release_cancel.py`:

- `test_interruption_class_is_stamped_on_every_release_row` — watchdog /
  deadline / measured-cache mapping on every row.
- `test_tail_by_interruption_class_emits_every_class_including_zero_rows` —
  every class is always emitted; a class with no releases reports an explicit
  zero row (`releases: 0`, zero total, `None` percentiles).
- `test_tail_by_interruption_class_matches_fixture_ground_truth` — per-class
  token/progress/latency tail against the hermetic fixture pair, now including
  a watchdog release (`user-echo` → task 44, explicit `llama_task_id` join,
  2 000 tokens after the cancel).
- `test_tail_by_class_reconciles_every_release_once` — the class split
  partitions the population (no release dropped or double-counted).

`proxy/tests/test_prefill_deadline_residual_analysis.py`:

- `test_parse_llama_lifecycle_attributes_interleaved_slots_by_task_id` — the
  interleaved-slot parser fix that removed the phantom "no explained stop"
  rows.

## 7. Limitations

- `llama-server.log` has no wall-clock timestamp; windows must be day-aligned
  and the join falls back to log order for legacy eviction lines without
  `llama_task_id` (0 unjoined on the current build).
- `cancel_to_stop_seconds` is derived from tokens and the observed prompt-eval
  rate (`seconds_basis_tok_s`), not a backend wall clock.
- The 2026-10-29 per-class table is recomputed from the committed release rows
  and inherits that dataset's join coverage (221/375 unjoined) and its
  pre-fix parser.
