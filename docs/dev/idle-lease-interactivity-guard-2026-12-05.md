# Interactive-tier latency guard — pre-change baseline and post-change window status

**Work item:** LP-0MXB3EOUG0059BAD (child of LP-0MX4UR1ET006Q4XF)
**Parent AC:** AC4 — interactivity guard for the cheap-refusal conversion.
**Measurement window:** `2026-12-05T11:08:00Z → 2026-12-07T11:08:00Z` (48 h, restart-free).
**Anchor restart:** pid **357433**, `2026-12-05T11:07:20Z` (`ps -o lstart`); the
`Starting LLama Proxy Server` line is `2026-12-05 11:07:22,568`.
**Loaded build:** `ef750db1d` — the last `dev` commit before the restart
(`2026-12-04 16:43:56Z`); the running process imported its code at launch.
**Attribution:** `source=manual actor=unknown reason=manual (no reason provided)`
— unattributed (the restart closed no measured window; V3 was already voided by
this restart).
**Artifact:** [`idle-lease-interactivity-guard-2026-12-05.json`](idle-lease-interactivity-guard-2026-12-05.json)

## Verdict

**PENDING — post-change window not yet available; the pre-change baseline is
established and matches the parent's reference `36.2 → 23.4 tok/s` occupancy
cost within measurement noise.** The idle-lease reuse change is merged to `dev`
(`48774f332`, `LP-0MXB3EO7T0073POF`) but **no running proxy restart has loaded
it** — the live anchor (`ef750db1d`, 2026-12-05) predates every cheap-refusal
child commit. The current restart-free window is therefore a *pre-change*
baseline, not an "after" window. The AC4 bar ("no interactive-tier regression
beyond the stated measured cost") **cannot be asserted until a post-change
window exists** (deploy + restart + ≥ 12 h restart-free). This is recorded as a
blocker on the work item; the post-change half is one command once the deploy
lands (below).

## Window selection (restart-free, anchored on the loaded build)

Per [`measurement-windows.md`](measurement-windows.md) § 1 a window is
restart-free by definition and is anchored on the restart that loaded the build
under test.

- **anchor restart:** `2026-12-05T11:07:20Z`, pid 357433 (§ metadata above);
- **window start:** `2026-12-05T11:08:00Z` (first whole minute after the restart);
- **window end:** `2026-12-07T11:08:00Z` (start + 48 h) — chosen as a clean,
  *closed*, reproducible 48 h interval;
- **restart-free proof:** the only `Starting LLama Proxy Server` marker in the
  window's log segments is the anchor line at `11:07:22,568` (before the window
  starts). The previous marker is `2026-12-04T16:25:03Z`, 18 h 42 m before the
  anchor; the next would only come from a restart, and none occurs.
- **longest available interval:** the same anchor has now been restart-free for
  **~51 h** at report time; the 48 h closed window below is the measured,
  reproducible slice of it.
- **this is a pre-change build:** `git show ef750db1d:proxy/config.yaml` has no
  `local_idle_lease_reuse_enabled` key; every cheap-refusal child commit
  (`e502b24f5` … `48774f332`, 2026-12-06 → 2026-12-07) is a descendant.

## Method

Only existing proxy log surfaces are parsed, through the shared
`scripts/lib/proxy_logs` discovery helper (gzip-aware, rotated-file aware):

- `dispatch_first_byte_ms=… dispatch_to_first_byte_ms=… cache_state=…
  … priority=… turn=…` — one line per **local** dispatch, emitted when the
  first byte arrives (so its timestamp is the first-byte instant);
- `Stream finished: … tokens=<prompt>/<completion>/<total> … provider=local …
  … turn=…` — one line per completed **local** stream, stamped at finish.

A dispatch is joined to its completion on `(session, turn)`. The decode interval
is `[first-byte timestamp, finish timestamp)` and the decode rate is
`completion tokens / decode seconds`. A turn is **both** when its decode
interval overlaps any other local turn's decode interval (with two slots, an
overlap can only be on the other slot); otherwise it is **solo**. This is the
method recorded in the parent item's cost model. The interactive tier is
`priority=high` (the CLI tier), local dispatches only.

The instrument is `scripts/interactive_tier_latency_guard.py` (new, reusable;
no bespoke one-off parsing) with unit tests in
`tests/test_interactive_tier_latency_guard.py` that pin the join, the
solo/both overlap split, the priority filter, and the window bounds.

## Exact command

```bash
python3 scripts/interactive_tier_latency_guard.py \
  --label "pre-change baseline" \
  --since "2026-12-05 11:08:00" \
  --until "2026-12-07 11:08:00" \
  --json > docs/dev/idle-lease-interactivity-guard-2026-12-05.json
```

Human-readable summary: drop `--json > …`.

## Pre-change baseline results

Window: 48.0 h, 743 058 lines across 11 log segments, coverage complete.
6 237 local dispatches; 5 801 joined to a completion (93.0 %; the residual are
dispatches whose stream was aborted before finish, which have no completion
token count and are correctly excluded from decode).

### Interactive-tier time to first byte (`priority=high`, local only)

| Metric | Value |
|---|---|
| samples (n) | 175 |
| p50 | **4 055 ms** |
| p95 | **55 162 ms** |
| p99 | 99 689 ms |
| max | 173 101 ms |

For context, all local dispatches (n = 6 237): p50 2 972 ms, p95 40 667 ms,
p99 84 258 ms. The high interactive-tier p95 is dominated by cold, large-prompt
turns (the `dispatch_first_byte_ms` includes the cold prefill wait); it is the
same population the parent's occupancy cost is measured on.

### Decode rate — solo vs both-slots-generating

| Group | n | p50 tok/s | p90 tok/s | aggregate tok/s | completion tokens | decode seconds |
|---|---|---|---|---|---|---|
| solo (only local turn) | 4 629 | **35.75** | 47.0 | 33.18 | 768 182 | 23 152 |
| both slots generating | 1 172 | **22.00** | 30.0 | 14.00 | 239 594 | 17 119 |
| all local turns | 5 801 | 34.00 | 45.0 | 25.02 | 1 007 776 | 40 271 |

### Comparison with the parent reference

| Basis | Solo (tok/s) | Both (tok/s) | Delta |
|---|---|---|---|
| Parent reference (n = 4 039 / 435) | 36.2 | 23.4 | −35 % |
| This window (n = 4 629 / 1 172) | **35.75** (p50) | **22.00** (p50) | −38.5 % |

The measured occupancy cost reproduces the parent's reference within noise
(solo −1.2 %, both −6.0 %; the both-group sample is ~2.7× larger here). The mix
is the important reading: `both` turns are 1 172 / 5 801 = **20.2 %** of local
turns in this window, so a shift in that mix must be judged against the
per-turn rates above, not against the blended total.

## Post-change window — PENDING DEPLOY

AC4's "after" half is **not measurable yet**: the change is on `dev` but not
loaded by any restart.

- **change commits (not loaded):** `48774f332` (`LP-0MXB3EO7T0073POF`,
  verified-idle foreign-lease reuse), with the residency children
  (`e502b24f5` … `94c3d619d`) as ancestors.
- **why no window exists:** the live restart-free anchor is `2026-12-05`
  (`ef750db1d`), which predates every child commit; a deploy restart is the
  missing prerequisite. The established measurement-window rule is *deploy
  before the window opens*, so the post-change window must be anchored on the
  restart that loads `48774f332`.

Once a restart loads the change (pid + commit recorded per § 1 of
`measurement-windows.md`), run exactly:

```bash
python3 scripts/interactive_tier_latency_guard.py \
  --label "post-change" \
  --since "<anchor restart + 1 minute>" \
  --until "<since + 24h>" \
  --json > docs/dev/idle-lease-interactivity-guard-<anchor-date>.json
```

Then compare against the baseline table above:

- **interactive-tier first byte:** post-change p50/p95 must not exceed the
  baseline beyond noise (the change admits extra work onto *idle* leases only,
  so the interactive tier is the population most exposed to a regression);
- **decode solo:** expected to hold ~35–36 tok/s (an idle lease carries no
  in-flight decode to steal GPU share from);
- **decode both:** expected to hold ~22–23 tok/s for the *new* population — the
  measured cost of the admitted work — while the **`both` share** may rise
  (more concurrent work admitted). A per-turn `both` rate materially below the
  baseline is the regression signal; a higher `both` *share* at the same
  per-turn rate is the intended conversion, not a regression.

The AC4 verdict line is therefore deferred: **no regression is asserted until
the post-change window above exists.** The baseline established here is the
comparison bar, and it matches the parent's `36.2 → 23.4 tok/s` reference.

## Reproduce

```bash
# baseline (this report)
python3 scripts/interactive_tier_latency_guard.py --label "pre-change baseline" \
  --since "2026-12-05 11:08:00" --until "2026-12-07 11:08:00" --json

# restart-free proof (only the anchor, before the window, should appear)
for f in /var/log/llama-proxy/proxy.log*; do
  zcat -f "$f" 2>/dev/null | grep -a "Starting LLama Proxy Server"
done | grep -E "2026-12-0[45]"
```

Every figure above is produced by the single command; no number is hand-edited.
The raw JSON artifact is committed next to this file.

## Blocking relationship

The post-change half depends on an operational step that has not happened: a
deploy that restarts the proxy onto a build containing `48774f332`. It is
recorded as a blocker on LP-0MXB3EOUG0059BAD; when the deploy lands, re-running
the command above completes AC4. The sibling post-deploy window measurement
(`LP-0MXB3EPG5006BEKC`, AC5) depends on this item and shares the same
post-deploy anchor.
