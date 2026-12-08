# Interactive-tier latency guard — post-change window

**Work item:** LP-0MXB3EOUG0059BAD (child of LP-0MX4UR1ET006Q4XF)
**Parent AC:** AC4 — interactivity guard for the cheap-refusal conversion.
**Post-change window:** `2026-12-07T21:25:00Z → 2026-12-08T11:25:00Z` (14 h, restart-free).
**Anchor restart:** pid **3076712**, `2026-12-07T21:23:59Z` (`ps -o lstart`);
`Starting LLama Proxy Server` at `2026-12-07 21:24:01,987`.
**Loaded build:** `1059511f2` (checkout HEAD at `2026-12-07T21:23:22Z`), the first
restart that loads the idle-lease reuse change `48774f332` (its ancestor, verified
with `git merge-base --is-ancestor`).
**Attribution:** `source=manual actor=unknown reason=manual (no reason provided)`
— **unattributed** (the deploy closed no measured window of its own; the change
was already on `dev`).
**Artifact:** [`idle-lease-interactivity-guard-2026-12-07.json`](idle-lease-interactivity-guard-2026-12-07.json)
**Traffic-matched control artifact:** [`idle-lease-interactivity-guard-2026-12-07-pre-matched.json`](idle-lease-interactivity-guard-2026-12-07-pre-matched.json)
**Pre-change baseline:** [`idle-lease-interactivity-guard-2026-12-05.md`](idle-lease-interactivity-guard-2026-12-05.md)
(48 h, build `ef750db1d`).

## Verdict

**PASS — no interactive-tier latency regression beyond the stated measured
occupancy cost (`36.2 → 23.4 tok/s`).**

Measured against a **traffic-matched pre-change control** (same pre-change build,
12 h immediately before the deploy restart), the change:

- **improved interactive-tier time to first byte** at every percentile —
  p50 `2 621 → 1 477 ms` (−43.6 %), p95 `73 533 → 23 629 ms` (−67.9 %),
  p99 `123 869 → 59 873 ms` (−51.7 %);
- left **per-turn decode essentially unchanged** — solo aggregate
  `32.39 → 32.41 tok/s` (+0.1 %), both-slot aggregate `13.19 → 12.89 tok/s`
  (−2.3 %), solo/both p50 `35.60/20.71 → 34.04/19.88 tok/s` (−4.4 %/−4.0 %);
- left the **concurrency mix and the occupancy cost unchanged** — both-slot
  share `11.8 % → 11.9 %`, occupancy ratio (both/solo p50) `58.2 % → 58.4 %`.

The change was **exercised** in the window: the reuse path logged
**2 admitted** foreign-lease turns and 37 refusals (all
`prefill_budget_exceeded`), plus one `economic_bypass_idle` admission. The
admitted work is 2 of 691 joined local turns (0.3 %), so it cannot explain a
per-turn decode shift either way; the measured deltas are window-to-window
variation, not admitted-work cost.

The post-change window is within ~4 % of the traffic-matched control per-turn
(both p50 −4.0 %, solo p50 −4.4 %). Against the 48 h baseline the both p50 gap
is −9.6 %, which is no larger than that baseline's own window-to-window spread
— the 12 h control already sits 5.9 % below the 48 h baseline on both p50.
See the comparison tables below.

## Window selection (restart-free, anchored on the loaded build)

Per [`measurement-windows.md`](measurement-windows.md) § 1 a window is
restart-free by definition and anchored on the restart that loaded the build
under test. Across 2026-12-05 → 2026-12-08 the proxy log contains exactly two
`Starting LLama Proxy Server` markers, so the three windows below are
restart-free by construction:

| Window | Role | Build loaded | Anchor (pid, start) | Interval | Hours |
|---|---|---|---|---|---|
| 2026-12-05 11:08 → 2026-12-07 11:08 | pre-change baseline | `ef750db1d` | pid 357433, 2026-12-05T11:07:20Z (marker 11:07:22,568) | closed 48 h | 48 |
| 2026-12-07 09:23 → 2026-12-07 21:23 | **traffic-matched pre-change control** | `ef750db1d` | same anchor as above | closed 12 h, ends before the deploy restart | 12 |
| 2026-12-07 21:25 → 2026-12-08 11:25 | **post-change** | `1059511f2` (contains `48774f332`) | pid 3076712, 2026-12-07T21:23:59Z (marker 21:24:01,987) | closed 14 h | 14 |

Why a traffic-matched control: load in the post-change window is roughly half
the 48 h baseline (91 083 log lines over 14 h vs 743 058 over 48 h) and its
both-slot share is `11.9 %` vs the baseline's `20.2 %`. Comparing against the
48 h baseline alone would confound the change with a large load/mix change. The
12 h window immediately before the deploy restart uses the **same pre-change
build** under comparable load (208 001 lines, both share `11.8 %`) and is
therefore the primary comparator.

### Restart-free proof

```bash
for f in /var/log/llama-proxy/proxy.log*; do
  zcat -f "$f" 2>/dev/null | grep -a "Starting LLama Proxy Server"
done | grep -E "2026-12-0[5-8]"
```

prints only:

```
2026-12-05 11:07:22,568 - INFO - Starting LLama Proxy Server
2026-12-07 21:24:01,987 - INFO - Starting LLama Proxy Server
```

The post-change window's only marker is the anchor, before the window start;
the control window sits entirely between the two markers.

### Change-loaded proof

```bash
# the anchor build has the change flag; the pre-change build does not
git -C proxy show 1059511f2:proxy/config.yaml | grep local_idle_lease_reuse_enabled
git -C proxy show ef750db1d:proxy/config.yaml | grep local_idle_lease_reuse_enabled || echo absent
# 48774f332 (the child that added reuse) is an ancestor of the anchor
git merge-base --is-ancestor 48774f332 1059511f2 && echo ancestor
```

The running build also exercised the code path (admission lines quoted under
"Admitted work" below), so this is not a flag-only inference.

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
overlap can only be on the other slot); otherwise it is **solo**. The
interactive tier is `priority=high` (the CLI tier), local dispatches only.
This is the method recorded in the parent item's cost model and in the
pre-change baseline.

The instrument is the existing `scripts/interactive_tier_latency_guard.py`
(reused unchanged; no bespoke one-off parsing). Its unit tests in
`tests/test_interactive_tier_latency_guard.py` pin the join, the solo/both
overlap split, the priority filter, and the window bounds.

## Exact commands

```bash
# post-change window (this report's primary table)
python3 scripts/interactive_tier_latency_guard.py --label "post-change" \
  --since "2026-12-07 21:25:00" --until "2026-12-08 11:25:00" \
  --json > docs/dev/idle-lease-interactivity-guard-2026-12-07.json

# traffic-matched pre-change control (same pre-change build, 12 h before deploy)
python3 scripts/interactive_tier_latency_guard.py \
  --label "pre-change traffic-matched control (12h)" \
  --since "2026-12-07 09:23:00" --until "2026-12-07 21:23:00" \
  --json > docs/dev/idle-lease-interactivity-guard-2026-12-07-pre-matched.json

# pre-change 48 h baseline (unchanged, committed with the baseline report)
python3 scripts/interactive_tier_latency_guard.py --label "pre-change baseline" \
  --since "2026-12-05 11:08:00" --until "2026-12-07 11:08:00" --json \
  > docs/dev/idle-lease-interactivity-guard-2026-12-05.json
```

Every number below is read from those three JSON artifacts; none is hand-edited.
The delta/percentage columns are arithmetic on the two JSONs:

```bash
python3 - <<'EOF'
import json
base = json.load(open("docs/dev/idle-lease-interactivity-guard-2026-12-05.json"))
ctrl = json.load(open("docs/dev/idle-lease-interactivity-guard-2026-12-07-pre-matched.json"))
post = json.load(open("docs/dev/idle-lease-interactivity-guard-2026-12-07.json"))
pct = lambda n, o: (n - o) / o * 100
for ref, name in ((base, "base"), (ctrl, "ctrl"), (post, "post")):
    for g in ("solo", "both"):
        d = ref["decode"][g]
        print(name, g, d["n"], d["p50_rate"], d["aggregate_rate"])
for g in ("solo", "both"):
    print("post-vs-ctrl", g,
          "p50 %+.1f%%" % pct(post["decode"][g]["p50_rate"], ctrl["decode"][g]["p50_rate"]),
          "agg %+.1f%%" % pct(post["decode"][g]["aggregate_rate"], ctrl["decode"][g]["aggregate_rate"]))
EOF
```

## Results

### Interactive-tier time to first byte (`priority=high`, local only)

| Window | n | p50 (ms) | p95 (ms) | p99 (ms) | max (ms) |
|---|---|---|---|---|---|
| 48 h pre-change baseline | 175 | 4 055.3 | 55 162.4 | 99 689.0 | 173 100.6 |
| 12 h traffic-matched control | 149 | 2 620.5 | 73 532.8 | 123 868.6 | 160 024.3 |
| **14 h post-change** | **136** | **1 476.9** | **23 628.6** | **59 873.0** | **145 234.7** |

Post-change vs traffic-matched control: p50 **−43.6 %**, p95 **−67.9 %**,
p99 **−51.7 %**. The first byte moves the right way (faster) at every
percentile; there is no interactive-tier latency regression.

The first byte includes the cold-prefill wait (`dispatch_first_byte_ms`), so a
large-prompt cold turn dominates the tail; the service-only figure
(`dispatch_to_first_byte_ms`, queue wait excluded) is p50 `1 476.4 ms`,
p95 `23 628.0 ms` — effectively identical, i.e. the improvement is not a
queue-wait artefact.

### Decode rate — solo vs both-slots-generating

| Window | Group | n | p50 (tok/s) | p90 (tok/s) | aggregate (tok/s) | completion tokens | decode seconds |
|---|---|---|---|---|---|---|---|
| 48 h baseline | solo | 4 629 | 35.75 | 47.00 | 33.18 | 768 182 | 23 152 |
| 48 h baseline | both | 1 172 | 22.00 | 30.00 | 14.00 | 239 594 | 17 119 |
| 48 h baseline | all | 5 801 | 34.00 | 45.00 | 25.02 | 1 007 776 | 40 271 |
| 12 h control | solo | 673 | 35.60 | 46.63 | 32.39 | 123 710 | 3 819 |
| 12 h control | both | 90 | 20.71 | 28.02 | 13.19 | 16 878 | 1 280 |
| 12 h control | all | 763 | 34.30 | 45.92 | 27.57 | 140 588 | 5 099 |
| **14 h post-change** | **solo** | **609** | **34.04** | **46.33** | **32.41** | **107 006** | **3 302** |
| **14 h post-change** | **both** | **82** | **19.88** | **26.27** | **12.89** | **16 156** | **1 253** |
| **14 h post-change** | **all** | **691** | **33.33** | **45.00** | **27.04** | **123 162** | **4 555** |

Join quality: 691 / 723 local dispatches joined to a finish (95.6 %); the
residual are streams aborted before finish, which have no completion token
count and are correctly excluded. Priority mix: `high` 136, `medium` 311,
`low` 276.

### Delta and occupancy cost vs the parent reference

| Basis | Solo p50 (tok/s) | Both p50 (tok/s) | Both/solo | Occupancy cost | Both share |
|---|---|---|---|---|---|
| Parent reference | 36.2 | 23.4 | 64.6 % | −35.4 % | — |
| 48 h baseline | 35.75 | 22.00 | 61.5 % | −38.5 % | 20.2 % |
| 12 h traffic-matched control | 35.60 | 20.71 | 58.2 % | −41.8 % | 11.8 % |
| **14 h post-change** | **34.04** | **19.88** | **58.4 %** | **−41.6 %** | **11.9 %** |

Per-turn deltas, post-change vs control: solo p50 **−4.4 %**, both p50
**−4.0 %**; aggregate solo **+0.1 %**, both **−2.3 %**. The both-slot share
(`11.8 % → 11.9 %`) and the occupancy ratio (`58.2 % → 58.4 %`) are unchanged
to within 0.2 pp. Against the 48 h baseline the
deltas are solo p50 −4.8 %, both p50 −9.6 %; that larger gap is the baseline's
own window-to-window spread — the 12 h control is already 5.9 % below the 48 h
baseline on both p50, because the 48 h window carried a much higher
concurrent (`both`) share (`20.2 %` vs `11.9 %`).

**Cost statement (AC4).** The measured occupancy cost is the same order as the
stated one: the both-slot p50 penalty is **−41.6 %** here, versus **−41.8 %** in
the traffic-matched control and **−35.4 %** for the parent reference
(`36.2 → 23.4 tok/s`). The admitted work itself is 2 turns (0.3 % of turns), so
this change contributes no measurable per-turn decode cost in this window.

## Admitted work (the change is live, and small)

`routing_idle_lease_reuse` lines in the post-change window:

- **admitted: 2** — `occupancy=1 max=2`, at `2026-12-08 00:48:00` (turn
  `f7f029f9`) and `2026-12-08 01:10:21` (turn `9182d89a`);
- **refused: 37** — all `reason=prefill_budget_exceeded`;
- plus one legacy `routing_idle_admit reason=economic_bypass_idle` at
  `2026-12-08 03:32:02` (a separate admission path, not the foreign-lease
  reuse gate).

2 admitted turns of 691 joined local turns = **0.3 %**. The change is
therefore *exercised* but contributes negligible extra concurrency in this
window, which is the expected outcome of an idle-only admission gate on a
low-load window.

## Co-tenancy caveats (why per-turn deltas are not attributed to the change)

- **Extra resident model instance.** At `2026-12-07 22:56:48` the router
  (`pid 3076794`) spawned a `Qwen3-Coder-Next` child on port 38437 (4 routed
  requests in-window) alongside the Qwen3 child that serves the proxy. The 48 h
  baseline and the 12 h control ran a single Qwen3 child (port 40815). Even a
  mostly-idle resident model changes the GPU memory/KV-cache budget.
- **Backend child churn.** The router served the proxy's Qwen3 turns from
  successive child instances (ports 49387 → 54729 → 51441), i.e. the backend
  reloaded within the window. Reloads are GPU-busy transients.
- **Sensitivity check.** In the sub-window before the extra instance appeared
  (`2026-12-07 21:25 → 22:56`), solo p50 is `37.0 tok/s` and both p50
  `20.9 tok/s` — at/above the control — consistent with the ~4 % full-window
  solo shift coming from co-tenancy rather than the idle-lease change.

```bash
python3 scripts/interactive_tier_latency_guard.py --json \
  --since "2026-12-07 21:25:00" --until "2026-12-07 22:56:48"
```

None of these caveats moves the verdict: every candidate explanation for the
small per-turn delta is co-tenancy or load variation, and none is the admitted
work (2 turns).

## Reproduce

```bash
# primary table + artifact
python3 scripts/interactive_tier_latency_guard.py --label "post-change" \
  --since "2026-12-07 21:25:00" --until "2026-12-08 11:25:00" --json

# traffic-matched control
python3 scripts/interactive_tier_latency_guard.py \
  --label "pre-change traffic-matched control (12h)" \
  --since "2026-12-07 09:23:00" --until "2026-12-07 21:23:00" --json

# restart-free proof (only the two anchors should appear)
for f in /var/log/llama-proxy/proxy.log*; do
  zcat -f "$f" 2>/dev/null | grep -a "Starting LLama Proxy Server"
done | grep -E "2026-12-0[5-8]"

# admitted / refused work in the window
for f in /var/log/llama-proxy/proxy.log*; do
  zcat -f "$f" 2>/dev/null
done | grep -aE "2026-12-0[78]" | grep -a "routing_idle_lease_reuse"
```

Every figure above is produced by these commands; no number is hand-edited.

## Blocking relationship and follow-on

- This item was blocked on the deploy that loaded `48774f332`; that deploy is
  the `pid 3076712` restart at `2026-12-07T21:23:59Z` (recorded on the work
  item). With this post-change window the blocker is resolved.
- The sibling post-deploy window measurement
  (`LP-0MXB3EPG5006BEKC`, AC5 union-busy window) depends on this item and
  shares the same post-change anchor (`pid 3076712`, build `1059511f2`).
