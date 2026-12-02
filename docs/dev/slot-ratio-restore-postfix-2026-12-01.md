# Writer-side sidecar pairing — post-deploy ≥ 24 h verdict (FIXED)

**Work items:** LP-0MVVI8TEU006KTOZ (root cause + fix, AC1/AC2/AC4),
LP-0MVVLQMG1000843Q (≥ 24 h post-deploy validation, AC1–AC5).
**Supersedes the verdict of:** LP-0MVTJVNSO008IZEB (`NOT FIXED`, 2026-10-29/30
window).
**Answers:** AC3 of LP-0MVVI8TEU006KTOZ and AC3 of LP-0MVJXV0MY000O77E.
**Measured:** 2026-12-02T14:47Z–15:00Z (window already closed).

## Verdict

**FIXED.** The restored-prefix credit fires. Over a restart-free ≥ 24 h
post-deploy window (`2026-11-30T14:47:00Z → 2026-12-01T14:47:00Z`, anchor =
proxy restart `2026-11-30T14:46:24Z`, pid 230038, loaded build `2373b5181`
which carries the fix `5c0f80f9` as an ancestor):

| Metric | Pre-fix (2026-10-29/30) | Post-fix (2026-11-30/12-01) |
|---|---|---|
| `slot_ratio_seed outcome=found` | **0** | **1912** (77.85 %, 13 sessions) |
| `slot_ratio_seed outcome=missing_sidecar` | 605 (98.1 %) | **478** (19.46 %, 11 sessions) |
| `slot_ratio_seed outcome=missing_snapshot` | 12 | 64 (2.61 %, 2 sessions) |
| `prefix_mismatch` / `expired` / `model_mismatch` | 0 / 0 / 0 | **2 / 0 / 0** (guard now runs) |
| `slot_ratio_restored` seed events | **0** | **1912** |
| routing decisions `cache_state=restored` | **0** | **553** of 12 332 (4.5 %) |
| `cache_state=restored` dispatch lines | **0** | **609** |
| routing decisions `cache_state=warm` | — | 2 479 |
| `slot_save` ok / failed | 103 / 33 (24 % fail) | 303 / 10 (**3.19 % fail**) |
| `slot_restore failed` | 0 (never attempted) | 2 |
| `slot persistence skipped reason=slot_busy` | 155 | 454 (over 2× the traffic) |

The residual 478 `missing_sidecar` seeds are attributed below; none of them is
the pre-fix cross-directory defect. On disk every snapshot and its sidecar now
live in the **same** directory (0 of 9 snapshots in a `{host}-{port}/`
subdirectory), which was the whole root cause.

## Window selection (restart-free, ≥ 24 h after the fix)

Per [`measurement-windows.md`](measurement-windows.md) § 1 a window is
restart-free by definition and the anchor is the restart that loaded the fix.
The most recent **closed** restart-free window is the one used here:

- anchor restart: `2026-11-30T14:46:24Z` (pid 230038; `Starting LLama Proxy
  Server` at 14:46:25,988), `--reason` attributed to the 2026-11-30 deploy;
- window start: `2026-11-30T14:47:00Z` (first whole minute after the restart);
- window end: `2026-12-01T14:47:00Z` (start + 24 h);
- restart-free proof: the only `Starting LLama Proxy Server` marker in the
  window's log segments is the anchor line at 14:46:25 (before the window
  starts); the next restart is `2026-12-02T00:02:19Z`, 33 h 16 m later
  (measurement-windows § 2);
- fix loaded: `git merge-base --is-ancestor 5c0f80f9 2373b5181` → true.

The live anchor (`2026-12-02T00:02:19Z`) is only 14.7 h old at report time, so
it cannot supply a ≥ 24 h window yet. A 14.73 h partial window on it is
included as a second data point and shows the same behaviour (below).

## Exact commands

Seed-outcome vocabulary, `cache_state` split, save/restore rates and the
`dispatch_first_byte_ms` buckets (JSON artifact committed next to this file):

```bash
python3 scripts/analyse_slot_ratio_restore.py \
  --log-dir /var/log/llama-proxy \
  --slot-cache-dir /home/rgardler/projects/llm/slot-cache \
  --window "post-fix=2026-11-30T14:47:00,2026-12-01T14:47:00" \
  --window "current-anchor-partial=2026-12-02T00:03:00,2026-12-02T14:47:00" \
  --json > docs/dev/slot-ratio-restore-postfix-2026-12-01.json
```

Per-write-path attribution of the residual `missing_sidecar` seeds:

```bash
python3 scripts/attribute_missing_sidecar.py \
  --log-dir /var/log/llama-proxy \
  --window "2026-11-30T14:47:00,2026-12-01T14:47:00" \
  --json > docs/dev/slot-sidecar-attribution-2026-12-01.json
```

Restart-free proof:

```bash
for f in /var/log/llama-proxy/proxy.log.2026-11-30_{14,20}.gz \
         /var/log/llama-proxy/proxy.log-2026-12-01_00.gz \
         /var/log/llama-proxy/proxy.log.2026-12-01_{02,08,14}; do
  zcat -f "$f"
done | grep -E "Starting LLama Proxy Server|Logging initialised"
# -> only 2026-11-30 14:46:25 (pid 230038), i.e. the anchor, before the window
```

On-disk pairing at report time:

```bash
cd /home/rgardler/projects/llm/slot-cache
echo "snapshots=$(find . -name '*.bin' | wc -l) sidecars=$(find . -name '*.bin.ratio.json' | wc -l)"
find . -name '*.bin' -printf '%f\n' | sed 's/\.bin$//' | sort > /tmp/snaps
find . -name '*.bin.ratio.json' -printf '%f\n' | sed 's/\.bin\.ratio\.json$//' | sort > /tmp/sides
comm -23 /tmp/snaps /tmp/sides   # snapshots without a sidecar
comm -13 /tmp/snaps /tmp/sides   # sidecars whose snapshot is gone
find . -mindepth 2 -name '*.bin' | wc -l   # legacy endpoint-dir snapshots
```

## AC1 (parent) — which write path produced each `missing_sidecar` snapshot

`docs/dev/slot-sidecar-attribution-2026-12-01.json` (post-fix window):

| Write path | Seeds |
|---|---|
| Eviction (`slot_save … saved=True source=eviction`) | **238** |
| Router (`slot_save success …`) | **77** |
| No successful save in the window | **163** |
| **Total `missing_sidecar`** | **478** |

Compare the pre-fix window (605 seeds: eviction 414 / router 181 / none 10).
The mix moved *towards* "no save at all in the window", which is the expected
shape once the directory defect is gone: a session that never got a successful
save cannot have a sidecar. The two named writer-side skips are visible in the
logs instead of being inferred from seed outcomes:

- `slot_sidecar_write_skipped reason=no_trustworthy_count source=eviction
  pairing=no_sidecar_source` — an eviction save with no recorded prompt prefix
  saves its snapshot but writes no sidecar (documented behaviour: never invent
  a token count, LP-0MVK0E80C009HUQC);
- `slot_sidecar_write_skipped reason=no_trustworthy_count source=router` — the
  router's 0-token fallback (LP-0MVVX6RAR002QAUT AC2).

Every residual `missing_sidecar` seed has `stored_messages=0` and `age_s=0`,
i.e. it is a *first* turn with nothing stored — never a stored prefix whose
sidecar went missing. By contrast the 1912 `found` seeds have
`age_s` p50 428.5 s / p90 8 664.6 s: real persisted prefixes.

## AC2 (parent) / AC1 (child) — on-disk pairing

Captured `2026-12-02T15:00:02Z`:

| Count | Value |
|---|---|
| snapshots (`*.bin`) | 9 |
| sidecars (`*.bin.ratio.json`) | 57 |
| **paired** (both present, same directory) | 4 |
| unpaired snapshots | 5 |
| orphan sidecars (snapshot gone) | 53 |
| snapshots in a legacy `{host}-{port}/` subdirectory | **0** |

**Same-directory pairing is universal** — the pre-fix defect (`.bin` in the
root, `.ratio.json` one directory down) is gone; 0 snapshots and 0 sidecars sit
in an endpoint subdirectory. Every live pair sits side by side.

The 5 unpaired snapshots are attributable, and none of them is the pre-fix
defect:

| Session | Cause |
|---|---|
| `herdr-1796222784-1070549-9499` | 2 × `slot_save failed … ReadTimeout` — llama-server completed the write, the proxy recorded `saved=False` and therefore wrote no sidecar |
| `audit-AH-0MX2GUHOD006W94L-parent-1a8f5920` | `slot_save failed … ReadTimeout` (same client-side timeout shape) |
| `audit-AH-0MX0RJJJ7003C44O-parent-cd2fb213`, `audit-RISE-…-parent-f77054ad`, `audit-RISE-…-phase2_deep-c05455d1` | audit sessions: eviction save with no recorded prefix (`slot_sidecar_write_skipped reason=no_trustworthy_count source=eviction`) |

The 53 orphan sidecars are the **reverse** direction (a sidecar outliving its
snapshot). They are inert — the seed path can only report them as
`missing_snapshot` (64 seeds, 2.61 %) — and
`scripts/cleanup-slot-cache.sh` sweeps orphans older than one day on its 04:00
run (rule 3), which is why the population is bounded to roughly one day of
saves. The retire helper (`session._retire_slot_snapshot`) does unlink the pair
together — observed live at 14:59:44Z, `.bin` and `.bin.ratio.json` removed in
the same second — so a surviving sidecar means the snapshot was unlinked in the
~1 s gap between llama-server's `.bin` write and the proxy's sidecar write:

```text
15:01:59 + slot_herdr-1796223078-1073004-20827.bin
15:02:00 + slot_herdr-1796223078-1073004-20827.bin.ratio.json   <- ~1 s later
14:59:44 - slot_herdr-1796223078-1073004-20827.bin              <- pair retire
14:59:44 - slot_herdr-1796223078-1073004-20827.bin.ratio.json
```

That is a retire/save race, not a path defect. Filed as a follow-up (below)
rather than fixed here: this item's ACs are a measurement, and a race fix needs
its own test-first change.

## AC3 (child) — restored vs cold first-byte latency

Same window, `dispatch_first_byte_ms` from local serves, by `cache_state`:

| Group | n | p10 | p50 | p90 | max |
|---|---|---|---|---|---|
| `restored` | 317 | 0.55 | **3.06** | 23.07 | 182.78 |
| `warm` | 1547 | 0.47 | 2.86 | 23.51 | 202.83 |
| `cold` | 777 | 0.36 | **0.70** | 42.20 | 162.56 |

By context bucket (edges 38 000 / 120 000 tokens):

| Bucket | restored n (p50 / p90) | cold n (p50 / p90) | warm n (p50 / p90) |
|---|---|---|---|
| ≤ 38 000 | 243 (2.58 / 16.19) | 761 (0.71 / 42.19) | 1527 (2.80 / 22.78) |
| 38 000–120 000 | 74 (4.56 / 59.40) | 9 (1.71 / 74.76) | 19 (44.53 / 139.02) |

Read this as a **classification** metric, not a speed-up metric: first-byte
time here is proxy-side time-to-first-token after the prefill decision, and
`restored`/`warm` sessions are the *large* ones that would otherwise pay a
cold prefill. The important number is that `restored` is no longer zero and
that it carries 317 samples in a single 24 h window.

## Second data point — current anchor (partial, 14.73 h)

`2026-12-02T00:03:00Z → 2026-12-02T14:47:00Z` (loaded build `0121e6a26`):

| Metric | Value |
|---|---|
| routing decisions | 5 725 |
| `cache_state=restored` | **164** |
| `slot_ratio_seed outcome=found` | **494** |
| `slot_ratio_restored` events | 494 |
| `missing_sidecar` | 437 |
| `slot_save` ok / failed | 77 / 4 |
| `slot_restore failed` | 0 |

Same signature on the current build, so the credit is not a property of one
deploy.

## What the fix was (recap)

`docs/dev/slot-sidecar-pairing-fix-LP-0MVVI8TEU006KTOZ.md`: llama-server writes
`<--slot-save-path>/<basename>` (it rejects subdirectories) while the proxy put
the sidecar, the restore pre-check and the seed lookup under
`<root>/{host}-{port}/`. The fix makes save/restore/sidecar/seed all use the
shared root and keeps the endpoint directory as a legacy read-only candidate.
Landing commits: `5c0f80f9` (path alignment + attribution tool + tests),
`eb626875` (pairing invariants + `slot_sidecar_write_skipped` logging),
`8afa2b0a` (slot-save timeout cliff: eviction saves no longer pinned to the
3.0 s static base).

## Follow-ups filed from this measurement

1. **Orphan sidecars (reverse direction)** — a sidecar can outlive its
   snapshot when a retire races a save (53 on disk, 64 `missing_snapshot`
   seeds = 2.61 % of the window). Inert but untidy; needs a test-first fix
   (per-session save/retire serialisation, or skip the sidecar write when the
   snapshot is already gone). Filed as **LP-0MX6995CP004YE7G**
   (`discovered-from` this item).
2. **Client-side `ReadTimeout` still leaves an unpaired snapshot** — when
   llama-server completes a save after the proxy's read timeout, the snapshot
   lands with no sidecar (`saved=False` → no sidecar write). 3.19 % of router
   saves; every one of the 5 unpaired snapshots on disk traces to it or to the
   documented no-recorded-prefix skip. Filed as **LP-0MX69A1OG008IOLF**
   (`discovered-from` this item).

Neither follow-up blocks the credit: 77.85 % of seeds are `found`, and the
restored credit is applied 1 912 times per 24 h.

## Reproduce

```bash
cd /home/rgardler/projects/llm
python3 scripts/analyse_slot_ratio_restore.py --log-dir /var/log/llama-proxy \
  --slot-cache-dir /home/rgardler/projects/llm/slot-cache \
  --window "post-fix=2026-11-30T14:47:00,2026-12-01T14:47:00" --json | \
  jq '.windows[0] | {seed_outcomes: .seed_outcomes.by_outcome, routing: .routing.by_cache_state, slots}'
```

The 2026-11-30/12-01 log segments are still present in `/var/log/llama-proxy`
(`proxy.log.2026-11-30_14.gz` … `proxy.log.2026-12-01_14`); once rotation ages
them out, the archive
`~/proxy-usage-reports/residency-24h-2026-11-30_to-2026-12-01/raw` covers the
same closed window with a verified `SHA256SUMS` (measurement-windows § 2).
