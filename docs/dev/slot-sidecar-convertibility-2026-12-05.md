# Residual `missing_sidecar` convertibility baseline and attribution

**Work item:** LP-0MXB3EHKJ004D3YL (first verification slice of
LP-0MX4UR1ET006Q4XF, AC1).
**Inputs (not duplicates):** LP-0MVTFITHI00948Y5 (the `slot=<basename>` seed
line that makes this join possible) and LP-0MVVLQMG1000843Q (the ≥ 24 h
post-deploy pairing verdict and its 2026-11-30/12-01 window).
**Measured:** 2026-12-07T00:55Z over the most recent **closed, restart-free**
≥ 24 h window (`2026-12-05T11:08:00Z → 2026-12-06T11:08:00Z`).
**Machine-readable companion:** [`slot-sidecar-convertibility-2026-12-05.json`](slot-sidecar-convertibility-2026-12-05.json).

## Verdict in one paragraph

Of the 358 `missing_sidecar` seed outcomes in the window, **137 (38.3 %) are
convertible** — the save that produced the snapshot had a trustworthy
cached-token count at save time — and **221 (61.7 %) are structurally
unconvertible** (142 had no successful save in the window at all, and 79 came
from an eviction save that logged `reason=no_trustworthy_count`). Converting
every convertible seed would lift the seed-hit rate from **82.04 %** to
**88.45 %** (1,891 / 2,138), which is **1.55 pp short of the ≥ 90 % bar**.
The earlier 2026-11-30/12-01 window delivers **90.64 %** on the same rule, so
the bar is only marginally reachable and the achievable rate is sensitive to
how many seeds happen to trail a no-count eviction save. Planning therefore
cannot promise ≥ 90 % from the convertible bucket alone: the 221-seed
structural floor (no-save + no-count) must also be addressed.

## Window selection (restart-free, ≥ 24 h)

Per [`measurement-windows.md`](measurement-windows.md) a window is restart-free
by definition and its anchor is the restart that loaded the current build.

- anchor restart: `2026-12-05T11:07:22Z` (`Starting LLama Proxy Server`;
  live process pid 357433 started `11:07:20Z`);
- window start: `2026-12-05T11:08:00Z` (first whole minute after the restart);
- window end: `2026-12-06T11:08:00Z` (start + 24 h);
- restart-free proof: `grep 'Starting LLama Proxy Server'` across the window's
  log segments returns **only** the anchor line at `11:07:22Z` (before the
  window), and the process is still the same pid at report time
  (`2026-12-07T00:46Z`) — no restart inside the window;
- fix present: `git merge-base --is-ancestor 5c0f80f9 HEAD` → true, and
  `5c0f80f9` is an ancestor of `origin/dev` (the writer-side pairing fix and
  the `slot_sidecar_write_skipped` logging are in the deployed tree).

## Denominator and pre-change baseline (restated against the ≥ 90 % target)

The seed-hit rate denominator is **every `slot_ratio_seed` lookup** in the
window (found + every non-found outcome), the same definition used by the
parent's 48 h baseline and the post-fix verdict.

| Baseline | `found` | lookups | seed-hit rate |
|---|---|---|---|
| 48 h parent baseline (LP-0MX4UR1ET006Q4XF) | 5,142 | 7,091 | **72.50 %** |
| 2026-11-30/12-01 post-fix (LP-0MVVLQMG1000843Q) | 1,912 | 2,456 | **77.85 %** |
| **This window (2026-12-05/12-06)** | **1,754** | **2,138** | **82.04 %** |
| Target (parent AC1) | — | — | **≥ 90 %** |

The ≥ 90 % target is restated against this denominator: it requires
`found ≥ 0.90 × 2,138 = 1,925` lookups, i.e. **+171 over today's 1,754**.

## Attribution per writer path (window totals)

`scripts/attribute_missing_sidecar.py` attributes each `missing_sidecar` seed
to the most recent **successful** save for that session prefix in the window.
The three buckets and their window totals:

| Write path | This window (12-05/06) | 2026-11-30/12-01 | 48 h parent window (re-run) |
|---|---|---|---|
| Eviction (`saved=True source=eviction`) | **194** | 238 | 794 |
| Router (`slot_save success …`) | **22** | 77 | 286 |
| No successful save in the window | **142** | 163 | 612 |
| **Total `missing_sidecar`** | **358** | **478** | **1,692** |

The per-bucket counts sum to the window total in every column
(194 + 22 + 142 = 358; 238 + 77 + 163 = 478; 794 + 286 + 612 = 1,692).

Seed-outcome vocabulary in this window: `found` 1,754 · `missing_sidecar` 358 ·
`missing_snapshot` 26 = **2,138 lookups**. Successful saves: eviction 101,
router 637; `eviction_save_failed` 5; `slot_busy` persistence skips 961.

### Reconciling the parent's 1,856 figure

The parent cites **1,856 `missing_sidecar` of 7,091 lookups**. Re-running the
attribution today over the same 48 h window (`2026-11-29T15:25Z →
2026-12-01T14:25Z`) yields **1,692 of 6,832**. The 164-seed / 259-lookup delta
is **log retention** (earlier segments have since been rotated out of
`/var/log/llama-proxy`), not a methodology change: the same tool, the same
window, the same writer-path rules. That 48 h window is **not restart-free** —
it contains proxy restarts at `2026-11-30T10:24Z…10:31Z` (five rapid restarts)
and `2026-11-30T14:46Z` — which is why the child AC's restart-free requirement
is satisfied by the 12-05/06 window (358 seeds) rather than by the 48 h
population. Both attributions sum to their window totals.

## Convertibility classification

**The test for "convertible" is explicit.** A `missing_sidecar` seed is
**convertible** when the save it is attributed to had a *trustworthy cached-token
count or stored prompt prefix at save time* — operationally, that save did
**not** emit `slot_sidecar_write_skipped reason=no_trustworthy_count` for the
same session and writer path. It is **structurally unconvertible** when:

- the attributed save emitted `reason=no_trustworthy_count` (the writer had no
  honest count and must not invent one — the eviction no-prefix skip or the
  router 0-token fallback), or
- there was no successful save in the window to convert at all
  (`no-save-in-window`).

A skip line is written in the same save call as the `slot_save` line, so the
script pairs a skip to the latest preceding same-session/same-path save within
a tight 5 s window; a looser pairing would borrow a neighbouring save's skip and
misclassify a convertible seed.

### By bucket (this window)

| Bucket | Seeds | Convertible | Structurally unconvertible | Mechanism |
|---|---|---|---|---|
| Eviction | 194 | **115** (59.3 %) | **79** (40.7 %) | `eviction_pairing` 115 · `eviction_no_trustworthy_count` 79 |
| Router | 22 | **22** (100 %) | **0** (0 %) | `router_pairing` 22 |
| No save in window | 142 | **0** (0 %) | **142** (100 %) | `no_save_in_window` 142 |
| **Total** | **358** | **137** (38.3 %) | **221** (61.7 %) | |

Mechanism counts: `eviction_pairing` 115, `eviction_no_trustworthy_count` 79,
`router_pairing` 22, `no_save_in_window` 142.
Convertible + structurally-unconvertible = 137 + 221 = **358 = the window
total** (every attributed seed is classified exactly once).

The pairing-skip evidence is small and fully enumerated: **8** eviction
`no_trustworthy_count` skips in the window (sessions `01a247d3` 1,
`audit-PH` 1, `herdr-17` 6) and **0** router skips. Those 8 events are enough
to strand 79 seeds (`01a247d3` alone trails a single skipped eviction save for
66 seeds), which is why the convertible share moves between windows.

### Per-session breakdown (this window)

| Session prefix | Total | Eviction conv/unconv | Router conv/unconv | No-save |
|---|---|---|---|---|
| `01a246a1` | 71 | 71 / 0 | 0 / 0 | 0 |
| `01a247d3` | 66 | 0 / 66 | 0 / 0 | 0 |
| `audit-PH` | 55 | 30 / 11 | 0 / 0 | 14 |
| `herdr-17` | 32 | 8 / 2 | 22 / 0 | 0 |
| `01a247f5` | 32 | 0 / 0 | 0 / 0 | 32 |
| `01a248d5` | 26 | 0 / 0 | 0 / 0 | 26 |
| `01a24803` | 17 | 0 / 0 | 0 / 0 | 17 |
| `audit-LP` | 14 | 0 / 0 | 0 / 0 | 14 |
| `01a246b9` | 13 | 0 / 0 | 0 / 0 | 13 |
| `audit-VC` | 9 | 0 / 0 | 0 / 0 | 9 |
| `audit-WL` | 8 | 0 / 0 | 0 / 0 | 8 |
| `audit-FO` | 7 | 0 / 0 | 0 / 0 | 7 |
| `audit-AH` | 6 | 6 / 0 | 0 / 0 | 0 |
| `01a246de` | 2 | 0 / 0 | 0 / 0 | 2 |
| **Total** | **358** | **115 / 79** | **22 / 0** | **142** |

### Convertibility across the comparison windows

| Window | `missing_sidecar` | Convertible | Unconvertible | Convertible share |
|---|---|---|---|---|
| 2026-12-05/12-06 (this) | 358 | 137 | 221 | 38.3 % |
| 2026-11-30/12-01 (post-fix) | 478 | 314 | 164 | 65.7 % |
| 48 h parent window (re-run) | 1,692 | 679 | 1,013 | 40.1 % |

The 2026-11-30/12-01 window has almost no no-count eviction skips (1 seed),
whereas this window and the 48 h window carry a material no-count eviction
population (79 and 401 seeds). The convertible share, and therefore the
projection, is **window-sensitive** — it is dominated by whether a handful of
eviction saves happened to have a recorded prefix.

## Post-change seed-hit rate the convertible buckets would deliver

Projection rule: `(found + convertible) / window_seed_lookups`, i.e. assume
every convertible `missing_sidecar` seed becomes `found` and nothing else
changes (the 26 `missing_snapshot` orphan-sidecar seeds stay non-found — they
have no snapshot to pair).

| Window | found | convertible | lookups | projected rate | vs ≥ 90 % |
|---|---|---|---|---|---|
| **2026-12-05/12-06 (this)** | 1,754 | 137 | 2,138 | **88.45 %** | **−1.55 pp** |
| 2026-11-30/12-01 (post-fix) | 1,912 | 314 | 2,456 | 90.64 % | +0.64 pp |
| 48 h parent window (re-run) | 5,072 | 679 | 6,832 | 84.18 % | −5.82 pp |

On the AC's primary (most recent restart-free) window the convertible bucket
alone does **not** reach the bar: 1,891 / 2,138 = 88.45 %, 34 seeds short (the
bar needs `found = 1,925`). Even on the most favourable comparison window it
clears by only 0.64 pp. The ≥ 90 % target is therefore **not achievable by
writer-side sidecar pairing coverage alone**; closing it requires the
structural buckets:

- the **79 no-count eviction seeds** need the session's prompt prefix recorded
  before eviction (so the save has an honest count — a separate, test-first
  writer change), and
- the **142 no-save seeds** need the persistence gate to admit a save: every one
  of their sessions logged at least one `slot persistence skipped reason=slot_busy`
  in the window, so the `slot_busy` gate (not sidecar pairing) is the proximate
  cause.

## Reliability and limitations

- **8-char session-prefix collisions.** The proxy logs sessions truncated to 8
  characters, so attribution merges every full session ID sharing a prefix. In
  this window six prefixes are heavily collided — `herdr-17` (248 distinct full
  IDs), `audit-WL` (225), `audit-LP` (138), `audit-FO` (105), `audit-PH` (104),
  `audit-AH` (13) — and `audit-VC` shares 4 IDs; together these cover **131 of
  the 358 seeds**. For those seeds the "most recent save for the prefix" may
  belong to a *different* session, so the convertible tag is **approximate and
  the 137 count is an upper bound**. The seven `01a24*` prefixes are effectively
  single-session (2 IDs each, the truncation duplicate) and cover 227 seeds;
  among them only 71 (all `01a246a1`) are convertible.
- **`no-save-in-window` means no save *in the window*, not "never saved".** The
  snapshot found by the seed path for these sessions predates the window, so no
  writer change inside the window can attach a count to it — structurally
  unconvertible for this snapshot, though future saves would be covered.
- **`missing_snapshot` is a different class.** The 26 `missing_snapshot` seeds
  are orphan sidecars whose snapshot is gone (reverse direction); they are not
  convertible by sidecar pairing and are retained in the denominator.
- The projection is a **static upper bound**: it assumes the writer change
  converts every convertible seed with no new failures, and it does not model
  router-side 0-token fallbacks that could reappear under different traffic.

## Reproduction — exactly one command

```bash
python3 scripts/attribute_missing_sidecar.py \
  --log-dir /var/log/llama-proxy \
  --window "2026-12-05T11:08:00,2026-12-06T11:08:00" \
  --json > docs/dev/slot-sidecar-convertibility-2026-12-05.json
```

This single command reproduces the JSON companion and every number in this
report: `seed_outcomes`, `missing_sidecar_attribution`, the new
`missing_sidecar_convertibility` split (`by_bucket`, `by_mechanism`),
`sidecar_write_skips`, and `seed_hit_rate` (including the `88.45 %`
projection and `1.55 pp` shortfall). The pre-existing output keys
(`window`, `seed_outcomes`, `successful_saves`, `persistence_skips`,
`missing_sidecar_seeds`, `missing_sidecar_attribution`,
`distinct_missing_sidecar_sessions`, `sessions`) are unchanged, so the
attribution stays directly comparable with
[`slot-sidecar-attribution-2026-12-01.json`](slot-sidecar-attribution-2026-12-01.json).

Comparison windows are reproduced the same way with their own `--window`:

```bash
python3 scripts/attribute_missing_sidecar.py --log-dir /var/log/llama-proxy \
  --window "2026-11-30T14:47:00,2026-12-01T14:47:00" --json | \
  jq '{seed_outcomes, missing_sidecar_attribution, missing_sidecar_convertibility, seed_hit_rate}'
```

The 48 h parent window (`2026-11-29T15:25:00,2026-12-01T14:25:00`) is
reproduced identically; it is **not** restart-free (restarts at
`2026-11-30T10:24Z…10:31Z` and `2026-11-30T14:46Z`).

## What this means for the rest of the plan

The 1,856-seed residual is **not** a single convertible pile. On a restart-free
≥ 24 h window it is roughly two-fifths convertible and three-fifths
structurally unconvertible, and the convertible two-fifths are worth about
+6.4 pp (82.04 % → 88.45 %), not the ≥ 90 % bar. The later children of
LP-0MX4UR1ET006Q4XF that change the writer must therefore budget for the
**no-count eviction** path (record the prompt prefix before eviction) and the
**no-save** path, not only for sidecar pairing, or restate AC1's bar against
what the convertible bucket can actually deliver.
