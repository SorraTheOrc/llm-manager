# Who writes a snapshot, and why only one of them can pair it

LP-0MXKZ90O3006FP1I. Two writers put `slot_<session>.bin` files into
`slot-cache/`:

| writer | triggered by | writes a sidecar? |
|---|---|---|
| **the proxy** | its own `POST /slots/{id}?action=save` (router/request, turn-completion, deferred retry, or eviction save) | **yes** — from a trustworthy token count |
| **llama-server** | its own context-checkpoint machinery, enabled by `--slot-save-path` (set in `models.ini` under `[global]`) | **no** — the proxy never sees the write |

llama.cpp logs the second continuously as `slot save_slot_ch: … appended N
context checkpoint(s) … to '<path>'`. Those files are real snapshots of a
session's KV, but nothing ever pairs them, so every later seed reports
`missing_sidecar` and the session cannot be restored.

## Measured split (3 h window, `classify_snapshot_writers.py`)

| class | snapshots | with a sidecar |
|---|---|---|
| `proxy_saved` | 7 | **7 (100 %)** |
| `engine_checkpoint` | 5 | **0 (0 %)** |

So the proxy's writer is reliable *when it runs*; the loss comes entirely from
files it never wrote. This is the number the earlier items were missing — they
were fixing a writer that was not at fault for those files.

## Chosen direction: adopt what the engine wrote

**Decision (b) in the item's terms.** Making the proxy the only writer would mean
disabling the engine's saving and losing snapshots for sessions the proxy never
explicitly saves; adopting costs nothing and recovers ~40 % of snapshots in the
measured window.

The adoption rule, when implemented, must keep the project's hard constraint:

- write a sidecar for an engine-written file **only** when the proxy holds a
  trustworthy count for that session (`get_recorded_prompt_prefix` /
  `sidecar_cached_tokens`), prefix-matched against the incoming conversation;
- otherwise write nothing and record the reason — never invent a token count;
- bound the work (one attempt per seed, no retry storm) and fail open, because it
  runs on the routing path.

## Adoption is now active (LP-0MXKZGJVS00182TC)

On a seed attempt whose `.bin` has **no sidecar**, the proxy now pairs it from a
count it already trusts, before reporting `missing_sidecar`:

1. `provider.get_recorded_prompt_prefix(model, session)` — accepted only when its
   message fingerprints still prefix-match the incoming conversation;
2. else, with `local_residency_sidecar_full_coverage_enabled` on, the uncapped
   sidecar measurement (`provider.get_sidecar_prefix_measurement`) — the same
   measured prompt when the divergence ceiling zeroed the routing prefix
   (LP-0MXRHC78N009URL9); its fingerprints must still prefix-match;
3. otherwise nothing.

The proxy's own save paths (router, completion, deferred retry and eviction)
all pair the sidecar, and a client-side save timeout reconciles a stable
snapshot before pairing it (LP-0MXRHC78N009URL9).

Guards, because this runs on the routing path:

| guard | behaviour |
|---|---|
| never invent a count | no trustworthy record ⇒ no sidecar, `slot_sidecar_adopt_skipped reason=no_trustworthy_count` |
| prefix match | a drifted head ⇒ no sidecar, `reason=prefix_mismatch` |
| bounded | exactly **one** attempt per seed, no retry |
| fail-open | any error ⇒ `None`, the seed behaves exactly as before |
| idempotent | an existing sidecar is read, never rewritten |

Success is logged as `slot_sidecar_adopted session=… cached_tokens=<n> slot=<basename>`.

## What this item delivers

The measurement and the decision record: the numbers above justified changing a
routing-path behaviour. The chosen direction is implemented and active — the
seed-time adoption shipped as its own follow-up (LP-0MXKZGJVS00182TC, commit
c5d7de587) so it could be measured before and after like every other change
here.

The never-invent-a-token rule is enforced in that adoption: a sidecar is
written only from a trustworthy count (prefix-matched against the incoming
conversation), otherwise no sidecar is written and the reason is recorded
(`slot_sidecar_adopt_skipped reason=no_trustworthy_count|prefix_mismatch`).
The before/after measurement is recorded on this item.
