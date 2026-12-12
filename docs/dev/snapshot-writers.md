# Who writes a snapshot, and why only one of them can pair it

LP-0MXKZ90O3006FP1I. Two writers put `slot_<session>.bin` files into
`slot-cache/`:

| writer | triggered by | writes a sidecar? |
|---|---|---|
| **the proxy** | its own `POST /slots/{id}?action=save` (dispatch `slot_save`, or the eviction save) | **yes** — from a trustworthy token count |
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

## What this item delivers

The measurement and the decision record, not the adoption itself: the numbers
above are what justify changing a routing-path behaviour, and they were not
available before. The adoption is filed as its own follow-up so it can be
measured before and after like every other change here.
