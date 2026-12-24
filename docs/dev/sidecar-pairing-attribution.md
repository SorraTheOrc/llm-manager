# Unpaired snapshots are now attributable

LP-0MXIXXGIU001MEBY. 27 % of slot snapshots (38 of 138 on 2026-12-11) carried no
ratio sidecar, while only **two** `slot_sidecar_write_skipped` events were
logged. The unpaired population therefore had **no attributable cause at all**,
because three very different situations were indistinguishable from the logs:

| situation | before | consequence |
|---|---|---|
| no trustworthy token count | logged (`slot_sidecar_write_skipped`) | benign, explainable |
| pairing raised | **DEBUG only** | invisible at shipped log level |
| `write_slot_ratio_sidecar` returned `False` | **silent** | invisible entirely |
| a path that never pairs | silent by design | indistinguishable from the above |

That last row is why the item could not simply be "fix the writer": with the
first three collapsed into silence, a snapshot written by a path that has no
pairing step looks exactly like one whose pairing failed.

## Change

Both pairing call sites now log every failure at **INFO** with a cause and the
pairing state:

- `proxy/proxy/session.py::_write_eviction_sidecar` — checks the return value
  (`slot_sidecar_write_failed reason=write_returned_false source=eviction
  pairing=no_sidecar`) and logs exceptions as `reason=exception error=<Type>`
  instead of DEBUG with a traceback.
- `proxy/proxy/router.py` (dispatch `slot_save` path) — same treatment with
  `source=dispatch`.

The existing `slot_sidecar_write_skipped reason=no_trustworthy_count` line is
unchanged: a genuinely uncountable save keeps its distinct, honest reason.

## What this buys

The next window can answer the question that could not be answered today: for
each unpaired `.bin`, is the cause *no count* (benign), *exception*, *False
return*, or *no pairing step on that path*? Any residue after these three are
accounted for is, by elimination, a write path with no pairing call — which is
then identified by name rather than inferred.

## Tests

`proxy/tests/test_sidecar_pairing_attribution.py`:

- a `False` return logs `reason=write_returned_false` with the pairing state;
- an exception logs at INFO with `reason=exception error=<Type>`;
- a successful write logs nothing (negative control);
- the pre-existing no-count skip keeps its own line and does not double-log.

## Post-instrumentation measurement (AC3) — 24 h window 2026-12-22 23:30 → 2026-12-23 23:30 UTC

Measured with the committed tools on a fresh restart-free 24 h window:

```bash
python3 scripts/explain_seed_quality.py --log-dir /var/log/llama-proxy \
    --start "2026-12-22 23:30:00" --end "2026-12-23 23:30:00" --json
python3 scripts/attribute_missing_sidecar.py --log-dir /var/log/llama-proxy \
    --window "2026-12-22T23:30:00Z,2026-12-23T23:30:00Z" --json
```

- Seeds: **2,642**; found **1,590** = **60.2 %** (baseline 65 %); outcomes:
  `unknown` 1,049, `missing_sidecar` **2**, `prefix_mismatch` 1.
- Diagnosis: dominant cause is **prefix** (1,050 seed failures on prefix
  grounds: 1,049 `unknown` + 1 `prefix_mismatch`), not the writer.
- `missing_sidecar` by writer path (AC3): **2, both `no-save-in-window`**
  (structurally unconvertible — no save happened in the window for those
  sessions).
- Writer outcomes in the window: `save_ok` 160, `save_failed` 17,
  `skip:no_trustworthy_count` 5.
