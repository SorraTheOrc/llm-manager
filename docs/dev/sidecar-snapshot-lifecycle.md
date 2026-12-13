# A sidecar and its snapshot live and die together

LP-0MX6995CP004YE7G. The risk is a race with a one-second window:

```
15:01:59 + slot_<session>.bin                 (llama-server writes it)
15:02:00 + slot_<session>.bin.ratio.json      (the proxy writes it, after the save response)
14:59:44 - slot_<session>.bin                 (a retire lands inside that gap)
```

The retire helper removes the pair together, so the damage is one-sided: the
snapshot goes, the sidecar arrives afterwards and stays. Such an orphan can only
ever seed as `outcome=missing_snapshot`, and until now only the daily cleanup
removed it.

## Chosen fix: the writer refuses to create an orphan

`write_slot_ratio_sidecar` now checks the snapshot twice:

1. **before** writing — if the snapshot is already gone, nothing is written and
   `slot_sidecar_write_skipped reason=snapshot_absent source=writer` is logged;
2. **after** the atomic replace — if the snapshot vanished during the write, the
   sidecar just created is removed immediately and
   `slot_sidecar_orphaned_removed reason=snapshot_retired_during_write` is logged.

Both checks are best-effort and never raise: a metrics path must not fail a save.

This was chosen over serialising save and retire per session because it needs no
lock, cannot deadlock with the dispatch path, and closes the race at the only place
that can create the orphan.

## Measured state at the time

`slot-cache` currently holds **0 orphan sidecars**, so this closes a race that was
observed on 2026-12-02 (53 orphans) rather than one active today. It also removes
the two `missing_snapshot`-only population's supply, so the seed outcome becomes
purely a statement about snapshots that exist.

## Tests

`proxy/tests/test_sidecar_never_outlives_snapshot.py` — a live snapshot is paired;
a retired snapshot gets none; a retire *during* the atomic replace leaves no
orphan; both log lines are asserted; and the retire helper still removes the pair.
