# Snapshot / sidecar reconciliation

LP-0MXKS3P0G005MDYM. Two questions that a single number conflates:

1. **Is the writer losing pairings right now?** — needs only the snapshots written
   *inside* the window.
2. **How does the cache look overall?** — a cumulative ratio over every run since
   the feature existed.

A cumulative ratio ("44 % unpaired") cannot answer (1), and quoting it as if it
could produced a wrong defect report on 2026-12-12: the disk held **187 snapshots
and 106 sidecars**, but the newest saves *were* being paired — the unpaired files
included 78 written before the window, some from the previous day.

## What the tool reports

| quantity | source |
|---|---|
| saves logged | `slot_save success` in the window |
| skips / failures logged | `slot_sidecar_write_skipped` / `..._failed`, by reason |
| snapshots written in the window | `.bin` mtime ≥ window start |
| of those paired / unpaired | sidecar presence beside each `.bin` |
| older unpaired | `.bin` older than the window with no sidecar — **history** |

The verdict is healthy when ≥ 80 % of the window's snapshots are paired, and it
says so *while naming the older files* as the reason the cumulative ratio looks
worse. Only an **unexplained remainder** among in-window snapshots justifies
calling the writer defective.

## The silent branch it found

`proxy/proxy/router.py` guarded its pairing block with

```python
if session_id and srv.current_model:
```

with **no `else`**, so a save lacking either wrote an unseedable snapshot and
logged nothing — neither a sidecar nor a skip. That branch is now logged as
`slot_sidecar_write_skipped reason=no_session_id|no_current_model source=router`.

## A bug in the first version of this tool

It stored *bin* names in a set and tested `name + ".ratio.json" in set`, so
nothing ever matched and every snapshot read as unpaired. Pinned by
`test_a_paired_snapshot_is_counted_as_paired`.
