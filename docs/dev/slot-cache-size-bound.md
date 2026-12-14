# Bounding the snapshot cache inside a day

`LP-0MXNUG9KZ004HSJ7`.

## The measurement

`slot-cache/` held **141 GiB across 160 files, every one younger than a day**:

```
<1d: 160 files, 140.4 GiB
```

So the configured `--max-size-gb 20` cap could **never** bind: the size rule
skipped every file younger than `--min-age-days 1`. The daily 04:00 cleanup ran
and reported `cache is now 22 GB (was 22 GB)` — it was correct about what it saw,
and a single day of writes had already added 118 GiB on top.

The completion-save path (`LP-0MXNI4MCY000Q1NL`) multiplies write volume, so this
was going to get worse, not better.

## The fix

Under **size pressure** the protection is a short in-flight window
(`--protect-minutes`, default **10**) instead of a day:

- a snapshot written in the last 10 minutes is never swept (a save may be in
  flight);
- the oldest pairs go until the cap is met, taking the `.ratio.json` sidecar with
  each one (no orphan sidecars);
- the day-long `--min-age-days` protection still governs the **age** rule and the
  **orphan sidecar** rule, unchanged.

## Measured effect

Running the fixed script on 2026-12-15 00:10:

| | before | after |
|---|---|---|
| `slot-cache/` | **140 GB** | **19 GB** |
| files | 160 | 27 |
| disk free | 646 GiB | **766 GiB** |

**121 GiB reclaimed**, and the cap is now reachable at any hour instead of only
just after 04:00.

## What is not in this change

The remaining scope of the item — snapshotting on idle-timeout and
slot-assignment-freed release paths, `snapshot_planned=True` on eviction, and
save-timeout retry — is tracked in the item; this change closes the operational
risk (an unbounded cache) that was the most urgent part.
