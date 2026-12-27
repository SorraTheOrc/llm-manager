# The snapshot cache cleanup runs every two hours, not once a day

`LP-0MXODJE2N004WAN2`.

## The measurement

`LP-0MXNUG9KZ004HSJ7` made the size cap enforceable at any hour; the daily 04:00
cron then honoured it. But one day of writes refills the cache well past the cap:
19 GB at 04:00 → 37 GB by 07:21 → 79–80 GB by midday.

## The change

`scripts/install-cron.sh` installs the slot-cache cleanup with
`SLOT_CACHE_SCHEDULE` (default `0 */2 * * *`) instead of `0 $((CLEANUP_HOUR+1)) * * *`:
the same script, the same `--protect-minutes 10` in-flight guard, no second
mechanism. `SLOT_CACHE_SCHEDULE` overrides it.

## Effect (2026-12-15, installed and run immediately)

| | before | after |
|---|---|---|
| `slot-cache/` | **80 GB** | **19 GB** |
| files deleted | — | 49 |

The cap now binds throughout the day.

## Tests

`tests/test_install_cron.sh` gains `test_slot_cache_cleanup_is_sub_daily`:
schedule must be sub-daily, must run `cleanup-slot-cache.sh`, and
`SLOT_CACHE_SCHEDULE` must override it.

## Measured effect (recorded 2026-12-27)

The entry is installed as `0 */2 * * * cd /home/rgardler/projects/llm &&
/home/rgardler/projects/llm/scripts/cleanup-slot-cache.sh >>
/home/rgardler/logs/pi-cleanup.log 2>&1` (crontab), and the cleanup log's last
write is `2026-12-27 10:00:01` — the 2-hourly firing confirmed.

Per-run summaries over the last ~24 h (12 two-hourly runs, `SUMMARY: N files
deleted; cache is now X GB (was Y GB)`): recorded cache sizes **0–12 GB**
(max **12 GB**), current `slot-cache/` **4.3 GB / 13 files**. Against the 37 GB
pre-change observation (and the 80 GB pre-schedule peak) the cache stays far
under the cap between runs; the cap binds throughout the day.
