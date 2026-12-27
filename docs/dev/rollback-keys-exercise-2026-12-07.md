# Rollback-key deactivation exercise — 2026-12-07

**Work item:** `LP-0MXB3EQ3000972DL` (parent `LP-0MX4UR1ET006Q4XF` AC6/AC8)
**Mechanisms:** 1 — sidecar writer coverage; 2 — verified-idle foreign-lease reuse
**Exercise tool:** `scripts/exercise_rollback_keys.py`
**Base revision:** `c92867516` (`origin/dev`)
**Verdict:** PASS — each key, on its own, restores the pre-change behaviour at
`false` and the post-change behaviour at the restored `true`.

## What was exercised, and how

Each key was exercised **on its own**, one state at a time, with the shipped
`proxy/config.yaml` loaded and only that one value overridden. Each state runs
in a **fresh interpreter** — the restart that reloads configuration. Every
observation below is produced by the shipped seams (no mocks, no live proxy):
`session._write_eviction_sidecar` / `slot_cache_ratio.full_coverage_enabled`
for mechanism 1, and `provider._get_local_concurrency_info` with
`idle_reuse_admitted` for mechanism 2.

The exercise does **not** restart the live proxy. The repository's design rule
(`docs/dev/slot-management-design.md` §12) is that a group of items takes a
single operator restart rather than one restart per item, so the production
restart that loads these changes remains the operator step recorded against
`LP-0MXB3EPG5006BEKC`'s post-deploy window.

Reproduce with one command:

```bash
python3 scripts/exercise_rollback_keys.py          # human-readable log
python3 scripts/exercise_rollback_keys.py --json   # full records
```

The exercise is also pinned by
`proxy/tests/test_rollback_keys_config_docs.py::test_deactivation_exercise_reproduces_both_rollbacks`.

## Mechanism 1 — `local_residency_sidecar_full_coverage_enabled`

Scenario: a local turn's measured `prompt_progress` (`total=18142`,
`cache=0`) proves the previous prefix was not reused, so the routing credit is
corrected to `0`; the snapshot still holds the whole measured prompt and is then
evicted and saved.

| State | Observed |
| --- | --- |
| `false` (rollback) | **no sidecar written**; `slot_sidecar_write_skipped reason=no_trustworthy_count source=eviction pairing=no_sidecar_source` — the pre-change writer coverage exactly |
| `true` (restored) | **sidecar written**, `cached_tokens=18142` = the uncapped measured prompt, paired with the same message fingerprints |

Recorded lines at `false`:

```text
routing_divergence_feedback model=Qwen3 session=rollback-exercise deficit_ratio=1.0000 measured_reusable_tokens=0 measured_new_tokens=18142 ...
routing_divergence_feedback_applied model=Qwen3 session=rollback-exercise recorded_tokens=18142 corrected_tokens=0 deficit_ratio=1.0000
slot_sidecar_write_skipped reason=no_trustworthy_count source=eviction pairing=no_sidecar_source session=rollback slot=0 model=Qwen3
```

At `true` the same two divergence lines are emitted and the sidecar is written;
no skip line. The count is always a measurement — the rollback removes the
pairing, it never invents a count.

## Mechanism 2 — `local_idle_lease_reuse_enabled`

Scenario: two **foreign** leases at the routing concurrency gate, both
verified idle (`active` false/true, empty `streaming_dispatch_tokens`), pool
size 2, with the ETA guard having admitted the newcomer.

| State | Free slots at the gate | Free slots after reuse admission | Verdict |
| --- | --- | --- | --- |
| `false` (rollback) | 0 / 2 | 0 / 2 | falls through with `local_concurrency_limit` — the pre-change occupancy semantics |
| `true` (restored) | 0 / 2 | 2 / 2 | served locally — both verified-idle foreign leases reused |

The `false` state reproduces the pre-change count byte-for-byte: the admission
argument is inert when the key is off, so the pool still reads as full and the
request is exiled exactly as before the change.

## Interpretation

- Both mechanisms are individually disableable by **one configuration value**,
  with no code revert and no extra restart-ordering constraint beyond the usual
  process restart (or `POST /admin/reload-config`, which re-reads the config
  without a restart).
- A missing or malformed value keeps the preserved default (`true`), so a typo
  can never silently disable either rollback — pinned by
  `test_missing_or_malformed_value_keeps_each_default`.
- The keys, their rollback blocks and the operator-facing documentation are
  pinned by `proxy/tests/test_rollback_keys_config_docs.py`, so config, readers
  and the three documents (`proxy/README.md`, `proxy/docs/routing.md`,
  `docs/dev/slot-management-design.md` §13) cannot drift apart.
