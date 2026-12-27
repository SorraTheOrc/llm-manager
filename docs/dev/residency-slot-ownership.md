# Residency slot ownership: adjudicated hypotheses (2026-12-10)

Committed verdicts on the mechanism hypotheses raised by
LP-0MXHML0OJ0045WL6 after resident-prefix admission fell to zero on the
2 × 327 680-token geometry. This document is **docs-only**: it changes no
production behaviour (parent AC5). Its purpose is that the children which
follow fix the mechanism the evidence supports, not the one the parent item
originally guessed.

| Item | Role |
|---|---|
| LP-0MXHML0OJ0045WL6 | parent (residency/slot ownership after the window increase) |
| LP-0MXHNBAPZ002Y9HP | this adjudication |
| LP-0MXHNARJP007XGV5 | hermetic harness that pins the defects (`proxy/tests/test_slot_ownership_lifecycle.py`) |
| LP-0MXHNB0N2002WBOT | per-decision `no_slot` attribution (makes H1/H2 falsifiable per window) |
| LP-0MXHNBJYD008YTRO | pin the served slot to the owned candidate (fixes H3) |
| LP-0MXHNBSR0001E88G | close the ownership leak and add slot-holder liveness (fixes H2/H4) |
| LP-0MXHNC12Y0028IQ7 | re-measure after the fix and make the report honest (uses the frozen baseline below) |

Related documentation: [slot-persistence-analysis-harness.md](../slot-persistence-analysis-harness.md)
(the log corpus reader), [local-slots-observability.md](../local-slots-observability.md)
(what `available_slots` / `slots_stale` mean), and the analyser in
`.pi/skills/proxy-usage-analysis/` (every figure below is reproducible with it).
[`residency-slot-ownership-deploy-2026-12-10.md`](residency-slot-ownership-deploy-2026-12-10.md)
records the deploy that put all three fixes in front of live traffic, with the
window anchor the re-measurement must cite.

## Verdicts at a glance

| # | Hypothesis (as stated on the parent item) | Verdict | Mechanism that is actually evidenced | Fix owner |
|---|---|---|---|---|
| H1 | The residency decision runs **before** the session is assigned a slot, so `no_slot` is structural for the first decision of every turn | **REFUTED** | Candidate-first admission is already implemented and is exercised on every decision: `slot_candidate=none` ⇔ unmeasured (695/695 lines), `slot_candidate=0\|1` ⇔ measured (330/330) | none; LP-0MXHNB0N2002WBOT keeps it falsifiable per window |
| H2 | **Long tenancy**: one long-lived session holds a slot for a long time while the other slot serves everyone else | **REFRAMED** | Not a long *request*: 97.3 % of denials occurred while at least one slot was **idle**, and 25.0 % while **both** were idle. A slot stays **bound** to a session after its request has finished processing, so the pool behaves as a 2-session cap, not a 2-request cap | LP-0MXHNBSR0001E88G (+ LP-0MXHNB0N2002WBOT to attribute it) |
| H3 | **No slot affinity**: the dispatch never asks for the session's own slot, so even a measured lookup reads zero | **CONFIRMED** | The main local dispatch never sends `id_slot`; llama-server picks the slot. 321 of 330 measured decisions read `n_past_actual=0`, and with contention fully cleared (258/258 measured) **admission was still 0** because the measurement reads zero | LP-0MXHNBJYD008YTRO |
| H4 | **New**: in-process registry exhaustion with no liveness, cleared only by a process restart at 14:08 | **REFRAMED** (half accepted) | Exhaustion *without* a liveness check is real (registry refusals with every slot idle). The "only a restart clears it" half is **false**: there was no restart at 14:08 (log rotation), denials continued after it, and the binding set self-healed by 15:40 with no restart | LP-0MXHNBSR0001E88G |

## How the evidence was produced

Corpus (two files, one process — see [the 14:08 boundary](#the-1408-boundary-is-a-log-rotation-not-a-restart)):

```bash
L=/var/log/llama-proxy/proxy.log.2026-12-10_08   # 08:19:46 -> 14:08:31
N=/var/log/llama-proxy/proxy.log                 # 14:08:48 -> now (16:00 at the time of writing)
```

Two definitions matter and are easy to confuse:

- **`slot_owner_session=`** on a `routing_resident_prefix` line is the **registry
  binding**, not a live request: the residency view joins the in-process
  registry (`proxy.session._slot_owners`) onto the `/slots` snapshot
  (`proxy/residency.py::get_residency_view`, which builds each
  `SlotResidency(owner_session=owners.get((ep, slot_id)))`).
  So "X owns a slot" means "the proxy's registry still binds a slot to X".
- **`available_slots=`** on a `status_request` line is `count(slots[] where
  is_processing == false)` from llama-server's `/slots`
  (`proxy/handlers.py`, `status_schema_version: 6`). It describes the engine,
  not the registry.

Report-derived figures (the deterministic CLI, which is what the daily report
and the audit read):

```bash
python3 .pi/skills/proxy-usage-analysis/scripts/analyze_proxy_usage.py \
  --start "<window start>" --end "<window end>" \
  --no-discord --no-metrics-update --output-dir /tmp/window --json
```

### Current window: measurement collapses to "no slot", admission to zero

Raw decision census over `$L` (whole file, 08:19:46 → 14:08:31):

```bash
grep -h 'routing_resident_prefix' $L \
  | sed -E 's/^[0-9-]+ [0-9]{2}:.*measurement=([^ ]+).*slot_candidate=([^ ]+).*/\1 slot_candidate=\2/' \
  | sort | uniq -c
#     689 unavailable:no_slot slot_candidate=none
#     212 measured slot_candidate=1
#     118 measured slot_candidate=0
#       6 unavailable:stale_view slot_candidate=none
```

The population split is exact and one-directional: **every** unmeasured
decision (689 + 6 = 695) has `slot_candidate=none`, and **every** measured
decision (330) has a slot id.

## Frozen baseline (re-measurement reference)

Figures below are `--json` output from the analyser above; both the window and
the key names are reproduced so a later comparison cannot drift.

| Window | `residency_decisions` | `residency_resident_admits` | `residency_measured_decisions` | `unavailable:no_slot` | other unmeasured |
|---|---|---|---|---|---|
| **Frozen baseline** 2026-12-08 05:00 → 12-09 05:00 | 1 596 | **1 070 (67.0 %)** | 217 (13.6 %) | 274 | `no_prior_measurement` 853, `stale_view` 252 |
| **Storm** 2026-12-10 10:21:29 → 13:21:29 | 689 | **0** | 133 (19.3 %) | 551 (80.0 %) | `stale_view` 5 |
| **Contention cleared** 2026-12-10 15:40:00 → 16:00:00 | 258 | **0** | 258 (100 %) | 0 | — |

The whole 2026-12-10 corpus (08:19:46 → 16:00) contains **2 564 residency
decisions and 0 admissions** (`grep -h 'routing_resident_prefix' $L $N | grep -o 'decision=[a-z_]*' | sort | uniq -c`).

> **Correction to the parent item's baseline.** The parent recorded "13.6 %
> resident admissions (217/1 596)". In the analyser's vocabulary 217 is
> `residency_measured_decisions` (decisions that *could* be measured), not
> `residency_resident_admits` (decisions logged with `decision=admit`), which
> was **1 070 (67.0 %)**. Both numbers are frozen above because both are
> useful — but the honest statement of the regression is *67.0 % → 0 %* of
> residency decisions admitting, not *13.6 % → 0 %*. The parent's fallback
> figure (9.8 % → 66.2 % of fallbacks being `resident_prefix_insufficient`) is
> unaffected and is taken as given.

This baseline also predates the window increase and mixes a healthy stretch
with an early collapse: the 2026-12-09 16:30:00 → 21:11:29 file
(`/var/log/llama-proxy/proxy.log.2026-12-09_211226`) holds **992 decisions and
0 admissions**, between 14:19–16:20 where 109 of 261 admitted. Episodes of
zero admission therefore predate the 2 × 327 680-token geometry; the larger
window lengthens them rather than inventing them.

## H1 — order of operations: REFUTED

**Claim.** The residency verdict runs before the requesting session is
assigned a slot, so `no_slot` is structural for the first decision of a turn.

**Evidence.** Candidate-first admission is implemented and runs *before* the
verdict. The gate is not ordering but the acquisition result, and the log says
so on the line itself — 08:50:31, the first denial of the storm:

```
2026-12-10 08:50:31,180 routing_resident_prefix provider=local model=Qwen
decision=resident_prefix_insufficient n_past_actual=none estimated_tokens=64362
slot_owner_session=herdr-1796892211-2809139-13958 residency_source=non_resident
measurement=unavailable:no_slot ... session=herdr-1796866982-3743653-30200 ...
slot_candidate=none ... residency_cause=foreign_lease
```

`slot_candidate=none` is the acquisition result, taken before the verdict, and
it is present on 695 of 695 unmeasured lines and on none of the 330 measured
ones (census above). A structural ordering bug cannot be selective like that.

**Code path.** `proxy/provider.py::_should_skip_local` acquires through
`_acquire_admission_candidate(...)` (line ~4380) *before* calling
`_should_skip_local_verdict`; the acquisition seam is
`proxy/session.py::acquire_slot_candidate` (line ~1449), which re-enters for a
session that already owns a slot, assigns the lowest free slot otherwise, and
returns `None` **only** when every slot is bound (`# All slots occupied — pool
is exhausted` in `session.py::_assign_slot_locked`, reached from
`acquire_slot_candidate` via `_slot_id_for_session`).

**Consequence.** No fix. LP-0MXHNB0N2002WBOT logs the acquisition outcome as
the `no_slot_cause=` token (`first_dispatch` / `pool_exhausted` /
`reassigned_in_turn`) so this stays falsifiable per window; ordering must not
be re-opened without a line that shows a measured verdict preceding an
acquisition.

## H2 — long tenancy: REFRAMED

**Claim.** With 327 680 tokens per slot, one long-lived session holds a slot
while the other slot serves everything else (the 258/162/135-decision holders).

**Refuted as stated.** Three independent measurements say the slots were not
held by a long-running request:

1. **The pool was idle, not busy.** For the 556 unmeasured decisions in the
   parent window, the most recent `status_request` poll within 60 s reported
   `available_slots=2` for **139 (25.0 %)** and `available_slots=1` for
   **402 (72.3 %)**; only 15 (2.7 %) saw `available_slots=0`:

   ```bash
   python3 - <<'PY'
   import bisect, datetime, re
   from collections import Counter
   polls, decs = [], []
   for ln in open('/var/log/llama-proxy/proxy.log.2026-12-10_08'):
       m = re.match(r'(\d\S+) (\d\d:\d\d:\d\d)', ln)
       if not m or not ('10:21:29' <= m.group(2) <= '13:21:29'):
           continue
       t = datetime.datetime.fromisoformat(f'{m.group(1)}T{m.group(2)}').timestamp()
       if 'status_request' in ln:
           a = re.search(r'available_slots=(\d+)', ln)
           if a:
               polls.append((t, int(a.group(1))))
       elif 'routing_resident_prefix' in ln and 'measurement=unavailable' in ln:
           decs.append(t)
   polls.sort(); pt = [p[0] for p in polls]
   c = Counter()
   for t in decs:
       i = bisect.bisect_right(pt, t) - 1
       c[f'avail={polls[i][1]}' if i >= 0 and t - pt[i] <= 60 else 'no_recent_poll'] += 1
   print(len(decs), dict(c))
   # 556 {'avail=1': 402, 'avail=0': 15, 'avail=2': 139}
   PY
   ```

   A worked pair (11:20:08 poll, 11:20:17 denial):

   ```
   2026-12-10 11:20:08 status_request ... available_slots=1 capacity_hint=saturated
   2026-12-10 11:20:17,225 routing_resident_prefix ... estimated_tokens=208534
   slot_owner_session=audit-WL-0MXANPQKI002I9EY-phase2_deep-3463e444
   residency_source=non_resident measurement=unavailable:no_slot ...
   slot_candidate=none session=01a25fa1-6044-71f5-b329-3bc661e69207
   ```

2. **The named holders were themselves denied.** In the 11:00 hour the two
   sessions the parent item named as holding both slots were refused with
   `no_slot` **104** (`01a25fa1-…`) and **47** (`01a25fbd-…`) times, while the
   actual top registry holders on that hour were
   `audit-WL-0MXANPQKI002I9EY-phase2_deep-…` (175 decisions) and
   `01a25f66-…` (72):

   ```bash
   awk '/routing_resident_prefix/ && $2>="11:00:00" && $2<"12:00:00"' $L \
     | sed -E 's/.*slot_owner_session=([^ ]+) .*/\1/' | sort | uniq -c | sort -rn | head
   ```

3. **Ownership churns.** The parent window shows 20 distinct owners across 17
   distinct requesting sessions in 689 decisions, so the "one long holder"
   shape is not what the registry contains.

**Reframed mechanism.** What is long is the *binding*, not the request: a slot
stays bound to a session after that session's dispatch has finished, and the
registry has no liveness join back to the engine before refusing the next
session (`session.py::_assign_slot_locked` consults only `_slot_owners`). On
a 2-slot pool that behaves as "at most 2 sessions may be resident-prefix
candidates at any time", and the third session is refused regardless of what
the GPU is doing. The end-of-turn release exists (`session.py::_free_slot_assignment`,
"every local dispatch ends with the slot handed back"), which is why ownership
churns at all — so the open question is *release coverage*, not a missing
release: which paths leave a binding behind while the engine reports the slot
idle.

**Fix owner.** LP-0MXHNBSR0001E88G (ownership leak + holder liveness), with
LP-0MXHNB0N2002WBOT adding the per-decision cause so the re-measurement can
tell "first dispatch of a turn" from "pool exhausted by other holders" from
"acquired-then-lost".

**Trade-off if the binding hold turns out to be intentional** (e.g. a cache
retention window that keeps a warm prefix for a returning session): the cost is
that with `session_slot_pool_size: 2` (`proxy/config.yaml`) and adaptive
dispatch leases of `base + 0.015 s/token` capped at
`local_dispatch_lease_max_seconds: 1500` (`router_helpers.py::_get_adaptive_lease_timeout_seconds`),
one 130 000-token turn can reserve a slot for up to 25 minutes, so the pool
serves at most ~2 × (1 / hold time) long dispatches. The measurement that would
*confirm* the trade-off rather than a defect: a restart-free window in which
denials still occur with **both** slots idle **and** `_slot_owners` empty at
the decision (i.e. the denial is not a binding refusal at all), or an
attribution showing every denial is a genuine first-dispatch-of-a-turn.

## H3 — no slot affinity: CONFIRMED

**Claim.** The main local dispatch never sends `id_slot`, so llama-server
chooses the slot and the previously-measured slot's KV is not served, which is
why even admitted sessions read `n_past_actual=0`.

**Evidence.** Every measured decision is one where the deciding session *is*
the registry holder (330/330), and 321 of those 330 read zero:

```bash
grep -h 'routing_resident_prefix' $L | python3 -c "
import sys, re
own = zero = nonzero = 0
for ln in sys.stdin:
    m = re.search(r'slot_owner_session=(\S+).*?session=(\S+)', ln)
    if m and m.group(1) == m.group(2):
        own += 1
        a = re.search(r'n_past_actual=(\S+)', ln).group(1)
        zero += a == '0'
        nonzero += a.isdigit() and a != '0'
print(own, zero, nonzero)"   # 330 321 9
```

Reuse is not impossible, only rare — the nine non-zero measurements (4 ×2, 68,
658, 1 519, 1 614, 18 395 ×3) all fall in 11:28–11:51 with `slot_candidate=0`,
i.e. the cases where llama-server happened to serve the slot that already held
the prefix. A measured-zero line for a session that *is* the holder:

```
2026-12-10 11:23:22,293 routing_resident_prefix ... n_past_actual=0
estimated_tokens=226783 reuse_ratio=0.000000
slot_owner_session=01a25fa1-6044-71f5-b329-3bc661e69207
residency_source=measured measurement=measured ... slot_candidate=0
session=01a25fa1-6044-71f5-b329-3bc661e69207 ... residency_cause=measured_zero
```

**Code path.** `id_slot` appears in exactly one production sender:
`proxy/compaction_summarizer.py` (`body["id_slot"] = int(id_slot)`, line ~559,
set by `build_slot_pinned_summarizer` at line ~767). Nothing in
`proxy/provider.py` or
`proxy/router_helpers.py` sets it on the main local dispatch, so llama-server
assigns the slot per request.

```bash
grep -rn 'id_slot' proxy/proxy/*.py   # compaction_summarizer.py (+ one docstring in compaction.py) only
```

**Decisive consequence.** When contention cleared at 15:40 the measurement
came back completely — 258 of 258 decisions measured — and admission was
**still 0** (table above), because the measurement reads zero. So the two
mechanisms are separable: H2/H4 gate *measurement*, H3 gates *admission*. A
contention fix alone cannot restore resident admission.

**Fix owner.** LP-0MXHNBJYD008YTRO (pin the served slot to the owned
candidate). The harness already pins the defect:
`proxy/tests/test_slot_ownership_lifecycle.py::test_owned_slot_with_zero_measurement_reports_measured_zero`.

## H4 — registry exhaustion with no liveness: REFRAMED

**Claim.** In-process registry exhaustion with no liveness: the storm begins
after the 08:08:49 restart, ends at the 14:08 restart, after which
`slot_candidate=1` returns immediately; only a process restart clears it.

**Accepted half.** Exhaustion without a liveness check is real: the registry
refuses while the engine reports idle slots (139 denials within 60 s of
`available_slots=2`, 402 more with `available_slots=1`; see H2's script), and
`session.py::_assign_slot_locked` (reached from `acquire_slot_candidate` via
`_slot_id_for_session`) only inspects `_slot_owners` — it never asks
whether the bound slot is processing, nor whether the bound session still has a
dispatch record (`observability.py::_build_status_slot_owners` already
documents the difference: *"A slot binding without a dispatch record is a stale
registry entry, not a lease"*).

**Refuted half.** "Only a restart clears it" is false, and so is the restart:

- **There was no restart at 14:08.** The process started at 08:08:47 and ran
  the whole day; `proxy.log` was *rotated* at 14:08:48 (the startup log records
  the rotation at 08:08 and never again). See the section below.
- **Denials continued after the boundary**: 607 denials in the 14:00 hour, the
  first post-rotation decision (14:08:56,504) still `slot_candidate=none`.
- **The binding set self-healed without a restart**: the last denial is
  15:33:14 and from 15:40:00 → 16:00:00 all 258 decisions are measured (table
  above) across 20 distinct requesting sessions. A permanent leak cannot do
  that.

**Reframed mechanism.** The registry is exhausted by bindings that outlive
their dispatch, and it recovers when the demand pattern that keeps re-binding
them lapses. Whether the residual is a genuine leak (a release path that
misses) or a deliberate retention window is **not** settled by these logs; the
code-level hazard is pinned by the harness
(`test_end_of_turn_release_frees_the_slot_for_every_key_form`, a strict
`xfail`), which shows `_free_slot_assignment(session, endpoint=…)` cannot free
a binding registered under a *different* endpoint key form.

**Fix owner.** LP-0MXHNBSR0001E88G, whose first job is to *prove* the leak in
production (registry size and per-binding age at the decision, not inferred
from `occupants`) and only then add liveness. If it cannot prove one, the
honest outcome is to close it as not-reproducible and re-scope the liveness
work to LP-0MXHNBJYD008YTRO / the queue.

**Measurement that would overturn this verdict.** A restart-free window in
which `unavailable:no_slot` denials happen with `available_slots=2` **and**
fewer than 2 registry bindings (so neither a binding hold nor a genuine
dispatch explains the refusal) — or, in the other direction, a binding count
that grows monotonically across hours with `available_slots` reported > 0.

## The ownership fix (LP-0MXHNBSR0001E88G)

The two accepted halves of H2/H4 — a binding that outlives its dispatch, and a
registry with no liveness check — are fixed here. The mechanisms were found in
the code, not inferred from the logs, and each is pinned by
`proxy/tests/test_slot_ownership_lifecycle.py`.

### 1. Release coverage (the leak)

`session._slot_owners` binds a session to `(endpoint, slot_id)` at admission
and every terminal path must hand it back. Five end-of-turn shapes did not:

| Path | Why the binding survived | Where it now releases |
|---|---|---|
| Normal completion (buffered) | `_cleanup_after_request` → `_release_completed_dispatch` skipped the *served* endpoint's record ("already transitioned"), and the endpoint-scoped decrement frees no slot | `router_helpers._release_completed_dispatch`, after the credit guard |
| Normal completion (streamed) | same seam | same |
| Client disconnect after the first byte | the disconnect release only frees when it removed the record/marker; the completion cleanup did not free the served slot | `_release_completed_dispatch` (completion cleanup) |
| Post-acceptance eviction | emitted after the record transition, before any slot free | `_release_completed_dispatch` |
| Prefill deadline / measured-cache early abort | `_release_unserved_dispatch` deleted the record, the marker and the abandoned identity, but never freed the assignment | `_release_unserved_dispatch` (last step) |

The guard matters: a **live sibling** dispatch of the same session on the same
endpoint (an overlapping credit on the shared record) keeps the slot, because
that dispatch is still using it.

### 2. Key-form agreement (the second leak)

The end-of-turn seam received four different vocabularies while the registry
keys bindings by `(endpoint_or_empty, slot_id)`:

* the **identity** may be the session id *or* a dispatch-lease key
  (`(endpoint, session_id)`, or a bare session id in legacy mode);
* the **endpoint** may be the concrete URL, the empty label, or the legacy
  `"local"` literal.

A release that compared those forms literally matched nothing and silently
leaked a finished session's slot. `session._free_slot_assignment` now
normalises both forms (`_normalise_release_target`) and resolves the binding
exactly first, then falls back to the other endpoint form — never freeing a
binding whose session still has a live dispatch record. `release_session_candidate`
shares the same resolution, so a refused admission cannot leak either.

### 3. Holder liveness: the idle-holder TTL

`server.slot_owner_ttl_s` (default **900 s**, `proxy/config.yaml`) bounds how
long a binding may outlive its dispatch:

* on every admission the proxy calls `session.reap_idle_slot_owners`;
* a binding older than the TTL whose session has **no live dispatch record**
  (not active, and past its post-stream cooldown) is released and logged once:

  ```
  slot_owner_reaped session=<id> slot=<n> endpoint=<url|none> held_s=<f> ttl_s=<n>
  ```

* a session with a live dispatch record is **never** reaped, and a binding with
  an unknown age (a fixture-installed or pre-change entry) is adopted rather
  than reaped on a fabricated age;
* the reap never raises, so it can never refuse local work.

**Why 900 s.** It is far longer than a normal turn, so a genuinely idle-but-live
session is not robbed of its warm prefix; far shorter than the hours-long
exhaustion of 2026-12-10 (139 denials within 60 s of `available_slots=2`), so a
leak self-heals without a restart; and below the adaptive dispatch-lease cap
(1500 s), so the reaper never fires while a lease can legitimately be live. A
non-positive value disables the reaper (operator opt-out).

The same predicate (`session._dispatch_record_is_live`) now drives
`observability._build_status_slot_owners`, so the published per-slot lease
state and the reap decision cannot disagree about "live".

### 4. Attributable starvation

When every slot of a backend's pool is bound, `session._assign_slot_locked`
logs **once per pool-state change** (the onset, and any change of holders):

```
slot_pool_exhausted endpoint=<url|none> pool_size=<n> holder_count=<n> holders=<id>@slot<id>:<age>s,...
```

The counter is additive in the usage report as
`residency_pool_exhausted_events` (plus
`residency_pool_exhausted_by_endpoint`), so a window's starvation is countable
from `--json` rather than inferred from a raw log scan.

### What this does **not** fix

H3 (no slot affinity: the main local dispatch never sends `id_slot`, so the
served slot is not the owned one) is LP-0MXHNBJYD008YTRO's. With the pool
healthy but the served slot unowned, admission is still 0: hold the two fixes
apart when reading a post-fix window (a healthy `residency_measured_decisions`
with `residency_resident_admits` still 0 means H3, not H2/H4).

## The 14:08 boundary is a log rotation, not a restart

This is recorded explicitly (parent AC3) because the parent item's research
read the boundary as a restart that reset `session._slot_owners`.

```bash
# 1. The process that started at 08:08:47 never restarted: its startup log
#    holds every line after 14:08 as well.
ls -1t /tmp/proxy-startup-2026*.log | head -3
#   /tmp/proxy-startup-20261210T080847Z-387802.log   <- still the live process

grep -c 'Proxy restart attribution' /tmp/proxy-startup-20261210T080847Z-387802.log   # 1
grep -c 'Application startup complete' /tmp/proxy-startup-20261210T080847Z-387802.log # 1
#   2026-12-10 08:08:48,239 - INFO - Proxy restart attribution: source=manual
#   actor=unknown reason=operator-requested full restart (cold backend reload) to
#   validate the 655,360-token window settings

# 2. The "14:08 restart" is a file boundary: the rotated file ends 14:08:31,
#    the live proxy.log starts 14:08:48 — and the startup log contains BOTH,
#    line for line.
tail -1 /var/log/llama-proxy/proxy.log.2026-12-10_08 | cut -c1-40   # 2026-12-10 14:08:31,757
head -1 /var/log/llama-proxy/proxy.log              | cut -c1-40   # 2026-12-10 14:08:48,481

# 3. The first decision after the boundary is a denial again, and 607 follow
#    inside the same hour.
2026-12-10 14:08:56,504 routing_resident_prefix ... decision=resident_prefix_insufficient
n_past_actual=none ... slot_owner_session=01a25f66-1612-7437-9e01-f4822436be0d
residency_source=non_resident measurement=unavailable:no_slot ... slot_candidate=none
```

So the storm does not stop at 14:08, the registry is not reset at 14:08, and
no restart was needed for the recovery that began around 15:33. Any future
reading of "08:50 → 14:08" must treat the end of that range as a log-file
boundary.

## False leads a future reader must not follow

1. **Ordering.** Candidate-first admission is implemented and exercised;
   `slot_candidate=none` ⇔ unmeasured on 695/695 lines (H1).
2. **Restart reset.** The 14:08 event is a rotation; denials continue after it
   and stop without one (H4, section above).
3. **`occupants=0` as liveness.** The logged `occupants=` field is
   `len(tenancy.occupants)` — a different structure from the registry — and it
   is **0 on every one of 2 658 residency decisions** in the sampled logs:

   ```bash
   grep -h 'routing_resident_prefix' /var/log/llama-proxy/proxy.log.2026-12-09_1[46]* \
     /var/log/llama-proxy/proxy.log.2026-12-09_2[12]* \
     /var/log/llama-proxy/proxy.log.2026-12-10_08 | wc -l          # 2658
   grep -ho 'occupants=[^ ]*' /var/log/llama-proxy/proxy.log.2026-12-09_1[46]* \
     /var/log/llama-proxy/proxy.log.2026-12-09_2[12]* \
     /var/log/llama-proxy/proxy.log.2026-12-10_08 | sort | uniq -c # 2658 occupants=0
   ```
   It carries no liveness information; use `available_slots=` from the
   `status_request` lines and the registry binding instead.
4. **"217 resident admits".** That number is
   `residency_measured_decisions`; resident admits were 1 070 in the same
   window (see the frozen baseline).
5. **Reading `slot_owner_session=` as "the request that is running".** It is
   the registry binding joined to the snapshot, not an in-flight request.

## Re-measurement procedure (restart-free, ≥ 24 h)

Prerequisites: the fix under test is merged and the proxy has been restarted
**once**, deliberately, to load it. Then:

1. **Start the clock at the startup line, not at midnight.** Take the
   `Proxy restart attribution` line of the process serving the window
   (`grep -h 'Proxy restart attribution' /tmp/proxy-startup-2026*.log | tail -1`)
   and use that timestamp as `--start`.
2. **Prove the window is restart-free before trusting it.** Exactly one
   startup log must cover it and that log must contain exactly one
   `Proxy restart attribution` / `Application startup complete` pair. A log
   rotation is allowed and expected (`proxy.log` vs `proxy.log.<date>_<hh>`);
   a new `proxy-startup-*.log` inside the window is a restart and invalidates
   the comparison.
3. **Run the analyser over the whole window** (≥ 86 400 s, no gaps):

   ```bash
   python3 .pi/skills/proxy-usage-analysis/scripts/analyze_proxy_usage.py \
     --start "<restart timestamp>" --end "<restart timestamp + 24h>" \
     --no-discord --no-metrics-update --output-dir /tmp/residency-remeasure --json \
     > /tmp/residency-remeasure.json
   ```

4. **Compare the frozen keys, not prose**: `residency_decisions`,
   `residency_resident_admits`, `residency_measured_decisions`,
   `residency_evicted_denials`, `residency_unmeasured_reasons` — plus, once the
   window is served by a process from LP-0MXHNBJYD008YTRO onwards, the
   slot-pin split of the measured population
   (`slot_pinned_measured_decisions` / `slot_unpinned_measured_decisions` /
   `slot_pin_unrecorded_measured_decisions`, and `slot_pinned_admits` /
   `slot_unpinned_admits`). Record the numbers next to the frozen baseline
   table above and in the report item LP-0MXHNC12Y0028IQ7. The split is what
   distinguishes "measured reuse is still low" from "the measurement read a
   slot the request never owned": `slot_unpinned_measured_decisions` ≈ 0 with
   admits still 0 is an H3-class result, not an H2/H4 one.
5. **Success is a move in `residency_resident_admits` share, or a recorded
   cause.** Measurement returning (high `residency_measured_decisions`) with
   `residency_resident_admits` still 0 means H3's fix did not take and the
   served slot is still not the owned slot; a non-improvement with
   `unavailable:no_slot` dominant means the binding hold was not addressed.
   Either outcome is a recorded verdict, never a silent pass.

### Re-measurement status: no post-fix window exists yet (2026-12-10 20:50 UTC)

Recorded here so the next reader does not mistake a pre-fix window for a
post-fix one — the same class of error as reading the 14:08 log rotation as a
restart.

- The three fixes reached `dev` today: LP-0MXHNBSR0001E88G `7e4a863de`
  (18:42), LP-0MXHNB0N2002WBOT `209360296` (19:38), LP-0MXHNBJYD008YTRO
  `25d036ccb` (20:30).
- The serving process is **older than all three**:
  `python3 -m uvicorn proxy.server:app --host 0.0.0.0 --port 8000` started
  **2026-12-10 08:08:47** (`ps -eo pid,lstart,cmd`), `n_ctx_slot = 327680`.
  uvicorn runs without `--reload`, so the in-memory `proxy/provider.py` is the
  pre-fix code.
- The field the split depends on is therefore **never emitted**:
  `grep -l 'id_slot_pinned' /var/log/llama-proxy/proxy.log*` matches nothing
  across the whole 2026-12-10 corpus.
- Consequence: the 12.5 h since 08:08 is restart-free but **pre-fix**, and
  every window in the frozen table above is pre-fix too. The re-measurement
  needs one deliberate restart onto `dev` (which starts the clock at its
  `Proxy restart attribution` line) and then ≥ 86 400 s without another one.
  Until then the report says *unrecorded* for the pin split rather than
  printing a misleading `0 pinned`, and no verdict on AC1/AC4 of
  LP-0MXHNC12Y0028IQ7 is asserted from pre-fix data.

## Impact

An operator can now tell, from committed evidence rather than inference, which
of the four mechanisms actually took resident admission to zero — and which
children must be fixed — instead of re-deriving it from logs and mistaking a
log rotation for a restart.

## Sidecar pairing — which paths pair and which deliberately do not (`LP-0MXIXXGIU001MEBY` AC5)

| path | pairs a ratio sidecar? | log line |
|---|---|---|
| router `slot_save` (`proxy/proxy/router.py`, `_save_slot`) | yes, when the snapshot call reports a trustworthy token count | `slot_sidecar_written source=router …`; otherwise `slot_sidecar_write_skipped reason=no_trustworthy_count source=router` or `slot_sidecar_write_failed reason=write_returned_false\|exception source=router` |
| eviction path (`proxy/proxy/session.py::_write_eviction_sidecar`) | yes, when a trustworthy count exists | `slot_sidecar_written source=eviction …`; failures as above with `source=eviction` |
| llama-server's own deferred `SLOT_SAVE` after the proxy client is cancelled (`proxy/proxy/session.py::_call_slot_endpoint` `CancelledError`) | **no** — the proxy never sees the 200; the snapshot can still be written by llama-server | `slot_save cancelled slot=<n> source=<router\|eviction> pairing=no_sidecar` (added so the cancelled path is no longer silent); residual unpaired snapshots are attributable by elimination and reported by `scripts/attribute_missing_sidecar.py` |

The full attribution record and the measured window are in
`docs/dev/sidecar-pairing-attribution.md`.
