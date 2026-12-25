# The pre-dispatch reserve endpoint prices proven residency

`LP-0MXN97TNG009A1KT`. `LP-0MXHMXRI0009E2QK` fixed the in-loop admission guard
so it prices the residency the ladder has proven; the **pre-dispatch reservation
endpoint** (`POST /llama/local/reserve`) was deliberately left alone and kept
the same defect.

## The defect

- `proxy/proxy/handlers.py` called `admission_reserve.reserve(body, config, …)`
  with no residency facts — `handlers.py` had no access to the ladder.
- `proxy/proxy/admission_reserve.py` therefore passed
  `residency_measured=(cached_ratio_source == "live")`, so any basis other than
  a live `/slots` reading priced the **whole prompt cold**.

Measured 2026-12-14 (the review window from `02:00`): the reserve path issued
**2 180** (reproduced: **2 193** for `02:00–11:10`) `prefill_budget_exceeded`
refusals against the in-loop guard's 2 774, and the refusal still read
`projected_wait_s=0.0 budget_s=30.0` — a refusal with zero projected wait.

An external dispatcher that probes before dispatching therefore received a cold
price for a warm prompt even after the in-loop guard was fixed.

## The fix

1. `admission_reserve.reserve()` accepts optional `measured_n_past` and
   `residency_measured` kwargs and forwards them to `evaluate_admission`.
   Absent them (`None`), today's live-only rule is unchanged.
2. `handlers.reserve_local_slot` resolves the same facts the in-loop guard does
   — `provider.expected_cached_ratio` and `provider._resolve_eta_residency`
   with the request's messages and the routing ratio — and passes
   `measured_n_past` / `residency_measured` (`measured_n_past is not None or
   _residency_is_measured(...)`). Fail-open: any error leaves the facts absent.
3. Every `local_admission_reserve admit=false` line (and every reserve payload)
   now reports the additive fields `pricing_basis=`, `new_tokens=` and
   `cold_budget_tokens=` on the same record, so one grep answers "was the
   price measured or assumed, and against which cap?". The vocabulary is the
   `PRICING_BASIS_*` constants in `prefill_eta.py`:
   - `measured` — a measured resident prefix priced the new tokens;
   - `predicted` — a predicted ratio priced them with no cold assumption;
   - `cold_assumed` — residency was unmeasured, so the whole prompt was priced
     cold.
   `cold_budget_tokens` is the configured `local_cold_prefill_budget_tokens`
   (25 000); `budget_tokens` on the guard line still reports the effective cap
   a free-pool deadline price may have raised.

## Measured effect on an equal window

Equal-length windows (`02:00–11:10`), same extraction, before the fix deployed
(2026-12-14) and immediately before this item's deploy (2026-12-15):

| measurement | baseline 2026-12-14 | equal window 2026-12-15 |
|---|---|---|
| reserve-path `prefill_budget_exceeded` | 2 193 (quoted baseline 2 180) | **681** |
| reserve decisions (`local_admission_reserve admit=`) | 3 911 | 3 485 |
| reserve refusal share | 56.1 % | 19.5 % |
| guard `prefill_budget_exceeded` rejects | 1 555 | 184 |
| guard `eta_pricing_ratio` mix on those | 1 446 zero / 109 non-zero | 27 zero / 157 non-zero |
| guard `eta_pricing_basis` mix on those | 1 426 measured / 129 predicted | 140 measured / 44 predicted |

The 2026-12-15 window already reflects the in-loop guard fix deployed
2026-12-14 12:56 (non-zero credit now the modal guard price), not this item's
reserve change. The post-deploy equal-window check is:

```bash
# same window length, after the proxy restarts with this commit
python3 - <<'PY'
import re, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, '.')
from scripts.lib.proxy_logs import discover_proxy_log_files, open_proxy_log_text
start, end = "2026-12-15 15:30", "2026-12-16 00:40"  # equal length, post-restart
res = Counter(); guard = Counter()
for p in discover_proxy_log_files(Path("/var/log/llama-proxy")):
    with open_proxy_log_text(p) as fh:
        for line in fh:
            if not (start <= line[:16] < end):
                continue
            if 'local_admission_reserve admit=' in line:
                res['all'] += 1
                if 'admit=false reason=prefill_budget_exceeded' in line:
                    res['pbe'] += 1
                    k = re.search(r'pricing_basis=(\S+)', line)
                    res['basis:' + (k.group(1) if k else 'absent')] += 1
            elif 'local_admission_guard decision=reject reason=prefill_budget_exceeded' in line:
                k = re.search(r'eta_pricing_ratio=(\S+)', line)
                guard['zero' if k and k.group(1) == '0.0000' else 'nonzero'] += 1
print(dict(res), dict(guard))
PY
```

Expected after deploy: reserve `prefill_budget_exceeded` refusals keep falling
against the 2 180 / 681 baselines, and their `pricing_basis` mix is no longer
dominated by `cold_assumed` while genuinely cold prompts remain refused.

## How it is verified

- `proxy/tests/test_reserve_residency_facts.py` pins the warm-admit / cold-refuse
  flip, the byte-identical absent-facts path, the forwarded kwargs, the three
  refusal fields on line and payload, and the handler resolving the same facts
  as the guard (messages + routing ratio).
- Full suite green through the test skill before the push to `dev`.

## Post-deploy restart-free 24 h window (2026-12-23 05:00 → 2026-12-24 05:00 UTC) — AC5

Proxy process up since 2026-12-22 00:52:49 UTC (build `0e09f2e57`, includes the
reserve pricing-basis fields); no restart inside the window.

The committed reserve-refusal reader (`local_admission_reserve admit=false`
lines over the window):

| metric | this window |
|---|---:|
| reserve refusals (all reasons) | 1,895 |
| `prefill_budget_exceeded` reserve refusals | **1,097** (1,090 `cold_assumed`, 7 `measured`) |
| `eta_exceeds_budget` | 610 |
| `prefill_eta_exceeds_deadline` | 5 |
| reserve `prefill_budget_exceeded` per hour | **45.7/h** |

Against the documented baseline 2,193 over 02:00–11:10 (~239/h) and the
2026-12-15 equal window 681 (~74/h): the reserve refusal rate fell further to
**45.7/h** (0.19× baseline). Pricing basis is reported on every refusal
(`cold_assumed` vs `measured`).
