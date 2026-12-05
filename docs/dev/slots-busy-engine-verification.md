# Busy-engine local-status live verification (F9)

**Work item:** LP-0MW3ED85H001AX7Z (parent LP-0MW10EZXX004M7BI)
**Verification window:** 2026-11-30, live engine (no synthetic numbers)
**Session:** driven implement session (probe script committed at
`proxy/scripts/probe_busy_status.py`)
**Engine:** llama.cpp build `b8782-e97492369`; router `:8080`; Qwen3 model
child; proxy `:8000`; preset `slots=2, ctx=131072` per slot.

This is the closing verification for the busy-engine `/slots` policy epic. It
proves the **post-change** `/llama/local/status` contract live against a
running engine, and re-runs the full project suite on the completed change set.
The decision record that this verifies is
[`docs/dev/slots-busy-engine-measurement.md`](slots-busy-engine-measurement.md).

---

## 1. Deployment note (why a restart was needed)

At the start of this verification the proxy on `:8000` was still serving
`status_schema_version: 8` — it predated the merged change and had **adopted**
the running llama-server across an earlier restart, so the adoption-hash in
`proxy/.llama_server_signature.json` was a pre-upgrade raw-file hash
(`8f8011a4…`) that no longer matched the current merged-config hash
(`3c20bb7f…`).

The live engine was verified to match the current config before the restart
(`/props`: `total_slots=2`, `default_generation_settings.n_ctx=131072`, build
`b8782-e97492369`, matching `2 × 131072 = 262144` total context and
`session_slot_pool_size = 2`), so the mismatch was a code-algorithm artifact,
not a config change. The signature was realigned and the proxy restarted with
the sanctioned script, **preserving the warm engine**:

```
bash scripts/start-proxy.sh --restart --keep-llama-server \
    --reason "LP-0MW3ED85H001AX7Z live-probe verification"
# → Preserving running llama-server (unchanged local backend config).
```

After the restart the proxy is healthy, serves `status_schema_version: 9`, and
`llama_server_running: true` with the same engine (warm prompt cache kept).
The realigned signature (`3c20bb7f…`) now matches the effective merged config,
so future restarts preserve the engine correctly.

---

## 2. Method

- **Probe script:** `proxy/scripts/probe_busy_status.py` drives one streaming
  local chat completion through the proxy using the **local-only** `private`
  model (its chain has no remote tier, so it can never bounce to a paid
  provider) and polls `/llama/local/status` at a 1 s cadence, including a
  12 s settle window after the decode finishes.
- **AC4 control:** the same decode is also run with `--control`, which drives
  the identical request **without any status polling**, so the polled and
  unpolled decode throughput are directly comparable.
- **Workload:** a 55-token prompt, `max_tokens=600`, `temperature=0.7` — a
  decode-only active-generation window (short prefill), which is the window the
  plan scoped AC1 to. The long-prefill honesty window is pinned deterministically
  by `test_long_prefill_window_is_honest_not_silently_fresh`.

Reproduce:

```
proxy/.venv/bin/python3 proxy/scripts/probe_busy_status.py \
    --base-url http://127.0.0.1:8000 --model private --max-tokens 600 --json
proxy/.venv/bin/python3 proxy/scripts/probe_busy_status.py \
    --base-url http://127.0.0.1:8000 --model private --max-tokens 600 --control --json
```

---

## 3. Results

### 3.1 Post-change `/llama/local/status` under a local decode

Final polled run — session `probe-f3106dceaeb0`, 27 polls (13 inside the
decode window), `status_schema_version: 9`, `slots_metrics_available: false`:

| Metric | Result |
|---|---|
| `slots_detail_stale` poll rate | **0 / 13 = 0 %** |
| `slot_counts_stale` poll rate | **0 / 13 = 0 %** |
| `slots_stale` poll rate | **0 / 13 = 0 %** |
| `prefill_eta_seconds` present | **13 / 13 = 100 %** |
| `queue_eta_seconds` present | **13 / 13 = 100 %** |
| fossil `generating`/`decode` after release | **0 polls** |
| `slots_field_sources` (sample) | `total_slots/available_slots/slots → ttl_cache`, age ≈ 0.53 s |
| decode tokens / duration | 600 tokens / 13.52 s |

A second polled run (`probe-195d734c9ff5`, 14 decode-window polls) reproduced
the same shape: 0 % stale on all three flags, 100 % ETA availability, no
fossil `generating`.

**AC1 — busy-but-healthy engine not reported stale.** Against the intake
baseline of ≈100 % `slots_detail_stale` (Window 1/Window 2) and the plan target
of **< 5 %** on the decode-only active-generation window, the measured rate is
**0 %**. The evidence supports the F4 verdict that `/slots` is
**prefill-bound, not decode-bound**; under decode the bounded `/slots` read
stays fresh and the `/props` geometry fallback is sub-ms.

**AC2 — no fossil `generating` for a released dispatch.** After the probe's
own decode was released, no slot retained `phase=decode` / `lease_state=generating`
for the probe session across the settle window. The eviction/prefill-deadline
fossil path (`prefill_deadline` / `lease_evicted`) is pinned by the committed
regression tests in `proxy/tests/test_slots_busy_engine_policy.py`
(`TestReleasedDispatchFossil`) and by the F5 fix.

**AC3 — ETA available or explicitly stale.** Every poll in the decode window
published a usable `prefill_eta_seconds` **and** `queue_eta_seconds` (100 %);
none were silently `null`. The stale-tooltip branch is exercised by
`test_stale_detail_publishes_last_measured_eta_with_marker` (last-measured value
+ `prefill_eta_stale` / `queue_eta_stale` + age), which is un-`xfail`ed and
green.

### 3.2 AC4 — a status read never blocks or delays the decode

| Run | Decode tokens | Duration | Decode tok/s |
|---|---|---|---|
| Polled (status every 1 s) | 600 | 13.52 s | **45.27** (stream) / **46.09** (engine `n_decoded`) |
| Control (no status polling) | 600 | 13.42 s | **45.56** |

The polled and unpolled decode throughput differ by **< 1 %** (45.27 vs 45.56
tok/s; the engine-counter cross-check 46.09 agrees with the stream figure to
~1.8 %). Status polling therefore adds no measurable cost to the running
generation — the contract "a status read must never block, refuse or delay a
generation" holds.

**Baseline comparison (workload caveat).** The nightly decode baseline in
`docs/dev/slots-busy-engine-measurement.md` §2.5 is **33.1–34.4 tok/s**
(mean ≈ 33.85, σ ≈ 1.7 %), measured on the nightly benchmark workload. The
measured **45.3–46.1 tok/s** here is a short 55-token-prompt burst (short
context, warm cache) and is therefore **faster**, not slower, than the nightly
figure — the direction that rules out a regression. The apples-to-apples AC4
evidence is the paired polled-vs-control comparison above, which is within
noise. No regression against the LP-0MW3ED5IC000L82Z baseline was observed, so
no follow-up regression item was required.

---

## 4. Full suite

The full project suite was run through the test skill on the completed change
set (branch tip before the final verification commit):

- **Result:** `success: true`, **1240 passed, 2 skipped, 0 failures** (suite
  commands ran in 615.6 s; the two skips are unrelated rotated-log /
  missing-runbook skips).
- Regression modules relevant to this epic are included and green:
  `test_slots_busy_engine_policy.py` (baseline slow-`/slots` degradation, HTTP
  500 fallback, ETA availability contract, released-dispatch fossil, decode-only
  < 5 % stale, long-prefill honesty, `/props` geometry authority, no-`/metrics`,
  additive/versioned payload, status-read-never-blocks), plus
  `test_slots_poll_coalescing.py`, `test_slots_500_fix.py`,
  `test_slots_detail_cache_fallback.py`, `test_slot_progress_staleness.py`,
  `test_llama_local_status.py`, and `test_slots_status_read_contract_docs.py`.

---

## 5. Outcome

- **AC1:** decode-only stale rate **0 %** (target < 5 %, baseline ≈100 %).
- **AC2:** **no fossil `generating`** on the released-dispatch path; eviction
  fossil pinned by regression tests + F5.
- **AC3:** ETA **available on 100 %** of decode-window polls; explicit
  stale-marker branch pinned by regression tests + F6.
- **AC4:** status polling changes decode throughput by **< 1 %** (paired
  control); measured throughput is not slower than the nightly baseline.
- **AC5 (parent):** regression tests reproduce the degradation and assert
  AC1/AC2/AC3 (`proxy/tests/test_slots_busy_engine_policy.py`).
- **Full suite:** green (1240 passed, 2 skipped, 0 failures).
- **Regressions:** none against the LP-0MW3ED5IC000L82Z baseline.
