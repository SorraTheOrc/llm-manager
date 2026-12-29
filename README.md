LLM Manager
===========

A local LLM proxy that exposes OpenAI-compatible APIs for both local
(llama-server) and remote (OpenAI, Anthropic, etc.) models behind a
single endpoint, with a live dashboard, model routing and switching,
per-session slot management, session recording, and full server
administration from the browser.

Release notes: every release must carry a project summary and a release-focus paragraph; see [docs/dev/release-notes.md](docs/dev/release-notes.md) for the provider requirement and the `scripts/check_release_notes.sh` pre-release check.

This repository contains a local copy of the llm proxy with an added model statistics panel and SSE status broadcasts. It was pushed to `SorraTheOrc/llm-manager` for development and review.

Key features
------------

### API & Routing
- **OpenAI-compatible API** — `/v1/chat/completions`, `/v1/completions`, and `/v1/embeddings` passthrough endpoints that route automatically to the correct backend.
- **Local + remote backends** — serves local models via llama-server and proxies remote models to external APIs (OpenAI, Anthropic, etc.).
- **Fallback model routing** — single model name can route to a list of models with the each falling back to the next based on availability/time/budget.
- **Model aliases & wildcards** — configure aliases such as `gpt-*` to match any model starting with a prefix.
- **Router mode** — multi-model routing with automatic model loading, fallback models, and a router status indicator in the UI.
- **Automatic model switching** — `/admin/switch-model/{model}` switches the running model; the UI shows live loading progress via SSE.

### Session & Slot Management
- **Job-level slot scheduler** — configurable slot pool with queueing, per-job timeouts, and load-aware skip to avoid ReadTimeouts under concurrency.
- **Dispatch leases** — per-session reservation of the local backend with adaptive timeouts and prefill-progress polling.
- **Priority-based routing** — per-request `X-Priority: low|medium|high` selects the provider chain and gates the routing knobs (queueing, economic-bypass, local-vs-remote); during the configured cheap window every request routes as `low`. The slot pool size is `session_slot_pool_size` (shipped as 2; the slot count is a config value, not a structural constant — see [the single-slot impact audit](docs/dev/single-slot-impact.md)) and no routing-policy change ever restarts the proxy.
- **Session tracking** — active session list with preview text, model, and provider; sessions can be deleted via the admin API.
- **Session recording retention** — automatic pruning of old recordings with configurable retention days and background intervals.
- **Grandfathering** — legacy session migration for in-flight requests across proxy restarts.

### Live Dashboard
- **Status bar** — proxy, current model, router mode, and llama-server status at a glance.
- **Model statistics panel** — live context size, KV cache tokens, and total tokens sent/received, updated over SSE.
- **Real-time slot status** — per-slot cards showing idle/processing/waiting states with token progress for the local server.
- **Model endpoints table** — overview of every configured model with its provider type (local/remote), primary endpoint, and fallbacks.
- **Server-Sent Events (SSE)** — `/events` pushes live status, model-switch, and slot updates to the UI.

### Interactive Testing
- **Quick Test console** — chat directly with the current model from the browser with streaming responses.
- **API endpoint tester** — one-click "Test" for chat, completions, models, and embeddings, with a model picker and request/response viewer.

### Logging & Observability
- **Live dual-pane log viewer** (`/logs`) — streaming proxy and llama-server logs with line limits, autoscroll, clear, and download controls.
- **Per-slot log isolation** — a dedicated Slots tab shows a live log section per llama-server slot, filterable server-side by slot/session.
- **Prompt Log tab** (`prompt-log.jsonl`) — a structured, append-only JSONL record of every handled chat/completions request: time, first non-system message, session ID, requested model and the model that actually served it after fallback routing. Browse it newest-first in the `/logs` Prompt Log tab (config `prompt_log:`; see `proxy/README.md#prompt-log-prompt-logjsonl`).
- **Request summary** — per-endpoint request counts and token statistics (with per-role breakdowns for chat traffic).
- **Session recordings** — PRIVACY WARNING: every prompt/completion/embedding is optionally recorded to disk; browse sessions, replay conversations, and inspect raw JSON via the admin API.
- **Prometheus metrics** — `/metrics` endpoint for monitoring.

### Administration
- **Health check** — `/health` reports readiness, self-healing state, GPU wedge detection, and TTS server status.
- **Priority window** — during the cheap window (01:00–10:00 local by default) every request routes as low; the header is never modified and no deferral is applied.
- **Hot config reload** — `/admin/reload-config` re-reads configuration without a restart.
- **Server control** — stop/restart the llama-server from the UI (with confirmation), plus TTS server lifecycle management.
- **Self-healing & recovery** — automatic backend recovery, GPU wedge detection, and disconnect-reaper middleware for stalled clients.
- **OpenAPI docs** — built-in Swagger UI and ReDoc for API exploration.

### Text-to-Speech
- **TTS server integration** — managed local TTS server with health monitoring in the `/health` endpoint.
- **Voice and speech APIs** — `/v1/voices` lists available voices and `/v1/audio/speech` synthesizes speech.

Quick start (development)
1. Create and activate a virtualenv:
   ```
   python3 -m venv .venv
   . .venv/bin/activate
   ```
2. Install Python test/runtime deps:
   ```
   pip install -r proxy/requirements.txt || pip install pytest pytest-asyncio httpx fastapi requests pyyaml tiktoken tokenizers
   ```
   The root checkout has no `requirements.txt` of its own — the proxy's
   `proxy/requirements.txt` is the single source of truth, and it includes the
   native-tokenizer deps (`tiktoken`, `tokenizers`) required by the full
   suite (vendored Qwen `proxy/tokenizers.py`, see
   `proxy/tests/test_qwen3_tokenizer.py`). Omitting them makes
   `get_tokenizer('qwen')` fall back to `None` and the tokenizer tests fail.
3. Run the proxy server (from repo root):
   ```
   cd proxy
   . .venv/bin/activate && python -m uvicorn server:app --host 127.0.0.1 --port 3000
   ```

Testing
- Unit tests (example):
  ```
  . .venv/bin/activate && python -m pytest proxy/tests/test_query_llama_status.py -q
  ```
- Full test suite (canonical, cached):
  ```
  /skill:test
  ```
  (equivalently `python3 .pi/.../run_tests.py --json` — see the test skill).
  Full-suite results are cached per git state by `run_tests.py` (2-hour TTL,
  git-state fingerprint) so repeated verification at the same commit reuses a
  green run instead of re-executing the suite.
- Full test suite (proxy, direct):
  ```
  . .venv/bin/activate && python -m pytest -q
  ```
  Prefer `/skill:test` above; the direct command bypasses the cache.

Git hooks
- Activate the committed hooks once per clone (idempotent):
  ```
  scripts/install_git_hooks.sh          # sets core.hooksPath=.githooks
  scripts/install_git_hooks.sh --check  # verify
  ```
  `.githooks/pre-push` runs the **full test suite** on every push to
  `dev`/`main` and refuses a red push; it also refuses to gate at all unless
  the checkout it measures *is* the pushed commit (clean tree at the pushed
  sha), so a green gate is always evidence about the pushed commit.
  Feature-branch pushes skip the suite.
  See [docs/dev/git-hooks.md](docs/dev/git-hooks.md) for bypass knobs,
  timeouts, and a stdin based push simulation.

#### Persistence-cap integration tests

The following test modules exercise the persistence-cap pin fix (LP-0MTIFR5W3006UAX8 / LP-0MTE9HAF8008909G):

| Module | Purpose |
|--------|---------|
| `proxy/tests/test_cap_persistence_pin.py` | Unified clamp derivation and persistence gating |
| `proxy/tests/test_clamp_derived_persistence.py` | Clamp derived from `effective_per_slot_threshold` (dynamic schedule-aware path) |
| `proxy/tests/test_slot_persistence_guards.py` | GPU-wedge safeguards: adaptive timeout, circuit breaker, skip-when-busy |
| `proxy/tests/test_persistence_cap_modes.py` | **New** — save→restore cycles for oversized (>50K) contexts in fast/cheap modes; restore-rate baselines (>80% for >50K); wedge parameter pinning |

Run all four: `. .venv/bin/activate && python -m pytest proxy/tests/test_cap_persistence_pin.py proxy/tests/test_clamp_derived_persistence.py proxy/tests/test_slot_persistence_guards.py proxy/tests/test_persistence_cap_modes.py -q`

> **Safety:** the default test run never spawns or kills real OS processes and
> never touches the live proxy/llama-server/TTS server. Live tests are opt-in
> (`RUN_LIVE_PROXY_E2E=1`, `RUN_LIVE_TTS=1`, `RUN_LIVE_HOST_FLOW=1`,
> `LIVE_PORT_KILL_TESTS=1`). See `docs/INTEGRATION.md`.

Linting
-------

This project uses [ruff](https://docs.astral.sh/ruff/) for Python linting
and formatting. Configuration is in `.ruff.toml` at the repo root.

### Quick start

.ruff.toml is auto-discovered from the repo root, so commands can be run from any location:

```bash
# Run all lint checks
.venv/bin/ruff check .

# Auto-fix fixable issues
.venv/bin/ruff check --fix .
```

### Rule set

| Category | Rules | Description |
|----------|-------|-------------|
| F (Pyflakes) | `F` | Logic errors, undefined names, unused imports |
| E (Pycodestyle errors) | `E` | Formatting errors (except line length) |
| W (Pycodestyle warnings) | `W` | Formatting warnings (blank line whitespace) |
| I (isort) | `I` | Import ordering |
| N (Naming) | `N` | PEP 8 naming conventions |
| UP (pyupgrade) | `UP` | Modern Python idioms |
| RUF100 | `RUF100` | Unused `# noqa` directives |

Line length is set to **120** characters (project convention). The E501
rule is disabled since line-length is advisory.

### Test directory exceptions

Test files in `tests/` and `proxy/tests/` allow `assert` statements,
`print()` calls, and unused imports (common in test helpers). These
exceptions are configured via `per-file-ignores` in `.ruff.toml`.

### Remaining issues

The tracked tree is lint-clean: `ruff check .` at the repo root reports `All
checks passed!` (exit 0, no findings). Known-defect warnings are limited to
stderr noise from a pre-existing invalid `# noqa` directive
(`proxy/proxy/handlers.py:522`, tracked separately) — it is not a finding.
Verify with:

```bash
.venv/bin/ruff check .
```

- Playwright UI tests (requires Node/npm and browser install):
  ```
  npm i -D playwright && npx playwright install
  npx playwright test proxy/tests/status-stats.spec.js
  ```

Worklog / tracking
- Associated worklog item: `LP-0MN5AW8DE1KJVAKX` (Add stats to the main page for the currently loaded model)

Notes
- The repository was pushed to `git@github.com:SorraTheOrc/llm-manager.git` and `origin` is configured to point to it.
- Before running integration or Playwright tests ensure the local llama-server (or a compatible mock) is available and any long model loading has completed — requests may return 503 while the model loads.

Configuration
-------------

Key server configuration in `proxy/config.yaml` under `server:`:

| Key | Default | Description |
|-----|---------|-------------|
| `slot_management.slot_pool_size` | `4` | Number of slots (GPU contexts) for job-level slot ownership. |
| `slot_management.slot_queue_max_depth` | `16` | Maximum jobs waiting in queue when all slots busy. |
| `slot_management.slot_job_timeout_seconds` | `300.0` | Seconds of inactivity before releasing a job's slot. The timeout check skips slots with an active request in flight to prevent premature slot release during long streaming responses. |
| `slot_management.slot_queue_overflow_retry_after` | `900` | Seconds in Retry-After header on queue overflow. |

When `slot_management` is present in config, the JobScheduler assigns each
multi-turn conversation (session) to a slot for its entire lifetime,
eliminating save/restore overhead between turns. When absent, the previous
hash-based slot assignment with save/restore is used.

Existing session slot settings (used when `slot_management` is absent):

| Key | Default | Description |
|-----|---------|-------------|
| `session_slot_pool_size` | `1` | Number of parallel dispatch sessions. Controls how many concurrent Pi agent sessions can hold dispatch leases simultaneously. Also sets llama-server's `--parallel` flag. |
| `session_slot_save_path` | `./slot-cache` | Directory for KV cache snapshots. |
| `session_slot_timeout_seconds` | `3.0` | Base slot save/restore timeout in seconds. Effective timeout = base + `session_slot_timeout_per_token_seconds` × estimated tokens, capped at `session_slot_max_timeout_seconds`. |
| `session_slot_timeout_per_token_seconds` | `0.0015` | Additional timeout seconds per estimated token (adaptive scaling; `0` disables the add-on). |
| `session_slot_max_timeout_seconds` | `60` | Upper bound on the adaptive save/restore timeout — preserves the no-wedge invariant so the circuit breaker still trips within a bounded window for stalled saves. |
| `session_slot_max_prompt_tokens` | `0` (dynamic) | Context-size gate: skip save/restore when the request context exceeds this many estimated tokens. `0` derives the cap from the per-slot clamp (local ctx size ÷ active slots). |
| `session_slot_max_consecutive_failures` | `3` | Circuit breaker: consecutive save/restore failures before entering cooldown (state is in-memory, reset on proxy restart). |
| `session_slot_failure_cooldown_seconds` | `300` | Cooldown duration after the circuit breaker trips; persistence resumes after expiry. |
| `session_slot_skip_when_busy` | `true` | Load-aware gate: skip save/restore when another local session is actively streaming, preventing ReadTimeouts under concurrent load (LP-0MSI1RWLM007N367). |

Dispatch-lease settings (per-session reservation of the local backend):

| Key | Default | Description |
|-----|---------|-------------|
| `local_dispatch_lease_timeout_seconds` | `60` | Base dispatch-lease timeout. An idle session holds an inactive lease for this duration after its last request; active leases are refreshed by stream data chunks. |
| `local_dispatch_lease_per_token_seconds` | `0.015` | Additional lease seconds per estimated prompt token (adaptive lease covering the cache-prefill phase). |
| `local_dispatch_lease_max_seconds` | `1500` | Upper bound for the adaptive token-estimate lease. |
| `local_dispatch_lease_prefill_poll_seconds` | `10` | Cadence (s) at which the proxy polls llama-server for observed prefill progress and extends the lease while progress advances (explicit sessions; `0` disables). |
| `local_dispatch_lease_prefill_buffer_seconds` | `30` | Safety buffer added to the lease expiry after each observed prefill-progress advance. |

Per-priority contention-queue tuning (cost vs latency)
----------------------------------------------------

**Reserve first; queue only as a straggler net.** A client that wants local
capacity should claim it *before* sending: `POST /llama/local/reserve` returns
the occupancy-aware admission verdict and, on `admit`, a single-use ticket the
request presents as `X-Local-Reservation: <id>`; a ticketed request dispatches
**without re-checking and without queueing**. Repeating the same reserve
request while its ticket is still pending returns the same ticket
(`reused: true`) instead of minting another, so per-tick retries cannot turn
into a ticket grant storm. `X-Local-Preference`
(`prefer-local` / `local-preferred` / `remote-ok`) states what the client wants
when local capacity is unavailable. That reservation handshake is the primary
cooperative path — see [`proxy/docs/routing.md`](proxy/docs/routing.md).

For everything else, when all local slots are busy the proxy can **queue** a
request waiting for a slot to free, or **fall back** immediately to the next
remote provider. Since LP-0MVT1146V007WXA4 the queue is a bounded **straggler
net, not a parking lot**: a shipped **30 s** wait budget and a **2**-deep cap,
sized from the measured evidence recorded in
[`docs/dev/contention-queue-sweep.md`](docs/dev/contention-queue-sweep.md)
(2026-10-22 3.3 h intake window; 2026-10-30/31 24 h pre-flip baseline).

Queue entry is gated by the request's effective priority (LP-0MVDT94F0003VHUA
AC3): ``low`` always queues (prefer a local slot over a paid remote call),
``high`` never queues (immediate remote fallback), ``medium`` follows the
configured policy. The caps bound the queue for every priority:

| Config key | Meaning | Clamped to |
|---|---|---|
| `contention_queue_policy` | ``queue`` or ``fallback`` (applies to ``medium``) | — |
| `contention_queue_max_depth` | Max queued requests | `[1, 16]` |
| `contention_queue_max_wait_seconds` | Max seconds to wait for a local slot | `[1, session_guardrail_max_runtime_seconds]` |

**Shipped defaults (unified config, slot pool `session_slot_pool_size: 2`):**

| Priority | Policy | Depth | Max wait | Rationale |
|---|---|---|---|---|
| **low** | ``queue`` (always) | `2` | `30s` | Straggler net — recover the seconds-scale gaps, never park a request |
| **medium** | ``queue`` (config-driven) | `2` | `30s` | Shipped default; a wait is worth taking only when it can win inside 30 s |
| **high** | never queues | — | — | Immediate remote fallback under local contention |

The sweep (LP-0MVT1146V007WXA4, parent LP-0MVIKPRMD000Y97R) shortened the wait
budget (60 → 30) and the depth cap (8 → 2): in the intake window every queue
loss burned the full budget, and more than half of the pre-flip wins landed at
or below 30 s. The three flip criteria and the two-line rollback (revert to
60 / 8 and restart the proxy) are recorded in
[`proxy/docs/routing.md`](proxy/docs/routing.md).

For cold-cache economics (AC3): ``low`` recovers ``large_context_bypass``
locally (queue for a slot) in both windows, ``high`` routes it remote, and
``medium`` follows the config flag.

**Tuning guidance:**

- **Raise depth/wait** → more local hits, higher cost, better throughput but
  worse tail latency under burst (and a longer dead-wait clock when the win
  does not arrive — re-measure before doing it).
- **Lower depth/wait** → faster fallback to remotes, lower local utilisation,
  better tail latency.
- Set ``contention_queue_policy: fallback`` to make ``medium`` (default)
  fall back instead of queueing (legacy fast-mode behaviour).

See `proxy/docs/routing.md` for the full contention-queue semantics, the
measured evidence and the rollback, and `proxy/docs/remote-fallback-timeout-budget.md`
for how the wait budget interacts with the client-visible timeout envelope.

Multiple local llama-server backends
-------------------------------------

Each `type: local` provider may declare its own `endpoint` URL (host:port)
pointing at a **pre-existing** llama-server instance. Listing several local
providers with different endpoints pools their GPU slot capacity: the proxy
routes to the first local provider and falls through to the next when it is
busy or unhealthy (sequential fallback — no load balancing).

```yaml
models:
  qwen:
    providers:
      - name: local-qwen-server-1
        type: local
        llama_model: Qwen
        endpoint: http://192.168.0.199:8080
      - name: local-qwen-server-2
        type: local
        llama_model: Qwen
        endpoint: http://192.168.0.200:8080
      - name: remote-fallback
        type: remote
        endpoint: https://api.provider-a.com/v1
        api_key_env: PROVIDER_A_KEY
```

- **Backward compatible:** omitting `endpoint` keeps the legacy behaviour —
  the provider routes to `http://localhost:{server.llama_server_port}`.
- **Per-endpoint dispatch leases:** each server independently tracks its own
  active session leases, keyed by `(endpoint, session_id)`, so a session
  holding a lease on one server does not consume a slot on another.
- **Per-endpoint slot persistence:** slot snapshots are saved under
  `{session_slot_save_path}/{host}-{port}/`, so slot state from one server
  never collides with another.
- **Health probes:** each local backend gets an HTTP `/health` probe, GPU OOM
  error-pattern detection, and slot-capacity awareness (available vs total
  GPU slots).
- **No lifecycle management:** the proxy assumes the llama-server instances
  are already running; starting/stopping multiple backends is out of scope.
  Single-server startup via `start-llama.sh` is unchanged.

See `proxy/MODEL_ADD.md` for the full provider-entry field reference.

Contributing
- Open issues and PRs in the `SorraTheOrc/llm-manager` repo. If you want changes merged upstream to `rgardler/llm`, open a PR from this repo to the upstream repository.

License
- See upstream project for license information.

---

## Session Recording

The proxy automatically records all session message payloads (prompts,
completions, embeddings) to disk for debugging, auditing, and analysis. 
Recording is **always on** and uses non-blocking I/O (``asyncio.create_task``)
to avoid impacting request latency.

### Configuration

Session recording is configured under the ``session_recording`` key in
``proxy/config.yaml``:

```yaml
session_recording:
  path: ~/.llm-proxy/session-recordings/   # Directory for recording files
  retention_days: 3                 # Prune recordings older than this (<= 0 disables)
  prune_interval_seconds: 3600      # How often the retention prune re-runs
```

The ``path`` defaults to ``~/.llm-proxy/session-recordings/`` if not
specified — an absolute location outside the proxy source tree so runtime
artifacts never pollute the repository (LP-0MT2TC7FG008BXIU).

### Retention pruning

Recordings older than ``session_recording.retention_days`` (default 3 days)
are deleted automatically — once at startup and then every
``session_recording.prune_interval_seconds`` (default 3600s) while the proxy
runs (LP-0MT2TC3PB005H1RD). Pruning runs as a background task, never blocks
startup or request handling, never follows symlinks out of the recording
root, and only touches files matching the recorder naming convention
(``*-request.json`` / ``*-response.json``). Set ``retention_days: 0`` to
disable pruning.

### Directory Structure

Recordings are organized on disk by session ID with timestamps:

```
<recording-path>/
  <session-id>/
    <timestamp>-request.json            # client → proxy (original request)
    <timestamp>-proxy_to_provider-request.json  # proxy → provider (after processing)
    <timestamp>-response.json          # provider → client (assembled response)
```

Each JSON file contains:
- ``session_id`` — The session identifier
- ``direction`` — One of ``client_to_proxy``, ``proxy_to_provider``, or ``provider_to_client``
- ``timestamp`` — ISO8601 timestamp of when the recording was written
- ``payload`` — The actual request/response message payload

### What gets recorded

- **Client → Proxy**: The original request payload as received from the client
  (messages, model, stream flag, etc.)
- **Proxy → Provider**: The request payload after proxy processing
  (session handling, model overrides, system prompt injection)
- **Provider → Client**: The final assembled response from the provider.
  For streaming responses chunks are fully assembled into a single JSON
  document before writing.

### What is NOT recorded

- HTTP headers (authorization, cookies, internal routing metadata)
- Proxy-internal secrets or API keys
- Individual SSE chunks (only the assembled response is recorded)

### Admin Endpoint

Recordings can be listed and retrieved via the admin HTTP API (requires
access to the proxy server):

```
# List all sessions with recordings
GET /admin/sessions

# List recordings for a specific session
GET /admin/sessions/<session-id>/recordings

# Retrieve a specific recording file
GET /admin/sessions/<session-id>/recordings/<filename>
```

Example response for listing recordings:

```json
{
  "session_id": "abc-123",
  "recordings": [
    {
      "filename": "2026-07-06T10:00:00.000000-request.json",
      "timestamp": "2026-07-06T10:00:00.000000",
      "direction": "client_to_proxy",
      "file_size": 1234
    }
  ]
}
```

When a session has no recordings, the endpoint returns HTTP 404 with a
descriptive message.

### Security Considerations

- Recordings contain user prompts and model responses, which may include
  PII or sensitive business data.
- Recordings are stored on the local filesystem only. There is no
  automatic sharing, network transmission, or cloud upload.
- The recording directory should be restricted to the user running the
  proxy (e.g., ``chmod 700``).
- Cleanup/retention policies should be configured separately to prevent
  disk space exhaustion. See the [Disk Space Management](#disk-space-management) section for
  cleanup scripts and retention policies.

---

## Disk Space Management

This project includes automated cleanup scripts to manage disk usage from
stale model caches, unused container images, stopped containers, and pi agent
session logs.

### Cleanup Scripts

All scripts are in `scripts/` and support `--dry-run` (preview without
deletion) and `--json` (machine-readable output).

| Script | Purpose |
|--------|---------|
| `scripts/cleanup-model-cache.sh` | Remove HuggingFace models not in `models.ini` and duplicate llama.cpp GGUF cache |
| `scripts/cleanup-container-images.sh` | Remove container images not referenced by project scripts or Containerfile |
| `scripts/cleanup-stopped-containers.sh` | Remove exited containers stopped for more than 7 days |
| `scripts/cleanup-pi-sessions.sh` | Remove old pi agent session logs (keep last 90 days / 50 sessions per workspace) |
| `scripts/cleanup-all.sh` | Orchestrator that runs all cleanup scripts |
| `scripts/install-cron.sh` | Install daily crontab entries for automated cleanup |

### Quick Start

```bash
# Preview what would be deleted
./scripts/cleanup-all.sh --dry-run

# Run actual cleanup
./scripts/cleanup-all.sh

# Install daily cron job (runs at 3 AM)
./scripts/install-cron.sh
```

### Retention Policies

| Category | Default Retention | Configuration |
|----------|------------------|--------------|
| Model cache | Keep only models listed in `models.ini` | Edit `models.ini` to add/remove models |
| Container images | Keep only images referenced by `scripts/` and `Containerfile` | `LLM_CLEANUP_ALL=1` to remove cross-project images |
| Stopped containers | Remove containers exited for >7 days | `--max-age DAYS` flag |
| Pi session logs | Keep last 90 days AND last 50 sessions per workspace | `--retention-days`, `--keep-sessions` flags |

### Cron Automation

By default, cleanup runs daily at **3:00 AM**. Slot cache cleanup
(if installed) runs at **4:00 AM** to avoid resource contention.

#### Individual Toggles

Each cleanup category can be independently disabled via environment
variables:

```bash
# Disable specific cleanup categories
CLEANUP_ENABLE_MODELS=0     # Skip model cache cleanup
CLEANUP_ENABLE_CONTAINERS=0 # Skip container and image cleanup
CLEANUP_ENABLE_PI=0         # Skip pi session log cleanup

# Combine with the orchestrator
CLEANUP_ENABLE_PI=0 ./scripts/cleanup-all.sh
```

> **Note:** Stopped container cleanup and container image cleanup are both
> controlled by `CLEANUP_ENABLE_CONTAINERS`. Stopped containers are removed
> before images to release image references held by stopped containers.
> Use the `--yes` flag with `cleanup-stopped-containers.sh` for non-interactive
> / cron use. Without `--yes` in a non-TTY environment, the script will prompt
> with a clear message instructing use of `--yes`.

#### Manual Cron Installation

```bash
# Install cron entries (daily at 3 AM)
./scripts/install-cron.sh

# Preview cron entries without installing
./scripts/install-cron.sh --dry-run

# Uninstall cron entries
./scripts/install-cron.sh --uninstall

# Use a custom hour (e.g., 2 AM)
CLEANUP_HOUR=2 ./scripts/install-cron.sh
```

Logs are written to `/var/log/pi-cleanup.log` by default. Log rotation
should be configured via the system's logrotate.

### Related Work

- Slot cache cleanup (LP-0MQMC4MNU002QJK4) — separate script
  `scripts/cleanup-slot-cache.sh` for KV cache snapshot retention.
  Runs at 4:00 AM to avoid conflict with the main cleanup at 3:00 AM.
  See the slot cache cleanup epic for details.

## GPU Offload (ROCm)

The proxy supports AMD ROCm GPU acceleration for LLM inference via the
router-mode llama-server. GPU offload is configured in `models.ini`:

```ini
[global]
ngl = 80          # GPU layers (99 = offload all layers to GPU)
```

### How it works

- Router-mode startup in `start-llama.sh` reads `[global] ngl` from `models.ini`
  and passes it as `-ngl <value>` to the llama-server command.
- This applies to ALL model workers spawned by the router (both Qwen and the
  mxbai-embed embeddings preset).
- Single-model mode resolves GPU layers with an env override on top:
  `LLAMA_NGL` wins, else `[global] ngl` from `models.ini`, else the launch
  fails with a clear message naming both sources (no silent CPU-only `-ngl 0`
  default).
- Single-model mode also takes its **role** from the preset's own keys:
  `embeddings = true` appends `--embeddings` and a `pooling` key appends
  `--pooling <value>`; the launcher logs the resolved
  `MODE=generation` / `MODE=embeddings` line at startup.

### Rollback to CPU-only

If ROCm instability occurs, operators can roll back to CPU-only mode:

1. **Quick (env var):** `LLAMA_NGL=0 ./start-llama.sh router`
2. **Permanent:** Set `ngl = 0` in `[global]` in `models.ini` and restart.

### Verification

- **Unit tests:** `proxy/tests/test_gpu_offload_verification.py` validates
  models.ini parsing, env var propagation, and command construction.
- **Live verification:** See `docs/gpu-offload-verification.md` for health
  checks, ROCm confirmation steps, and baseline measurement.
- **Guard tests:** All guard tests pass. A regression in GPU offload
  settings will cause test failures.

### Pre-requisites

- AMD GPU with ROCm drivers
- llama-server compiled with `-DGGML_HIP=ON`
- ROCm environment variables in `start-llama.sh`:
  - `HSA_OVERRIDE_GFX_VERSION=11.5.1`
  - `ROCM_LLVM_PRE_VEGA=1`
