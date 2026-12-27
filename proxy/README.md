# LLama Proxy Server

A proxy server that routes OpenAI-compatible API requests to either a local llama-server or remote API services based on configuration.

## Features

- **Unified API Endpoint**: Single endpoint for all LLM requests, regardless of backend
- **Web UI**: Built-in dashboard for monitoring, model switching, and API testing
- **Local Model Management**: Automatically starts/stops llama-server with the correct model
- **Remote API Routing**: Forward requests to OpenAI, Anthropic, or other OpenAI-compatible APIs
- **Hot Model Switching**: Automatically switches local models when a different model is requested
- **Provider Fallback**: Automatic failover between providers per model with configurable cooldown and circuit breaker
- **Streaming Support**: Full support for streaming responses (SSE)
- **Client Disconnect Detection**: Automatically detects client disconnections during streaming, cancels in-flight backend processing, releases scheduler slots, removes queued jobs, and maintains accurate `active_queries` counters
- **Request/Response Logging**: Comprehensive logging with time-based rotation. INFO-level request log lines now include the resolved session ID (`session_id=<value>`), assigned slot ID (`slot=<value>` or `slot=none`), and a body preview that excludes system-prompt content to prevent sensitive system-prompt data from leaking into logs. Console output for STREAM CHUNK messages now prints only the streamed text content (delta.content) to reduce noisy JSON envelopes in the terminal; rotating file logs continue to record the full JSON chunk records unchanged.
- **Request + Token Counters**: In-memory counters with periodic JSON persistence
- **Session Recordings Index**: The `/admin/sessions` endpoint (web UI session dropdown) is served from an in-memory metadata index instead of re-reading the recordings tree on every call. See [Session recordings](#session-recordings).
- **Priority-based routing**: every request carries an effective priority (`X-Priority: low|medium|high`, default `medium`; capped to `low` during the configured cheap window, `server.priority_window`, default 01:00–10:00 local). The effective priority selects the model's provider chain — each provider entry declares the priorities it serves as a `priorities` list, and the chain is that model's `providers` list filtered by the priority (LP-0MVGPZWY0001JD1D) — and gates the routing knobs (contention-queue entry, economic-bypass recovery, local-vs-remote preference) — LP-0MVDT94F0003VHUA AC1–AC3. The slot pool is fixed at 2 (`session_slot_pool_size`); no routing-policy change ever restarts the proxy. The fast/cheap mode machinery (overlays, `proxy/.mode`, `mode_schedule.yaml`, `/admin/set-mode`) was removed (AC4).
- **Session-Based Incremental Ingestion**: Reduce CPU and latency with per-session KV cache reuse
- **Snapshot sidecar pairing is attributable**: every slot-save path logs `slot_sidecar_written`, `slot_sidecar_write_skipped` or `slot_sidecar_write_failed` (and a cancelled save logs `slot_save cancelled … pairing=no_sidecar`), so an unpaired snapshot has a named cause — see `docs/dev/residency-slot-ownership.md`
- **Timed-out slot saves reconciled**: when a slot-save HTTP call times out client-side but llama-server wrote a size-stable snapshot, the proxy pairs the routing-ratio sidecar so the snapshot stays seedable and logs the reason when it cannot (`docs/dev/slot-save-timeout-reconciliation.md`)
- **Live Log Tail + Stats**: `/logs` UI and `/logs/tail` SSE stream for logs/counts/tokens. The logs page has three tabs: **Slots** (default) shows one live log section per slot reported by llama-server (idle slots included, with a live status badge), **All Logs** keeps the unfiltered proxy/llama panes plus the session-recording view, and **Prompt Log** lists the structured prompt-log entries newest-first (see [Prompt Log](#prompt-log-jsonl)). Slot sections are ordered numerically by slot id (0, 1, 2, …) regardless of the `/slots` payload order, and a working slot with no matching log lines yet shows a "no log lines yet" placeholder instead of an empty pane (cleared as soon as the first line streams in). Each slot header badge shows the **full session ID** (untruncated, with the full ID also on hover) — slot session IDs are no longer shortened to 8 characters (LP-0MV6CZGN6003Z5QI).
- **Host-first Deployment**: systemd service units for llama-server and proxy with host-based startup model
-- Systemd integration details removed: the repository no longer distributes systemd unit files. Run the proxy manually or manage service units outside this repo. See [Host-first deployment](#host-first-deployment) for example systemd units.

## Request Logging

The proxy logs every incoming request at **INFO** level via the `llama-proxy` logger. This is visible in normal proxy logs (no need for debug mode).

### Log Format

#### Local proxy path (llama-server)

```
[local] POST http://localhost:8080/v1/chat/completions body={...} session_id=sess-abc123 slot=7 session={"x-session-id": "sess-abc123"}
```

#### Remote proxy path

```
[remote] POST http://localhost:8080/v1/chat/completions -> https://api.openai.com/v1/chat/completions body={...} session_id=sess-abc123 slot=none session={"x-session-id": "sess-abc123"}
```

### Fields

| Field | Description |
|-------|-------------|
| `session_id=<value>` | The resolved session ID (internal identifier used by the session manager). Omitted when no session is resolved. |
| `slot=<value>` | The assigned slot identifier. Uses `"none"` when no slot is assigned or for the remote proxy path. Uses `"queued"` when the request is waiting in the scheduler queue. |
| `body={...}` | A truncated preview of the request body (first 500 chars). **System message content is excluded** from the preview to prevent sensitive system-prompt data from appearing in logs. Only user-facing message content (role="user" and role="assistant") is included. |
| `session={...}` | The session-related headers extracted from the request (X-Session-Id, X-Client-Request-Id, X-Session-Affinity). |

### System Prompt Redaction

The body preview automatically filters out messages with `role: "system"` to prevent sensitive system-prompt content from leaking into proxy logs. Only `role: "user"` and `role: "assistant"` messages are included in the preview.

### Prompt Log (`prompt-log.jsonl`)

Every handled `POST /v1/chat/completions` and `POST /v1/completions` request
appends **exactly one** JSON line to `prompt-log.jsonl` in the configured log
directory (`logging.directory`, default `/var/log/llama-proxy`), and the
`/logs` page surfaces it in its **Prompt Log** tab (LP-0MVP79OBP002G6Z1).
Unlike the raw `proxy.log`, this is a compact, machine-readable record of
*what* was submitted and *where it went*:

```json
{"endpoint":"v1/chat/completions","prompt":"Refactor the parser","requested_model":"qwen3.6","routed_model":"local/qwen3.6-35b","session_id":"sess-123","status_code":200,"timestamp":"2026-10-26T12:34:56.789Z","truncated":false}
```

| Field | Description |
|-------|-------------|
| `timestamp` | ISO-8601 UTC arrival timestamp (millisecond precision). |
| `session_id` | Resolved via the shared header chain (`x-session-id` → `session_id` → `x-client-request-id` → `x-session-affinity`), else `"unknown"` — the same IDs shown elsewhere in the UI. |
| `prompt` | The request's first **non-system** message (chat) or its `prompt` field (completions). System-prompt content is never written, matching the body-preview redaction above. |
| `truncated` | `true` when `prompt` was shortened to `prompt_log.max_prompt_chars`. |
| `requested_model` | The model alias the client asked for (`body.model`). |
| `routed_model` | The model that actually served the request, from the response's `X-Resolved-Model` header: `local/<llama_model>` for local dispatch, `<provider>/<model>` for a remote/fallback dispatch. Requests rejected before routing record `error:<code>` instead (e.g. `error:startup_ramp`, `error:model_loading`, `error:unknown_model`, `error:http_503`). |
| `endpoint`, `status_code` | The API path and the response status. |

The entry is written **once**, after dispatch resolved, so the requested and
routed model are always consistent — there is no in-place line mutation and no
partially written line. Recording happens outside the request coalescer, so a
coalesced duplicate HTTP request also produces its own entry (both report the
same routed model). The append is fire-and-forget: the request path only
enqueues the line, a daemon writer thread performs the file I/O, and append
errors are counted (`write_errors`) and logged at most once a minute instead
of failing the request.

Configuration (`prompt_log:` in `proxy/config.yaml`):

```yaml
prompt_log:
  enabled: true            # false -> nothing written; the UI tab shows a disabled notice
  max_prompt_chars: 2000   # prompt cap; longer prompts are stored truncated
  max_entries: 500         # bounded recent window the UI reads/renders
  max_file_bytes: 52428800 # rotate to prompt-log.jsonl.1 past this size (0 disables)
  max_rotated_files: 3     # .N backups kept; older ones are dropped
  # path: /custom/prompt-log.jsonl   # optional override (default: <logging.directory>/prompt-log.jsonl)
```

Retention is bounded on three axes: prompt text is capped by
`max_prompt_chars`, the UI reads at most `max_entries` lines from a **bounded
tail** of the file (never the whole file), and rotation keeps at most
`1 + max_rotated_files` files of `max_file_bytes` each. Embeddings, TTS,
`/v1/models` requests and historical backfill are deliberately out of scope.

The tab polls `GET /logs/prompt-log` (JSON: `enabled`, `entries` newest-first,
`counters`, `max_entries`, `file`) while it is visible; a missing or empty log
file renders an empty state rather than an error.

### Usage analysis (proxy-usage-analysis skill)

The `proxy-usage-analysis` skill turns the last 24h of proxy logs into
per-session standard/low CSVs and a Markdown report with data-backed
configuration recommendations (fallback reasons, slot contention, context
pressure, priority-window comparison). It parses the structured INFO lines the
proxy emits — `Stream started`/`Stream finished` (with authoritative
`tokens=prompt/completion/total`, or the explicit `tokens=missing` marker when
the upstream reported no usage), `Fallback triggered`, `routing_skip_local`,
and `local_dispatch_denied` — streaming large logs line by line.

The analysis pipeline is fully deterministic — no LLM is in the loop. The
daily report is produced unattended by a cron job at 05:00; the skill is a
thin, CLI-focused wrapper around the underlying script for on-demand runs:

```bash
python3 .pi/skills/proxy-usage-analysis/scripts/analyze_proxy_usage.py \
    --log-dir /var/log/llama-proxy \
    --hours 24 \
    --output-dir ~/proxy-usage-reports
```

Outputs (in `--output-dir`, default `~/proxy-usage-reports`):
`report.md` (the aggregate report plus recommendations),
`standard_sessions.csv`, `low_priority_sessions.csv`
(one row per session; standard/low split derived from the priority
window, LP-0MVDT94F0003VHUA AC6), and `errors.csv`/`errors.json`. Existing
outputs are archived into a dated subdirectory before each run overwrites
them (`~/proxy-usage-reports/YYYY-MM-DD/`), so history is kept. The cron
job at 05:00 runs the report daily and logs to
`~/proxy-usage-reports/cron.log`.

See `.pi/skills/proxy-usage-analysis/SKILL.md` for the CLI options and
`.pi/skills/proxy-usage-analysis/REFERENCE.md` for interpretation guidance.

## Host-first deployment

The repository supports two deployment models for running llama-server:

- **Host-first (systemd)** — llama-server runs directly on the host, managed by systemd. The example unit files in `docs/systemd/` call `start-llama.sh` directly for direct host execution.
- **Proxy-managed (container)** — When the proxy manages llama-server startup via `start_llama_server()` (in `proxy/proxy/lifecycle.py`), it uses the configured `llama_start_script` (default: `scripts/podman_start_llama.sh`) which runs llama-server inside a podman container.

### Host vs. Container startup

| Mode | How it starts | Managed by | Use case |
|------|--------------|------------|----------|
| **Host-first (host-direct)** | Proxy's `start_llama_server()` calls `start-llama.sh` directly on the host (single attempt) before falling back to the configured container script | Proxy lifecycle | When `llama_allow_host_fallback: true` (default), preferred path for proxy-managed startups |
| **Proxy-managed (container)** | Proxy's `start_llama_server()` runs the configured `llama_start_script` (e.g., `scripts/podman_start_llama.sh`) | Proxy lifecycle | Development, ad-hoc proxy startups, or when host-direct fails |
| **Host-first (systemd)** | Systemd unit calls `start-llama.sh` directly on the host | `systemctl --user` or `sudo systemctl` | Production deployments, reboot-safe supervision |

The container path is **not deprecated** and remains fully supported. It is the default configured `llama_start_script` in `config.yaml`. The host-first fallback (`llama_allow_host_fallback: true`) attempts host-direct startup first and falls back to the container script if the host-direct attempt fails. This provides the best of both worlds: fast host-direct startup when available, with automatic fallback to container-based operation.

To disable the host-first fallback and use the container script exclusively (matching the original pre-host-first behavior), set:

```yaml
server:
  llama_allow_host_fallback: false
```

### Startup behavior (proxy-managed mode)

The proxy starts llama-server via the configured `llama_start_script` (from `proxy/proxy/lifecycle.py`):
1. The proxy invokes the configured `llama_start_script` with the target model
2. If the start script fails, the proxy retries up to 4 times with exponential backoff
3. If all attempts fail, the proxy reports a clear error message

### Configuration

```yaml
server:
  llama_start_script: /path/to/start-llama.sh  # Script to start llama-server
  llama_allow_host_fallback: true               # Allow host-direct start as fallback
```

**`llama_allow_host_fallback`** (boolean, default: `true` in the shipped config):
- When `true`: the proxy may attempt starting llama-server directly on the host (via the configured script) if the primary container-based startup fails.
- When `false`: the proxy uses only the configured `llama_start_script` (container-based) and does NOT attempt host-direct fallback.
- To disable host-fallback, set `llama_allow_host_fallback: false` in the `server:` section of `config.yaml`.

> **Note:** When running under systemd (host-first mode), the systemd unit calls `start-llama.sh` directly and bypasses the proxy\'s startup logic entirely. The `llama_allow_host_fallback` config option only affects the proxy-managed startup path.

### Systemd service units

Example systemd unit files are provided in `docs/systemd/`:
- `docs/systemd/llama-server.service` — llama-server service unit
- `docs/systemd/llama-proxy.service` — proxy server service unit

Both units document two deployment approaches:
- **User service** (recommended) — runs under the operator's login session, uses `~/.config/systemd/user/`
- **System service** — runs independently of user sessions, uses `/etc/systemd/system/`

See the individual unit files for setup commands, configuration, and verification steps.

### Log paths

The proxy distinguishes between development and production log paths:

| Mode | Proxy logs | llama-server logs |
|------|------------|-------------------|
| Development | `./logs/proxy.log` | `./logs/llama-server.log` |
| Production (user service) | `$XDG_STATE_HOME/llama-proxy/logs/proxy.log` | `$XDG_STATE_HOME/llama-server/logs/llama-server.log` |
| Production (system service) | `/var/log/llama-proxy/proxy.log` | `/var/log/llama-server/llama-server.log` |

### Verification

Verify services are running after deployment:

```bash
# Check llama-server health
curl http://localhost:8080/health

# Check proxy health
curl http://localhost:8000/health

# View systemd logs (user service)
journalctl --user -u llama-server.service -f
journalctl --user -u llama-proxy.service -f

# View systemd logs (system service)
sudo journalctl -u llama-server.service -f
sudo journalctl -u llama-proxy.service -f
```

## Requirements

## Requirements

- Python 3.10+
- Podman with a container image containing llama-server (llama.cpp)
- `proxy/scripts/start-proxy.sh` script for starting llama-server

See `../LLAMA_README.md` for build and setup instructions.

## Installation

### Quick Install

```bash
cd ~/projects/llm/proxy
sudo ./install.sh
```

This will:
1. Create a Python virtual environment
2. Install dependencies
3. Create the log directory

### Manual Install

```bash
# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Create log directory (optional - server will use ./logs/ as fallback)
sudo mkdir -p /var/log/llama-proxy
sudo chown $USER:$USER /var/log/llama-proxy

<!-- systemd unit installation removed from repo distribution -->
<!-- If you wish to run the proxy as a systemd unit, create and manage service files outside of this repository. -->
```

## Testing

To run the test suite, activate the virtual environment contained in the `proxy` folder. The repository's install script creates a `.venv` under `proxy/` — activate it and run the tests as follows:

```bash
cd proxy
source .venv/bin/activate
# (optional) install/update dependencies
pip install -r requirements.txt
# run tests
pytest -q

# refactor parity baseline (used during proxy/server.py extraction)
pytest -m refactor_parity -q
```

The `refactor_parity` selection covers the contract paths that must remain stable during refactor slices:
- routing/model lifecycle (`test_model_lifecycle_router_unit.py`, `test_model_lifecycle_router_integration.py`, `test_backend_resilience.py`)
- session/delta behavior (`test_incremental_ingestion.py`, `test_session_manager.py`)
- observability/status/log endpoints (`test_llama_local_status.py`, `test_logs.py`)

If you prefer not to activate the virtualenv, you can run pytest directly from the venv binary:

```bash
proxy/.venv/bin/pytest -q
```

## Configuration

Edit `config.yaml` to configure the server:

```yaml
# Server settings
server:
  host: "0.0.0.0"
  port: 8000
  llama_start_script: "proxy/scripts/start-proxy.sh"
  llama_router_mode: true
  llama_router_preload:
    - "embeddings"
    - "Qwen"    # preload the configured default model (Qwen)
  llama_models_max: 1
  llama_server_port: 8080
  llama_startup_timeout: 300
  session_single_flight_mode: "queue"
  session_single_flight_max_queue_depth: 1
  session_slot_save_path: "/home/rgardler/projects/llm/slot-cache"
  session_slot_pool_size: 1
  session_slot_timeout_seconds: 3.0
  session_guardrail_max_runtime_seconds: 1800
  session_guardrail_max_completion_tokens: 2048
  session_guardrail_repetition_min_pattern_chars: 64
  session_guardrail_repetition_min_repeats: 10
  session_guardrail_invalidate_on_cutoff: true
  session_guardrail_invalidate_on_repetition: false
  session_require_restore_signal: false

# Default model to load on startup; it must name a `models.ini` preset.
default_model: "Qwen"

# Logging configuration
logging:
  directory: "/var/log/llama-proxy"
  rotation_hours: 6
  retention_days: 7
  level: "INFO"

# Audit model configuration
# The audit skill uses these settings to determine which model to call
# for audit operations. See proxy/provider_resolver.py for details.
audit_model: "deepseek-v4-flash"
audit_model_fallbacks:
  - "deepseek-v4-flash"

# Model routing
models:
  session_guardrail_repetition_min_repeats: 10
  session_guardrail_invalidate_on_cutoff: true
  session_guardrail_invalidate_on_repetition: false
  session_require_restore_signal: false

# Default model to load on startup; it must name a `models.ini` preset.
default_model: "Qwen"

# Logging configuration
logging:
  directory: "/var/log/llama-proxy"
  rotation_hours: 6
  retention_days: 7
  level: "INFO"

# Model routing
models:
  qwen:
    type: "local"
    llama_model: "Qwen"
    force_full_prompt: true  # Disable delta routing for this model
    aliases:
      - "qwen"
      - "qwen3-coder"
      - "qwen*"          # Wildcard: matches qwen3-32b, qwen3-coder-instruct, etc.

  provider-a:
    type: "remote"
    endpoint: "https://api.provider-a.com/v1"
    api_key_env: "PROVIDER_A_KEY"
    aliases:
      - "my-model-*"      # Wildcard: matches my-model-anything
      - "my-model"
```

### Wildcard Patterns in Aliases

Aliases support wildcard patterns using fnmatch syntax:

| Pattern | Description | Example Matches |
|---------|-------------|-----------------|
| `*` | Matches any sequence of characters | `gpt-*` matches `gpt-4`, `gpt-4-turbo`, `gpt-3.5-turbo` |
| `?` | Matches any single character | `gpt-?` matches `gpt-4`, `gpt-5` but not `gpt-4o` |
| `[seq]` | Matches any character in seq | `gpt-[34]` matches `gpt-3`, `gpt-4` |
| `[!seq]` | Matches any character not in seq | `gpt-[!3]*` matches `gpt-4` but not `gpt-3.5` |

**Priority:** Exact matches always take precedence over wildcard patterns. If a model name matches both an exact alias and a wildcard pattern, the exact match wins.

**Example:** With these aliases:
```yaml
qwen:
  aliases: ["qwen", "qwen3-coder"]   # Exact matches

provider-a:
  aliases: ["my-model-*"]            # Wildcards route ALL my-model-* to provider-a
```

- Request for `my-model` → Routes to provider-a
- Request for `my-model-extra` → Routes to provider-a
- Request for `qwen3-coder` → Routes to local qwen

### Friendly Model Aliases

In addition to model IDs and wildcard patterns, the proxy supports short,
human-friendly aliases that map directly to configured model presets.
These are useful when callers should not need to know internal preset IDs.

**Example configuration:**
```yaml
qwen3-next:
  providers:
    - name: local-qwen3-next
      type: local
      llama_model: Qwen3-Next
  aliases:
    - qwen3-next
    - qwen3-coder-next
    - plan       # Route requests for model="plan" to Qwen3-Next
    - code       # Route requests for model="code" to Qwen3-Next
    - author     # Route requests for model="author" to Qwen3-Next
```

Requests with `model: "plan"`, `model: "code"`, or `model: "author"` are
routed to the `qwen3-next` preset. The same case-insensitive and wildcard
precedence rules apply:

- `"plan"`, `"Plan"`, `"PLAN"` → all resolve to `qwen3-next`
- `"code"`, `"Code"`, `"CODE"` → all resolve to `qwen3-next`
- `"author"`, `"Author"`, `"AUTHOR"` → all resolve to `qwen3-next`
- Exact aliases (`plan`, `code`, `author`) take precedence over wildcard patterns

Friendly aliases are listed in the `/v1/models` response and can be discovered
programmatically by inspecting the `aliases` field of each model entry.

### Model Types

**Local Models** (`type: local`)
- Served by the local llama-server
- `llama_model`: Name passed to `start-llama.sh`
- Server automatically switches models when needed

**Remote Models** (`type: remote`)
- Forwarded to external API endpoints
- `endpoint`: Base URL of the API
- `api_key_env`: Environment variable containing the API key
- `headers`: Additional headers to include (optional)

#### Remote request sanitization

Before a chat-completions request is forwarded to a remote provider, the proxy
sanitizes the request shape and the accumulated message history
(LP-0MSC1BNP90017L9K):

- **Top-level fields**: a conservative OpenAI-compatible allowlist is kept;
  local/experimental fields are stripped (logged at INFO).
- **Message history** (`_sanitize_remote_messages`, always-on): malformed
  tool-call/tool-result sequences that remote providers reject with HTTP 400
  are repaired or pruned — never sent as-is:
  - repair: assistant `content: null` → `""` when `tool_calls` present; missing
    `type` → `"function"`; missing `function.arguments` → `""`
  - prune: tool messages with missing or dangling `tool_call_id`; assistant
    `tool_calls` entries missing `id`; empty `tool_calls` arrays
  - preserve: truncated `function.arguments` JSON and valid tool-call
    sequences (RCA showed these are accepted by the remote chain)
  - every mutation is logged at DEBUG

### Audit Model Configuration

The audit skill (`skill/audit/`) uses the `audit_model` and `audit_model_fallbacks`
settings to determine which model to call for audit operations. The resolver
maps short model names to provider-prefixed model identifiers.

#### Configuration

```yaml
audit_model: "deepseek-v4-flash"
audit_model_fallbacks:
  - "deepseek-v4-flash"
```

#### Resolution

The resolver maintains a static mapping table (in `proxy/provider_resolver.py`) that
maps well-known short names to provider-prefixed model IDs:

| Short name | Resolved IDs |
|------------|-------------|
| `deepseek-v4-flash` | `opencode/deepseek-v4-flash`, `opencode-go/deepseek-v4-flash`, `openrouter/deepseek/deepseek-v4-flash` |

Canonical model IDs were discovered via `pi --list-models`:
- `opencode-go/deepseek-v4-flash`
- `openrouter/deepseek/deepseek-v4-flash`
- `opencode/deepseek-v4-flash`

#### Fallback Behaviour

When the primary `audit_model` fails to resolve, the resolver attempts each
fallback in order. If all names fail, startup validation logs a warning (lenient
mode, default) or errors (strict mode). The default strictness is lenient to
avoid blocking startup when models are temporarily unavailable.

#### Startup Validation

At server startup the resolver validates that at least one valid model can be
resolved. Configuration:

```yaml
# Not yet exposed in config.yaml — resolved programmatically from the resolver
# Default: strict=false (lenient — logs warnings but does not fail startup)
```

#### Observability

The resolver produces structured logs and a lightweight metric:

- **Log**: `INFO` on successful resolution, `WARNING` on unresolvable names
- **Metric**: `provider_resolver_unresolved_total` — count of unresolvable
  lookups keyed by short name

#### Migration Note

The SorrasAgents integration will consume this resolver in a separate work item
(LP-0MQGO0PWJ001R5QI covers the resolver implementation; SorrasAgents update
follows). Until then, the resolver is available for standalone testing via the
CLI:

```bash
cd proxy && source .venv/bin/activate
python -m proxy.provider_resolver deepseek-v4-flash
# Output: Resolved to: opencode/deepseek-v4-flash, opencode-go/deepseek-v4-flash, openrouter/deepseek/deepseek-v4-flash
```

### Provider Fallback

Each model can define an ordered list of `providers` for automatic failover. The `providers` list replaces the old top-level `endpoint`, `api_key_env`, and `headers` fields on each model entry. This is a **breaking change** — existing flat-format model entries must be migrated to the provider list format.

When a request arrives for a model with a `providers` list, the proxy tries each provider in order. If a provider fails (connection error, timeout, HTTP 4xx/5xx, or slot exhaustion for local models), the proxy immediately tries the next provider in the list. This continues until a provider succeeds or all providers are exhausted.

#### Provider Entry Fields

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `name` | string | yes | Unique identifier for this provider entry |
| `type` | string | yes | `"local"` or `"remote"` |
| `endpoint` | string | remote | Base URL of the remote API |
| `api_key_env` | string | remote | Environment variable containing the API key |
| `headers` | dict | remote (optional) | Additional headers to include |
| `llama_model` | string | local | Name of the local model |
| `available_times` | list | no | List of `"HH:MM-HH:MM"` UTC windows during which this provider may be used (timed access, see below) |
| `rate_limit_rpm` | int | no | Maximum dispatches to this entry per rolling 60-second window (free-tier request budget — see [Free-tier request budgets](#free-tier-request-budgets-rate_limit_rpm)) |
| `budget` | dict | no | Per-**entry** behaviour override for the free-tier budget knobs (`reserve_ratio`, `wait_max_seconds`, `max_waiters`, `affinity_ttl_seconds`) — wins over the model block and the `server.*` defaults, see [Per-model and per-entry budget knobs](#per-model-and-per-entry-budget-knobs-budget) |
| `max_context_tokens` | int | no | Maximum estimated prompt context the entry may serve. A request estimated above it skips the entry and falls through to the next provider — a size mismatch, not a failure (no cooldown/affinity/queue side effects). Absent/`0` = ungated. Shipped values are sourced — see [Per-entry context limits](#per-entry-context-limits-max_context_tokens) (LP-0MVF9N2QL001CDA7, LP-0MVF9N31A0006VH5) |
| `display_name` | string | no | Human-readable tier label for the X-Resolved-Model header (e.g. `MunitoAI Free`, `OpenCode Go 3`). Overrides the `provider` brand in the display string only — failure-domain, cooldown and usage-limit keying still use `provider`. Use it to distinguish same-brand tiers/accounts (LP-0MVCQ36QV009QX8K, LP-0MVDUW7OB006UT62). |

#### Free-tier request budgets (`rate_limit_rpm`)

Free tiers (e.g. `munitoai-free`) allow only a handful of requests per minute.
Declaring `rate_limit_rpm` on such an entry makes dispatch **capacity-aware**
(LP-0MVDQ1GMO00801PL), so a burst of agents cannot exhaust the allowance by
retrying into it:

- while the rolling 60-second window has capacity the entry is used normally;
- a fraction of the window (`server.provider_rate_limit_reserve_ratio`,
  default `0.3`) is **reserved for in-progress sessions**: a **new** session may
  use at most `rate_limit_rpm - reserve` dispatches (3 of 3 for
  `munitoai-free` — the reserve rounds down, so the current budget has no
  reserved slots) and, once that is spent, skips the entry immediately — it
  never waits, so parked requests cannot compound the contention;
- a session already served by the entry may use the reserved slots, and if the
  window is still full it may wait a short, bounded time
  (`server.provider_rate_limit_wait_max_seconds`, **default 15 s**,
  depth-capped by `server.provider_rate_limit_wait_max_waiters`, aborted on
  client disconnect) so it keeps its prompt cache/prefix continuity;
- affinity expires after `server.provider_affinity_ttl_seconds` (default 900),
  after which the session counts as new again.

Skips log `Provider budget exhausted: skipping provider=<p> limit=<n>
remaining=<n> reason=provider_budget_exhausted …` and appear in the exhaustion
`diagnostics` as `status: "provider_budget_exhausted"`; a waited dispatch records
`status: "provider_budget_exhausted_waited"` with `elapsed_wait_seconds`. An entry without
`rate_limit_rpm` is never gated (behaviour unchanged).

```yaml
      - name: some-free-tier
        type: remote
        endpoint: https://api.example.com/v1
        api_key_env: SOME_FREE_KEY
        rate_limit_rpm: 15
```

#### Per-model and per-entry budget knobs (`budget`)

The four *behaviour* knobs above are global defaults. Any fallback chain can
override them with a `budget` block on its model entry, and any provider entry
with its own `budget` block — **precedence is entry > model > server > built-in
default**, per knob, so a layer sets only what it cares about
(LP-0MVDVK5TM004TQQV):

```yaml
models:
  plan:
    budget:
      reserve_ratio: 0.4        # share of rate_limit_rpm reserved for in-progress
      wait_max_seconds: 10      # per-request wait cap for in-progress sessions
      max_waiters: 4            # concurrent waiter cap
      affinity_ttl_seconds: 600 # how long a session counts as in-progress
    providers:
      - name: munitoai-free
        rate_limit_rpm: 15      # entry-level override of the budget size
        budget:                 # optional per-entry behaviour override
          reserve_ratio: 0.2
```

- All five keys are optional at every layer; absent keys fall through to the
  next layer, so **existing configs behave exactly as before** (byte-identical
  `BudgetDecision` values and log lines when no `budget` block is present).
- Values are clamped/validated exactly as the server-level knobs are (ratio to
  `[0, 1]`, wait/TTL/waiter counts to `>= 0`); malformed values are logged and
  fall back to the next layer — fail open, never fail closed.
- The effective value's **source layer** is visible in the budget skip/wait log
  lines and the `diagnostics` attempt entries as `budget_source=<knob>@<layer>`
  (e.g. `budget_source=reserve_ratio@model`); skipped only when server/default
  supplied every knob.
- The budget **bucket remains keyed by provider entry**: `plan`, `author` and
  `code` tuning the same entry still share one `rate_limit_rpm` window (one
  account quota). Per-model tuning changes *how* a chain treats that shared
  window, never the size of the window.
- `models.compact` is *not* budget-gated: the summarizer dispatches to its
  providers directly and a `budget` block there is accepted but inert until
  that dispatch is gated (LP-0MVFYYYXS0011T58).

#### Example: Remote Fallback

```yaml
models:
  mimo-v2.5:
    providers:
      - name: remote-primary
        type: remote
        endpoint: https://api.provider-a.com/v1
        api_key_env: PROVIDER_A_KEY
      - name: remote-fallback
        type: remote
        endpoint: https://api.provider-b.com/v1
        api_key_env: PROVIDER_B_KEY
    aliases:
      - mimo*
```

In this example, requests for `mimo-v2.5` first try the primary remote provider. If that fails, they fall back to the secondary provider.

#### Example: Local-to-Remote Fallback

```yaml
models:
  hybrid-model:
    providers:
      - name: local-llama
        type: local
        llama_model: Qwen
      - name: remote-fallback
        type: remote
        endpoint: https://api.provider-a.com/v1
        api_key_env: PROVIDER_A_KEY
    aliases:
      - hybrid*
```

In this example, requests first try the local `Qwen` model. If the local server is unavailable, has no available slots, or returns errors, the request falls back to the remote provider.

#### Per-Entry Context Limits (`max_context_tokens`)

Each provider entry may optionally declare `max_context_tokens`, the maximum
**estimated prompt context** it may serve. At dispatch time, a request whose
routing estimate exceeds the ceiling **skips** the entry and falls through to
the next eligible provider (LP-0MVF9N2QL001CDA7):

- the estimate reuses the authoritative routing pipeline, so the gate is
  consistent with the local thresholds and the hard routing cap, and it is
  computed **once per request** (no duplicate tokenizer pass per provider);
- a skip is recorded as an attempt (`status=provider_context_exceeded`,
  carrying estimate + limit) and logged — it is a size mismatch, **not** a
  failure: no cooldown, no failure-domain exclusion, no usage-limit reset, no
  affinity record, no contention-queue entry, and the entry stays eligible for
  later, smaller requests; each skip increments the cumulative
  `backend_signals.provider_context_exceeded` counter (mirroring
  `context_too_large`, visible on `/health` and `/admin/metrics`);
- absent / `0` / non-positive = ungated (byte-for-byte previous behaviour);
  on a local entry it composes as an **additional hard cap**
  (`min(existing local thresholds, max_context_tokens)`);
- shipped values are **sourced** (upstream model context window or the
  provider's documented per-minute token allowance), never guessed — see the
  value table and provenance in `proxy/config.yaml` (sourced-limits block) and
  `proxy/MODEL_ADD.md`;
- at least one tier (the final `deepseek-flash`) is capped at the **largest
  upstream context window**, so an oversized prompt always has a destination
  and the chain cannot exhaust because of caps alone.

Copy-pasteable example — a capped local entry, a capped free tier and an
ungated final tier:

```yaml
models:
  some-model:
    providers:
      - name: local-qwen
        type: local
        llama_model: Qwen
        max_context_tokens: 50000      # extra hard cap on top of the local thresholds
      - name: some-free-tier
        type: remote
        endpoint: https://api.example.com/v1
        api_key_env: SOME_FREE_KEY
        model: some-model
        max_context_tokens: 150000     # estimated prompt-context ceiling
      - name: some-final-tier
        type: remote
        endpoint: https://api.example.com/v1
        api_key_env: SOME_FINAL_KEY
        model: some-model
        # max_context_tokens omitted -> ungated (absent/0/non-positive)
```

#### Timed Access (`available_times`)

Each provider entry may optionally restrict *when* it may be used with an
`available_times` list of `"HH:MM-HH:MM"` windows. This is useful for
providers with peak-hour pricing (e.g. DeepSeek charges peak rates between
01:00–04:00 and 06:00–10:00 UTC) — operators can keep the provider in the
fallback chain but only allow the proxy to route to it when it is cheap.

- **UTC only** — windows are interpreted in **UTC**, never server local time.
- **End-exclusive** — a `"10:00-12:00"` window includes 10:00 but excludes 12:00.
- **Overnight ranges** — `"22:00-02:00"` wraps past midnight (covers 22:00–23:59 and 00:00–01:59).
- **Multiple windows** — a provider is eligible if the current UTC time falls inside *any* of its windows.
- **Backward compatible** — a provider without `available_times` (or with an empty list) is unrestricted and behaves exactly as before.
- **Fail-open parsing** — malformed window strings are logged and ignored. If *every* window is malformed the provider is treated as unrestricted, so a config typo never breaks proxy startup.

Example — use DeepSeek only outside its peak-pricing windows:

```yaml
models:
  plan:
    providers:
      - name: local-qwen
        type: local
        llama_model: Qwen
      - name: deepseek-v4-flash
        type: remote
        endpoint: https://api.deepseek.com
        api_key_env: DEEPSEEK_API_KEY
        model: deepseek-v4-flash
        available_times: ["10:00-12:00", "14:00-16:00"]
    aliases:
      - plan*
```

During fallback resolution, a provider whose current UTC time is **outside**
all its windows is skipped exactly like a provider in cooldown — it is *not*
marked with a failure count or cooldown, and becomes eligible again as soon
as a window reopens. Both selection entry points (`resolve_provider()` and the
fallback loops used by `proxy_with_fallback` / `proxy_with_remote_fallback`)
honor the windows, so local-first chains, remote fallback, and concurrency-
limit remote fallback all behave consistently.

#### Unavailability Detection

A provider is considered unavailable when:
- **Connection error**: DNS failure, connection refused, timeout
- **HTTP error**: Response with status >= 400 (4xx or 5xx)
- **Slot exhaustion** (local models): `available_slots == 0` and `total_slots > 0`

#### Cooldown / Circuit Breaker

After a provider fails, it is marked as unavailable for a cooldown period. During cooldown, subsequent requests skip that provider and try the next available one. This prevents wasting time on known-bad endpoints.

- **Default cooldown**: 60 seconds
- **Configuration**: Set `server.provider_cooldown_seconds` in `config.yaml`
- **Retry-After**: If the upstream response includes a `Retry-After` header, the larger of the configured cooldown and the header value is used
- **Local cold-start exemption (LP-0MV9UNIOZ009RIAN)**: While the cold-start
  window is active (`cold_start.is_cold()` — see the `local_cold_start_*`
  knobs in `config.yaml` and the Local cold-start immunity section in
  `docs/routing.md`), a **local** request that receives HTTP 503
  (llama-server still warming up after a restart) or a connection error is
  **deferred** with the `local_cold_start_retry_after_seconds` hint — the
  60s cooldown is **not** applied and the failure counter is untouched, so
  local recovers immediately instead of quarantining for up to a minute per
  restart. The exemption is strictly bounded: any other 5xx during the
  window, or any error after the window expires, is still quarantined
  normally so genuine local faults are never masked.
- **FreeUsageLimitError (HTTP 429, LP-0MRGU0I91006ODFD)**: When a remote provider returns a `FreeUsageLimitError` without an explicit reset duration, it is marked unavailable for 3 hours (10800s). No per-provider overrides are active (the last override, `opencode-big-pickle`'s 24h entry, was removed with the provider in LP-0MT652JRM004ZLSI). 429s that carry an explicit reset duration take the usage-limit reset quarantine path instead (see Routing), which takes precedence.
- **Transient `[overloaded]` 429 (LP-0MW46PBWL008T317)**: An OpenCode Go 429 whose body carries the `[overloaded]` marker ("the server is overloaded; retry shortly", with `Retry-After: 2` / `retry-after-ms: 2000`) is a **short retryable cooldown** honouring the upstream wait (floored at 1 s, capped by `server.overloaded_cooldown_max_seconds`, default 30 s), never a failure-domain exclusion and never an account quarantine — sibling accounts on the same gateway stay eligible. The entry is retried by the next chain-hold cycle (429-then-200 succeeds with a ~2 s hold), and a chain that keeps overloading falls through to the next provider after the bounded holds. Logged with `reason=overloaded`. The standard `Retry-After` / `retry-after-ms` headers are honoured directly (no `respect_ratelimit_headers` opt-in needed for them).
- **Genuine balance exhaustion (LP-0MW46PBWL008T317)**: Once a `use_balance: true` account may dispatch on credit, a genuine out-of-credit response — HTTP 402, or a usage-limit body on a non-429 status — quarantines the failing **API-key account** with the reset-aware usage-limit quarantine (real reset timing from the body / the `/v1/usage` snapshot, or the bounded guess), so the entry is not retried in a loop. The quarantine is **cumulative**: it never shortens an existing usage-limit quarantine. Keyed on `api_key_env@endpoint:model`, so paid siblings stay eligible. Logged with `reason=balance_exhaustion`.
- **Usage-limit quarantine (LP-0MSLJPOCC0001ROJ, bounded by LP-0MUQTCMW2001VXH8, window-aware by LP-0MVPAE77Z002VGIA, absolute-timestamp aware by LP-0MVT8SAZE00570J5, balance-aware by LP-0MW46PBWL008T317)**: A 429 usage-limit error (`GoUsageLimitError`, a `FreeUsageLimitError` carrying a reset time, or the `insufficient_quota` / `free_daily_limit_exceeded` markers MunitoAI sends for its daily free limit) quarantines only the failing **API-key account**, not the whole gateway. An **explicit** reset is honoured in full (plus a 2-minute margin): a `Resets in 22hr 43min` duration, or an **absolute** `It resets at 2026-10-30 00:00 UTC` instant (also `YYYY-MM-DD HH:MM[:SS] UTC`, ISO-8601 `Z` and explicit `±HH:MM` offsets — a bare timestamp with no timezone evidence is treated as unparseable). An absolute instant is hard evidence but **bounded to the period the payload names** (`free_daily_limit_exceeded` / "daily … limit" → 24 h), so a far-future or clock-skewed timestamp can never lock the account out indefinitely; a past or unparseable timestamp falls back to the guessed rules below. Because the daily-limit check runs *before* the generic HTTP-error handling, an advertised daily reset always beats the rolling `x-ratelimit-*` header window. For an `opencode-*` account with a fresh `/v1/usage` snapshot the quarantine follows the **quota window the 429 named** (`metadata.limitName`): a `weekly` limit returns after the weekly reset, never after the monthly one (previously every 429 was pinned to the monthly account-level reset, so a weekly-limited account could stay out for weeks — the 2026-10-24 incident). An absent/unknown `limitName` is bounded by the soonest still-open window instead of the monthly value, and a named window whose snapshot data is contradictory is capped at the guess cap. Window-derived quarantines are **revalidated on the quota-poll cadence**: as soon as a fresh poll shows that window reset, the quarantine is cleared and the account is routed to again without a restart. A **guessed** duration — derived from `metadata.limitName` / the payload's period wording alone when the gateway omits the reset time, which is the common opencode case — is capped at **24 hours** (`server.usage_limit_guess_cap_seconds`, or the `LLAMA_PROXY_USAGE_LIMIT_GUESS_CAP_SECONDS` env override) and is **never persisted**, so a duration-less 429 can no longer lock a healthy account out for the full 7/30-day period. Guessed quarantines are also re-validated by a cheap self-healing probe (at most one probe per 5 minutes per account); the first successful probe clears the quarantine and the account is routed to within the same request cycle. An operator can clear any quarantine immediately with `POST /admin/clear-usage-limit`.
- **Reset-aware account quarantine (LP-0MVFA1VRT007T9HT)**: With `respect_ratelimit_headers` enabled, a **quota** 429 (body `rate_limit_error`/`rate_limit_exceeded`/`insufficient_quota`/`free_daily_limit_exceeded`, or `x-ratelimit-over-limit: yes`) that also carries a parseable `x-ratelimit-reset-*` duration quarantines the failing **API-key account** for the parsed reset **plus the 2-minute usage-limit margin** — distinct from the 2-second `ratelimit_cooldown_margin_seconds` applied to the provider-ENTRY cooldown. The quarantine is keyed on `api_key_env@endpoint:model`, so a paid sibling on the same gateway stays eligible; it is persisted to `provider-state.json`, survives restarts, and feeds the exhaustion `retry_after`. A 429 with no reset signal keeps the plain short cooldown and per-request account-key exclusion. See the account-scoped quarantine subsection in `docs/routing.md`.
- **State**: Cooldown state is persisted across restarts (see Provider Availability Persistence below) — a cooldown set before a restart is still honoured after it.
- **Scope**: Cooldown state is global across all sessions within a single proxy process.
  When a provider fails in one session, all other sessions immediately see it as
  unavailable until the cooldown expires. Multi-worker deployments (multiple
  proxy processes) have independent cooldown state per worker.

##### Provider Availability Persistence (LP-0MUI6KB67005X44B)

Provider availability state — the per-provider/brand cooldown and the
usage-limit account quarantine — is persisted across proxy restarts so a
restart does not re-expose an already-exhausted upstream account and emit a
fresh HTTP 429.

- **State file**: `proxy/provider-state.json`, beside `proxy/.mode` and
  `proxy/grandfathering-state.json` (gitignored runtime state).
- **Persisted**: the provider/brand/entry/failure-domain cooldowns
  (`_provider_unavailable_until`) and the **explicit-duration** usage-limit
  account quarantine (`_usage_reset_at`). Absolute epoch expiries are written,
  so wall-clock time is the source of truth across the restart boundary — a
  restart neither extends nor resets a cooldown/quarantine. **Guessed**
  (period-name-only) quarantines are deliberately excluded: a `limitName` is
  weak evidence and must not survive a restart as a long-lived lockout
  (LP-0MUQTCMW2001VXH8). Since schema **version 2** the payload also carries
  `usage_reset_window` — the quota window each persistable quarantine was
  derived from — so a restarted proxy can still revalidate (and clear) a
  window-derived quarantine as soon as `/v1/usage` reports that window reset
  (LP-0MVPAE77Z002VGIA). A **version-1** payload still loads: its entries have
  no window metadata and are revalidated as legacy entries, cleared by the
  first healthy poll rather than surviving as a multi-week lockout.
- **Written**: atomically (temp file + `os.replace`) on every availability
  mutation — the cold path (a provider failing or an upstream 429). Already
  expired entries are omitted from the payload. A write failure is logged and
  ignored; it never breaks routing.
- **Restored**: at startup, alongside the request/token counters. Expired
  entries are dropped at load and the number of restored entries is logged at
  INFO (`provider-state: restored N cooldown entries and M usage-limit
  quarantine entries`). A missing, corrupt or unparsable state file is handled
  safely: the maps start empty and a warning is logged; startup is never
  blocked.
- **Not persisted**: `_provider_failure_count` (the exponential-backoff
  failure counter) and the sibling-failure / local-400 streak state. Backoff
  deliberately restarts at its base interval after a restart; those counters
  are cheap to re-learn and persisting them would over-extend transient
  backoff.
- **Override**: set `LLAMA_PROXY_PROVIDER_STATE_FILE` to use a different path
  (used by tests).
- **Scope**: the state is per proxy process. A single proxy instance per host
  is assumed; two processes sharing one state file would be last-writer-wins
  (there is no file locking).

##### Cross-Request Stall Circuit Breaker (Tier 3)

In addition to the per-failure cooldown above (Tier 2), the proxy includes a
cross-request stall circuit breaker (Tier 3) that tracks stall frequency per
provider within a sliding time window. When a provider exceeds the stall
threshold within the window, it is marked unavailable via the same cooldown
mechanism, affecting subsequent requests immediately.

This prevents unreliable providers from stalling on every request, since the
per-stream retry count resets between requests. A provider that stalls
repeatedly across requests is quarantined after the threshold is exceeded.

- **Sliding window**: 300 seconds (default)
- **Stall threshold**: 3 stalls (default) within window triggers cooldown
- **Cooldown duration**: 180 seconds (default) — separate from provider_cooldown_seconds
- **Configuration keys** (optional, defaults apply when absent):
  - `server.upstream_stall_window_seconds` (default: 300)
  - `server.upstream_stall_threshold` (default: 3)
  - `server.upstream_stall_cooldown_seconds` (default: 180)
- **State**: The stall sliding-window counters are in-memory only and reset on
  proxy restart; a triggered cooldown expiry is persisted via the shared
  Provider Availability Persistence state above. Shared across all sessions.
- **Integration**: Uses the same `mark_provider_unavailable()` mechanism as Tier 2.
  Stalls during cooldown are recorded but do not extend the cooldown.

##### Local HTTP 400 Observability & Deterministic Escalation (LP-0MTXEBQ4E001BMI2)

A local 4xx is treated as a request-shape incompatibility: the request falls
back to the next provider WITHOUT poisoning the local provider cooldown
(transient one-off noise stays cheap). But local 400 rejections were
otherwise **silent** — no log line, no metric — so a 400 that is
deterministic for a session (e.g. a compacted history llama-server rejects
every turn) routed remote invisibly turn after turn.

- **Per occurrence:** every local 400 logs
  `Local HTTP 400 from provider=... body_snippet=<upstream body>` at INFO and
  increments `proxy_http_errors_total{status="400", reason="local_http_400"}`
  so the rejection cause is discoverable from the snippet.
- **Deterministic repeat:** when the SAME session repeats a local 400 within
  a 600 s sliding window (threshold 2), a WARNING
  (`Deterministic local HTTP 400: ...`) plus
  `proxy_http_errors_total{status="400", reason="local_http_400_deterministic"}`
  escalates the failure instead of silently routing remote each turn. A
  successful local dispatch resets the streak (only unbroken same-session 400
  runs escalate). No cooldown is applied either way — the local provider
  stays eligible for the next request.
- **Typed error, then a terminal breaker
  (LP-0MW95BDJQ002DSVI / LP-0MW95BE7X00574OL):** a resend of a history already
  rejected is answered immediately with the typed `deterministic_client_error`
  (HTTP 400, `Retry-After`, `X-Deterministic-Client-Error: identical_history`),
  and after `deterministic_client_error_escalation_threshold` resends (default
  `5`, read top-level or inside `server`) with the terminal `session_wedged`
  error (`X-Session-Wedged`, `Retry-After` >= 60 s,
  `proxy_http_errors_total{reason="session_wedged"}`). Neither consumes a
  chain-hold cycle nor dispatches remote. A successful local stream or a
  changed history resets the count. See
  [`docs/routing.md`](docs/routing.md#terminal-breaker-session_wedged-lp-0mw95be7x00574ol).

#### All Providers Exhausted

When all providers are exhausted:
- **Slot exhaustion** (all providers were local and had no slots): Returns HTTP 429 with a JSON body `{"error": "All providers exhausted", "code": "all_slots_exhausted", "message": "Model server busy: 0/<total_slots> slots available. Retry later.", "retryable": true, "retry_after": <seconds>, "retry_at": "<RFC 3339 UTC>"}` plus a matching `Retry-After` header. The delay is the measured remaining service owed by the live occupant(s) when one is observable, otherwise `server.slot_unavailable_retry_after` (default `5` s, the knob the router-level slot `503` also advertises); it is floored at 1 s and capped by `server.max_retry_after_seconds`. The timer also bounds a chain hold (`min(chain_hold_seconds, retry_after)`) instead of the legacy full hold (LP-0MVUXY1CL005KWCC).
- **Other errors**: Returns HTTP 503 with a JSON body containing `error: "All providers exhausted"`, a stable `code`, and `retry_after`.
- **Time-window exhaustion**: When every provider is skipped *solely* because its `available_times` window excludes the current UTC time (no cooldown, no provider actually tried), the 503 is distinguishable by `code: "outside_time_window"`; the window-specific prose lives in `detail`, while `error` stays the client-recognised `"All providers exhausted"`. The `diagnostics` entries carry `status: "outside_time_window"`. Mixed cases (a provider in cooldown, a usage-limit quarantine, or an error plus a time-window skip) keep the generic `code: "all_exhausted"` response, but the `diagnostics` still include the `outside_time_window` entries so the cause is visible (LP-0MU56ZM0K005F69G).

The response contract is **additive-only**: the legacy `error` prose is retained for older clients, the stable `code` discriminator is what new clients should key on, and `retry_after` / the `Retry-After` header, `unavailable_providers` and `diagnostics` remain present where available.

**Not exhaustion: a pin-local admission refusal (LP-0MVNTJJGX00375VQ).** A
request pinned to the local route (`X-Local-Preference: local-only` /
`local-preferred`) that the local capacity guard refuses is a
**capacity/intent** outcome, not an exhausted chain: no remote provider is
consulted, so both pin-local refusal paths answer HTTP 429 with
`error: "Local admission refused"` and `code: "local_admission_reject"` —
never `"All providers exhausted"`. The exhaustion prose and the
`all_exhausted` / `outside_time_window` / `all_slots_exhausted` codes stay
reserved for a chain that really did exhaust (where a `prefer-local` request
that the guard refused *and* whose remaining chain is exhausted still receives
`code: "local_admission_reject"` with the retained exhaustion prose).

##### Client-facing retry-timer cap (LP-0MV0MM5R60025XZE)

The `retry_after` field and the matching `Retry-After` header are **the same
value** and are capped at `server.max_retry_after_seconds` (default `3600` = 60
minutes). The honest computed wait can be many hours (the next `available_times`
window edge or a usage-limit reset); advertising that verbatim parks an
unattended client far longer than capacity routinely takes to return. Waits at
or below the cap are advertised unchanged; waits above it are clamped to the
cap. This bounds the **advertisement only** — the true reset stays visible in
`diagnostics` (`reset_in`/`reset_at` for a quota block) and
`unavailable_providers`, and provider schedules, cooldowns and quarantine
durations are untouched. A missing, malformed or non-positive value falls back
to the default `3600` so the cap cannot be accidentally disabled. The trade-off:
during a genuine long outage a blocked client retries at most once per 60
minutes, while the operator retains the true reset for diagnosis. The cap is
well above the chain-hold budget (`chain_hold_seconds × chain_hold_max_cycles` =
900 s by default), so capping never turns a hours-away exhaustion into a doomed
hold (LP-0MU56ZKQD005SX08 AC5).

###### Verified retry contract (LP-0MV728XBH00546FB)

The behaviour above is **end-to-end verified** by the deterministic integration
test `proxy/tests/test_overnight_exhaustion_e2e.py` (`test_overnight_gap_window_plus_quarantine_contract`,
`test_overnight_gap_hold_bounded_by_small_retry_after`,
`test_overnight_sole_cause_window_code_and_timer`, and
`test_exhausted_zero_when_availability_exists`).  The test pins the following
contract and serves as a **regression guard** — it fails against the pre-fix
commit (`52307b7f`) and passes once the epic's children land:

1. **Truthful `retry_after`** — `body["retry_after"]` equals the exact soonest
   availability (the `available_times` window edge or usage-limit reset), not
   the capped advertisement.  Under the default config (cap = 3600 s, real
   wait = ~40 000 s) the test asserts the value is clamped to the cap.
2. **Matching `Retry-After` header** — the HTTP header and the JSON body field
   carry the **same integer** value.
3. **Both `code` variants** — `all_exhausted` (mixed blockers) and
   `outside_time_window` (schedule-only) are each tested with the same
   `retry_after`/header assertions.
4. **`retry_after = 0` edge** — asserted exactly when a provider can serve
   immediately.
5. **Bounded hold** — when `retry_after` is large (hours away) the hold never
   sleeps through `chain_hold_max_cycles`; it returns the terminal response
   immediately with its accurate `Retry-After`.
6. **Small `retry_after`** — the hold tracks the real `retry_after` (2 s) and
   sleeps for exactly that duration, never exceeding it.

The test uses an injected UTC clock and monkeypatches hold sleeps to record
requested durations — no real sleep > 1 s.  Regression evidence is maintained
in the test docstring.

###### Client expectation: ContextHub honours the full advertised hint

The ContextHub client (`ContextHub/packages/tui/extensions/Worklog/lib/recovery/retry-logic.ts`)
honours the proxy's `Retry-After` / `retry_after` via `calculateDelay()`, which
uses the server hint as **authoritative** — the local exponential backoff does
not override it.  The delay tracks the server-requested value with upward-only
jitter (default 25 %), and is bounded by `serverHintMaxDelayMs` (default
`6 * 60 * 60 * 1000` = **6 hours**) rather than the local exponential ceiling
(`maxDelayMs` = 10 min).

This means:

- The client **honours the full advertised hint** (the capped value) up to its
  own 6 h ceiling.  A `Retry-After: 3600` is waited for up to 60 minutes
  (plus jitter); a truthful multi-hour `Retry-After` (when the cap is raised
  or absent) is waited out in full.
- The local exponential backoff cap (600 s = 10 min) **does not clamp**
  server-hint-derived delays — the server's recommendation is authoritative.
- The wait is **interruptible** by ESC / session switch via `interruptibleSleep`.

The proxy's advertisement cap (default 3600 s) and the client's ceiling
(default 6 h) are **independent knobs** — the client's ceiling is the upper
bound for honest hints, not a clamp on the proxy's advertisement.  The 6 h
client ceiling absorbs an overnight provider gap (the proxy's availability
window can span several hours) while still bounding a malformed or hostile
hint.

##### Exhaustion taxonomy (response + log)

| Cause | `diagnostics` status | `unavailable_providers` | Log line |
|-------|----------------------|-------------------------|----------|
| Outside `available_times` window | `outside_time_window` | — (window-skipped) | `Skipping provider=<p>: outside its available_times window (UTC)` |
| Usage-limit quarantine | `usage_limit_reset` (+ `reset_in`/`reset_at`) | `<provider>: <reset seconds>` | `Skipping provider=<p>: usage_limit_reset_pending (account=…, window=<rolling\|weekly\|monthly\|unknown>, …)` / `usage_limit_reset=` on the exhaustion line |
| Local slot held by another session | `local_lease_active` / `fallback_after_queue` | — | `local_dispatch_denied session=… owner=… active=…` |
| Free-tier request budget exhausted (`rate_limit_rpm`) | `provider_budget_exhausted` / `provider_budget_exhausted_waited` | — | `Provider budget exhausted: skipping provider=<p> limit=<n> remaining=<n> reason=provider_budget_exhausted …` |
| Prompt context above the entry's `max_context_tokens` | `provider_context_exceeded` | — | `routing_skip_provider_context provider=<p> type=<t> status=provider_context_exceeded estimated_tokens=<n> limit=<limit> reason=provider_context_exceeded …` |
| All local slots busy (slot exhaustion) | `slot_exhaustion` | — | `Model server busy: 0/N slots available` (429) |
| Provider / brand cooldown | `http_exception` / `empty_response` / etc. | `<name or brand>: <seconds>` | `marking provider unavailable` / `unavailable={…}` on the exhaustion line |

##### Triage runbook

1. **Read the `code`** in the 503 body (or the `Retry-After` header). `all_exhausted` → generic; `outside_time_window` → the schedule is the sole cause; `all_slots_exhausted` → local slot exhaustion (429).
2. **Check `diagnostics`** for the dominant `status` values and `unavailable_providers` for cooldown/quarantine seconds. A `usage_limit_reset` entry with hours of `reset_in` is a quota block, not a schedule gap.
3. **Check the `Retry-After` header**: it is the computed time until the soonest real availability (window edge / usage reset / cooldown), bounded by `server.max_retry_after_seconds` (default `3600` s). The slot-exhaustion `429` (`all_slots_exhausted`) carries the same header/body pair, bounded the same way, from the measured occupant remainder or `server.slot_unavailable_retry_after`. To read the unbounded true wait, use `diagnostics` (`reset_in`/`reset_at`) and `unavailable_providers` (see the retry-timer cap above).
4. **In `proxy.log`**, follow the `routing_check` / `routing_skip_local` / `compaction_bypass_eval` lines for the session; each carries the model, estimate, cached ratio and — for held requests — `chain_hold_cycle=N`.
5. **Distinguish a hold cycle from new demand**: a line with `chain_hold_cycle>0` belongs to one held request being retried, not a new client request. `proxy-usage-analysis` should exclude those from demand counts (LP-0MUIEO6IP0030CT3).

#### Chain-Hold Retry (deferred exhaustion)

Most chain exhaustion is transient — 60s provider cooldowns, 180s stall
circuit-breaker cooldowns, 5–10 min `available_times` window edges. Rather
than erroring immediately when the final provider in a fallback chain is
unavailable, the proxy can **hold** the request and restart the chain cycle
from the **first** provider once short cooldowns have had time to expire
(LP-0MSH94Z7K007VKC9).

- **`server.chain_hold_seconds`** (default `300`) — how long to hold an
exhausted chain's request before starting a new cycle from the first
provider. `0` retries immediately (no wait).
- **`server.chain_hold_max_cycles`** (default `3`; `0` = infinite) — how many
hold-retry cycles are allowed before the existing exhaustion/error response
is returned unchanged. With the defaults, the chain runs at most 4 times
(initial run + 3 holds).
- **`retry_after` bound** (LP-0MU56ZKQD005SX08) — the hold never waits longer
than the exhaustion response's real `retry_after`: each hold waits at most
`min(chain_hold_seconds, retry_after)`, and when `retry_after` exceeds the
total budget (`chain_hold_seconds × chain_hold_max_cycles`) the terminal
response is returned immediately with its accurate `Retry-After` instead of
sleeping through doomed cycles. A `retry_after` of `0` retries immediately.
The `retry_after` used here is the client-facing value, so it is also bounded
by `server.max_retry_after_seconds` (default `3600` s); the default cap stays
above the default hold budget (`900` s), so the hold decision is unchanged
(LP-0MV0MM5R60025XZE AC5).
- **Cycle observability** (LP-0MU5AIAAY003KVM0) — every hold cycle re-runs the
full chain (local routing + compaction evaluation). `routing_check`,
`routing_skip_local`, `compaction_bypass_eval` and the hold line carry
`chain_hold_cycle=N` so repeated lines from one held request are not mistaken
for new client demand.
- **Local lease denial** (LP-0MU5BOMJM008F17C) — a `local_lease_active` denial
is a capacity condition, not a provider failure: with
`contention_queue_policy: queue` the request waits up to
`contention_queue_max_wait_seconds` for the protected local slot before
falling back to the remote chain (`contention_queue_dispatch ...
reason=local_lease_active` when admitted, `contention_queue_fallback_after_queue`
on budget expiry). The wait predicate accounts for **both** occupancy gates
(LP-0MU498TWH008DBCI): the generating-only pool AND the prefill-in-flight count,
so a request denied solely by the router's prefill-aware guard waits for the
prefill to finish instead of re-dispatching immediately. Each wait logs
`contention_queue_wait ... saturation=<generating|prefill|none>` so the two
saturation kinds are distinguishable in observability.
- **Lease fairness** (LP-0MVOJ6KAW004EBV0) — one session cannot monopolise
  the local gate by chaining prefill-lease renewals while others queue.
  `server.local_dispatch_no_first_byte_hold_seconds` (default
  `local_prefill_deadline_seconds + local_dispatch_lease_prefill_buffer_seconds`,
  210 s at shipped 180 + 30; `0` disables) caps the total first-byte-less hold:
  at the bound `_extend_lease_during_prefill` refuses extension regardless of
  signal, logs `lease_hold_cap_exceeded`, and releases the record + marker so a
  queued session is admitted (`lease_released reason=no_first_byte_hold_cap`).
  `server.local_dispatch_fairness_yield_holdoff_seconds` (default 2 s; `0`
  disables) makes a session that already delivered a first byte yield at a
  request boundary when another session is queued: its idle lease is released,
  the waiter is woken, and the session logs `local_dispatch_yield` and waits
  out the hold-off before re-acquiring. Producing streams are never killed and
  retention priority (warm-slot affinity) is preserved. Details:
  `proxy/docs/routing.md`; AC4 post-deploy measurement procedure:
  `docs/dev/prefill-recovery-verification.md`.
- **Idle admission does not preempt a lease** (LP-0MVK35UX20081BIB, measured
  2026-10-22 21:48 → 2026-10-23 21:48): an idle-admitted request is *not*
  granted a foreign session's lease, not even a verified-idle one. The window
  measured 0/31 idle-admitted conversions and **zero** of them refused by
  `local_lease_active` — the 1,731 lease refusals in that window (100 % shape
  B: `active` records with no work behind them) block *other* sessions, and
  preempting them would only turn refusals into aborted prefills while costing
  the displaced owner a re-prefill. The override's real constraint is prefill
  feasibility (`local_prefill_deadline_seconds` / the ETA guard's queue
  budget), tracked as LP-0MVRCLPVI0057116. Lease occupancy is reclaimed only by
  the no-progress watchdog, orphan cleanup, session eviction and adaptive
  expiry. Numbers and rationale: `docs/dev/idle-window-measurements.md`;
  design note: `docs/dev/slot-management-design.md` §9.2.
- **Verified-idle foreign-lease reuse at the routing gate** (LP-0MXB3EO7T0073POF,
  parent LP-0MX4UR1ET006Q4XF AC3/AC6/AC7): the routing **concurrency** gate — not
  the dispatch-lease gate above — no longer counts a foreign record that holds
  no streaming dispatch token (`streaming_dispatch_tokens` empty: `active:
  False`, or finished-but-not-released) as occupancy. The prompt is priced with
  the shared `prefill_eta.evaluate_admission` guard before any reuse, a
  generating slot is never a candidate (its in-flight KV is never invalidated),
  the existing `local_concurrency_limit` fall-through is unchanged, and every
  verdict adds one `routing_idle_lease_reuse outcome=admitted|refused
  candidates=<n>` line. **Rollback — one value:**
  `server.local_idle_lease_reuse_enabled: false` (also `0` / `off` / `no`) makes
  a foreign idle lease count as occupancy again. Design note:
  `docs/dev/slot-management-design.md` §13; exercise log:
  `docs/dev/rollback-keys-exercise-2026-12-07.md`.
- **Idle admission is priced against prefill feasibility** (LP-0MVRCLPVI0057116):
  the idle override is the *last rung* of the admission ladder, so it consults
  the shared `prefill_eta.evaluate_admission` guard — the flat
  `local_cold_prefill_budget_tokens` cap plus the wait, prefill-deadline and
  `local_admission_guard_budget_safety_fraction × deadline` bounds — before it
  admits a `large_context_bypass`. A prompt the guard refuses keeps the
  economic remote fallback and is logged as `routing_idle_admit_refused ...
  reason=prefill_budget_exceeded|eta_exceeds_budget|
  prefill_eta_exceeds_safety_budget`; it is never dispatched and then cancelled
  at the deadline. The guard knobs are read per dispatch, so
  `POST /admin/reload-config` retunes it without a restart; the physical
  `context_too_large` cap and the `local_lease_active` dispatch gate stay
  non-overridable. Post-fix window (2026-10-26 00:00 → 2026-10-30 06:00):
  7,567 pre-dispatch refusals and 57 admissions, of which 6 reached a first
  byte; the 30 still cancelled at the deadline were all warm/small prompts
  (`new_tokens` 40–21,021) starved with zero progress behind a competing
  prefill — the separate zero-progress head-of-line residual
  LP-0MVO8H7VQ003B12I, not a pricing failure. Decision (LP-0MVJXGSEG0045IAF):
  keep the flag on with the eligibility fix, not `enable_by_default` until a
  clean no-deadline-abort window after that residual fix. Numbers:
  `docs/dev/idle-window-measurements.md`.
- **The estimated prefill carries an explicit per-request overhead**
  (LP-0MWLZGHN50003SKC): `prefill_eta` fits
  `base_prefill_ms + coded_tokens × coded_ms_per_token + new_tokens ×
  prefill_ms_per_token`, so the fixed dispatch/hand-off cost is paid once
  instead of being absorbed into the cached per-token rate. A 99 %-cached
  follow-up (49 new tokens behind a 7.9 k prompt) prices at ~0.5 s against its
  436 ms measurement rather than the pre-fix 22.6 s, while cold pricing is
  unchanged (an all-cold window cannot identify the intercept and keeps the
  through-origin fit). The `local_admission_guard` line's `coded_tokens`,
  `coded_ms_per_token`, `prefill_ms_per_token` and `base_prefill_ms` fields
  make that arithmetic auditable from one line; full model, the revised
  cached-rate ceiling and the rollback story:
  [docs/routing.md](docs/routing.md#prefill-eta-admission-guard-lp-0mvguv5e005uwbq-lp-0mviq0f8t002fs42).

Behavior:
- **Streaming requests** (`stream: true`) receive periodic SSE comment lines
  (`: chain exhausted (<diagnostics>); retrying from <first> in <Ns>`) during
the hold, so clients can surface live progress; the real result (or the
terminal error) streams after the hold. Client-side surfacing of these
comments is tracked in SA-0MSHAKSEA001LQ6T.
- **Non-streaming requests** are held silently (deferred response) with no
mid-hold feedback channel.
- **Client disconnect** aborts the hold promptly — no wasted waiting.
- The hold only defers the exhaustion verdict: successful responses, provider
ordering, and existing cooldown/circuit-breaker behavior are unchanged.
- The feature is enabled when either knob is configured; production
`config.yaml` ships both. Both values are validated as non-negative at
startup (a `0`/`0` combination — zero hold interval with infinite cycles —
is rejected as an unbounded busy-retry loop).

#### Observability

When a fallback occurs:
- **Response header**: `X-Provider: <provider-name>` is added to the response, indicating which provider handled the request.
- **Logging**: An INFO-level log is emitted:
  ```
  Fallback triggered for model=v1/chat/completions, from=remote-primary, to=remote-fallback, reason=HTTP 502
  ```
- **HTTP 400 (remote)**: A per-fallback INFO log line includes the response body snippet (first 512 chars) so the rejection reason (e.g. missing `tool_call_id`) is discoverable, and `proxy_http_errors_total{endpoint,status="400",reason=...}` is incremented (LP-0MSC1BNP90017L9K):
  ```
  Remote HTTP 400 from provider=remote-primary model=v1/chat/completions reason=HTTP 400 body_snippet={"error": ...}
  ```

#### Migration Guide

To migrate from the old flat format to the new `providers` list format:

1. Replace the top-level `endpoint`, `api_key_env`, and `headers` fields with a `providers` list.
2. Each entry in the `providers` list must have a `name`, `type`, and type-specific fields.
3. For single-provider models, simply wrap the existing config in a `providers` list.

**Before (old format):**
```yaml
models:
  my-model:
    type: remote
    endpoint: https://api.provider-a.com/v1
    api_key_env: PROVIDER_A_KEY
    aliases:
      - my-model
      - my-model-*
```

**After (new format):**
```yaml
models:
  my-model:
    providers:
      - name: my-provider
        type: remote
        endpoint: https://api.provider-a.com/v1
        api_key_env: PROVIDER_A_KEY
    aliases:
      - my-model
      - my-model-*
```

**Important:** The old top-level `endpoint`/`api_key_env` format is **deprecated** and will be removed in a future release. All models must use the `providers` list format.

### Custom System Prompts

Each model entry may include a `system_prompt` configuration to inject a default
system prompt into all requests targeting that model or any of its aliases.

#### Configuration

```yaml
models:
  assistant-model:
    type: local
    llama_model: Qwen
    aliases:
      - "assistant"
      - "asst"
    system_prompt:
      mode: "prepend"       # "override" or "prepend" (required)
      file: "proxy/prompts/assistant.txt"
```

#### Modes

| Mode | Behaviour |
|------|-----------|
| `override` | Replaces **all** client-supplied system messages with the prompt file content. |
| `prepend`  | Inserts the prompt file content as the first system message **before** any client-supplied system messages. |

If `system_prompt` is present but `mode` is missing or invalid, config validation
fails at startup with a clear error message.

> **Live example (first deployment):** the production `author` model
> (`proxy/config.yaml`) injects `proxy/prompts/author.txt` — the wiki
authoring guidelines — with `override` mode on every `model=author` request,
so authoring terminology, citation and first-mention naming rules apply
without any client supplying them (LP-0MV5S5IMX0091DZ5). See
`proxy/MODEL_ADD.md` for the worked example and the local-override escape
hatch (`.sorraAgents/prompts/author.txt`).

#### Prompt file resolution precedence

When a request arrives, the proxy looks for the prompt file in this order:

1. **Local override**: `.sorraAgents/prompts/<alias>.txt` (project-local, not committed)
2. **Repo default**: The path specified in `system_prompt.file`, resolved against the repo root
3. **No prompt** if neither exists

This allows operators to deploy per-instance prompt overrides without modifying
the repository. Override files are looked up by alias name (e.g.,
`.sorraAgents/prompts/assistant.txt` for the `assistant` alias).

#### File format and limits

- Files must be **plain text UTF-8**.
- Maximum file size: **64 KB**. Files larger than this are ignored and logged.
- Non-UTF-8 files are ignored and logged.
- **No caching**: prompt files are read on every request.

#### Security considerations

- **Do not store secrets or credentials in prompt files.** Prompts are plaintext
  and may appear in logs, upstream request payloads, or the debug endpoint.
- Local override files (`.sorraAgents/prompts/`) are outside the repository
  and should be managed via deployment tooling, not committed.
- Enable the debug endpoint (see below) only for development or QA.

#### Example prompt file

Create `proxy/prompts/assistant.txt`:

```
You are a helpful and knowledgeable assistant. Your responses should be
concise, accurate, and well-structured. When asked to write code, include
comments and follow best practices.
```

#### Debug endpoint

When enabled, the debug endpoint at `GET /debug/prompt?alias=<alias>` returns
sanitized information about the resolved prompt:

```json
{
  "alias": "assistant",
  "resolved": true,
  "mode": "prepend",
  "source_path": "/path/to/prompt.txt",
  "content_preview": "You are a helpful...",
  "size_bytes": 182
}
```

To enable, set `server.debug: true` in `config.yaml`:

```yaml
server:
  debug: true
```

By default, the endpoint returns only the first 200 characters of content
(`content_preview`). Pass `&full=true` to get the full content when debug
mode is enabled. Without debug mode, the endpoint is accessible only from
localhost (127.0.0.1).

### Operating modes (fast / cheap)

The proxy runs in one of two operator-selected operating modes:

- **fast** — cloud-backed: remote providers are eligible and requests can
  fall back to cloud tiers (`proxy/config-fast.yaml`, a 2-slot pool inherited
  from the base).
- **cheap** — 3-slot local pool (slated to converge to 2, LP-0MVCGYAI80084PCZ)
  with the same models/provider chains as
  fast: remote providers (including paid tiers) stay enabled and are used
  when local slots are exhausted (`proxy/config-cheap.yaml`,
  LP-0MSMIPPJI007GU9N). The only intended difference from fast mode is the
  local slot pool (1 vs 3).

#### Config model: single authoritative config + priority routing

`proxy/config.yaml` is the **single authoritative config**: the fast/cheap
mode overlays (`proxy/config-fast.yaml`, `proxy/config-cheap.yaml`), the
persisted mode file (`proxy/.mode`), the mode schedule
(`proxy/mode_schedule.yaml`) and the `LLAMA_PROXY_CONFIG` overlay selection
were removed with the mode axis (LP-0MVDT94F0003VHUA AC4). The overlay values
were merged into the base: the slot pool is fixed at 2, the contention queue
policy/caps are single server keys, and the cheap-window routing policy is
declared as `server.priority_window`.

Routing policy now lives **per request**, not per machine state:

- `X-Priority: low|medium|high` (absent/invalid → `medium`) is parsed per
  request; during the configured cheap window (`server.priority_window`,
  default local 01:00–10:00) every request routes as `low` — the header is
  never modified and no 503/Retry-After deferral is applied (AC1).
- Each provider entry may declare `priorities` (AC2; LP-0MVGPZWY0001JD1D) —
  the list of `low|medium|high` priorities it may serve. The chain for a
  request is the model's own `providers` list filtered by the request's
  effective priority, in `providers` order:
  `chain(P) = [p for p in providers if P in p["priorities"]]`.
  Membership is declared once, on the provider definition itself. The former
  per-model `priority_routes` name map is **removed** — see
  [Migrating from `priority_routes`](#migrating-from-priority_routes).
  A model that declares no `priorities` anywhere keeps every provider eligible
  for every priority (today's `medium` semantics: `embed`, `private`), so an
  unlabelled config stays 100% backward compatible.
- **No tier implication** — `[medium, high]` never includes `low`; a provider
  serves exactly the priorities listed. Model-level opt-in is fail-closed: if
  any provider of a model declares `priorities`, every provider of that model
  must, and together they must cover every priority (validated at load).
- **Per-priority ordering is not supported**: the chain order is always the
  model's `providers` order, so an entry cannot be positioned differently for
  different priorities. Add a separate provider entry instead.
- The routing knobs (contention-queue entry, economic-bypass recovery,
  local-vs-remote preference) are keyed to the effective priority (AC3) —
  see the README "Per-priority contention-queue tuning" section.

### Migrating from `priority_routes`

`priority_routes` (a per-model map from priority to an ordered list of
provider **names**) was removed in LP-0MVGPZWY0001JD1D. There is no
compatibility shim and no deprecation window: a config that still declares it
fails at load with a message naming the replacement key. To migrate, delete
the `priority_routes` block and label each provider entry with the priorities
its entry appeared under:

```yaml
# Before
models:
  plan:
    providers:
      - name: local-qwen
        type: local
        llama_model: Qwen
      - name: munitoai
        type: remote
        # …
    priority_routes:
      low: [local-qwen]

# After
models:
  plan:
    providers:
      - name: local-qwen
        priorities: [low, medium, high]
        type: local
        llama_model: Qwen
      - name: munitoai
        priorities: [medium, high]
        type: remote
        # …
```

Chain order after migration is the `providers` order, which is why the old
`priority_routes` lists always had to agree with it.

Because `config.yaml` is the only config, the restart signature simply hashes
the base config (still via the shared canonical helper
`proxy/proxy/config_merge.py::merged_config_sha256`, so a base-only
local-backend change forces the co-located llama-server to restart; the
signature no longer carries a mode label).

### Config model: base + mode overlays

`proxy/config.yaml` is the **authoritative base** config. The mode profiles
`proxy/config-fast.yaml` and `proxy/config-cheap.yaml` are **overlays**: a
`load_config()` call with no explicit path deep-merges the mode overlay on top
of the base. Merge semantics are a recursive dict merge — scalars, lists and
`null` in the overlay replace the base value wholesale (lists are never merged
element-wise).

Each overlay therefore declares only the values that genuinely differ from the
base, and deleting an overlay makes `mode_config_file()` fall back to
`config.yaml`:

- `config-fast.yaml` keeps the `models` provider lists whose `available_times`
  differ from the base plus 5 `server` overrides — 18 raw server-level
  differences from base (5 overridden/added + 13 inherited).
- `config-cheap.yaml` keeps 8 `server` overrides and inherits `models`
  entirely (its models are identical to the base) — the same 13 base keys
  were previously omitted.

Because `config.yaml` is authoritative, every base-only key (for example
`startup_ramp`, `sibling_fallback_*`, `summarizer_*` and the `upstream_*`
timeouts) is now inherited by fast and cheap mode instead of silently falling
back to code defaults. This is the intended effect of making the base
config authoritative.

The active mode is persisted in `proxy/.mode` (gitignored runtime state);
when absent the mode defaults to **fast** (current behavior). The mode
survives restarts: `proxy/scripts/start-proxy.sh` reads the persisted mode at
startup, selects the matching config overlay, and exports
`LLAMA_PROXY_CONFIG` so the server and API-key resolution use the same
profile.

The **restart signature hashes the *merged* config** (base + overlay), not
the raw overlay file (LP-0MUJRVYQH002IEHW). Because the mode files are
overlays that omit base-inherited local-backend keys (`local_model_ctx_size`,
`session_slot_pool_size`, `llama_server_port`), a base-only change to
`config.yaml` must still change the signature so `start-proxy.sh --restart`
restarts the co-located llama-server; an unchanged merged config preserves
the warm llama-server. Both the shell read path (`start-proxy.sh`) and the
Python write path (`lifecycle._config_file_sha256`) compute the hash through
the same canonical helper `proxy/proxy/config_merge.py::merged_config_sha256`
(sha256 of the merged dict serialised as sorted-key JSON), so the hashes are
byte-identical for the same config inputs. After upgrading from a pre-change
signature file (which holds a raw-file hash), the first `--restart` sees a
mismatch and conservatively restarts llama-server once — fail-safe, because
a wrong preserve is worse than one cold start.

Switch modes from the web UI (Admin Endpoints card) or via the admin API:

```bash
# Query the current mode
curl http://localhost:8000/admin/mode
# -> {"mode": "fast"}

# Switch to cheap mode (persists the mode, then restarts the proxy)
curl -X POST http://localhost:8000/admin/set-mode \
  -H 'Content-Type: application/json' -d '{"mode": "cheap"}'
```

Requesting the mode that is already active is a noop (no restart).
Switching to a different mode persists the new mode and triggers a **full
proxy restart** in the background — the endpoint responds before the
restart kills the process. A **bounded drain** protects in-flight local
streams (LP-0MT631JKW008WAKE): while the drain is active (default 30s,
`server.mode_switch_drain.max_seconds`), NEW chat requests are deferred
with a short `503` + `Retry-After`, and the process kill is delayed until
in-flight local streams finish (or the bound elapses). The window is short
and bounded so the "no long rejection window" property of slot-schedule
transitions is preserved (LP-0MSF9RUSQ007M346); `enabled: false` restores
the old "just restart" behavior. A second switch while a restart is pending
is a noop if the mode matches, otherwise rejected with `409` (avoids
restart loops).

#### Restart attribution

Every restart is attributable from the logs alone
(LP-0MVAPNC2900145RH): the `Mode-switch restart spawned: … --restart`
line carries `source=… actor=… mode=… reason=…` markers captured at
`set_mode()` time, and `start-proxy.sh --restart` echoes its reason into
the new process's startup log just before the `Starting LLama Proxy
Server` marker (`Proxy restart attribution: source=… actor=… reason=…`).

- **`/admin/set-mode`** accepts optional body fields `source`
  (`scheduler|worker|api|manual`; absent/unknown → `api`), `actor` and
  `reason` so the web UI, the ContextHub mode-switch worker and operator
  scripts can self-identify.
- **`start-proxy.sh --restart --reason "<text>"`** records the reason;
  precedence is `--reason` flag > `LLAMA_PROXY_RESTART_REASON` env var >
  the default of `manual (no reason provided)`.
- The **scheduler** attributes its own transitions as
  `source=scheduler actor=mode-scheduler` (`Mode scheduler: applied
  scheduled mode … source=scheduler actor=mode-scheduler`).

A reproducible grep that attributes every marker-carrying restart:

```bash
zgrep -h "Mode-switch restart spawned:.* source=" proxy.log* | wc -l
# every Mode-switch line carries a source= marker on the new logging path
```

#### Fast → cheap cooldown

Because every switch is a **full proxy restart** that kills in-flight
streams, a stale mode-switch worker could otherwise revert an active
worker's `fast` switch within seconds and repeatedly interrupt live
requests (LP-0MU6MQIPP0058198: 10 switches in 12 h, several fast→cheap
reverts only 13–20 s apart). A **30-minute cooldown on the fast→cheap
direction** bounds that flip-flop:

- A real transition to `fast` (manual or scheduled) records a
  `last-fast-switch` timestamp in `proxy/.mode.last-fast-switch`
  (gitignored runtime state). A no-op request for `fast` while already
  `fast` does **not** refresh the clock.
- A **manual** `POST /admin/set-mode {"mode":"cheap"}` inside that window
  is rejected **before** any state mutation, so the mode is unchanged and
  no restart is armed.
- `cheap → fast` is never delayed (`fast` is the escape hatch for active
  agent work), and the **scheduled** cheap transition at the schedule
  boundary bypasses the cooldown, so the operator's configured schedule
  still applies.
- The timestamp is file-persisted so it survives the restart the `fast`
  switch itself triggers; a missing file fails open (no cooldown on a
  fresh install or when `fast` has never been recorded).

The rejection is `429 Too Many Requests` with a `Retry-After` header and a
machine-readable `retry_after_seconds` field so a caller can back off
without another `GET /admin/mode` probe:

```http
HTTP/1.1 429 Too Many Requests
Retry-After: 1620
Content-Type: application/json

{
  "detail": "fast mode was switched on less than 30 minutes ago; refusing fast->cheap switch during the cooldown (retry in 27 minutes)",
  "retry_after_seconds": 1620
}
```

`retry_after_seconds` is `ceil(30 min − elapsed)`, at least `1`; the human
hint rounds that up to whole minutes (`retry in 27 minutes` above). At
exactly 30 minutes (or later) the switch succeeds as before. The cooldown
window is a fixed module constant (`MODE_SWITCH_COOLDOWN_SECONDS`), not an
operator-configurable key.

#### Session grandfathering across mode switches

Since a mode switch restarts the proxy and re-selects the config profile, a
session that was using a remote model (e.g. the
opencode/opencode-go/deepseek fallback tiers of `plan`/`author`/`code`)
would normally lose that access mid-conversation if the new mode restricted
it. The proxy therefore **grandfathers in-flight sessions**: sessions that
made at least one request before the switch keep using their model —
including its full provider chain (local-first, with the remote fallbacks) —
until the **earlier** of:

- the next scheduled mode transition (per the active `mode_schedule`), or
- the session going idle (no request for the session TTL, default 3h).

When the mode schedule is disabled, a configurable fallback grace window
(default = session TTL) bounds grandfathered access instead.

Grandfathering is keyed on the client-supplied `X-Session-Id` (the same
trust model as session tracking): only explicit sessions with prior activity
are eligible; anonymous requests and brand-new sessions are never
grandfathered. Bindings are persisted to disk (beside `proxy/.mode`) and
restored at startup, so a session reconnecting after the mode-switch restart
is recognized. This **deliberately relaxes the cheap-mode "no paid calls"
guarantee for grandfathered sessions only**, and only within the grace
deadline; normal cheap-mode traffic is unaffected. Grandfathered remote
requests are marked with a `grandfathered=true` log line and a
`grandfathered` backend signal so usage analysis can distinguish them.

Enable/disable via `server.mode_switch_grandfathering` in the config
profiles (`enabled: false` turns the feature off; `fallback_grace_seconds`
overrides the grace window when the mode schedule is disabled).

### Automatic mode schedule

By default the proxy **enforces a time-of-day schedule** (local server
time):

- **cheap** from `01:00` until `10:00`
- **fast** from `10:00` until `01:00` (i.e. 10:00 through midnight, plus
  00:00–00:59)

A background scheduler checks every 30s (and immediately at startup). A
**manual API switch** (or UI switch through `set-mode`) is respected until
the **next scheduled transition** instead of being reverted on the next
tick: e.g. switching to `fast` at 02:00 (scheduled cheap) keeps the proxy
in fast until 10:00, even across restarts/reboots. The override expiry is
persisted in `proxy/.mode.override-until` (gitignored runtime state) and is
computed from the `mode_schedule` at switch time. Once the next scheduled
transition passes, the schedule reasserts control (the timer applies the
scheduled mode through the normal `set-mode` path — persist + background
restart). With `enabled: false` or a schedule that never changes mode, a
manual switch persists until the next API call. A switch in progress
(pending restart) is left alone and retried on the next check.

The schedule is configured in the standalone `proxy/mode_schedule.yaml`
file (NOT inside the model profiles — each profile keeps a single
slot-count definition, LP-0MTZRM5HV0007S0V):

```yaml
# proxy/mode_schedule.yaml
enabled: true
entries:
  - time: "01:00"
    mode: cheap
  - time: "10:00"
    mode: fast
```

Set `enabled: false` to disable the timer; an absent file uses the
built-in schedule above. Entries follow the same "most recent time at or
before now, wrapping circularly" rule.

### Environment Variables

| Variable | Description |
|----------|-------------|
| `LLAMA_PROXY_CONFIG` | Path to a config file. When set, the file is treated as an overlay and deep-merged onto the authoritative base `proxy/config.yaml`; if it points at `config.yaml` itself the file is loaded once (no second load). When unset, the persisted operating mode selects `config-fast.yaml` / `config-cheap.yaml`, which is merged onto `config.yaml` (default fallback: `./config.yaml`). The restart signature (used by `--restart` to decide whether to preserve the warm llama-server) is derived from this **merged** config via the shared `merged_config_sha256` helper, not from the raw overlay file |
| `LLAMA_PROXY_DEV` | Set to `1` to enable dev mode (alternative to `--dev` flag) |
| `LLAMA_START_SCRIPT` | Override the start script path |
| `OPENAI_API_KEY` | API key for OpenAI |
| `ANTHROPIC_API_KEY` | API key for Anthropic |
| `PROXY_PORT` | Override proxy web server port (default: 8000 prod, 8001 dev) |
| `LLAMA_PROXY_PROVIDER_STATE_FILE` | Override the provider-availability state file (default: `proxy/provider-state.json`). Used by tests; `_provider_unavailable_until` and the explicit-duration `_usage_reset_at` quarantine (plus its `usage_reset_window` metadata) are persisted here (guessed quarantines are not) |
| `LLAMA_PROXY_PREFILL_ETA_STATE_FILE` | Override the prefill-ETA calibration snapshot file (default: `proxy/prefill-eta-state.json`). The rolling calibration windows and reference-prompt history are written here (throttled, atomically) and reloaded at startup so a proxy restart does not drop to the uncalibrated cold prior (LP-0MXRHA4W70039U80) |
| `LLAMA_PROXY_USAGE_LIMIT_GUESS_CAP_SECONDS` | Cap (seconds) applied to a guessed (period-name-only) usage-limit quarantine; default 24h. Overridden by `server.usage_limit_guess_cap_seconds` |
| `LLAMA_SERVER_PORT` | Override llama-server backend port (default: 8080 prod, 8081 dev) |
| `PORT` | Override backend port (alias for LLAMA_SERVER_PORT) |
| `LLAMA_PROXY_USE_ENV_KEYS` | Set to `1` to keep environment provider API keys even when they disagree with `~/.pi/agent/auth.json` — the opt-out of fail-closed stale-key detection, equivalent to the `--use-env-keys` flag (LP-0MVF7DRMK001NHT8) |
| `XDG_STATE_HOME` | Base dir for state (defaults to `~/.local/state`) |

### API key rotation and stale env keys

`start-proxy.sh` resolves every provider key declared as `api_key_env` in the
effective config from, in order, the environment and
`~/.pi/agent/auth.json`. The covered variables are `OPENCODE_API_KEY`,
`OPENCODE_2_API_KEY`, `OPENCODE_3_API_KEY`, `DEEPSEEK_API_KEY`,
`MUNITOAI_API_KEY` and `MUNITOAI_FREE_API_KEY`.

A key inherited from a long-lived shell — or from an agent/herdr session that
was started before a rotation — otherwise wins silently over a freshly rotated
`auth.json`. Stale-key detection is therefore **fail-closed by default**: when
an environment variable is set but disagrees with the `auth.json` entry for the
same variable, the proxy refuses to start and names the offending variable with
both fingerprints:

```text
ERROR: stale API key environment variable(s) detected — refusing to start.
       The environment disagrees with /home/<user>/.pi/agent/auth.json, so a rotated
       auth.json would be silently ignored:
  - OPENCODE_API_KEY  (environment fp=xxxxxxxx, auth.json fp=yyyyyyyy; auth.json key(s) tried: opencode-go) — stale environment key, MISMATCH

Fix one of these, then restart:
  1. Unset the stale variable(s) so the auth.json key is used:
       unset OPENCODE_API_KEY
  2. Re-export the current key from /home/<user>/.pi/agent/auth.json.
  3. Explicitly keep the environment keys (stale-key detection is
     then disabled for this restart):
       --use-env-keys   or   LLAMA_PROXY_USE_ENV_KEYS=1
```

Only an 8-character key fingerprint is ever logged — both on startup
(`[env] <VAR> from environment (matches auth.json, fp=...)`,
`[env] <VAR> resolved from ~/.pi/agent/auth.json (fp=...)`) and in the
refusal — so a stale key is diagnosable from the logs alone without exposing
the secret.

Opt out explicitly when the environment is the intended source of truth:

- `--use-env-keys` — interactive restarts.
- `LLAMA_PROXY_USE_ENV_KEYS=1` — unattended restarts (herdr/agent-spawned)
  that cannot pass CLI flags.

With the opt-out a mismatch keeps the environment key and logs a warning that
the rotated `auth.json` is **ignored for this restart**; unset the opt-out and
rotate the launching shell's environment to return to fail-closed behaviour. A
variable set in the environment while `auth.json` has no matching entry is kept
with a warning that staleness cannot be verified, so only a genuine mismatch
blocks startup and mixed setups (some keys from the environment, some from
`auth.json`) start normally.

### Slot configuration

The live profile defines its local llama-server slot count **once** via
`session_slot_pool_size` (the pool size / `--parallel N`) in
`proxy/config.yaml`:

| Profile | Slots | Notes |
|---------|-------|-------|
| `config.yaml` (default/fallback) | 4 | authoritative base — raised from 2 by LP-0MXXWGOKK004NA6U at the 655,360-token window |
| `config-fast.yaml` / `config-cheap.yaml` | — | retired overlays (LP-0MVDT94F0003VHUA); the base value applies |

> **Slot-count change (LP-0MXXWGOKK004NA6U): 2 -> 4 at the 655,360-token
> window.** The earlier N=2 verdict (LP-0MV9UNGEB009XUZ5 /
> LP-0MVCGYAI80084PCZ) is superseded: at `session_slot_pool_size: 2`,
> `local_concurrency_limit` accounted for 61.9 % of fallbacks while demand
> exceeded 2 concurrent sessions in 11.3 % of minutes (and 4 in only 0.38 %),
> so four slots leave the total window unchanged (`4 x 163,840 = 655,360`)
> and keep most concurrency overflow local. The retain/rollback verdict and
> rollback command (`session_slot_pool_size: 2` plus an attributed restart)
> are recorded on LP-0MXXWGOKK004NA6U.

There is **no time-based slot schedule** (the previous `slot_schedule`
mechanism was removed, LP-0MTZRM5HV0007S0V): the slot count changes only
when the operating mode changes, because a mode switch restarts the proxy
with the new profile. The profile also pins its total context
(`local_model_ctx_size`, **655,360** since LP-0MXGHV5TT0045D1W — the adopted
context-ladder window), so the per-slot context is always
`local_model_ctx_size // session_slot_pool_size` (163,840 at the shipped 4
slots; routing clamp 159,744).

#### Changing the slot count

Edit `session_slot_pool_size` and restart the proxy (no hot reload). The
shipped profile runs 4 slots (LP-0MXXWGOKK004NA6U). The slot count feeds
llama-server's `--parallel`
(via `LLAMA_PARALLEL`, set by the lifecycle) and the local dispatch lease
pool — keep `session_slot_pool_size` aligned with what llama-server
actually runs.

### Upstream Timeout Configuration

The proxy uses two separate timeout values for upstream remote connections:

| Config Key | Default | Description |
|-----------|---------|-------------|
| `server.upstream_idle_timeout_seconds` | `120` | Per-chunk idle timeout for SSE streaming. When the upstream stops sending data mid-stream without closing the connection, the proxy waits this long for the next chunk before detecting a stall. Raised from 30s to 120s to tolerate long reasoning pauses from remote reasoning models (e.g. opencode-go/deepseek-v4-flash on large contexts) which can pause >30s between chunks while still being alive (LP-0MS9FR9LG002AJ4C). Matches the local `stream_idle_timeout_seconds` (120s). Tier-1 retries only occur while zero content has been delivered; once content flows, a stall terminates the stream immediately with `finish_reason: error` instead of re-sending the whole request. |
| `server.upstream_retry_connect_timeout_seconds` | `30` | Timeout for establishing a retry connection after a stall. Decoupled from the idle timeout so operators can tune retry connection timeouts independently (typically shorter). |
| `server.upstream_retry_max_attempts` | `3` | Maximum number of retry attempts (initial attempt + retries) for a stalled upstream stream. Aligned with Pi's default maxRetries=3. |
| `server.upstream_retry_base_delay_seconds` | `2.0` | Base delay for exponential backoff between retries. The actual delay is `min(base_delay * 2^attempt, max_delay)`. Aligned with Pi's default maxRetryDelayMs=60000. |
| `server.upstream_retry_max_delay_seconds` | `60.0` | Maximum delay between retries (cap on exponential backoff). |
| `server.upstream_max_stream_duration_seconds` | `14400` | Hard cap on total remote stream lifetime (LP-0MSVP7ZML003XZTJ). The per-chunk idle timeout only fires on silence, so a "connected but idle" upstream (keep-alives/heartbeats flowing, empty deltas) never terminates and can hold proxy state (local_active_query, slots) for hours. On expiry the stream is terminated with a synthetic `finish_reason: error` (error.type `stream_max_duration`) and NO retry, and `llama_remote_stream_terminated_total{reason="stream_max_duration"}` increments (alert: `RemoteStreamWatchdogTerminated`). |
| `server.upstream_activity_timeout_seconds` | `1800` | Max time since the last CONTENT-bearing chunk before a remote stream is terminated (LP-0MSVP7ZML003XZTJ). Heartbeats/keep-alives/empty deltas do NOT count as content progress, so a connected-but-idle stream (e.g. a pi-agent pane holding a remote stream for 13+ hours) is cleaned up. Termination yields error.type `stream_activity_timeout`, no retry, and increments `llama_remote_stream_terminated_total{reason="stream_activity_timeout"}`. |
| `server.upstream_request_timeout_seconds` | `120` | Upstream request-level timeout (LP-0MRF77A0E0026B9T). Caps the read timeout for the initial HTTP response from the upstream provider. Prevents 15+ minute silent hangs when the upstream is slow to respond or silently returns empty content. Different from the per-chunk idle timeout (`upstream_idle_timeout_seconds`) which detects mid-stream stalls. |
| `server.upstream_empty_retry_max_attempts` | `1` | Maximum number of additional attempts when an upstream returns a semantically empty response (no content, stopReason: stop, total_tokens: 0). For **streaming** responses, a delta counts as content when it carries non-empty `content`, a non-empty `tool_calls` list, or non-empty `reasoning_content`, so tool-call-only and reasoning-only streams are never flagged empty (LP-0MS8XAPXT009W3CL). Default: 1 retry. |
| `server.upstream_empty_retry_base_delay_seconds` | `2.0` | Base delay (in seconds) before retrying on empty response. |
| `server.upstream_stall_window_seconds` | `300` | Sliding window duration (seconds) for the cross-request stall circuit breaker (Tier 3). Stalls older than this are ignored when counting toward the threshold. |
| `server.upstream_stall_threshold` | `3` | Number of stalls within the sliding window that triggers the circuit breaker to mark the provider unavailable for the cooldown duration. |
| `server.upstream_stall_cooldown_seconds` | `180` | Cooldown duration (seconds) applied when the stall circuit breaker threshold is exceeded. Separate from `provider_cooldown_seconds` (Tier 2 cooldown). |

The retry connection timeout (`upstream_retry_connect_timeout_seconds`) controls how long the proxy waits for a retry connection to be established before counting the retry as failed and either retrying again (with exponential backoff) or exhausting retries. The per-chunk idle timeout (`upstream_idle_timeout_seconds`) controls how long the proxy waits between SSE chunks before detecting a stall.

Tier-1 per-stream retries are **content-aware** (LP-0MS9FR9LG002AJ4C): a stall (idle timeout or `httpx.ReadTimeout`) only triggers a whole-request retry while **zero** content-bearing chunks have been delivered. Once any content (`content`, `tool_calls`, or `reasoning_content`) has been sent to the client, a stall terminates the stream immediately with a synthetic `finish_reason: error` — the multi-hundred-KB request is never re-sent, so failure time stays bounded and the client can retry with full context.

Streaming empty-response detection (`_delta_has_content` in `proxy/proxy_remote.py`) classifies a stream delta as meaningful output when it contains non-empty `content`, a non-empty `tool_calls` list, or non-empty `reasoning_content`. Tool-call-only streams (e.g. deepseek-v4-flash emitting `delta.tool_calls` with `content` always `null`/`""`) and reasoning-only streams therefore pass through unchanged instead of triggering the empty-response retry or the synthetic `finish_reason: error` fallback. A stream is retried as empty only when it produces none of those fields. When an empty-response retry does fire, the log records `saw_tool_calls` / `saw_reasoning` diagnostics to aid future diagnosis.

#### Error handling strategy (recovery-first + informative-error fallback)

The proxy's stream error handling follows a **recovery-first** strategy with an
**informative-error fallback** (recommendations from the Aug 3 error analysis,
LP-0MSDFKCK4007CPMY):

1. **Recover first** — on a pre-content mid-stream failure (empty response,
   connect failure, pre-content stall), the proxy attempts to **silently
   continue** by re-routing to the next healthy provider in the configured
   chain, bounded by the number of remaining providers and respecting the
   content-delivered boundary (never re-route once any `content`,
   `tool_calls`, or `reasoning_content` chunk has been forwarded). Providers
   that fail mid-stream enter the existing per-provider cooldown / stall
   circuit breaker so recovery cannot loop forever. See
   **LP-0MSDRRDWK009QT4E**.
2. **Informative error only when recovery is impossible** — when every
   provider has failed/is in cooldown, or content was already delivered
   (re-routing is unsafe), the synthetic `finish_reason: error` SSE event
   carries a structured `error` payload:
   `{type, message, provider, model, entry, suggested_action}`. This is
   backward compatible — existing clients still see `finish_reason: error`
   (unchanged) — while a future client can render the detail. See
   **LP-0MSDRRJPF0052STT**.
3. **Proxy-code bugs are self-diagnosing (LP-0MSDRRPV0001TCLX)** — a
   `NameError`/`AttributeError` raised inside the local stream loop
   (`router.py` `proxy_to_local` → `stream_generator`) is a proxy-side
   coding bug (undefined name / bad attribute access), never an upstream
   fault. The generic handler classifies these distinctly and logs a full
   traceback (`PROXY-CODE BUG in local stream loop: <Type> ...`), while
   genuine upstream stream errors (httpx exceptions) continue to log the
   classic `Stream error: ... error=<Type>` warning. Both paths still emit
   the synthetic `finish_reason: error` + `[DONE]` terminal events so
   clients see a clean stream end. (Root cause of the Aug 3 NameError ×3:
   `_invalidate_session_and_slot` was called on the guardrail-cutoff
   invalidation path but not imported; the import landed in LP-0MSETOTWY000SU0Z.)

Both changes are tracked as follow-up work items from the analysis; see
`proxy/docs/error-analysis-2026-08-03.md` for the full taxonomy, quantified
impact (recovery-first avoids the pre-content window; informative-error
covers 100% of client-visible errors), and the emission-site audit
(`proxy/docs/sse-error-emission-audit.md`).

##### Residual stream-error classes (fix-or-classify, LP-0MUI5B98B0080CIB)

Both strategies above are live, so the residual `finish_reason: error`
events are no longer "adopt the strategy" work — they break down into a
deterministic root-cause taxonomy (LP-0MUQO82LJ008F1FS, rendered by the
`proxy-usage-analysis` skill):

- **`upstream_stall_after_content`** — the upstream stalled *after* content
  was delivered, so re-route is impossible; the informative error is the
  correct terminal outcome (by design).
- **`mode_switch_restart`** — an in-flight **local** stream was killed by a
  mode-switch / llama-server restart. The bounded drain
  (`server.mode_switch_drain.max_seconds`, 30s fast/cheap, 90s base) waits
  for in-flight local streams, but a stream that outlives the bound, or one
  the proxy no longer tracks when `start-proxy.sh --restart` restarts
  llama-server, is still killed. The drain outcome is logged
  (`mode_switch_drain: waited=… remaining=… timed_out=…`) and the
  `proxy-usage-analysis` skill classifies these deterministically
  (LP-0MUQO862J001VBWU). The drain is deliberately **not** extended — doing
  so would reintroduce the long rejection window ruled out by
  LP-0MSF9RUSQ007M346.
- **`remote_chain_exhaustion`** — the remote provider chain was exhausted
  (empty response / stall retries while siblings were in cooldown); correct
  handling, not a proxy defect.

##### Client-visibility gap: pi-ai drops the enriched error payload

The informative `error` object (`type` / `message` / `suggested_action`) is
emitted in the SSE event, but `@earendil-works/pi-ai`'s `mapStopReason()`
collapses `finish_reason: "error"` to the generic string
`Provider finish_reason: error` and discards the payload before the client
sees it. Tracked upstream as
[earendil-works/pi#10752](https://github.com/earendil-works/pi/issues/10752)
(LP-0MUQO862N002559W). Until it lands, clients retry the generic string (the
ContextHub recovery extension does this — WL-0MUQO8AEE003G1Z2).

##### SSE event re-framing guarantee (LP-0MUOBUPBC002GYTL)

Upstream `aiter_bytes()` reads are arbitrary — a single read can contain a
complete event **plus the start of the next**, or end mid-event. The proxy
previously forwarded those raw bytes and then appended synthetic/retry events,
so a dangling partial could be concatenated with the next `data:` line. The
client's SSE decoder merged both into one event whose payload was not valid
JSON, surfacing as:

```
Error: Unrecognized error: Error reading response: malformed server-sent event JSON.
```

Every client-facing byte stream (the remote path in `proxy_remote.py` and the
local path in `router.py`) is now re-framed through the shared
`SSEEventReframer` helper in `proxy/utils.py`:

- **Only complete events are forwarded.** Bytes are emitted up to a blank-line
  boundary (`\n\n` or `\r\n\r\n`); a trailing partial event is buffered and
  released once its boundary arrives. Complete events are still flushed as
  soon as they are read, so streaming latency is unchanged.
- **Partials are dropped on every stream transition.** Stall retry,
  empty-response retry, provider re-route, watchdog/synthetic terminal and
  error events, and a clean stop after `finish_reason` all call
  `discard_pending()` before emitting anything new. An abandoned attempt's
  partial can never be concatenated with the next stream's first event.
- **Synthetic events are standalone.** Proxy-synthesised terminal/error events
  are emitted as their own well-formed `data: <json>\n\n` events, never merged
  with pre-existing bytes.
- **The held partial is bounded (fail closed).** A single event larger than
  `SSEEventReframer.DEFAULT_MAX_PENDING_BYTES` (8 MiB) raises
  `SSEFrameOverflowError`, clearing the buffer so the stream terminates with a
  synthetic error instead of buffering unbounded or forwarding a truncated
  tail as if it were a new event.

Well-formed upstreams are unaffected: event content, ordering, and
`data: [DONE]` semantics are byte-identical to the upstream stream.

##### `reasoning_content` round-trip repair (LP-0MSGU3JNU0092AFQ)

Remote thinking-mode providers (Console `opencode.ai/zen`, Console Go
`opencode.ai/zen/go`, `api.deepseek.com`) reject multi-turn requests with
HTTP 400 (*"The `reasoning_content` in the thinking mode must be passed back
to the API"*) when any assistant message lacks the `reasoning_content` field.
The client (opencode) drops the **empty** `reasoning_content: ""` that the
upstream emitted on tool-call-only turns. The proxy repairs the payload
before remote send:

- `proxy_remote.py::_sanitize_remote_messages` injects `reasoning_content:
  ""` (matching upstream emission) on assistant messages where the field is
  missing or `null` — additive-only, existing values never touched.
- Both fallback functions (`proxy_with_fallback`, `proxy_with_remote_fallback`)
  intercept the specific 400: when all providers are exhausted, a synthetic
  JSON error with `suggested_action` remediation is returned instead of the
  raw upstream body, so the opaque 400 never reaches the client.

##### Thinking preservation for thinking-only responses (LP-0MSEHOE7B005DE08,
LP-0MTTSBT0R004HC6B)

When a model emits **only** `reasoning_content` (thinking) with empty/null
`content` and no tool call, the proxy preserves thinking **only** in
`reasoning_content` without synthesising any placeholder into `content`:

- `_extract_assistant_content` (non-streaming) and
  `_extract_assistant_content_from_sse` (streaming) return `None` when
  reasoning_content has no tool call. Thinking text is never promoted into
  `content`.
- The full thinking text stays **untouched** in `reasoning_content` and is
  persisted unchanged in session history — no thinking text is dropped or
  replayed as content on later turns.
- Tool-call extraction from `reasoning_content` (`<function=...>...</function>`)
  is unaffected: tool-call-only responses still return the tool call.
- When real `content` is present, it is returned as-is — the `None` return
  only applies when there is no content and no tool call.

**Context saving:** replaying the full thinking text as `assistant.content`
in multi-turn session history wastes context. By returning `None`, thinking
remains exclusively in `reasoning_content`.

**Empty-response semantics preserved:** `_is_empty_response` treats a
non-empty `reasoning_content` (with no tool call) as **not empty** via its
own reasoning-content check, so thinking-only responses never trigger
cooldown/fallback retries. No placeholder synthesis is needed.

### Local Stream Timeout Configuration

The proxy uses a separate idle timeout for **local model** (llama-server) streaming, distinct from the remote upstream timeout above. This timeout governs pauses between tokens from the local inference engine, which can be significantly longer during complex reasoning chains (LP-0MS14PM7J003XPS8).

| Config Key | Default | Description |
|-----------|---------|-------------|
| `server.stream_idle_timeout_seconds` | `120` | Per-chunk idle timeout for SSE streaming from the local provider. When llama-server stops sending tokens without emitting a `[DONE]` event or closing the connection, the proxy waits this long for the next chunk before synthesising a finish event and ending the stream. Increased from 30s to 120s to accommodate long reasoning pauses in Qwen reasoning models. |
| `server.stream_heartbeat_interval_seconds` | `10` | Interval at which the proxy emits `{"type":"heartbeat"}` keepalive events to the client during local streaming. The idle timeout budget is decremented each heartbeat cycle when no data arrives. |

### Remote HTTP Client Configuration

The proxy uses a shared, pooled `httpx.AsyncClient` for all remote upstream requests, replacing per-request client creation. This enables connection reuse (TCP/TLS keepalive) and configurable connection-level timeouts.

Configuration is under `server.remote_http_client`:

| Config Key | Default | Description |
|-----------|---------|-------------|
| `server.remote_http_client.connect_timeout_seconds` | `30` | Timeout for establishing new connections to upstream providers. |
| `server.remote_http_client.read_timeout_seconds` | `300` | Read timeout for the entire response. Set generously to avoid interfering with per-request adaptive timeouts. |
| `server.remote_http_client.pool_connections` | `50` | Maximum number of connections in the pool. |
| `server.remote_http_client.pool_keepalive_connections` | `10` | Maximum number of idle keepalive connections to maintain. |
| `server.remote_http_client.keepalive_seconds` | `60` | Time in seconds before an idle keepalive connection is closed. |

The pool is initialized at server startup and closed on shutdown. Per-request adaptive timeouts (see Adaptive Timeouts) still apply via the `timeout` parameter passed to each request, independent of the pool's connection-level timeouts.

Retry behavior uses bounded exponential backoff: `delay = min(base_delay * 2^attempt, max_delay)`. After all retry attempts are exhausted, the provider-level cooldown (see Provider Fallback) applies separately, preventing immediate retry by subsequent requests.

### Development Mode

The proxy supports a development mode that allows running a dev instance side-by-side with the production proxy. Dev mode uses alternate ports, DEBUG logging, and auto-reload for rapid iteration.

#### Dev Mode Ports

| Component | Default (prod) | Default (dev) | Overridable via |
|-----------|---------------|---------------|----------------|
| Proxy web server | 8000 | 8001 | `PROXY_PORT` env var |
| llama-server backend | 8080 | 8081 | `LLAMA_SERVER_PORT` or `PORT` env var |

#### Direct uvicorn invocation

You can also run the proxy directly with uvicorn for development:

```bash
source .venv/bin/activate
export LLAMA_PROXY_DEV=1
python -m uvicorn proxy.server:app --host 0.0.0.0 --port 8001 --reload --log-level debug
```

#### Dev Mode Details

- **Opt-in only**: Dev mode must be explicitly enabled via `--dev` flag or `LLAMA_PROXY_DEV=1` environment variable
- **Separate PID file**: Dev instances use `proxy.dev.pid` to avoid conflicts with production
- **Separate log directory**: Dev logs go to `$XDG_STATE_HOME/llama-proxy-dev/logs/` (or `~/.local/state/llama-proxy-dev/logs/`)
- **Auto-reload**: Code changes trigger automatic server restarts during development
- **DEBUG logging**: All log levels are emitted for maximum visibility during development
- **No production impact**: Dev mode does not modify production config or defaults

> **Warning**: Ensure no other service is listening on port 8001 or 8081 before starting the dev instance.

Systemd-specific instructions removed. If you run systemd units outside this repository, add environment variables via `systemctl edit <unit>` or your system's preferred method.

## Usage

### Starting the Server

**Via `start-proxy.sh` (detached by default — the normal way):**

```bash
cd proxy
bash scripts/start-proxy.sh --restart    # add --keep-llama-server to preserve a warm llama-server
```

The script performs every synchronous check first (port free, provider API keys
resolved, config readable, plus the `--restart` cleanup) and then launches
uvicorn in its **own session/process group** (`setsid`, or `nohup` + `disown`
when `setsid` is unavailable) with its stdout/stderr redirected to a log file.
It prints one handoff line and exits 0:

```
Proxy launched detached: child pid 12345, output in /tmp/proxy-startup-20261102T121336Z-3865714.log | health check: curl -sf http://127.0.0.1:8000/health
```

Each run writes its **own** startup log (LP-0MVZ810NG008A3EW D3); `/tmp/proxy-startup.log`
stays as a symlink to the newest one, so `tail -30 /tmp/proxy-startup.log` keeps
working while the log of an earlier incident survives. That matters: on
2026-11-02 a pytest run overwrote the only startup log of the OOM incident with
`FAKE_UVICORN` output and destroyed the forensic record. Point the directory
elsewhere with `LLAMA_PROXY_STARTUP_LOG_DIR`, or a single file with `--log-file`.

Because the server outlives the launcher, a failed startup after the handoff
(bind error, model load failure, import error) can only be seen in the log —
**poll `/health`** instead of trusting the exit code:

```bash
curl -sf http://127.0.0.1:8000/health || tail -30 /tmp/proxy-startup.log
```

| Flag | Effect |
|------|--------|
| `--foreground` | **Interactive debugging only** — blocking `exec` of uvicorn in the current process group. Unattended callers may set `START_PROXY_FOREGROUND=1` instead. |
| `--log-file <path>` | Where the detached server's stdout/stderr go. Default (no flag): a per-invocation file in `$LLAMA_PROXY_STARTUP_LOG_DIR` (default `/tmp`) plus a `proxy-startup.log` symlink to it. |
| `--restart` | Kill any running proxy, llama-server and TTS processes first. |
| `--keep-llama-server` | With `--restart`, preserve a warm llama-server (KV / prompt cache). |
| `START_PROXY_PORT_KILL_DISABLED=1` | With `--restart`, skip the **port fallback** (`fuser -k 8080/8081`) only. Set it for any sandboxed/CI run of the script: that phase selects its victims by *port*, so it signals whatever holds 8080/8081 — including a live backend the caller does not supervise. Phases 1–2 (command-line selected) are unaffected. LP-0MW3PLEH8008O4I7: leaving it unset in `tests/test_start_proxy_self_kill.py` meant every suite run SIGKILLed the live TTS server and llama-server router ([evidence](../docs/death-attribution-class-a-LP-0MW3PLEH8008O4I7.md)). |

> **NEVER start the proxy in the foreground under an agent tool call.**
> A tool-call timeout SIGKILLs the entire process group, so a foreground uvicorn
dies mid-startup with no `Shutting down` line and leaves the proxy offline
(LP-0MVGT0E6W000Q8CY). Run the detached command above, never `--foreground`,
and never pipe the launcher into `| tail` (holding the caller's stdout open is
the same failure by another route). `--foreground` exists only for an
interactive terminal session.

**Direct uvicorn:**
```bash
source .venv/bin/activate
# Production
python -m uvicorn proxy.server:app --host 0.0.0.0 --port 8000

# Development (with auto-reload and DEBUG logging)
LLAMA_PROXY_DEV=1 python -m uvicorn proxy.server:app --host 0.0.0.0 --port 8001 --reload --log-level debug
```

### Diagnosing a proxy killed by a tool-call timeout

The proxy can be killed by the harness that launched it, not by a crash. The
signature is unambiguous — check all four:

1. The proxy log ends abruptly with **no `Shutting down` line** (SIGKILL, not a
   clean shutdown).
2. The triggering tool result read `Command timed out after <N> seconds`.
3. The launcher was run in the foreground (a bare `start-proxy.sh` invocation
   before the default was detach, or an explicit `--foreground`).
4. Sibling services are still alive — `curl -sf http://127.0.0.1:8080/health`
   (llama-server) and the TTS server on 8081 answer while the proxy on 8000
   does not.

Recovery is a plain restart; do not re-investigate the launch path:

```bash
cd proxy && bash scripts/start-proxy.sh --restart
```

llama-server is preserved by default when its recorded signature matches the
effective config, so the restart keeps the warm KV / prompt cache and is fast.
Then poll `/health` as described above.

### Verbose per-chunk SSE logging (`--verbose`)

By default the proxy logs per-chunk SSE data (`STREAM CHUNK | data: ...` lines) at
DEBUG level, so they are **not** written to `proxy.log` at the default INFO level.
This cuts log volume by >99% over a 24h window (previously ~920MB/6h) and reduces
proxy CPU spent on log I/O (LP-0MS9GAN2P002NR4M).

Enable verbose chunk logging for debugging stream issues with any of:

```bash
# start-proxy.sh flag (recommended; run from the repository root)
# The script detaches by default, so this returns a handoff line immediately —
# the STREAM CHUNK lines land in the detached log, not in this terminal.
proxy/scripts/start-proxy.sh --verbose --restart --log-file /tmp/proxy-verbose.log
# then: curl -sf http://127.0.0.1:8000/health ; tail -f /tmp/proxy-verbose.log

# Environment variable (works with any launcher, including direct uvicorn)
LLAMA_PROXY_VERBOSE=1 proxy/scripts/start-proxy.sh --restart

# Config key in config.yaml
#   logging:
#     verbose_chunks: true
```

Lifecycle lines (`Stream started:`, `Stream finished:`, truncation warnings) remain
at INFO level in all modes, and chunk content is always suppressed from the console.

Note on start-proxy.sh hardening

The bundled `proxy/scripts/start-proxy.sh` script now prefers the virtualenv Python interpreter (`.venv/bin/python3`) when available, falls back to the system `python3`, and will set `PYTHONPATH` to the repository root if it is not already set to avoid import errors when running from the repository checkout.

The script also **detaches the server by default** (LP-0MVGT0E6W000Q8CY): after the checks below it launches uvicorn in its own session with stdout/stderr redirected to a per-invocation log (`/tmp/proxy-startup-<UTC>-<pid>.log`, with `/tmp/proxy-startup.log` as a symlink to the newest — override with `--log-file`), prints one handoff line and exits 0. Startup failures after the handoff are visible only in that log, so poll `/health`. Use `--foreground` (`START_PROXY_FOREGROUND=1` when flags cannot be passed) only for interactive debugging — never under an agent tool call, whose timeout would SIGKILL the server's process group.

### `prometheus_client` import resolution and the repo-root stub (LP-0MXAB72LA0041NM3)

The script is **launch-directory independent**: it resolves its own location,
`cd`s to the proxy root and resolves `.venv` absolutely, so it may be run from
the repository root, a worktree root or the proxy directory. This matters
because `python -m uvicorn` prepends the *working directory* to `sys.path`. If
the proxy is launched from the repository root, the tracked **test-only stub**
`<checkout>/prometheus_client.py` shadows the installed `prometheus_client`
package. The stub satisfies the attribute probes in `proxy/metrics.py` but
`generate_latest()` returns a fixed four-line payload, so `/metrics` keeps
answering HTTP 200 while `llama_slots_busy`, the slot-sample heartbeat and every
genuine proxy series disappear — the GPU-workload recording rule records no
series (GPU usage reads `unknown`) and every proxy alert silently goes dark.

To make this impossible to ship silently, `start-proxy.sh` runs a preflight
(the `proxy.prometheus_guard` helper, run as a script so it never imports the
heavy `proxy` package) after normalising the working directory. It
**fails closed** with a clear, non-zero-exit error if the resolved
`prometheus_client` is a shadowing module — a local stub or any module that is
not the installed distribution — and it prints the resolved path on success so a
deploy can record which file is actually serving `/metrics`. Honest absence (the
client is not installed) is *not* treated as fake data: `/metrics` then reports
metrics disabled, and the Prometheus alert below fires because the slot series
are absent while the target is up. The server lifespan performs the same check,
so a direct `python -m uvicorn proxy.server:app` launched from the checkout root
also refuses to start rather than serving fake metrics. Verify any launch
location with:

```bash
proxy/scripts/start-proxy.sh --check-prometheus-client
# prometheus_client OK: .../site-packages/prometheus_client/__init__.py
```

A Prometheus alert (`monitoring/metrics_health_alerts.yaml`) also fires when
`llama_slots_busy` or `llama_slots_sample_timestamp_seconds` is absent while
`up{job="llama-proxy"} == 1` for 15 minutes, so a silent fake-200 scrape cannot
recur unnoticed.

### OOM protection and crash recovery (LP-0MVZ810NG008A3EW)

On 2026-11-02T12:03:08Z a **global** OOM killed the proxy and its llama-server
backend together (~96.7 GiB of GPU-backed amdgpu GTT memory on a 124 GiB host,
`gpu_reclaim` 0, `vm.overcommit_memory` 0), and nothing restarted the proxy for
~10.5 minutes. Three mechanisms now cover that:

- **OOM ranking.** The proxy applies `server.oom_score_adj` (default `-900`) to
  itself and `server.llama_server_oom_score_adj` (default `+800`) to the spawned
  or adopted llama-server, so the kernel's `oom_badness` ranking sacrifices the
  model backend before the front door. The score is written to the whole
  process **tree** — the start-script wrapper at spawn time (so later forks
  inherit it) plus every `llama-server` process already running, including the
  router and the per-model children it forks — and re-asserted every ~30 s by
  the backend watchdog (LP-0MW3K7XJ30027RV6: writing only to the wrapper left
  the live router and its child at `0`). Raising a score is always permitted;
  lowering one below 0 needs `CAP_SYS_RESOURCE` (the systemd **system** unit sets
  `OOMScoreAdjust=-900`), and a refused lowering is logged with the remedy at
  startup. Verify with
  `for p in $(pgrep -x llama-server); do cat /proc/$p/oom_score_adj; done` or
  `python3 scripts/verify_oom_protection.py` (`--apply` to reapply), and the
  proxy's own score with
  `cat /proc/$(pgrep -f 'uvicorn proxy\.server' | head -1)/oom_score_adj`.
- **Supervision.** `scripts/systemd/llama-proxy.service` and
  `scripts/systemd/llama-podman-wrapper.service` use `Restart=always` with
  `RestartSec=2`. A hand-launched proxy is not supervised by design (the
  launcher detaches and exits).
- **Pre-OOM visibility.** Every startup logs the measured gap since the previous
  process's last log write (`Recovery: previous proxy log write … Ns before this
  start`), the current `MemAvailable`/GTT pressure verdict, and the applied
  `oom_score_adj`; `/metrics` publishes `llama_host_mem_available_ratio`,
  `llama_host_gtt_used_ratio_of_ram`, `llama_host_memory_sample_timestamp_seconds`
  and `llama_oom_score_adj`. Alerts live in
  [`monitoring/host_memory_alerts.yaml`](../monitoring/host_memory_alerts.yaml).

Operator procedure: [docs/dev/oom-recovery-runbook.md](../docs/dev/oom-recovery-runbook.md).

Before launching the server the script also checks whether the selected port (default `8000`, or overridden with `--port`) is already in use on the local host. If the port is occupied the script exits with a helpful message indicating the port and suggesting running with a different `--port` value.

This makes manual invocations of the proxy more robust across developer environments and reduces confusing import or bind errors when starting the server directly.
```

**Production:** Run the proxy under a service manager so an involuntary
SIGKILL/OOM is recovered automatically. The shipped units use
`Restart=always` + `RestartSec=2` (see
[`scripts/systemd/README.md`](../scripts/systemd/README.md)):

```bash
systemctl --user enable --now llama-podman-wrapper.service llama-proxy.service
systemctl --user status llama-proxy.service
```

A manually started process (`start-proxy.sh`) is **not** supervised: the
launcher detaches and exits, so nothing restarts the proxy after a kill.

### Web UI

The proxy includes a built-in web interface for monitoring and testing. Access it at:

```
http://localhost:8000/
```

#### Features

**Status Bar**
- Real-time display of current model, server health, and llama-server status
- Automatic refresh on page load

**Slot Status**
- Real-time per-slot status cards for the local llama-server (idle/processing/waiting indicators, decoded-token progress)
- Updates live via SSE broadcasts from `/events` (per-slot data queried from the llama-server `/slots` endpoint, targeting the discovered model-child port rather than the router — see _Child-port discovery_ below)
- The per-slot `session_id` (and the top-level `local_owner_session_id`) is always a plain session-id **string**. Per-endpoint dispatch leases are keyed internally by an `(endpoint, session_id)` tuple; the proxy normalises it via `_dispatch_key_session_id()` before it reaches the wire (WL-0MUKY4MAX0008I0L). Older proxies may still send the legacy two-element array (`["<endpoint>", "<session-id>"]`); the UI (`normaliseSessionId()` in `templates/index.html`) tolerates both shapes and never calls `.substring()` on a non-string.
- Covered by Playwright E2E tests in `tests/slot-status.spec.js`

**Quick Links**
- Direct links to API documentation, health endpoint, and model list
- "Load Model" buttons to quickly switch between local models

**Configured Models Table**
- Lists all models from config.yaml with their type (local/remote) and aliases
- "Load Model" buttons for local models to trigger model switching

**Quick Test Section**
- Interactive chat interface for testing the currently loaded model
- Supports streaming responses (Server-Sent Events)
- Enter a prompt and see real-time model output

**API Passthrough Endpoints**
- Test buttons for each OpenAI-compatible endpoint:
  - Chat Completions (`POST /v1/chat/completions`)
  - Text Completions (`POST /v1/completions`)
  - List Models (`GET /v1/models`)
  - Embeddings (`POST /v1/embeddings`)
- Model dropdown selector to choose which model to test
- Shows example request JSON and actual response
- Useful for verifying API compatibility and debugging

### API Endpoints

#### Health Check
```bash
curl http://localhost:8000/health
```

Response:
```json
{
  "status": "healthy",
  "ready": true,
  "current_model": "qwen",
  "llama_server_running": true,
  "backend_signals": {
    "connect_failures": 0,
    "read_failures": 0,
    "timeout_failures": 0,
    "other_failures": 0,
    "concurrency_rejects": 0
  }
}
```

#### LLama Local Status

Internal endpoint that returns a small JSON object describing the current status
of the local llama.cpp (llama-server) process.

```bash
curl http://localhost:8000/llama/local/status
```

Response:
```json
{
  "active_query": false,
  "local_active_query": false,
  "model_switch_in_progress": false,
  "current_model": "qwen",
  "llama_server_running": true,
  "available_slots": 2,
  "total_slots": 4
}
```

**Fields:**

| Field                     | Type          | Description                                                                 |
|---------------------------|---------------|-----------------------------------------------------------------------------|
| `active_query`            | `bool`        | `true` while a request is being processed (at least one in-flight request). |
| `local_active_query`      | `bool`        | `true` only while LOCAL model work is in flight, derived from live dispatch records (a retained post-stream lease or a leaked counter does not count); remote provider streams are excluded (LP-0MSL2ZLLS009RVKR, LP-0MVKSXR4P001V0CM). Reflects the in-flight dispatch from **admission through first byte** (the whole prefill), and a teardown applies only to the dispatch that owns it (LP-0MVYZEYZY003IQAH). |
| `local_in_flight_requests`| `int|null`    | Number of active local dispatch records (`null` in legacy mode without the registry). Sampled after the `/slots` query in the same poll, so a dispatch admitted during a multi-second poll is attributed (LP-0MVZ3V8UR003KCSZ). |
| `model_switch_in_progress`| `bool`        | `true` during a background model load or model switch.                     |
| `current_model`           | `string|null` | Name of the currently loaded model, or `null` when no model is loaded.     |
| `llama_server_running`    | `bool`        | `true` when the llama-server process is running and responsive.            |
| `available_slots`         | `int`         | Number of model-serving slots that are currently idle (not processing), derived from the served `slots[]` when a detail list is available. When the served slot data is stale — the per-slot detail **or** the counts pair came from the last-known cache — no availability is asserted: the value is withheld as `0` with `availability_unknown: true`. In particular a cache-served counts pair is never published as a positive `available_slots`, even when the detail snapshot is fresh, so the payload cannot pair a fossil `available_slots>0` with a fresh-detail `saturated` / `abandoned_busy` hint (LP-0MVRMI5HK00558TB, LP-0MW1VDZIX0011D8M, LP-0MVXSX0TZ00798KA). |
| `total_slots`             | `int`         | Total number of model-serving slots configured on the llama-server. Geometry is authoritative from the cheap `/props` read (sub-millisecond under load) whenever `/slots` cannot answer or answered from the last-known counts pair; a `/slots` answer is used as-is when it arrives (LP-0MW3ED6K5000RT5R). |
| `capacity_hint`           | `string`      | `idle` \| `prefill_bound` \| `saturated` \| `abandoned_busy`, from the per-slot decision table; reconciled with live dispatch/activity state when slot detail is stale (LP-0MVGDUVGE0024YAI, LP-0MVKSXR4P001V0CM). `abandoned_busy` means the pool is occupied only by work the proxy has abandoned — busy, not ours (LP-0MVRMI5HK00558TB); **treat any unrecognised value as busy**. |
| `slots_stale`             | `bool`        | **Age-derived**: `true` iff the served snapshot is undatable or its age exceeds `slots_max_snapshot_age_seconds` (`local_slots_max_snapshot_age_seconds`). It is **not** a cache flag — a fresh snapshot inside the ceiling reports `false` with `slots_stale_reason: null` even when served from the shared cache; the cache paths are disclosed by `slot_counts_stale` / `slots_detail_stale` (v8, LP-0MVVXGM54009TOXD). |
| `slots_detail_stale`      | `bool`        | The served per-slot detail (and therefore the `capacity_hint` input) came from the last-known cache — the **expected** state during a long prefill, where `/slots` blocks for seconds (LP-0MW3ED6K5000RT5R). |
| `slot_counts_stale`       | `bool`        | The `available_slots` / `total_slots` pair is cached. When true, the cached `available_slots` is withheld as `0` (with `availability_unknown: true`) rather than published beside a fresh-detail hint; `capacity_hint` and `slots[]` still come from the fresh detail, while `total_slots` geometry may still be truthful from `/props` (LP-0MVXSX0TZ00798KA, LP-0MW3ED6K5000RT5R). |
| `local_lease_hosts`      | `object`      | **Additive per-host lease map** (v10, LP-0MX3VNP2G0011N3Z): keyed by resolved client IP (the explicit `unknown` bucket is a normal key), covering the union of the local-dispatch and audit lease registries — a host known to only one of them appears with zeros for the other. Each entry carries `live_local_leases` (**live gauge**, never cumulative — the local dispatch leases that host holds *right now*, keyed per host on the dispatch record, not the credit), `leases_opened` / `leases_closed` (process-lifetime cumulatives that only ever increase) and `slot_seconds` — cumulative local slot-seconds attributed to the host, i.e. the **lease wall-clock duration** (acquire → release / reap / teardown), not measured GPU time and not a prefill/decode split — beside `live_audit_leases` (that host's live audit-tier leases). The cumulatives are **process-lifetime** and reset on proxy restart: the field is a live counter snapshot, never a durable time series (log-derived figures remain the durable record). The per-host identity holds at every instant: `leases_opened == live_local_leases + leases_closed`, so `live_local_leases == 0` means no dispatch is in flight for that host right now — not that the host has never served work. The cumulatives reconcile with the log: one `lease_acquired` line per `observe_start` and one `lease_released reason=<path>` line per `observe_release`, so per-host opened/closed can be recounted from the log and compared with this payload. Cardinality is bounded by `server.local_lease_hosts_max` (default 256) — a new host beyond the cap, or one whose identity does not resolve, rolls into `unknown`. Identity is header-first (`X-Forwarded-For` / `X-Real-IP` when a reverse proxy sets them, else the direct peer address), so attribution is trustworthy only behind a reverse proxy that sets them; this is the pre-existing `_resolve_client_ip` property, not a new trust boundary. Read in-process, non-awaiting and fail-open: an internal error publishes an empty map, never a 5xx. |
| `local_abandoned_slots`   | `int`         | Slots annotated `abandoned` — dispatches the proxy gave up on that llama-server has not released yet (LP-0MVRMI5HK00558TB). The count is **endpoint-wide aware**: an abandonment recorded without a resolvable slot identity (or whose recorded id no longer matches the draining slot) is stored as one endpoint-wide registry entry and still counts once here, so no abandonment the proxy gave up on is invisible (LP-0MVUVHB1V006HA5I, LP-0MVUVHAQP001IRKK). |
| `slots[].abandoned`      | `bool`        | `true` when the proxy gave up on the dispatch occupying this slot and llama-server has not released it yet; always paired with `abandonment_reason` (`prefill_deadline`, `session_evicted`, `no_progress_watchdog`, `client_disconnect`, `orphan_cleanup`, `measured_cache_deficit`), `abandoned_session_id` and `abandoned_at_seconds_ago` so a ghost is never a bare boolean (LP-0MVRMI5HK00558TB). |
| `slots[].abandoned_scope` | `string \| null` | Which registry entry produced a slot's `abandoned` annotation: `"slot"` (the slot's own recorded identity matched), `"endpoint"` (an endpoint-wide entry applied to a processing slot that no lease **and** no live dispatch record owns — i.e. a draining ghost), or `null` when the slot is not abandoned. Additive within `status_schema_version` 4 (LP-0MVUVHB1V006HA5I). |
| `slots_snapshot_source` | `string` | Which read path produced the served `/slots` snapshot: `upstream` \| `snapshot` \| `ttl_cache` \| `failure_backoff` \| `none` (LP-0MW3ED73W007JYGI). |
| `slots_snapshot_age_seconds` | `float \| null` | Age of that snapshot, from the fetch that produced it; `null` when no snapshot could be dated (LP-0MVVXGM54009TOXD, LP-0MWECWYWK000U3E1). |
| `slots_field_sources` | `object` | **Authoritative path per occupancy field + its age** (v9, LP-0MW3ED6K5000RT5R): `{"total_slots": {"source", "age_seconds"}, "available_slots": {…}, "slots": {…}}`. `source` is one of `upstream` \| `ttl_cache` \| `failure_backoff` \| `snapshot` \| `props` \| `counts_cache` \| `config` \| `slots` \| `none`. `total_slots` is the fresh `/props` geometry whenever `/slots` cannot answer (or answered from a fossil pair), so a prefill-blocked read never publishes the configured pool size or a stale count as geometry. Additive: `slots_snapshot_source` / `slots_snapshot_age_seconds` keep describing the `/slots` snapshot itself. |
| `slots_metrics_available` | `bool \| null` | Whether the engine advertises `/metrics` (`/props` `endpoint_metrics`). The LP-0MW3ED5IC000L82Z measurement rejected the `/metrics` occupancy path (HTTP 501 on the deployed engine, aggregate-only), so the proxy never queries it; `null` means the capability could not be read — never a fabricated `false` (v9, LP-0MW3ED6K5000RT5R). |
| `prefill_eta_stale` / `queue_eta_stale` | `bool` | `true` when `prefill_eta_seconds` / `queue_eta_seconds` is the **last measured** value republished on a stale-detail poll, rather than a live estimate (v9, LP-0MW3ED6K5000RT5R). |
| `prefill_eta_age_seconds` / `queue_eta_age_seconds` | `float \| null` | Age of that last measurement in seconds; `null` on a fresh poll. A stale poll never silently nulls a routing ETA: with no measurement ever recorded the value stays `null` (never a fabricated `0`). |
| `prefill_budget_seconds` | `float \| null` | The **queue-wait budget** a default-priority caller is paced against (`contention_queue_max_wait_seconds`); `null` when no budget is resolvable — never a fabricated `0`. It is *not* the admission refusal bound; see `prefill_admission_budget_seconds` (v11, LP-0MXAH59SM005A8LL). |
| `prefill_queue_wait_budget_seconds` | `float \| null` | The same queue-wait budget under a name that says what it is — always equal to `prefill_budget_seconds`, which keeps its name and meaning (v11, LP-0MXAH59SM005A8LL). |
| `prefill_admission_budget_seconds` | `float \| null` | The **admission bound**: the projected wait at or above which `prefill_eta.evaluate_admission` itself refuses (`local_prefill_deadline_seconds`), read from the same helper the guard compares against. It is priority-independent, so it is the bound that governs a caller whose queue-wait comparison is inapplicable; for a queuing caller the tighter of the two numbers is the effective bound. `null` when the bound is disabled/unresolvable — never a fabricated `0` (v11, LP-0MXAH59SM005A8LL). |
| `budget_priority` | `string \| null` | The priority the published queue-wait budget applies to (`default`); a `high` priority session never queues, so its queue budget is `0` and `prefill_admission_budget_seconds` is what bounds it. `null` when no queue-wait budget is published (v11, LP-0MXAH59SM005A8LL). |
| `status_schema_version`   | `int`         | Payload schema version (currently `11`; every bump has been additive — `4` carried the abandonment fields in this table, `5` added the `local_route_*` fields, `6`/`7` came with the `available_slots` derivation-from-`slots[]` change that also added `availability_unknown`, `8` redefined `slots_stale` as age-derived against `slots_max_snapshot_age_seconds`, `9` added `slots_field_sources`, `slots_metrics_available` and the ETA freshness markers and made `/props` the geometry authority when `/slots` cannot answer, `10` added the per-host `local_lease_hosts` map, and `11` added `prefill_admission_budget_seconds` beside the queue-wait budget, its `prefill_queue_wait_budget_seconds` alias and the `budget_priority` label, so no field is removed or reinterpreted). |

`slots_max_snapshot_age_seconds` bounds the status surface's presentation only: local admission's residency measurement has its own, much stricter 5.0 s ceiling (`RESIDENCY_SNAPSHOT_MAX_AGE_SECONDS` in `proxy/residency.py`) — both ceilings, why they differ and the refresh-path failure modes are documented in [docs/local-slots-observability.md](../docs/local-slots-observability.md).

**Performance:**

The endpoint is designed to remain responsive even under load. The underlying
`query_llama_status()` call is wrapped with a configurable timeout
(default: 1 second, overridable via the `STATUS_QUERY_TIMEOUT` environment
variable). If the query times out, safe defaults (mostly `false`/`null`) are
returned and `llama_server_running` is set to `false`.

The poll budget is chosen from the LP-0MW3ED5IC000L82Z measurement
(`docs/dev/slots-busy-engine-measurement.md`). `/slots` answers in ~31–124 ms
under decode but blocks for the whole duration of a long prefill (10 of 11
reads > 1 s), so the detail read stays bounded at `STATUS_QUERY_TIMEOUT`
(default **1.0 s**) — raising it to cover a prefill would serialise every 1 s
status poller behind that prefill. A bounded read that expires serves the
last-known snapshot with explicit staleness instead of blocking. The counts
pair and the per-slot detail come from **one** shared, TTL-cached and
single-flight-coalesced fetch per poll, and the `/props` geometry read is
bounded at **0.25 s** (measured p95 0.6 ms), TTL-cached for 5 s and coalesced
the same way, so the documented worst case is **1.25 s** per poll. Liveness
(`/health`) and cheap model state (`/v1/models`) stay cheap reads; `/metrics`
is **not** adopted (the measurement rejected it), and is never queried.

Local dispatches the proxy abandons (prefill deadline, session eviction,
no-progress watchdog, client disconnect, orphan sweep, measured cache deficit)
are cancelled upstream where a handle exists and otherwise reported per slot as
`abandoned` with its reason, session and `abandoned_scope`, so a ghost
llama-server is still finishing never reads as live work. Every abandonment
records an identity that can match the slot it gave up on, or an **endpoint-wide**
entry that matches a draining slot on that endpoint only while no lease and no
live dispatch record owns it — so a release with no resolvable slot id is still
annotatable, and live work is still reported `saturated`. The entry is cleared
when a fresh `/slots` snapshot reports the slot free and is TTL-bounded (900 s)
regardless. `scripts/capacity_signal_verification.py` counts a
`measured_cache_deficit` release as an abandonment event; that widens the
attribution baseline (the historical 247-poll / 12-poll counts used the
narrower reason set), which every report states explicitly. Details in
[docs/per-slot-status-verification.md](docs/per-slot-status-verification.md#abandoned-work-lp-0mvr5hk00558tb-ac1)
and
[docs/routing.md](docs/routing.md#abandoned-local-dispatches-lp-0mvr5hk00558tb-ac1).
The post-deadline prefill-thrash cooldown is scoped to the **(session, prompt
fingerprint)** that actually failed and is released as soon as a fresh snapshot
proves the GPU free, so it never vetoes an unrelated prompt on an idle GPU while
still refusing the re-dispatch it was armed for
(LP-0MVRMI5HK00558TB; details in
[docs/routing.md](docs/routing.md#post-deadline-prefill-thrash-cooldown-lp-0mvkukfhh005udwl-rescoped-by-lp-0mvt2ksxy002o75c)).

#### Cross-host Audit Admission Budget

(LP-0MW95FYMH006XYNK, parent epic LP-0MW0KZUJP0019SLS.) Audit sessions run
against the one local `llama-server` GPU that **every host and project
shares**, so the proxy owns the audit cap and the live lease registry (at most
`audit_admission.max_audits` — default 1 — live leases across all client
hosts). The herdr dispatcher consumes this lease-derived availability signal
instead of a per-host `budget.json` assertion:

```bash
# Availability read (the dispatcher's capacity signal)
curl http://localhost:8000/llama/local/audit/availability
# -> {"cap": 1, "live": 0, "available": 1, "leases": []}

# Acquire / renew / release an audit-tier lease
curl -X POST http://localhost:8000/llama/local/audit/lease \
  -H 'Content-Type: application/json' \
  -d '{"session_id": "audit-LP-0MW0KZUJP0019SLS-ctx-deadbeef"}'
# -> {"admit": true, "lease_id": "...", "cap": 1, "live": 1,
#     "available": 0, "ttl_s": 3600, "expires_at": "...",
#     "client_ip": "10.0.0.12", "client_ip_source": "x-forwarded-for"}
curl -X POST http://localhost:8000/llama/local/audit/lease/renew \
  -d '{"session_id": "audit-LP-0MW0KZUJP0019SLS-ctx-deadbeef"}'
curl -X DELETE http://localhost:8000/llama/local/audit/lease/audit-LP-0MW0KZUJP0019SLS-ctx-deadbeef
```

**Client identity in the responses.** `acquire`, `renew` and `release` echo
the caller's `client_ip` / `client_ip_source` additively beside the existing
fields (LP-0MX3VN1UW002TK7V) — resolved by the same `_resolve_client_ip` seam
the log lines use (`X-Forwarded-For` / `X-Real-IP` when a reverse proxy sets
them, else the direct peer address). An unresolved identity is reported as
`"unknown"`, never omitted or fabricated; `release` echoes the released
lease's identity, falling back to the caller's. Existing keys, status codes
and headers are unchanged, so an older client that ignores the new fields
behaves exactly as before. The availability read's `leases[]` entries likewise
carry `client_ip` and `client_ip_source`; `/llama/local/status` publishes each
host's live audit leases as `local_lease_hosts[<host>].live_audit_leases` and
the same counts as `audit_leases_by_host` (see
[docs/routing.md](docs/routing.md#cross-host-audit-admission-budget-lp-0mw95fymh006xynk)).

A second **different** audit session is refused (`reason:
audit-budget-saturated` + bounded `retry_after_s`) and waits; the same
holder's re-acquire/renew is idempotent. Expired leases are reclaimed
(`audit_lease_reclaimed reason=expired`) and expiry compares on the proxy's
clock only. The per-host ContextHub `~/.herdr/downtime/budget.json`
(`maxAudit`) is no longer authoritative — a conflicting value logs a startup
WARNING. Full contract: [docs/routing.md](docs/routing.md#cross-host-audit-admission-budget-lp-0mw95fymh006xynk).

This endpoint requires no authentication (internal) and is rate-unlimited.

**Per-dispatch live-work attribution (LP-0MVYZEYZY003IQAH).** `local_in_flight_requests`,
`local_owner_session_id` and `local_active_query` describe the in-flight dispatch
from admission through first byte, not just generation. A `lease_renewed`
retained lease (`active: false`, future `expires_at`) reserves the slot for the
owning session but is **not** live work. A dispatch record is keyed
`(endpoint, session_id)`, so back-to-back turns of one session share a key; each
acquisition stamps a per-dispatch token and a teardown/release carrying a
different token is a no-op, so a late turn-N teardown cannot clear turn-N+1's
attribution (the 2026-11-01/02 residual class). The cache-served
`available_slots` paired with a fresh `saturated` hint is a **separate** family
tracked by LP-0MVXSX0TZ00798KA. The residual artifact
`saturated_without_live_work_attribution.csv` carries the live-work evidence
columns (`local_in_flight_requests`, `local_active_query`,
`local_owner_session_id`, `slots_stale`, `slot_counts_stale`) after its original
seven, so a residual poll is re-checkable from the artifact alone
(LP-0MVZ3V96D007A825).

### Child-port discovery (why `/slots` bypasses the router)

The llama-server **router** (port `server.llama_server_port`, usually 8080)
proxies `GET /slots` to the owning model child (Qwen etc. on dynamic ports).
When the child is mid-giant-prefill it cancels the proxied connection and the
router answers **HTTP 500** — a proxy-polling artifact, not a model failure
(F3 triage / `docs/dev/slots-500-triage.md`). Every proxy-initiated `/slots`
query (status handler, SSE payload, slot-availability check, progress probes),
resolved centrally by `_resolve_local_slots_target()`
(`proxy/proxy/router_helpers.py`), therefore targets the **model child port
directly** whenever one is known.

Discovery sources, in order (rotation- and restart-proof,
LP-0MVP7525P008RXMF):

1. **Live signal (tail of `llama-server.log`)** — the router's per-request
   line `proxying request to model <model> on port <port>` (baseline: 38,761
   lines and zero spawn lines in the 2026-10-26 log).
   **Router log-format gap (LP-0MXVV1PG80022HYO):** the current llama.cpp
   router build emits **no `proxying request` lines at all** (2026-12-20 live
   log: zero such lines), so the startup spawn line below is the surviving
   live signal — which is what makes the gz-aware rotated-log scan (source 3)
   load-bearing rather than a nicety: once the spawn line rotates out of the
   live log it is only reachable through the compressed archive.
2. **Startup spawn line** — `spawning server instance with name=<model> on
   port <port>` (head of a fresh log; covers the very first polls after a
   restart before any request is proxied).
3. **Rotated logs, gz-aware** — rotated candidates (`llama-server*.log*`)
   are scanned newest-first when the current log is sparse (NUL-padded after
   logrotate) or carries no matching signal, **including gzip-compressed
   archives** (`llama-server.log-*.gz`), read through a bounded gzip-aware
   head/tail window (`_read_gz_log_window()`: head reads stop at the window
   size; tail reads keep a rolling buffer capped at 64 MiB of decompressed
   bytes — never a full decompression on the status path;
   LP-0MXVV1N0G0076VBL). Because `compress` in the logrotate drop-in gzips
   rotated files, this is the path that keeps the spawn line discoverable
   after rotation (see the `compress`/`delaycompress` + `copytruncate`
   comments in `scripts/llama-proxy-logrotate`).

**Copytruncate empty window (LP-0MXVV1N0G0076VBL).** `copytruncate` copies
the log and then truncates it to 0 bytes, leaving a window in which the
current log holds no signal. During that window (current log size 0) only
finalised, immutable `.gz` archives from the log's own directory are trusted,
newest first — uncompressed rotated files hold pre-truncation content whose
spawn lines may belong to dead process generations and must never win
unvalidated. When no validated signal is found in the window, discovery
returns `None` and the caller falls back to the router port (the observable
fallback below) rather than pinning a dead port.

Caching: positives per `(pid, model)` re-verified every `CHILD_PORT_CACHE_TTL`
(default 300 s); negatives TTL-bounded (`CHILD_PORT_MISS_TTL`, default 30 s)
so a signal that appears later is picked up instead of being pinned to `None`
for the life of the pid.

**Validation and invalidation (LP-0MXVV1NUF008AZY3).** Before any candidate
port (live or rotated/gzip log signal) is written to the positive cache it is
passed through the bounded `_validate_child_port()` TCP probe (default 50 ms,
`CHILD_PORT_VALIDATE_TIMEOUT`), so a dead rotated-log port is rejected and
never cached while status polls cannot stall behind it. The accepted result is
what the positive cache stores, so the hot `/slots` path pays no per-request
probe. A `/slots` poll that fails with `connection_error` against the resolved
child port clears the matching `_child_port_cache` / `_child_port_cache_at`
entry (`_invalidate_child_port()`), forcing the next
`_discover_local_child_port()` call to re-run full discovery and validate a
fresh live/gzip signal; if none is live it returns `None` so callers fall back
to the router port instead of pinning the dead port.

**Escalation and self-heal (LP-0MXVV1OMS007LDKR).** A bounded tracker counts
consecutive `/slots` `connection_error` failures over a rolling window
(default threshold 3 within 60 s). Once sustained it re-invokes
`_invalidate_child_port()` and logs a throttled `WARNING`
(`slots_connection_error_sustained`, default once per 300 s) so the
escalation reaches `proxy.log` instead of being metrics-only. A successful
`/slots` read clears the streak, completing the self-heal loop:
invalidate → re-run gz-aware discovery with validation → cache → next poll
succeeds. The Prometheus rules `LlamaSlotsConnectionErrorSustained` and
`LlamaSlotsStalePastCeiling` cover the sustained cases the loop cannot heal;
thresholds and behaviour are documented in
[docs/local-slots-observability.md](../docs/local-slots-observability.md).

**Fallback (observable, AC3):** when no child port can be discovered the query
falls back to the router port and the proxy logs (throttled to one per 300 s)
`slots_child_port_unavailable: no model child port discovered for model=<m>;
falling back to router port <p> — every proxy-initiated /slots poll will
traverse the router and can 500 during giant prefills`, and increments
`llama_slots_child_port_fallbacks_total{reason="no_child_port_router_mode"|
"no_child_port_single_server"}` in `/metrics`. In single-server mode
(`llama_router_mode: false`) there is no child, so the fallback is expected:
counted, logged at debug level only.

**Measured effect (post-fix night, 2026-10-24 20:00 → 2026-10-25 07:00).** On
stale per-slot detail the reconciled `capacity_hint` never claimed `saturated`
without live local work: all 2,927 stale/no-work polls read `idle` (zero false
`saturated` among 9,012 detail-stale polls) and `saturated` with
`available_slots=0` fell from 82.3 % to 7.64 % of polls. `slots_stale` itself
stayed at 79.61 %, because that build predated the child-port resolver
(`f58e8964`) — the polling budget, not the capacity signal, drove that rate.
Figures, per-poll attribution and the re-derivation commands are in the
[per-slot status contract](docs/per-slot-status-verification.md).

#### Unloaded-model skip

The fallback above is the **regression** signal: a *loaded* model whose child
port cannot be discovered. A poll for a model that is **not loaded at all**
carries no slot information and is not a discovery failure, so
`_resolve_local_slots_target()` consults a synchronous loaded-set guard
**before** discovery (LP-0MVWBXEAI008YZ7B, slice 3 of LP-0MVVCY3HQ0009F0K).
The guard reads the same TTL-cached `/models` snapshot as the model-resolution
rule below — no second cache and no extra `/models` request while it is warm.

- **Loaded** → poll as documented above: discover the child port, and keep the
  fallback counter + throttled warning for a loaded model with no child port.
- **Definitively not loaded** → the resolver returns the documented
  `(None, None)` **skip sentinel**. No `/slots` request is issued,
  `llama_slots_child_port_fallbacks_total` is **not** incremented and no
  `slots_child_port_unavailable` warning is emitted. The skip is recorded in
  `llama_slots_child_port_skipped_total{reason="model_not_loaded"}` (every
  skip) plus a throttled debug line (`slots_child_port_skipped: model not
  loaded …`, one per 300 s). Every proxy-initiated call site honours the
  sentinel, so no proxy surface can re-introduce the noise.
- **Indeterminate** → **fail open**: a `/models` probe error, a stale or
  unparseable snapshot, or a name the router does not list at all all resolve
  to "unknown", and the poll proceeds exactly as today. The guard never skips
  on `srv.current_model` disagreement alone.

Skipping is admission-neutral: `_check_slot_availability()` already returned
`None` for the router's definitive 400, so a skipped unloaded-model poll
returns the same result and never starts refusing or blocking a request
(AC7) — it only removes the request, the counter increment and the warning.

Attribution is therefore unambiguous. A **skipped-counter delta with no
corresponding router `/slots` request** is the expected unloaded-model
outcome; a **fallback-counter delta** (with the `slots_child_port_unavailable`
warning) is a genuine child-port discovery regression for a loaded model; a
router-responder `/slots` 400/500 that neither counter accounts for is the
residual class owned by LP-0MVP7HV7Q001AJF8. `_discover_local_child_port()`
itself is unchanged — a missing signal still means "no port"; the loadedness
classification is layered above it.

The rule is verified by
[`proxy/tests/test_slots_unloaded_model_skip.py`](tests/test_slots_unloaded_model_skip.py):
`TestUnloadedModelSkipSignal` (AC1/AC6), `TestLoadedModelFallbackSignal`
(AC2), `TestFailOpenCharacterisation` and `TestAdmissionUnchanged` (AC7). Run
that module through the project test skill (or
`pytest proxy/tests/test_slots_unloaded_model_skip.py`) to re-verify the rule.
The operator-facing triage guidance is in
[docs/dev/slots-500-triage.md](../docs/dev/slots-500-triage.md)
(*Observability signal* / *Target signal going forward*).

#### Model resolution rule

Every proxy-initiated `/slots` query sends an explicit `?model=` — the query
helpers append it unconditionally, so a model-less request is unreachable
(fenced by the guard test, see below). The id is resolved from the router's
`/models` ids/presets by `resolve_local_model_id()`
(`proxy/proxy/router_helpers.py`), in this order:

1. **Explicit caller model** — a model the caller already knows (e.g. the
   embed child `mxbai-embed`) is used verbatim (`source=explicit`).
2. **`srv.current_model`** — the model the proxy itself loaded/manages
   (`source=current_model`).
3. **Sole non-embed `/models` preset** — when `GET /models` lists exactly one
   non-embedding id, that id is used. Router ids are *presets*, never assumed:
   `Qwen`, `Qwen3-32B`, `Qwen/Qwen3-Coder-Next-GGUF:Q5_K_M`, …
   (`source=models_snapshot`).
4. **Live child-port log signal, canonicalised** — the model named by the
   newest `proxying request to model <model> on port <port>` line is matched
   case-insensitively against the `/models` ids, so the emitted `?model=` is
   the router's own spelling even when the log only names an alias
   (`Qwen` → `Qwen3-32B`, ``source=log_signal+models_snapshot``).
5. **Live child-port log signal verbatim** — that signal is the id the router
   itself reported, so it is resolvable by definition
   (`source=log_signal`).
6. **`"Qwen"` as a logged last resort** (`LAST_RESORT_MODEL_ID`) — used only
   when nothing above exists; the fallback is never silent, logging
   `slots_model_resolution_last_resort: ...` (throttled) (`source=last_resort`).

The sole-preset `/models` match (rule 3) deliberately precedes the live log
signal: when `/models` names exactly one non-embed model there is nothing to
disambiguate, while the log signal is still used both to canonicalise a preset
alias (rule 4) and, absent `/models`, verbatim (rule 5).

The `/models` snapshot is fetched once per llama-server pid/model and cached
with the same TTL as the child-port cache; the sync discovery path never
blocks on HTTP (`ensure_router_model_ids()` warms the cache on the async
dispatch path). The resolved **id** and the resolved **port** are independent:
a preset alias mismatch (`Qwen3-32B` vs the log's `Qwen`) still resolves the
child port, so every query targets the discovered child port and never
traverses the router under load.

**Router `/slots` HTTP 400 classes.** The router answers `GET /slots` with a
400 in three situations, and only the third is expected:

| Class | `?model=` sent | Meaning | Action |
|---|---|---|---|
| **Missing** | none | Proxy defect: a construction site forgot the parameter | Fenced by the guard test — a model-less `/slots` URL fails the suite |
| **Unknown / unresolvable** | an id/preset the router does not list | Proxy defect: the id was not resolved from `/models` | Fix the resolution — the id must come from rules 1–5 above |
| **Unloaded** | a valid id whose model has no live instance (idle unload, preload window) | Expected truth: the router's definitive "model absent" answer | Fail open — cached counts are not substituted (`slots_failure_is_definitive_model_absent`) |

The rule is enforced by
[`proxy/tests/test_slots_model_param_guard.py`](tests/test_slots_model_param_guard.py)
(a static fence: every `/slots` URL carries `?model=` inline or is extended by
an unconditional appender) and the resolution order by
[`proxy/tests/test_slots_model_id_resolution.py`](tests/test_slots_model_id_resolution.py).
Per-query attribution of individual router 400s (a caller tag plus a
`http_400` failure metric on the detail/progress paths) is deferred to
LP-0MVTDMXXH005D5D5: llama.cpp's router access line omits the query string, so
a historical 400 cannot be attributed from `llama-server.log`. The full class
split and its triage commands are in
[docs/dev/slots-500-triage.md](../docs/dev/slots-500-triage.md).

#### List Models
```bash
curl http://localhost:8000/v1/models
```

#### Chat Completions
```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

#### Streaming Chat Completions
```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen",
    "messages": [{"role": "user", "content": "Hello!"}],
    "stream": true
  }'
```

#### Lease Release

Proactively release the dispatch lease for the caller's session, allowing other
sessions to acquire the local backend without waiting for the idle timeout
(default 180s) or disconnect detection.

```bash
curl -X POST http://localhost:8000/v1/leases/release \
  -H "Content-Type: application/json" \
  -d '{"session_id": "sess-abc123"}'
```

Response (200 — lease released or no matching lease):
```json
{"status": "ok"}
```

Response (400 — missing/empty `session_id`):
```json
{"detail": "session_id is required"}
```

The endpoint is **idempotent**: calling it with a `session_id` that has no
matching lease returns `200 OK` (no-op). This is useful for automated
workflows that want to clean up after completing a task without knowing
whether the lease is still active.

The release also pops the session's `local_prefill_in_flight` marker, even when
no dispatch record matches, so it is the **manual fallback** for a local route
wedged by an orphaned prefill marker (LP-0MWKWGLRT003AUG4). Recovery is
normally automatic: the 10 s dispatch-cleanup sweep reclaims a marker with no
backing dispatch record and logs `prefill_marker_reclaimed session=<id>
reason=orphaned`, with no proxy restart required. Prefer the sweep; use this
endpoint when the route needs reopening immediately (the 2026-11-17 incident
was cleared this way after 505 denial lines).

**Important:** This endpoint releases the dispatch lease record from
`local_dispatch_records` and pops the session's `local_prefill_in_flight`
marker. It does **not** release the scheduler slot (job ownership), which is
managed separately via disconnect detection or timeout.

#### Dispatch Lease

When a session dispatches a request to the local llama-server, the proxy
creates a **dispatch lease** in `local_dispatch_records`. The lease reserves
the local backend for the owning session and expires after
`local_dispatch_lease_timeout_seconds` (default `60`; reduced from 180s in
LP-0MRHV4UYE0013F6P to limit cross-session blocking). While a lease is
active, competing sessions receive `503 local_lease_active` responses.

Each lease carries the client host it came from: acquisition stamps
`client_ip` / `client_ip_source` on the record from the same identity seam the
lease log lines use (`_resolve_client_ip` — reverse-proxy header first, then
the direct peer). Every release, reaper and teardown path then accrues that
lease's wall-clock duration to the host's cumulative `slot_seconds` in the
bounded `proxy.lease_hosts` registry exactly once (LP-0MX3VMF7Z0024SOK). A
lease acquired with no `Request` in scope (background cleanup) fabricates no
identity and accounts to the explicit `unknown` bucket.

The lease is refreshed/extended by three mechanisms:

1. **Data-chunk refresh (LP-0MRDKV44T003FRBP):** every real SSE data chunk
   during streaming pushes `expires_at` out by the base timeout, so long
   streams never lose their lease.
2. **Adaptive token-estimate lease (LP-0MRDUQ9QC003LDDP, LP-0MSEHMMBK0062ZPI):**
   at acquisition, the lease duration is
   `base + est_prompt_tokens × local_dispatch_lease_per_token_seconds`
   (default `0.015`/token), capped at `local_dispatch_lease_max_seconds`
   (default `1500`). This covers the cache-prefill phase of large-context
   requests, which emits no stream data to trigger mechanism 1.
3. **Prefill-progress extension (LP-0MSE05J53004C6EL):** for **explicit**
   sessions (X-Session-Id header / session-affinity), while a request is in
   the prefill phase (dispatched, no actual data chunk yet), the proxy polls
   llama-server for observed prefill progress — per-slot `n_past` /
   `n_prompt_tokens_processed` from `/slots`, falling back to aggregate
   `kv_cache_tokens` from `query_llama_status()` — at
   `local_dispatch_lease_prefill_poll_seconds` cadence (default `10`). Each
   time the observed progress advances, `expires_at` is pushed out by
   `local_dispatch_lease_prefill_buffer_seconds` (default `30`), so very
   large prefills beyond the 1500s adaptive cap keep their lease. Extension
   stops when the first data chunk arrives (mechanism 1 takes over) or the
   stream ends; when progress is unobservable the lease keeps the adaptive
   estimate from acquisition rather than being dropped. Polling is
   non-blocking (bounded by `STATUS_QUERY_TIMEOUT`, default 1s) and set
   `local_dispatch_lease_prefill_poll_seconds: 0` to disable it.

Each progress-based extension is logged as `lease_extended_during_prefill
session=... progress=... buffer=...s`.

Anonymous/non-explicit sessions do **not** receive the prefill-progress
extension; they rely on the adaptive token-estimate lease
(LP-0MSEHMMBK0062ZPI).

#### Post-deadline local dispatch gate (terminal detour + thrash cooldown)

When a local dispatch is cancelled by the prefill deadline
(`prefill_deadline_exceeded`, backstop `local_prefill_deadline_seconds`,
default 120), the proxy makes two guarantees so the gate recovers in minutes
instead of holding other sessions for the incident's ~6 min (LP-0MVSAMN14001DMTY
fix, verified by LP-0MVSAMS5O006OAIS):

1. **Terminal for the request.** The cancellation marks the *request* object,
   so that same request can never re-acquire a fresh dispatch lease after the
   release (the 2026-10-26 re-dispatch that re-armed a lease ~150 ms later). A
   concurrent request from the same session is unaffected.
2. **Session cooldown.** The session is kept off local for the same prompt for
   `local_prefill_thrash_cooldown_seconds` (default 120 since 2026-10-31,
   `LP-0MVWC8JCG007GAPW`; was 600). The gate is enforced
   at every local-dispatch **acquisition choke point** — `proxy_to_local`
   before any local resource is acquired and `_try_acquire_local_dispatch`
   before the lease record is created — so paths that bypass the provider
   chain (in-request retries, `ui.py` direct dispatch) are covered too.

Both refusals return the retryable **503 `backend_error`** shape (never
`local_lease_active`/`no_slots_available`, which would make the client queue
for a slot the gate refuses to grant).

**Rollback knobs** (`server.*` in `proxy/config.yaml`):

| Knob | Default | Rollback meaning |
|---|---|---|
| `local_prefill_thrash_cooldown_seconds` | `120` | **`0` disables** the thrash cooldown entirely — restores pre-fix behaviour (no arming, no `routing_skip_local reason=prefill_thrash_cooldown`, no early clear). Reduced from 600 s on 2026-10-31 (`LP-0MVWC8JCG007GAPW`) so a pin-local session's cold-prefix abort costs 2 minutes, not 10; interim until the benefit gate (`LP-0MVWBD91Z004U135`) lands. |
| `local_prefill_thrash_recovery_fraction` | `0.9` | Size gate on the cooldown's early clear — `0` restores clear-on-any-success (the measured bug). |

Deprecated knobs are not re-tuned without fresh evidence
(`local_cold_prefill_budget_tokens 25000` etc. remain as deployed).

**Reading the evidence lines in `proxy.log`:**

- `routing_skip_local ... reason=prefill_thrash_cooldown cooldown_remaining=Ns`
  — the session's post-deadline window is armed for this prompt; the chain
  falls through to the next provider. `entry=router_dispatch` /
  `entry=lease_acquire` name which choke point refused.
- `routing_skip_local ... reason=post_deadline_terminal` — this *request* was
  already cancelled by the deadline; local is terminal for it.
- `lease_released ... reason=prefill_deadline` — a cancelled dispatch released
  its lease (0.0 s is the healthy shape; a long gap is the wedge signature).
- `local_dispatch_denied session=... owner=... active=...` — a competing
  session held the gate; classify by the owner's hold duration (the AC bound
  is <=300 s of unproductive hold, `scripts/prefill_recovery_verification.py
  --measure`).

#### Automatic Counter Recovery

The proxy includes an automatic recovery mechanism for the `local_active_queries`
counter, which tracks the number of in-flight requests to the local backend.

Every 10 seconds (as part of `_dispatch_cleanup_loop`), the recovery check runs:

1. If `local_active_queries > 0` and **no** active dispatch records exist, the
   counter is considered **stuck** (e.g., from a swallowed exception in
   `_decrement_local_active_queries`). It is reset to `0` and a WARNING-level
   log is emitted:
   `"local_active_queries counter recovered: reset from %d to 0 (no active dispatch records)"`

2. If active dispatch records exist (legitimate in-flight requests), the counter
   is **not** reset.

3. In legacy mode (no `local_dispatch_records`), the counter is reset whenever
   it is > 0, since there is no dispatch-record-based way to distinguish a
   stuck counter from legitimate in-flight requests.

This ensures the proxy self-recovers from a leaked `local_active_queries`
counter within seconds, without requiring a proxy restart.

### Admin Endpoints

#### Reload Configuration
```bash
curl -X POST http://localhost:8000/admin/reload-config
```

#### Switch Model
```bash
curl -X POST http://localhost:8000/admin/switch-model/qwen2.5
```

#### Current Mode
```bash
curl http://localhost:8000/admin/mode
```
Returns the currently persisted operating mode:
```json
{"mode": "fast"}
```

#### Set Mode (fast / cheap)
```bash
curl -X POST http://localhost:8000/admin/set-mode \
  -H 'Content-Type: application/json' -d '{"mode": "cheap"}'
```
Switches the proxy between **fast** (cloud-backed) and **cheap**
(3-slot local pool, same models as fast — remote providers enabled)
operating modes. Requesting the active mode is a noop; a
different mode is persisted (survives restarts) and triggers a full proxy
restart in the background. Invalid modes return `400`; a switch while a
restart is pending returns `409` when the mode differs; a manual
`fast`→`cheap` switch less than 30 minutes after a `fast` switch returns
`429` with `Retry-After` and a `retry_after_seconds` body field (see
[Fast → cheap cooldown](#fast--cheap-cooldown)); a switch made while the
**mode-switch lock** is engaged returns `423` (see below).

#### Mode-switch lock (performance investigations)

Lock mode switching so a slot sweep / benchmark cannot be corrupted by a
fast↔cheap change mid-run (the automatic schedule and the herdr
mode-switch worker both switch modes, each triggering a proxy restart):

```bash
# Engage (reject any CHANGE to the mode; normal operation is unaffected
# while off — the default)
curl -X POST http://localhost:8000/admin/mode-switch-lock \
  -H 'Content-Type: application/json' \
  -d '{"enabled": true, "reason": "1/2/3 slot sweep"}'

# Inspect
curl http://localhost:8000/admin/mode-switch-lock
# {"enabled": true, "source": "runtime"}

# Release
curl -X POST http://localhost:8000/admin/mode-switch-lock \
  -H 'Content-Type: application/json' -d '{"enabled": false}'
```

While engaged: a request to change the mode is rejected (`423 Locked`) with
no state mutation and no restart, and the mode scheduler stands down (the
current mode is held). A request for the already-active mode is still a
harmless noop. The state persists in `proxy/.mode-switch-lock`, so it
survives the proxy restart the investigation itself may trigger. The
default is **off** (normal operation) and can also be pinned per deployment
via `server.mode_switch_lock.enabled` in `config.yaml`.

#### Stop LLama Server
```bash
curl -X POST http://localhost:8000/admin/stop-server
```

#### Dump Current Counters (debug)
```bash
curl http://localhost:8000/admin/dump-counts
```

Returns current in-memory request and token counters:

```json
{
  "counts": {
    "POST /v1/chat/completions -> local": 1
  },
  "tokens": {
    "sent:POST /v1/chat/completions -> local": 42,
    "recv:POST /v1/chat/completions -> local": 128,
    "total_sent": 42,
    "total_recv": 128
  }
}
```

#### Reset Counters
```bash
curl -X POST http://localhost:8000/admin/reset-counts
```

Resets in-memory request/token counters and triggers immediate persistence.

#### Clear Usage-Limit Quarantine
```bash
# Clear every pending usage-limit quarantine
curl -X POST http://localhost:8000/admin/clear-usage-limit

# Clear one account (the key is shown in the exhaustion diagnostics)
curl -X POST http://localhost:8000/admin/clear-usage-limit \
  -H 'Content-Type: application/json' \
  -d '{"account": "OPENCODE_2_API_KEY@https://opencode.ai/zen/go"}'
```

Clears pending usage-limit quarantine entries and persists the change, so a
recovered account is reintroduced without a proxy restart. Returns
`{"status": "success", "cleared": [<account-keys>], "count": N}`
(LP-0MUQTCMW2001VXH8).

## Client Disconnect Detection

The proxy automatically detects when a client disconnects during a streaming response and performs cleanup to prevent resource leaks and false overload signals.

### How It Works

1. The proxy periodically calls `request.is_disconnected()` (every 10 SSE chunks) during streaming in both local and remote proxy handlers.
2. When a disconnect is detected:
   - The streaming loop is broken immediately
   - The httpx connection to the backend is closed
   - The JobScheduler slot is released (if one was allocated) via `scheduler.remove_job()`
   - The `active_queries` counter is correctly decremented
   - Any queued jobs for the disconnected session are removed from the queue
3. Cleanup code runs in a `finally` block, ensuring resources are released even on generator closure.

### Configuration

Client disconnect cleanup timeout can be configured in `config.yaml`:

```yaml
server:
  disconnect_cleanup_timeout: 5.0  # seconds, default: 5.0
```

This timeout controls how long the proxy waits for cleanup operations (e.g., closing the httpx connection) to complete. If a cleanup operation exceeds this timeout, it is cancelled and the proxy continues with remaining cleanup steps.

### Behavior on Non-Streaming Requests

For non-streaming requests, the proxy reads the full backend response before returning. Client disconnect during non-streaming processing is detected by Starlette's built-in mechanisms, and resources are cleaned up in the request handler's error paths.

### Queue and Slot Cleanup

When a client disconnects:
- **While queued**: The job is removed from the JobScheduler queue and marked as cancelled. When a slot becomes available, cancelled jobs are skipped.
- **While a slot is allocated**: The slot is released immediately for use by another session. The `active_queries` counter is decremented.

### Observability

The proxy logs client disconnect events at INFO level with the session ID and slot ID:
```
client_disconnect session=<session_id> slot=<slot_id>
```

In addition to per-stream detection, a background **disconnect reaper** cancels
non-streaming in-flight requests whose client disconnected mid-request, so
abandoned connections do not accumulate server-side CLOSE-WAIT sockets
(LP-0MSNM9UCC002CHYU). Idle keep-alive sockets are closed via
`server.timeout_keep_alive` (default 5s).


## Session Recordings

Raw client↔proxy↔provider traffic is recorded to disk for debugging and
analysis (see [Session-Based Incremental Ingestion](#session-based-incremental-ingestion)
for the related cache feature). Recordings are organised per session:

```
<recording-path>/
    <session-id>/
        <timestamp>-request.json
        <timestamp>-proxy_to_provider-request.json
        <timestamp>-response.json
```

### Session list is index-backed and bounded

The `/admin/sessions` endpoint (web UI session dropdown) is served from an
**in-memory metadata index** — it does **not** re-scan the recordings tree on
every call (LP-0MSNKMZCP003T8OG). Behaviour:

- **Warm reads**: after recordings are written, `list_sessions()` and
  `list_sessions_by_model()` serve from the shared index with **zero file
  reads**. The index is shared between the write path and the UI so both see
  the same state.
- **Bounded cold start**: after a proxy restart the index is rebuilt lazily
  on the first request, visiting only the **N most-recent session dirs** by
  directory mtime (`server.session_recording.cold_scan_dir_limit`, default
  `50`) and reading at most two small files per dir. `last_activity` is
  derived from filename timestamps. The full recordings tree is never
  re-read.
- **15-session cap**: the endpoint returns at most the 15 most-recent
  sessions (`MAX_SESSION_DROPDOWN_COUNT`), matching the UI dropdown.
- **Bounded index size**: the index keeps at most
  `server.session_recording.max_index_entries` entries (default `1000`); the
  least-recently-active sessions are evicted when the cap is exceeded.

### Observability

`GET /admin/metrics` returns an `index_observability` block:

```json
"index_observability": {
  "index_size": 3,
  "index_hits": 1234,
  "cold_scans": 1,
  "last_scan_duration_seconds": 0.012
}
```

- `index_hits` — list requests served from the warm index (zero disk reads).
- `cold_scans` — list requests that triggered a bounded cold-start scan.
- `last_scan_duration_seconds` — duration of the most recent cold scan.
- `index_size` — current number of entries in the shared index.

## Session-Based Incremental Ingestion

The proxy supports session-based incremental prompt ingestion to reduce CPU usage and latency for multi-turn conversations.

### Strict restore policy (important)

Delta routing is only gated on explicit backend restore evidence when `server.session_require_restore_signal` is enabled. The default configuration (`false`) favors optimistic delta forwarding while still invalidating on history mismatch.

- If restore evidence is missing in API headers/body, the proxy performs compatibility checks against llama-server logs:
  - session-specific restore phrases when available, and
  - restore markers (`restored context checkpoint`, `load_session`, etc.) that appear in log lines appended during the active request window.
- If neither API nor log evidence is found and strict restore is enabled, the proxy sends the full prompt and sets `X-Session-Fallback-Reason: missing_restore_signal`.
- If message history was edited, the proxy invalidates the session and falls back with `X-Session-Fallback-Reason: history_mismatch`.
- When no previous history exists, requests are full-ingestion by design.

### How It Works

1. Client sends a chat completion request with an `X-Session-Id` header (preferred), or one of the compatible headers `session_id`, `X-Client-Request-Id`, or `X-Session-Affinity` (the proxy generates a UUID v4 if none are present).
2. The proxy tracks full message history for each session.
3. For subsequent requests, the proxy computes a delta against prior history.
4. The proxy forwards delta messages **only** when strict restore confirmation has been observed for that session; otherwise it forwards the full prompt.
5. The proxy returns `X-Session-Id`, `X-Session-Created`, `X-Session-Delta`, and (when applicable) `X-Session-Fallback-Reason`.
6. Sessions expire after 3 hours of inactivity and are automatically cleaned up.

### Limitations

- **KV cache ownership**: The proxy never stores or mutates KV tensors; llama-server owns the cache. The proxy only passes session metadata and deltas so llama-server can restore/cache internally.
- **Editing earlier messages invalidates the KV cache**: If a client modifies any earlier message in the conversation, the proxy detects the mismatch and falls back to sending the full history, invalidating the previous session and creating a new one.
- **Cache-aware large-context routing**: The proxy tracks KV cache warmth per-session
  (not just per-model) to avoid expensive full re-prefill when a session's backend
  slot has been evicted or reassigned. New sessions default to **cold** (bypass
  threshold: 38K tokens in fast mode / 60K in cheap mode, see
  [Large-Context Routing](#large-context-routing-cache-aware-bypass)); sessions with
  confirmed cache persistence are **warm** (bypass threshold: 100K tokens). See
  [Large-Context Routing](#large-context-routing-cache-aware-bypass) for details.
- **Context window limits**: llama-server's KV cache has finite capacity. The local chat preset is configured with a **655,360-token context window split across 4 slots** — 163,840 tokens per slot, routing clamp 159,744 (the window was raised from 262,144 by LP-0MXGHV50F002J7BU on the measured ladder in [`docs/dev/ctx-ladder-measurement-LP-0MXGHV4620098YTL.md`](../docs/dev/ctx-ladder-measurement-LP-0MXGHV4620098YTL.md) and split across 4 slots by LP-0MXXWGOKK004NA6U). Very long conversations may exceed this limit. The context window size is set in [`models.ini`](../models.ini) (router mode) and [`proxy/scripts/start-proxy.sh`](proxy/scripts/start-proxy.sh) (single-model mode).

  > **Resource note**: the live preset serves `Qwen4-35B-A3B` at `UD-Q8_K_XL` (58.0 GiB of weights across two files, the second being the Engram/n-gram table). It requires mmap rather than `--no-mmap` — `load-mode = mmap`, `lazy-mode = on` and `override-tensor = per_layer_token_embd=CPU` keep the ~20.7 GiB Engram table out of VRAM and off the resident set, which is what lets the weights, the 40 GiB prompt cache and the other host tenants coexist on a 124 GB unified-memory host. Do not switch this preset to `--load-mode none`: it would make ~78 GiB resident. Measured load shape, prompt-cache re-derivation (checkpoint size 63.094 MiB, ~1.87 GiB per full-context prompt) and the tokeniser parity corpus are recorded in [`docs/dev/qwen4-chat-preset-swap-LP-0MXFC28I70071WZQ.md`](../docs/dev/qwen4-chat-preset-swap-LP-0MXFC28I70071WZQ.md). The canonical size can be adjusted by changing `ctx-size` in `models.ini` and `CONTEXT` in `start-llama.sh`.
- **Ephemeral sessions**: Sessions are held in memory and are lost when the proxy restarts. Cross-restart persistence is not supported in this version.
- **Per-model delta disable**: Set `force_full_prompt: true` (or `disable_delta: true`) in a model config to always send full history. Use this for models that force full prompt reprocessing (SWA/hybrid/recurrent cache behavior).

### Using Sessions

#### Python Example

```python
import httpx

# Start a session - no X-Session-Id header
response = httpx.post(
    "http://localhost:8000/v1/chat/completions",
    json={
        "model": "Qwen",
        "messages": [
            {"role": "user", "content": "Hello!"}
        ]
    }
)

# The proxy returns X-Session-Id in the response headers
session_id = response.headers.get("x-session-id")
print(f"Session ID: {session_id}")

# Next turn - include X-Session-Id header (or session_id/X-Client-Request-Id)
response2 = httpx.post(
    "http://localhost:8000/v1/chat/completions",
    json={
        "model": "Qwen",
        "messages": [
            {"role": "user", "content": "Hello!"},
            {"role": "assistant", "content": "Hi! How can I help?"},
            {"role": "user", "content": "Tell me about sessions."}
        ]
    },
    headers={"X-Session-Id": session_id}
)

# X-Session-Delta header shows incremental ingestion was used
delta = response2.headers.get("x-session-delta")
print(f"Delta request: {delta}")  # "true" when only new messages were sent
```

#### Curl Example

```bash
# First request - proxy generates a session ID
SESSION_ID=$(curl -s -D - http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen", "messages": [{"role": "user", "content": "Hello"}]}' \
  | grep -i "^x-session-id:" | tr -d '\r' | cut -d' ' -f2)

echo "Session ID: $SESSION_ID"

# Second request - use the session ID
# Only new messages need to be sent (the proxy computes the delta)
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-Session-Id: $SESSION_ID" \
  -d '{
    "model": "Qwen",
    "messages": [
      {"role": "user", "content": "Hello"},
      {"role": "assistant", "content": "Hi there!"},
      {"role": "user", "content": "What are sessions?"}
    ]
  }'
```

### Session Client Example

A complete Python client example is provided in `examples/session_client.py`:

```bash
# Run 3-turn conversation with session reuse
python examples/session_client.py --model Qwen --turns 3

# Run comparison benchmark (with vs without session)
python examples/session_client.py --compare
```

### Session Admin Endpoints

```bash
# List all active sessions
GET /admin/sessions

curl http://localhost:8000/admin/sessions

# Delete a specific session
curl -X DELETE http://localhost:8000/admin/sessions/<session-id>
```

### Session Metrics

Session and restore metrics are available on `/admin/metrics`:

```bash
curl http://localhost:8000/admin/metrics
```

Important fields:
- `session_metrics.sessions_active`
- `session_metrics.sessions_created_total`
- `session_metrics.sessions_expired_total`
- `restore_success_total`
- `restore_fallback_total` (per-reason map, e.g. `missing_restore_signal`, `history_mismatch`)
- `delta_payload_bytes_total`
- `single_flight_metrics` (queue/reject/active session counters)
- `guardrail_metrics` (cutoff + invalidation counters)
- `backend_ready`
- `backend_signals` (cumulative counters, including
  `backend_signals.provider_context_exceeded` — per-entry `max_context_tokens`
  skips, mirroring `context_too_large`; see
  [Per-Entry Context Limits](#per-entry-context-limits-max_context_tokens))

### Large-Context Routing (Cache-Aware Bypass)

The proxy uses a **dual-threshold** large-context routing mechanism to decide
whether a local provider should be skipped in favor of a remote fallback. This
avoids expensive full re-prefill of large prompts when the backend KV cache is
cold (invalidated or uninitialized).

#### Cache State

Cache state is tracked **per-session** so that one session's warm cache does not
contaminate another session's routing decisions:

- **Cold** — The session's backend KV slot is invalidated or has never been
  populated. Large-context requests bypass local at the **cold threshold**
  (mode-aware, LP-0MSOMVOPH004ATAK: 38K tokens in fast mode, 42K in cheap
  mode; configurable via `local_large_context_cold_cache_threshold`).
- **Warm** — The session has confirmed cache persistence. Large-context requests
  bypass local at the **effective warm threshold** — the minimum of the
  physical per-slot clamp and a latency-derived economic ceiling
  (LP-0MU466L1X003RTHN; default effective value: 120K tokens in fast mode,
  raised from 100K by LP-0MVHSET0A008VU95).
- **No session ID** — Falls back to model-level cache state (conservative).
  Sessions without a session_id header default to the same cold behavior.

#### Lifecycle

| Event | Cache Effect |
|-------|-------------|
| New session (no prior activity) | Cold by default — uses cold threshold |
| Successful slot save after a local response | Session becomes warm — uses warm threshold |
| Slot eviction or session invalidation | Session resets to cold — uses cold threshold |
| Proxy restart | All sessions cold (model-level re-initialized from config) |

Cache-warm marking is tied to **slot-save success** (not just any HTTP response
success). A response that does not save the slot (e.g., slot persistence
disabled, non-streaming proxy-only mode) does **not** warm the cache.

#### Measured residency: unmeasured is cold (`LP-0MW81DFML006O5KL`)

For prompts above the cold threshold the threshold is chosen from the session's
**measured** reusable prefix (the cached `/slots` snapshot plus the in-process
slot-ownership registry), not from the predicted `cached_ratio` alone:

| Basis at admission | Threshold applied |
|---|---|
| measured-resident (`residency_source` = `measured`, `measured_last_dispatch` or `session_slot`) | warm cap (`local_large_context_warm_cache_threshold`, 120 000) |
| unmeasured (`residency_source=unknown`: no fresh snapshot *and* no slot ownership, or a probe that raised) | cold cap (`local_large_context_cold_cache_threshold`, 38 000 base/fast, 42 000 cheap) — above it the request skips local with reason `unmeasured_residency_cold` |

Unmeasured used to fail open to the predicted ratio; that admitted a 55 492-token
prompt priced `cached_ratio=1.00` on 2026-11-07 20:48:51, evicted 180.1 s later.
The denial is not idle-overridable — it reports a missing measurement, not a
price an idle GPU can beat; `local_last_resort_*` stays the final local
override when no remote provider can serve the request. Design, rung order and
the log grammar: `proxy/docs/routing.md` → *Residency-aware admission ladder*.

**Rollback: one value, byte-for-byte.**
`local_unmeasured_residency_cold_enabled: false` (`false` / `0` / `off`;
missing or malformed keeps the shipped `true`) restores the pre-change
behaviour exactly: an unmeasured basis degrades to the predicted ratio and logs
`decision=admit_predicted` / `decision=skip_predicted` with
`n_past_actual=none`. `local_resident_prefix_min_ratio: 0` is the broader
switch that disables the whole residency ladder.

#### Configuration

```yaml
local_large_context_cold_cache_threshold: 38000   # fast mode: 38K (was 30K); 0 = disable cold bypass
local_large_context_warm_cache_threshold: 300000  # absolute warm upper bound; 0 = disable
local_large_context_economic_ceiling_ratio: 0.4578  # warm economic ceiling = ratio x model ctx
```

> **These two warm knobs are a co-change** (LP-0MVHSET0A008VU95). The absolute
> value is only an **upper bound** on the economic ceiling, so setting it above
> `round(ratio x local_model_ctx_size)` leaves it unused — raising the absolute
> alone is a silent no-op. `validate_local_routing_config` reports a startup
> config-consistency warning when the ceiling shadows the configured absolute.

The effective warm threshold is resolved through a **3-term model**
(LP-0MU466L1X003RTHN):

```
effective_warm = min(physical per-slot clamp, economic ceiling)
  physical = local_model_ctx_size // slots - 4096
  economic = round(local_large_context_economic_ceiling_ratio x local_model_ctx_size)
             capped by local_large_context_warm_cache_threshold (when > 0)
```

The **physical** term is a hard capacity limit; the **economic** term is a
latency/utilisation limit that scales with the model context size (not the slot
count). The per-slot clamp dominates at 3+ slots; the economic ceiling
dominates at 1 slot. The absolute `local_large_context_warm_cache_threshold`,
when set, remains an upper bound; a ratio of `0` falls back to it and both `0`
disables the warm cap.

The cold threshold is **mode-aware** (LP-0MSOMVOPH004ATAK) and follows the
base + overlay model: the base `config.yaml` (and therefore the fast overlay,
which does not override it) uses `38000`; `config-cheap.yaml` overrides it to
`42000` (LP-0MT50SMU1005ZAD6 / LP-0MT50WCCP000DU00, after the initial 60000
raise breached the cheap queue guardrails and was reverted —
LP-0MSRM54YO007YG0K AC7).
Each value stays below the effective warm threshold (at the shipped 4-slot
geometry the physical clamp resolves to `159,744`, so the effective warm
threshold is `min(159744, min(round(0.4578 x 655360), 300000)) = 159744`;
1-2 slots resolve to `300000` and 3 slots to `214357`) so the (cold, warm] band never collapses
(LP-0MSI2M5BT004BCDP). Prompts above the effective warm threshold are never
routed local (`context_too_large` — physical capacity).

When a threshold is set to `0`, the corresponding bypass is disabled entirely.

#### Related Headers

When the proxy bypasses local due to cache state, the response includes:
- `X-Session-Fallback-Reason: cache_cold_large_context` — logged when a
  cold/warm cache causes a local bypass.

### Single-flight + guardrails

The proxy enforces **per-session single-flight** by default. Only one in-flight
request per session is allowed; additional requests are queued or rejected based
on config.

Config keys:
- `server.session_single_flight_mode` — `queue` (default) or `reject`
- `server.session_single_flight_max_queue_depth` — max waiting requests per session
- `server.session_single_flight_queue_timeout_seconds` — timeout (in seconds) for queued requests. When the timeout expires, the waiting request is rejected with a `queue_timeout` error instead of hanging indefinitely. Default `120` seconds (LP-0MS14PM88007NNUJ).

Guardrails stop runaway responses and invalidate sessions when configured:
- `server.session_guardrail_max_runtime_seconds` — cutoff streaming after N seconds
- `server.session_guardrail_max_completion_tokens` — cutoff on excessive output
- `server.session_guardrail_repetition_min_pattern_chars` — repetition pattern length
- `server.session_guardrail_repetition_min_repeats` — repetition count to trigger cutoff
- `server.session_guardrail_invalidate_on_cutoff` — invalidate session after runtime/token cutoff
- `server.session_guardrail_invalidate_on_repetition` — invalidate session after repetition cutoff
- `server.session_guardrail_max_token_rate` — token-rate guardrail threshold (tokens/second). Default `0` = disabled.
- `server.session_guardrail_token_rate_window_seconds` — rolling window (seconds) used to compute sustained tokens/sec.

When a guardrail triggers, `/admin/metrics` exposes `guardrail_metrics` with the
cutoff reason and invalidation counters for observability.

Token-rate guardrail calibration and notes:
- Disabled by default. Operators must explicitly enable it by setting `server.session_guardrail_max_token_rate`.
- Measurement is best-effort: token counting uses the existing `count_text_tokens` utility and SSE chunk boundaries, so rates are approximate.
- The guardrail requires a sustained violation over the full rolling window (`session_guardrail_token_rate_window_seconds`) to avoid cutting short legitimate short bursts.
- To calibrate a threshold:
  1. Enable the Prometheus token-rate metrics (see below) in a non-enforcing, observability-only run — start with a very high threshold or deploy in a canary environment.
  2. Observe `llama_token_rate_gauge{session_id="..."}` (instantaneous gauge) or compute a percentile from `llama_token_rate_histogram` over representative traffic, for example:
     ```promql
     histogram_quantile(0.95, sum(rate(llama_token_rate_histogram_bucket[5m])) by (le))
     ```
  3. Choose a threshold comfortably above your normal operating percentile (e.g., above 99th percentile of normal traffic), and test in canary before broad rollout.

Note: token-rate measurement is approximate and intended as a pragmatic guardrail; prefer conservative thresholds and monitor metrics closely after enabling.

### Slot persistence (KV save/restore)

To avoid llama-server invalidating KV checkpoints between turns, the proxy can
restore and save slot snapshots on each request. This requires llama-server to
run with `--slot-save-path` pointing at the same path.

**Snapshot directory (LP-0MVVI8TEU006KTOZ).** Snapshots live directly in
`session_slot_save_path`: llama-server's slot endpoint accepts only a bare
filename (`fs_validate_filename(..., allow_subdirs=False)`) and writes it under
its own `--slot-save-path`. The proxy therefore keeps the `slot_<session>.bin`
snapshot, its `.ratio.json` sidecar and the restore existence check in that
same directory, even when the request targets a specific `endpoint`. An older
per-endpoint `{host}-{port}/` layout is still read/retired for compatibility,
but nothing writes there any more: the divergence it caused (snapshot in the
root, sidecar in the subdirectory) made every seed report `missing_sidecar` and
no restore ever run. Point every local llama-server's `--slot-save-path` at
`session_slot_save_path`.

**Sidecar-write observability (LP-0MVVX6RAR002QAUT).** Whenever a snapshot is
saved but its `.ratio.json` sidecar cannot be written honestly, one INFO line
makes the skip attributable instead of inferable only from later seed outcomes:

```text
slot_sidecar_write_skipped reason=no_trustworthy_count source=router session=… slot=… model=…
slot_sidecar_write_skipped reason=no_trustworthy_count source=eviction pairing=no_sidecar_source session=… slot=… model=…
```

`reason=no_trustworthy_count` means there was no measured usage, recorded
prefix or estimable message text to pair the snapshot with, so no sidecar is
invented; `source` names the write path — `router` (a response save whose
`sidecar_cached_tokens()` returned 0) or `eviction` (no request body, so only
a measured prefix could pair it; `pairing=no_sidecar_source` marks that case).
The snapshot itself is still saved — only the pairing is skipped — and the
session's next measured turn writes a paired snapshot that replaces it.

**Sidecar writer full coverage (LP-0MXB3EIRL00627QL).** A divergence correction
caps the *routing credit* at the tokens a measurement proved reusable (often 0
after a full re-prefill). The saved snapshot still holds the whole measured
prompt, so with `local_residency_sidecar_full_coverage_enabled: true` (the
default) the eviction and router writers pair from the **uncapped** measurement
(the same measured prompt size and fingerprints kept before the cap) and from
llama-server's measured `prompt_progress` total when the usage block was not
extractable. Setting the key to `false` restores the pre-change writer
coverage exactly (those saves skip with `no_trustworthy_count`); the count is
always a measurement, never an estimate on the eviction path.

Config keys:
- `server.session_slot_save_path` — directory for slot snapshot files
- `server.session_slot_pool_size` — number of slots; should match llama-server `--parallel`
- `server.session_slot_timeout_seconds` — base timeout for save/restore calls
- `server.session_slot_timeout_per_token_seconds` — adaptive add-on per estimated token
- `server.session_slot_max_timeout_seconds` — cap on the scaled timeout
- `server.session_slot_skip_when_busy` — load-aware gate (default-on in config)
- `server.local_residency_sidecar_full_coverage_enabled` — sidecar writer full
  coverage (default `true`; `false` is the one-value rollback)

The proxy restores the slot before each request and saves it after the response.
To avoid slot mismatches, keep `session_slot_pool_size` aligned with
llama-server's `--parallel` setting; for single-slot debugging set both to 1.
If a session is invalidated (history mismatch or guardrail), the slot file is
removed to avoid stale restores. Ensure llama-server is launched with
`--slot-save-path` (see `start-llama.sh` / `models.ini`) and, for SWA/hybrid
models, `--swa-full` to prevent checkpoint invalidation.

**Load-aware gating (LP-0MSI1RWLM007N367):** llama-server serializes each KV
copy behind its slot work, so saves issued while another local session is
actively streaming can exceed the adaptive timeout (ReadTimeout, ~1.8% of saves
under load). When `session_slot_skip_when_busy: true`, save/restore is skipped
for a request whenever another local session is actively streaming. The gated
session resumes cold via full prefill on its next turn; the adaptive timeout
(coeff 0.0015/token, cap 60s) + circuit breaker (`session_slot_max_consecutive_failures`)
still bound genuinely stalled saves. The busy signal is proxy-side dispatch-lease
state, so no extra llama-server call is made.

A correlation script (`scripts/slot-persistence-correlate.py`) maps save/restore
ReadTimeout windows to concurrent local load and the adaptive-timeout cadence;
run it with `--json` for machine-readable output.

### Operator verification checklist

Use these steps to validate strict restore behavior in your environment:

1. Start a chat request without `X-Session-Id`; capture returned `X-Session-Id`.
2. Repeat with the same session id and appended messages.
3. Check headers:
   - `X-Session-Delta: true` indicates delta forwarding.
   - `X-Session-Delta: false` plus `X-Session-Fallback-Reason` explains fallback.
4. If fallback is `missing_restore_signal`, inspect llama-server logs for session-specific restore lines (for example phrases containing `load_session` and the same session id).
5. Check `/admin/metrics`:
   - `restore_success_total` increases when backend restore evidence is observed.
   - `restore_fallback_total` increments by reason when strict policy blocks delta.
   - `delta_payload_bytes_total` grows only when delta forwarding is used.
6. Confirm payload reduction over repeated turns (target baseline >=30% reduction for representative conversations).

## Prometheus metrics

The proxy exposes Prometheus exposition-format metrics at `/metrics` (text/plain).
Available metrics (best-effort):

- `llama_process_rss_bytes` (gauge) — process RSS in bytes.
- `llama_model_rss_bytes{model="..."}` (gauge) — estimated per-model RSS (when multiple models are loaded the proxy divides process RSS evenly across models as an approximation).
- `llama_model_load_events_total{model="...",event="load|unload"}` (counter) — model lifecycle events.
- `llama_models_loaded` (gauge) — number of loaded models reported by router-mode.
- `proxy_http_errors_total{endpoint="...",status="...",reason="..."}` (counter) — HTTP errors by endpoint, status class, and reason. Incremented via `record_http_error(endpoint, status, reason)` at each 5xx response. Reasons include: `backend_error`, `backend_unavailable`, `self_healing`, and `slot_exhaustion`. See [5xx Error Runbook](docs/runbook-5xx.md) for investigation guidance.

Token-rate observability metrics (exposed on `/metrics`):

- `llama_token_rate_gauge{session_id="..."}` (gauge) — Best-effort instantaneous tokens/second observed for an active session. Useful for short-term spikes and live dashboards.
- `llama_token_rate_histogram{session_id="..."}` (histogram) — Bucketed distribution of observed token rates per session. Use Prometheus `histogram_quantile()` over a reasonable window (e.g., 5m) to compute operational percentiles for calibration.

Quota observability metrics (LP-0MVF7KQED005TG9Z, exposed on `/metrics`):

- `quota_rolling_percent{account="...",entry="..."}` (gauge) — rolling-window quota percentage consumed.
- `quota_weekly_percent{account="...",entry="..."}` (gauge) — weekly-window quota percentage consumed.
- `quota_monthly_percent{account="...",entry="..."}` (gauge) — monthly-window quota percentage consumed.
- `quota_effective_headroom{account="...",entry="..."}` (gauge) — remaining allowance percentage across the binding (minimum) window.
- `quota_seconds_to_reset{account="...",entry="..."}` (gauge) — seconds until the account's monthly allowance resets.
- `quota_resets_at_timestamp_seconds{account="...",entry="..."}` (gauge) — Unix timestamp of the monthly allowance reset.
- `quota_surge_active{account="...",entry="..."}` (gauge) — 1 when quota-driven surge is active for the account.
- `quota_exhausted{account="...",entry="..."}` (gauge) — 1 when the account quota is exhausted.
- `quota_last_poll_timestamp_seconds{account="...",entry="..."}` (gauge) — Unix timestamp of the last successful `/v1/usage` poll.
- `quota_poll_failures_total{account="...",reason="..."}` (counter) — failed `/v1/usage` polls by account and reason (e.g. `QuotaPollError`, `ReadTimeout`).

`account` is the account key derived from the provider entry's `api_key_env` **name** (e.g. `OPENCODE_2_API_KEY`) — never the API key value; `entry` is the configured provider entry name. The same derived per-account fields (including `surge_active`/`exhausted`, `resetsAt` and `seconds_to_reset`) are also exposed in the `/events` status payload's `quota` section and on the home-page model rows, and all surfaces degrade cleanly (no quota data) until the first successful poll (LP-0MVF7KQED005TG9Z AC2/AC2b).

Example queries:
- 95th percentile token-rate across all sessions:
```promql
histogram_quantile(0.95, sum(rate(llama_token_rate_histogram_bucket[5m])) by (le))
```
- Current token-rate gauge for a specific session:
```promql
llama_token_rate_gauge{session_id="<session-id>"}
```

These metrics are best-effort and will no-op when the `prometheus_client` library is not available. They are scoped per-session to help identify high-rate sessions that might indicate a runaway generator.

Example Prometheus scrape config:

```yaml
scrape_configs:
  - job_name: 'llama-proxy'
    static_configs:
      - targets: ['localhost:8000']
```

A fully configured Prometheus instance with alert rules, data retention,
and systemd service setup is documented in [monitoring/README.md](../monitoring/README.md).

### Alerting Rules

- **Llama memory**: Warning at 75% of 90GB; critical at 90GB — `monitoring/llama_memory_alerts.yaml`.
- **Proxy 5xx errors**: Critical alert when `rate(proxy_http_errors_total{endpoint="/v1/chat/completions",status="5xx"}[5m]) > 5` for 5 minutes — `monitoring/proxy_5xx_alerts.yaml`.

A minimal Grafana dashboard JSON is included at `monitoring/grafana_llama_memory_dashboard.json` with panels for llama-server RSS, models loaded, proxy 5xx error rate, and GPU memory (GTT — where models live — plus the ~1 GiB VRAM carve-out, both from `gpu-metrics.service` via node_exporter's textfile collector).

### Deploying Prometheus and Grafana

See [monitoring/README.md](../monitoring/README.md) for step-by-step deployment
instructions covering Prometheus and Grafana binary installation, systemd user
service setup, Grafana datasource and dashboard provisioning, and
verification steps.

Grafana is deployed with one host script,
[`scripts/deploy_grafana.sh`](../scripts/deploy_grafana.sh): it installs the
pinned Grafana release, provisions the Prometheus datasource and the
`LLama Server Memory` dashboard, installs the systemd user unit, binds it to
`127.0.0.1:3000` (tailnet via `tailscale serve --tcp=3000`), generates the
admin password file at `~/.config/grafana/admin.pass`, and verifies the
result. Run `scripts/deploy_grafana.sh --check` to verify without changing
anything (`--check --allow-absent` reports an undeployed host as exit 0).

### Runbook

See [5xx Error Runbook](docs/runbook-5xx.md) for on-call investigation, remediation, and escalation steps when the `ProxyHttpErrorsHigh` alert fires.

## Model Switching Behavior

When a request specifies a model that differs from the currently loaded model:

1. The proxy stops the current llama-server
2. Starts llama-server with the new model
3. Waits for the server to be ready (up to `llama_startup_timeout` seconds)
4. Forwards the request

If loading fails, the proxy returns HTTP 503 with a `Retry-After` header:

```json
{
  "error": "model_loading",
  "message": "Failed to load model qwen2.5",
  "retry_after": 30
}
```

Clients should handle this by retrying after the specified delay.

### Crash-path safeguards

The proxy now adds bounded backend retries for transient local transport failures
(connect/read/timeout). Retry behavior is controlled by:

- `server.backend_retry_attempts`
- `server.backend_retry_base_delay_seconds`
- `server.backend_retry_max_delay_seconds`
- `server.backend_retry_jitter_ratio`

#### Adaptive Timeouts

The proxy supports adaptive timeouts that scale based on prompt size. This
prevents unnecessary timeouts for large prompts while keeping reasonable
limits for small requests.

Enable with:

- `server.llama_adaptive_timeout_enabled` (default `false`)
- `server.llama_adaptive_timeout_base_seconds` (default `60`)
- `server.llama_adaptive_timeout_per_token_seconds` (default `0.01`)
- `server.llama_request_timeout` (default `300`) — used as max timeout cap

The adaptive timeout formula is:
```
timeout = min(base + per_token * estimated_tokens, max_timeout)
```

For example, with default settings:
- Small prompt (100 tokens): `60 + 0.01 * 100 = 61s`
- Medium prompt (1000 tokens): `60 + 0.01 * 1000 = 70s`
- Large prompt (10000 tokens): `60 + 0.01 * 10000 = 160s`
- Very large prompt (25000 tokens): capped at `300s`

Token estimation uses a heuristic of ~4 bytes per token for UTF-8 text.

Concurrency pressure is controlled by `server.max_concurrent_queries` (default 4).
When the guard rejects a request, the proxy returns a 503 and increments
`backend_signals.concurrency_rejects`.

A watchdog loop monitors the backend process and, in router mode, also checks
for unhealthy worker children (for example zombie/defunct states). If a crash or
worker failure is detected, health switches to `degraded`, `backend_reachable`
becomes `false`, and router mode starts automatic self-healing.

Self-healing uses exponential backoff and is capped by:

- `server.llama_self_heal_max_attempts` (default `3`)
- `server.llama_self_heal_window_seconds` (default `300`)
- `server.llama_self_heal_backoff_base_seconds` (default `1`)
- `server.llama_self_heal_retry_after_seconds` (default `30`)

While self-healing is active, proxy requests return HTTP `503` with
`Retry-After: 30` and a machine-readable `backend_recovery_in_progress` payload.

If the backend is unavailable (either `backend_ready` is `false` or the backend
process has not been started), requests to `/v1/chat/completions` and other
completions endpoints immediately return HTTP `503` with a `backend_unavailable`
payload and `Retry-After` header, **without** attempting to connect to the
backend. This eliminates the window between a backend crash and watchdog
detection where clients would previously receive raw 500 errors.

When self-healing is not active, existing backend failure behavior is unchanged.

#### Fault-injection validation (reproducible)

Run the crash-path repro script:

```bash
cd proxy
./scripts/fault-injection-backend-crash.sh
```

Artifacts are written under `proxy/logs/fault-injection/run-<timestamp>/`.
Expected triage signatures include:

- `backend_retry path=... signal=connect_failures|read_failures|timeout_failures`
- `concurrency_reject active=... max=...`
- `watchdog detected llama-server exit code=...`
- `watchdog router restart backend_ready=...`

Use `/health` and `/admin/metrics` snapshots from the run directory to verify
readiness transitions and backend signal counters. `/health` now includes
`backend_reachable`, `self_healing_in_progress`, and `backend_recovery`.

### Router Mode (Multi-Model)

When `llama_router_mode` is enabled, the proxy launches llama-server in router mode and
preloads the embeddings model plus the configured primary model. Requests are routed
to the appropriate model without stopping the server. The router exposes management
endpoints like `GET /models` and `POST /models/load`.

#### `llama_models_max` — Choosing a value

The `llama_models_max` config option (passed as `--models-max` to llama-server)
limits how many models can be loaded concurrently in router mode. When a new model
is requested beyond this limit, llama-server evicts the least-recently-used model
(triggering an `unload_lru` event). This is normal but excessive eviction/reload
churn degrades latency.

Recommended values for common setups:

| Setup | `llama_models_max` | Rationale |
|-------|-------------------|-----------|
| **Single model** (e.g., one chat model only) | `1` | Only one model needed; no eviction risk. |
| **Dual model** (embed + one chat model, preloaded both) | `2` | Embeddings + chat model both fit without eviction. |
| **Multi-model** (3+ models, e.g., embed + several chat models) | `3`–`4` | Allows embed + 2–3 chat models. Monitor eviction rates to tune. |
| **Heavy multi-model** (5+ models with varied sizes) | `5`–`8` | Requires sufficient GPU memory. Watch for OOM or eviction churn. |

The proxy monitors llama-server logs for `unload_lru` events and emits a warning
when 3 or more evictions occur within a 5-minute rolling window. The threshold
is configurable via environment variables:

- `LLAMA_UNLOAD_LRU_WINDOW_MINUTES` — rolling window duration (default: `5`)
- `LLAMA_UNLOAD_LRU_THRESHOLD` — events that trigger a warning (default: `3`)

#### Unknown local model names are refused (autoload guard)

In router mode the proxy may forward a request's model name to llama-server,
which runs with `--models-autoload`. A name that is not a configured local
model would therefore autoload an arbitrary `models.ini` preset — a single
stray request naming `Qwen3-Coder-Next` once loaded a second 35B model that
exhausted RAM and OOM-killed the backend (LP-0MXF2VNIM008ACMI).

The proxy now refuses such a request with `HTTP 400` and logs
`Refusing local dispatch for unsanctioned local model: requested=… resolved=…
session=… endpoint=…` (so a bad client/test identifies itself on its next run).
The allow-list is the set of `llama_model` ids declared under `models:` (local
providers) plus the summarizer model; it fails open when the config declares no
`models:` at all. Unused presets should not be kept in `models.ini`, because
they are what an unsanctioned name would autoload.

If you see eviction warnings, increase `llama_models_max` or reduce the number
of concurrently used models.

### Slot Cache Retention

Slot snapshot files (`slot_*.bin`) accumulate in the directory configured by
`session_slot_save_path` (default: `slot-cache/`). A cleanup script is provided
to prevent disk-space exhaustion:

**Script:** `scripts/cleanup-slot-cache.sh`

**Default retention policy:**
- Remove slot files older than **7 days** (`--max-age-days`, default: `7`)
- Retain the **3 most recently modified** files per unique slot prefix
  (`--keep-recent`, default: `3`)
- Delete each snapshot's `.ratio.json` routing sidecar with the snapshot, and
  prune orphan sidecars whose snapshot is gone — the scan covers the cache root
  **and** any legacy per-endpoint `{host}-{port}/` subdirectories
  (LP-0MVK0E80C009HUQC, LP-0MVVI8TEU006KTOZ)
- Never delete anything newer than **1 day** (`--min-age-days`, default: `1`):
  the size rule protects recent snapshots and the orphan sweep protects recent
  sidecars, keeping them and reporting them as kept in the summary. Aged
  orphans are still pruned, and `--min-age-days 0` disables this protection
  (LP-0MVUJBFRL005VDNA)

**Usage:**

```bash
# Preview deletions without removing anything
./scripts/cleanup-slot-cache.sh --dry-run

# Run cleanup with defaults (7 days, keep 3 per prefix)
./scripts/cleanup-slot-cache.sh

# Custom retention
./scripts/cleanup-slot-cache.sh --max-age-days 14 --keep-recent 5

# Custom slot-cache directory
./scripts/cleanup-slot-cache.sh --path /custom/slot-cache-path
```

The script is idempotent and exits 0 on success. Errors (e.g., un-deletable files)
are logged as warnings without causing a non-zero exit.

**Automated cleanup (cron):**

To run the cleanup automatically every evening at 10 PM, add the following
crontab entry (run `crontab -e`):

```cron
0 22 * * * /home/rgardler/projects/llm/scripts/cleanup-slot-cache.sh >> /home/rgardler/projects/llm/logs/cleanup-slot-cache.log 2>&1
```

Adjust the path to match your repository location.

## Logging

Logs are written with time-based rotation:

**Production:** `/var/log/llama-proxy/` (if you configure logging to this directory when running under a service manager)
**Development (no root):** `./logs/` (fallback when `/var/log/llama-proxy` is not writable)

### Log Files

| File | Description | Rotation |
|------|-------------|----------|
| `proxy.log` | Proxy server logs (requests, responses, lifecycle) | Every 6 hours, 7 days retention |
| `llama-server.log` | llama-server stdout/stderr | On each restart, last 15 kept |
| `request_counts.json` | Persisted request counters (endpoint keys) | Updated periodically and on reset |
| `token_counts.json` | Persisted token counters (endpoint keys + totals) | Updated periodically and on reset |
| `provider-state.json` | Persisted provider cooldowns and usage-limit account quarantine (with the per-account quota `usage_reset_window`) (beside `proxy/.mode`, **not** in the log directory) | Rewritten atomically on each availability change; expired entries pruned; restored at startup |
| `prefill-eta-state.json` | Persisted prefill-ETA calibration snapshot: the rolling solitary/contended/cold sample windows and the reference-prompt history (beside `proxy/.mode`, **not** in the log directory) (LP-0MXRHA4W70039U80) | Rewritten atomically (throttled to one write per 30 s) as samples are recorded; restored at startup so a restart keeps `prefill_eta_calibrated`/`deadline_capacity_calibrated` true |

### Proxy Log Settings
- **Rotation**: Every 6 hours
- **Retention**: 7 days
- **Format**: `TIMESTAMP - LEVEL - MESSAGE`

**Restart-safe, single-writer logging (LP-0MVLHMAWV008EKTI).** On startup a
non-empty `proxy.log` is renamed aside to `proxy.log.YYYY-MM-DD_HHMMSS`
(named for its last write, never overwriting an existing rotated file), so a
restart archives the pre-restart window instead of risking its loss and the
new process always starts a fresh file. Only one proxy may own a log
directory: an exclusive `flock` on `proxy.lock` makes a second instance fail
fast with the holder's pid, and `start-proxy.sh` reaps a bound-less stale twin
(`reap-stale-proxy.sh`) before launching. Measurement scripts that assert log
coverage call `measure_log_coverage()` (`scripts/lib/proxy_logs.py`), which
turns an unexplained gap between adjacent files into a verdict failure. See
[docs/dev/proxy-log-lifecycle.md](../docs/dev/proxy-log-lifecycle.md).

Log entries include:
- Incoming requests (method, path, target, body preview)
- Responses (status code, body preview)
- Streaming chunks (debug level)
- Server lifecycle events

### llama-server Logs

The llama-server output is captured to `llama-server.log`. Each time the server restarts (e.g., model switch), the current log is rotated:
- `llama-server.log` → `llama-server.1.log` → `llama-server.2.log` → ...
- The last 15 log files are retained

**The log relay survives proxy restarts (LP-0MVECX47Z004LJAQ).** llama-server's
stdout/stderr are redirected **directly into `llama-server.log`** at spawn time,
so the write descriptor is owned by the backend process itself — not by a
proxy-side reader thread. A proxy-only restart therefore keeps the log flowing
even when the new proxy *adopts* the already-running backend (preserving the
warm prompt cache, LP-0MUCEFCL6001ZXYN). Previously the relay was a
proxy-owned pipe reader, which died with the old proxy and left
`llama-server.log` frozen while the pipe still had writers.

When the proxy adopts a backend spawned by a *pre-fix* proxy, the relay cannot
be re-attached (the old reader thread is gone). Instead of freezing silently
the proxy logs a **WARNING** and marks the llama log source unhealthy; restart
llama-server to restore logging. The adoption itself is preserved (no forced
restart) so the warm prompt cache is not discarded.

Log freshness is observable from `GET /health`:

| Field | Meaning |
|-------|---------|
| `llama_log_age_seconds` | Seconds since `llama-server.log` was last written (`null` when the file is absent) |
| `llama_log_source_healthy` | `false` when the relay is known broken (adopted pre-fix backend) or the log is stale with no live writer |

Prefill progress entries (`[slot:N MODEL] Processing a/b tokens (P%)`) are
recovered by a tailer over `llama-server.log`, which is restarted on adoption —
so progress logging also continues across a proxy-only restart.

View logs:
```bash
# Development logs
tail -f ./logs/proxy.log
tail -f ./logs/llama-server.log

# Production logs
tail -f /var/log/llama-proxy/proxy.log
tail -f /var/log/llama-proxy/llama-server.log

# Systemd journal
journalctl -u llama-proxy -f
```

### Web UI: per-slot log view (`/logs`)

The logs page opens on the **Slots** tab, which renders one live log section per
**active slot** (a slot is active while it is processing or still carries a
mapped dispatch session — recently finished generations stay inspectable until
the session ends). Each section has a header (slot id, session id, status) and a
live log pane streaming that slot's relevant lines from both `proxy.log` and
`llama-server.log` (lines carry a `proxy`/`llama` source badge). Sections share
equal heights so every slot is visible at once; clicking a section expands it to
fill the log area and clicking again restores the equal-height layout. The slot
list comes from the existing `/events` SSE stream, so it refreshes as slots
become active/inactive and survives a busy llama-server via the
`_last_slot_details_cache` fallback.

The unfiltered two-pane log view and the session-recording view are available
unchanged on the **All Logs** tab.

**Per-slot filtering rule** (`proxy/proxy/slot_log_filter.py`, pytest-covered in
`proxy/tests/test_slot_log_filter.py`):

- `llama-server.log` lines are attributed by their slot id marker (`id <N> |` or
  `id=<N>`, e.g. `slot update_slots: id  2 | task ...`); non-slot lines
  (`srv ...`) never match.
- `proxy.log` lines are attributed primarily by `session=<uuid>` against the
  slot's mapped dispatch session, falling back to `slot=<n>` markers. Lines
  tagged `slot=none` (session not yet assigned) or without markers are
  excluded from slot sections but remain visible on the All Logs tab.

Streaming reuses the existing `/logs/tail` SSE fan-out: the optional `slot` and
`session` query params filter a single file tail server-side
(`/logs/tail?source=llama&slot=2&session=<uuid>`), and the unfiltered
`source=proxy|llama` behaviour is unchanged when those params are omitted.

The Slots tab uses **one** SSE connection per slot —
`/logs/tail/slot?slot=<n>&session=<uuid>` — which carries both the slot's
`proxy.log` and `llama-server.log` lines, each message tagged with `source`.
Two connections per slot (plus the two raw All Logs panes and the `/events`
status stream) exhausted the browser's ~6-connections-per-origin budget, so
most slot panes never received any log output (LP-0MUJZHTCN006IZRW). The raw
All Logs panes now connect only while that tab is active, and the follow loop
streams appended lines even while counts/tokens updates are delivered
continuously (the previous fast path starved the file check during active
generation).

## TTS (Text-to-Speech) /v1/audio/speech

The proxy supports text-to-speech synthesis via the OpenAI-compatible
`/v1/audio/speech` endpoint.  Requests are forwarded to a local
[qwentts.cpp](https://github.com/ServeurpersoCom/qwentts.cpp) TTS server that
uses a quantised Qwen3-TTS model for inference on AMD ROCm / HIP hardware.

### Endpoint

```
POST /v1/audio/speech
Content-Type: application/json

{
  "model": "qwen3-tts",
  "input": "Text to convert to speech.",
  "voice": "serena",
  "response_format": "wav",
  "lang": "english"
}
```

**Request fields**

| Field | Required | Description |
|-------|----------|-------------|
| `model` | Yes | Model identifier (passed through to tts-server) |
| `input` | Yes | Text to synthesise (must be non-empty) |
| `voice` | No | Speaker voice (see pre-registered voices below; omit for default) |
| `response_format` | No | Output format (currently only `wav` is supported) |
| `lang` | No | Language hint (e.g. `"english"` or `"chinese"`); passed through to the TTS backend without validation. When absent, the backend uses its startup default (`--lang`). |

> **Voice validation:** The proxy validates the `voice` field against the
> list of known voices (fetched from the TTS server and cached with a 5-minute
> TTL). If the requested voice is not in the list, the proxy falls back to
> `vivian` and adds a standard HTTP `Warning` header (RFC 7234, code 299) to
> the response, e.g.:
> `Warning: 299 proxy "voice='alloy' not recognized, using default 'vivian'"`
> When no `voice` field is provided the request is passed through unchanged.

**Pre-registered voices**

The proxy uses the **custom_voice** variant of the Qwen3-TTS model,
which includes 9 built-in speakers:

| Voice | Dialect |
|---|---|
| `serena` | standard |
| `vivian` | standard |
| `uncle_fu` | standard |
| `ryan` | standard |
| `aiden` | standard |
| `ono_anna` | standard |
| `sohee` | standard |
| `eric` | sichuan_dialect |
| `dylan` | beijing_dialect |

List available voices at any time via the proxy:

```bash
curl http://localhost:8000/v1/voices
```

This returns:

```json
{
  "voices": [
    {"name": "serena", "kind": "speaker"},
    {"name": "vivian", "kind": "speaker"},
    ...
  ]
}
```

**Creating new voices (voice cloning)**

The custom_voice model does not support registering new voices via API —
the 9 pre-registered speakers above are fixed. To clone a voice from a
reference audio clip, you need to switch to the **base** variant of the
model instead. The base model supports zero-shot voice cloning via the
`qwen-tts` CLI:

```bash
# Clone a voice from a reference WAV + transcript
cd qwentts.cpp
./qwen-tts \
  --model models/qwen-talker-1.7b-base-Q8_0.gguf \
  --codec models/qwen-tokenizer-12hz-Q8_0.gguf \
  --ref-wav /path/to/reference.wav \
  --ref-text /path/to/transcript.txt \
  --lang English \
  -o cloned.wav < prompt.txt
```

For the proxy route, if you need voice cloning, swap the model in
`config.yaml` (`tts_model_path`) to the base variant and the tts-server
will accept new voice registrations via:

```bash
POST /v1/voices
Content-Type: application/json

{
  "name": "my_cloned_voice",
  "wav_b64": "<base64-encoded WAV>",
  "text": "Transcript of the reference audio"
}
```

Then use it like any other voice: `"voice": "my_cloned_voice"`.

**Response**  
- **Success (200):** Audio file with `Content-Type: audio/wav` (24 kHz, mono, 16-bit PCM WAV).
- **Error (400):** Missing or empty `input`, missing `model`, or empty body.
- **Error (502):** TTS server is unreachable, timed out, or returned an HTTP error.
  All 502 responses use a structured JSON error format:

  .. code-block:: json

      {
          "error": {
              "type": "tts_error",
              "code": "tts_server_unreachable",
              "message": "User-friendly description with actionable guidance."
          },
          "status": 502,
          "path": "/v1/audio/speech"
      }

  Error codes:

  - ``tts_server_unreachable`` — The TTS server process is not running or
    not accessible on the configured host/port.
  - ``tts_server_timeout`` — The TTS server did not respond within
    ``tts_timeout_seconds``.  The message includes the timeout duration
    and suggests next steps.
  - ``tts_server_error`` — The TTS server returned an HTTP error response.
    When available, the payload includes a ``root_cause`` field with the
    backend's own error body for debugging.

### Curl Examples

```bash
# Basic usage
curl -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-tts",
    "input": "Hello, this is a test of the text-to-speech system.",
    "voice": "serena"
  }' \
  --output speech.wav

# With different voice
curl -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-tts",
    "input": "The quick brown fox jumps over the lazy dog.",
    "voice": "dylan",
    "response_format": "wav"
  }' \
  --output fox.wav
```

### Configuration

The TTS server is configured under the `server:` section of `config.yaml`:

| Key | Default | Description |
|-----|---------|-------------|
| `tts_server_host` | `localhost` | Host the tts-server listens on |
| `tts_server_port` | `8081` | Port the tts-server listens on |
| `tts_start_script` | `proxy/scripts/start-qwentts.sh` | Path to the startup script |
| `tts_model_path` | `""` (auto-detect) | Talker LM GGUF path |
| `tts_codec_path` | `""` (auto-detect) | Codec / tokenizer GGUF path |
| `tts_enabled` | `true` | Set to `false` to skip TTS server startup |
| `tts_timeout_seconds` | `30` | Timeout in seconds for TTS server requests |

### Lifecycle

The TTS server lifecycle is managed by the proxy:

- **Startup:** Started asynchronously alongside llama-server during proxy
  `lifespan()` startup.  The proxy waits up to 30 seconds for the TTS server
  to become reachable on its configured port.
- **Zombie cleanup (pre-start):** Before spawning a new TTS server,
  `start_tts_server()` kills any process already holding the TTS port
  (default `8081`) via `_kill_process_on_port()`.  Port-to-PID detection uses
  `ss -ltnp`, falling back to `fuser` and `/proc/net/tcp`.  This cleans up
  orphaned `tts-server` processes left behind by crashed (SIGKILL) or
  uncleanly-shutdown proxy instances, so restarts never accumulate zombies.
- **Spawn verification:** After spawning, `start_tts_server()` verifies the
  process stays alive for 0.5 s.  If it exits immediately (e.g. the port was
  still held and `start-qwentts.sh` exited with code 1), the function returns
  `None` instead of a dead process handle, so the watchdog/health probes never
  trust a process that failed to bind its port.
- **Shutdown:** Stopped gracefully (SIGTERM, 30 s timeout, then SIGKILL) during
  proxy shutdown, before llama-server is stopped.
- **`start-proxy.sh --restart`:** Kills TTS processes by name — both the
  `start-qwentts.sh` wrapper (`pkill -f 'qwentts'`) and the `tts-server` binary
  (`pkill -f 'tts-server'`) — with a SIGTERM phase followed by a SIGKILL
  fallback, so both wrapper and binary are reliably terminated before the
  proxy restarts.
- **Health checks:** Probed automatically on the configured port before
  marking the server as ready.

### Building the TTS Server

The TTS server is built from the `qwentts.cpp` submodule:

```bash
# Prerequisites — ROCm / HIP SDK installed, gfx1151-capable GPU
cd qwentts.cpp
cmake -B build \
  -DGGML_HIP=ON \
  -DAMDGPU_TARGETS=gfx1151
cmake --build build -j$(nproc)

# Binaries are placed in build/bin/
ls build/bin/tts-server  # the server binary
```

*See `qwentts.cpp/BUILD_NOTES.md` for the exact build flags used on this machine.*

### Models

GGUF-quantised models are downloaded from
[Serveurperso/Qwen3-TTS-GGUF](https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF)
and placed in `qwentts.cpp/models/`:

- **Talker LM:** `qwen-talker-1.7b-customvoice-Q8_0.gguf` (~1.9 GB, 1.7B params, Q8_0 quant)
- **Codec / Tokenizer:** `qwen-tokenizer-12hz-Q8_0.gguf` (~278 MB)

The startup script auto-detects model files in `qwentts.cpp/models/` unless
`tts_model_path` / `tts_codec_path` are explicitly set in `config.yaml`.

### Integration Tests

End-to-end integration tests that exercise a live tts-server are located in:

```
pytest proxy/tests/test_tts_integration.py -v
```

These tests are **automatically skipped** when the tts-server is not running
(default port `localhost:8081`).  To run them:

1. Start the proxy (which starts the tts-server): `bash proxy/scripts/start-proxy.sh`
2. In another terminal: `pytest proxy/tests/test_tts_integration.py -v`

Alternatively, start the tts-server directly:

```bash
bash proxy/scripts/start-qwentts.sh --port 8081
```

## Troubleshooting

### Server won't start
1. Check if port 8000 is in use: `lsof -i :8000`
2. Check logs: `journalctl -u llama-proxy -n 50`
3. Verify config syntax: `python -c "import yaml; yaml.safe_load(open('config.yaml'))"`

### Model fails to load
1. Test start script manually: `/home/rgardler/projects/llm/start-llama.sh qwen`
2. Check llama-server port: `lsof -i :8080`
3. Increase `llama_startup_timeout` in config

### Remote API errors
1. Verify API key is set: `echo $OPENAI_API_KEY`
2. Check endpoint URL in config
3. Review proxy logs for error details

### TTS server won't start
1. Check the TTS server port: `lsof -i :8081`
2. Verify the tts-server binary exists: `ls -la qwentts.cpp/tts-server`
3. Start the TTS server manually and check output:
   ```bash
   bash proxy/scripts/start-qwentts.sh --port 8081
   ```
4. Verify GPU is accessible: `rocm-smi` (should list gfx1151)
5. Review proxy logs for TTS-specific errors: `tail -f ./logs/proxy.log | grep -i tts`

### TTS server starts but health check fails
1. Verify correct port: `curl -X POST http://localhost:8081/v1/audio/speech -H "Content-Type: application/json" -d '{"model":"test","input":"ping"}'`
2. Check for port conflicts with other services (llama-server uses :8080)
3. Increase `startup_timeout` if the model takes longer than 30 s to load on GPU

### Audio response is garbled or silent
1. Verify WAV header: `head -c 44 speech.wav | xxd | head -5` (should start with `RIFF`)
2. Ensure the output file is opened in binary mode: `--output speech.wav`
3. Custom_voice model has 9 pre-registered speakers (`serena`, `vivian`, `uncle_fu`, `ryan`, `aiden`, `ono_anna`, `sohee`, `eric`, `dylan`) — pass `voice` to select one.
4. Check sample rate: `ffprobe speech.wav` (expected: 24000 Hz, mono, 16-bit PCM)

## Testing

The project includes end-to-end tests using Playwright to verify the Web UI and SSE functionality.

### Python tests (pytest)

The proxy backend includes Python tests. To run them from the `proxy` folder:

```bash
# from repository root
cd proxy
source .venv/bin/activate   # if you have a virtualenv
# or create one: python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest
```

Some integration tests expect a local proxy/llama-server to be running (see test files for details).

### Setup

```bash
# Install test dependencies
npm install

# Install Playwright browsers
npx playwright install chromium
```

> **`node_modules` must never be committed.** The implement framework
> auto-symlinks the main checkout's `node_modules` into worktrees, so inside a
> worktree `proxy/node_modules` is a symlink to the main checkout's dependency
> tree (running `npm install` there writes through to the main checkout).
> It was accidentally committed four times as a broken self-referential
> symlink, which breaks `npm install` and Playwright in `proxy/`; it is
> git-ignored at the repo root (`.gitignore`) and in `proxy/.gitignore` and is
> guarded by `tests/test_no_tracked_dependency_symlinks.py` (LP-0MV81ZIL8008RS9J).
> To obtain a fresh dependency tree in the main checkout:
>
> ```bash
> rm -rf proxy/node_modules && cd proxy && npm install
> ```

### Running Tests

```bash
# Run all tests
npx playwright test

# Run specific test file
npx playwright test status-bar.spec.js

# Run tests matching a pattern
npx playwright test --grep "SSE"

# Run with headed browser (visible)
npx playwright test --headed

# Run diagnostic tests
npx playwright test diagnostic.spec.js
```

### Test Coverage

The test suite covers:

- **Status bar elements** - Verifies IDs and initial state
- **SSE connection** - Confirms EventSource connects to `/events`
- **SSE initial status** - Validates initial status message is received
- **Model switch via API** - Tests that external API calls trigger UI updates via SSE
- **Load Model button** - Tests UI button triggers status updates
- **API passthrough tests** - Tests model switching when using test buttons
- **Slot Status** - Verifies slot cards render with correct status colors and identifiers, and update when SSE delivers new slot data

## Architecture

```
┌─────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   Client    │────▶│  LLama Proxy    │────▶│  llama-server   │
│             │     │  (port 8000)    │     │  (port 8080)    │
└─────────────┘     └────────┬────────┘     └─────────────────┘
                             │
                             │              ┌─────────────────┐
                             └─────────────▶│  OpenAI API     │
                                            └─────────────────┘
                                            ┌─────────────────┐
                                            │  Anthropic API  │
                                            └─────────────────┘
```

### Internal Module Structure

The proxy server (`proxy/proxy/`) has been refactored from a monolithic `server.py`
into a modular composition:

| Module | Responsibility |
|--------|---------------|
| `server.py` | Bootstrap, composition wiring, module-level globals, lifespan, `main()` |
| `router.py` | Core proxy routing (`proxy_to_local`, `proxy_to_remote`) and request/response logging (`log_request`, `log_response`, `log_response_chunk`) |
| `handlers.py` | HTTP route handlers (FastAPI APIRouter) — `/health`, `/v1/models`, `/metrics`, `/admin/*` |
| `lifecycle.py` | Model lifecycle orchestration, model loading, refcounting, background loads, router-model loading |
| `backend_health.py` | Backend recovery, self-healing, watchdog monitoring, worker-health checks, router model health monitoring |
| `session.py` | Session coordination, delta/fallback/single-flight, restore signal detection, `ContentOnlyConsoleHandler` |
| `observability.py` | Backend signal counters, SSE client sets (`sse_clients`, `log_tail_clients`), persistence loops |
| `metrics.py` | Prometheus metrics helpers (gauges, counters, exposition format) |
| `ui.py` | Web UI endpoints (dashboard at `/`, log viewer at `/logs`, SSE streaming) |
| `templates/` | HTML template files for Web UI (`index.html`, `view_logs.html`) |
| `session_manager.py` | Core session manager class (session create/lookup/expiry) |

Each module uses a lazy `_srv()` import pattern to access `server.py` module-level
state without circular imports. Backward-compatibility re-exports in `server.py`
preserve existing test imports.

## License

See repository root for license information.
