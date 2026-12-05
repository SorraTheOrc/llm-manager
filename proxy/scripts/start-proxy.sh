#!/usr/bin/env bash
set -euo pipefail

# Start the proxy application
# Usage: ./scripts/start-proxy.sh [--restart] [--keep-llama-server] [--reason "<text>"] [--verbose] [--use-env-keys] [--foreground] [--log-file <path>] [--check-prometheus-client] [uvicorn-args...]
#
# The script is launch-directory independent: it resolves its own location,
# `cd`s to the proxy root and resolves `.venv` absolutely, so it can be run from
# the repository root, a worktree root or the proxy directory. It then Fails
# closed if `prometheus_client` does not resolve to the installed distribution
# (LP-0MXAB72LA0041NM3): `python -m` prepends the working directory to sys.path,
# so the tracked pytest stub <checkout>/prometheus_client.py could otherwise
# shadow the real package and make /metrics serve a fixed fake payload while
# `up` stayed 1 (blank llama_slots_busy -> GPU usage unmeasurable, all proxy
# alerts dead).
#
# Flags:
#   --check-prometheus-client
#               Run only the prometheus_client import-resolution preflight,
#               print the resolved path and exit (no port/process/API-key work).
#               Used to verify a launch from any directory is clean.
#   --foreground
#               Blocking `exec` of uvicorn for interactive debugging. DEFAULT:
#               validate, then detach uvicorn into its own session with stdio in
#               a log file, print one handoff line and exit 0 — a launcher killed
#               by an agent tool-call timeout can then no longer take the server
#               down (LP-0MVGT0E6W000Q8CY). Unattended callers may instead set
#               START_PROXY_FOREGROUND=1.
#   --log-file <path>
#               Detached server's stdout/stderr. DEFAULT (no flag): a
#               per-invocation file in `$LLAMA_PROXY_STARTUP_LOG_DIR` (default
#               /tmp) named `proxy-startup-<UTC>-<pid>.log`, with
#               `proxy-startup.log` kept as a symlink to the newest one, so a
#               later run (or a test suite) can never overwrite the startup log
#               of an earlier incident (LP-0MVZ810NG008A3EW D3). An explicit
#               `--log-file` is used verbatim.
#   --restart   Kill all running proxy/llama-server/TTS processes before starting
#   --reason    Restart reason echoed into the new process's startup log
#               (LP-0MVAPNC2900145RH; flag > LLAMA_PROXY_RESTART_REASON >
#               `manual (no reason provided)`).
#   --keep-llama-server
#               Proxy-only restart: preserve the co-located llama-server so its
#               warm KV / prompt cache survives (LP-0MUCEFCL6001ZXYN). With
#               --restart and no explicit flag, llama-server is preserved
#               automatically when its recorded signature matches the effective
#               config; it is restarted when the local-backend config actually
#               changes. The signature hashes the merged config (the base alone
#               since the mode overlays were removed, LP-0MVDT94F0003VHUA AC4)
#               via the shared merged_config_sha256 helper
#               (LP-0MUJRVYQH002IEHW); pre-upgrade raw-file-hash signatures
#               mismatch once and conservatively restart llama-server.
#   --verbose   Enable verbose per-chunk SSE logging (STREAM CHUNK lines at INFO level)
#   --use-env-keys
#               Keep the environment's provider API keys even when they
#               DISAGREE with ~/.pi/agent/auth.json. Stale-key detection is
#               fail-closed by default: a mismatch refuses to start, so a
#               rotated auth.json can never be silently ignored. Unattended
#               restart paths (herdr/agent-spawned) cannot pass flags, so they
#               may instead set LLAMA_PROXY_USE_ENV_KEYS=1. This flag is
#               consumed here and never forwarded to uvicorn
#               (LP-0MVF7DRMK001NHT8).
#
# Detached launch contract (LP-0MVGT0E6W000Q8CY): by default every
# pre-launch check (port free, provider API keys resolved, config readable,
# restart/cleanup) runs synchronously; then uvicorn is launched in its own
# session with stdout/stderr in the log file, one handoff line is printed
# (child PID, log path, curl /health command) and the script exits 0. Startup
# failures AFTER the handoff (bind errors, model load, import errors) appear
# only in the log — the exit code cannot report them, so callers MUST poll
# /health instead of relying on the launcher's status. Never run in the
# foreground under an agent tool call: a tool-call timeout SIGKILLs the whole
# process group, taking uvicorn down with it; use `--foreground` only for an
# interactive terminal session.
#
# Automatically resolves required API keys from:
#   1. Environment variables (already set) — verified against auth.json; a
#      stale value refuses startup unless --use-env-keys /
#      LLAMA_PROXY_USE_ENV_KEYS=1 is given
#   2. ~/.pi/agent/auth.json as fallback
#
# Every resolved provider key is logged as an 8-character fingerprint only;
# a full key is never printed (LP-0MVF7DRMK001NHT8).

# LP-0MXAB72LA0041NM3: resolve the script/checkout root FIRST and make every
# path below launch-directory independent. `python -m uvicorn` prepends the
# *working directory* to sys.path, so launching from the checkout root put the
# tracked pytest stub <checkout>/prometheus_client.py ahead of the installed
# package. That silently turned /metrics into a fixed fake payload (blank
# llama_slots_busy -> GPU usage "unknown" for a day) while `up` stayed 1. A
# cwd-relative `.venv` was the other half of the bug: it only resolved when the
# script happened to be invoked from the proxy directory.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# Normalise cwd: `python -m` prepends cwd to sys.path, so the cwd must be the
# proxy directory (which has no prometheus_client.py stub), never the checkout
# root. Does not affect the cwd the operator started in beyond path arguments.
cd "$REPO_ROOT"

VENV_DIR="$REPO_ROOT/.venv"
VENV_PY="$VENV_DIR/bin/python3"
VENV_ACTIVATE="$VENV_DIR/bin/activate"
PY_BIN=""

# Prefer venv python if present, fall back to system python3, then python
if [ -x "$VENV_PY" ]; then
  PY_BIN="$VENV_PY"
elif [ -x "$VENV_DIR/bin/python" ]; then
  PY_BIN="$VENV_DIR/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PY_BIN="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
  PY_BIN="$(command -v python)"
else
  echo "Error: no Python interpreter found. Please install Python 3 or create a .venv." >&2
  exit 1
fi

# Source venv activate if present (this keeps behavior consistent for users)
if [ -f "$VENV_ACTIVATE" ]; then
  # shellcheck source=/dev/null
  source "$VENV_ACTIVATE"
fi

# Set PYTHONPATH if not set (REPO_ROOT is the proxy package root)
if [ -z "${PYTHONPATH:-}" ]; then
  export PYTHONPATH="$REPO_ROOT"
  echo "Notice: PYTHONPATH not set, defaulting to repo root: $REPO_ROOT" >&2
fi

# Determine port: default 8000 unless overridden by --port or PROXY_PORT/PORT env var
PORT="${PROXY_PORT:-${PORT:-8000}}"
RESTART=0
VERBOSE=0
KEEP_LLAMA_SERVER=0
RESTART_REASON=""
# LP-0MVF7DRMK001NHT8: stale-key detection is fail-closed by default. The
# opt-out is either the --use-env-keys flag or LLAMA_PROXY_USE_ENV_KEYS=1
# (unattended restarts cannot pass flags).
USE_ENV_KEYS=0
if [ "${LLAMA_PROXY_USE_ENV_KEYS:-}" = "1" ]; then
  USE_ENV_KEYS=1
fi
# LP-0MVGT0E6W000Q8CY: the launch is detached by default so a killed launcher
# (e.g. an agent tool-call timeout SIGKILLing the process group) cannot take the
# server down with it. --foreground (or START_PROXY_FOREGROUND=1 for unattended
# callers that cannot pass flags) restores the blocking `exec` behaviour.
FOREGROUND=0
if [ "${START_PROXY_FOREGROUND:-}" = "1" ]; then
  FOREGROUND=1
fi
# LP-0MXAB72LA0041NM3: --check-prometheus-client runs only the import-resolution
# preflight (printing the resolved prometheus_client path) and exits, without
# touching ports, processes or the API-key checks. Used by the regression test
# that replays a launch from the checkout root.
CHECK_PROMETHEUS=0
# Directory holding the default per-invocation startup log (D3). Tests and
# operators can point it elsewhere without passing --log-file.
DETACH_LOG_DIR_DEFAULT="${LLAMA_PROXY_STARTUP_LOG_DIR:-/tmp}"
DETACH_LOG_FILE="$DETACH_LOG_DIR_DEFAULT/proxy-startup.log"
# LP-0MVZ810NG008A3EW D3: an explicit --log-file is written verbatim; the
# DEFAULT path is per-invocation (see the detach block) so one run can never
# clobber another run's startup log.
DETACH_LOG_FILE_EXPLICIT=0
UVICORN_ARGS=()
prev=""
for arg in "$@"; do
  if [ "$prev" = "--reason" ]; then
    # --reason <text>: consumed here, never forwarded to uvicorn
    RESTART_REASON="$arg"
    prev=""
  elif [ "$prev" = "--log-file" ]; then
    # --log-file <path>: consumed here, never forwarded to uvicorn
    DETACH_LOG_FILE="$arg"
    DETACH_LOG_FILE_EXPLICIT=1
    prev=""
  elif [ "$prev" = "--port" ] || [ "$prev" = "-p" ]; then
    PORT="$arg"
    UVICORN_ARGS+=("--port" "$arg")
    prev=""
  else
    case "$arg" in
      --port=*)
        PORT="${arg#*=}"
        UVICORN_ARGS+=("$arg")
        ;;
      --port)
        prev="--port"
        ;;
      -p)
        prev="-p"
        ;;
      --restart)
        RESTART=1
        ;;
      --reason)
        prev="--reason"
        ;;
      --reason=*)
        RESTART_REASON="${arg#*=}"
        ;;
      --foreground)
        # LP-0MVGT0E6W000Q8CY: keep today's blocking `exec` for interactive
        # debugging. Consumed here — uvicorn rejects unknown CLI flags.
        FOREGROUND=1
        ;;
      --log-file)
        prev="--log-file"
        ;;
      --log-file=*)
        DETACH_LOG_FILE="${arg#*=}"
        DETACH_LOG_FILE_EXPLICIT=1
        ;;
      --keep-llama-server)
        # LP-0MUCEFCL6001ZXYN: proxy-only restart — preserve the co-located
        # llama-server so its warm KV / prompt cache survives.
        KEEP_LLAMA_SERVER=1
        ;;
      --use-env-keys)
        # LP-0MVF7DRMK001NHT8 AC3: explicit opt-out of fail-closed stale-key
        # detection. Consumed here — uvicorn rejects unknown CLI flags.
        USE_ENV_KEYS=1
        ;;
      --check-prometheus-client)
        # LP-0MXAB72LA0041NM3: run only the import-resolution preflight and exit.
        CHECK_PROMETHEUS=1
        ;;
      --verbose)
        # Enable verbose per-chunk SSE logging (STREAM CHUNK lines at INFO
        # level). Consumed here rather than passed to uvicorn, which rejects
        # unknown CLI flags (LP-0MS9GAN2P002NR4M).
        VERBOSE=1
        ;;
      *)
        UVICORN_ARGS+=("$arg")
        ;;
    esac
  fi
done

# Translate --verbose into the env var read by proxy/utils.setup_logging
if [ "$VERBOSE" -eq 1 ]; then
  export LLAMA_PROXY_VERBOSE=1
  echo "Verbose mode enabled: per-chunk SSE logging at INFO level" >&2
fi

# ---------------------------------------------------------------------------
# prometheus_client import guard (LP-0MXAB72LA0041NM3 AC2)
# ---------------------------------------------------------------------------
# cwd is normalised to REPO_ROOT above, but a polluted PYTHONPATH could still
# shadow the installed package with a single-file module. Fail closed here —
# before any restart or port mutation — so a proxy can never start serving the
# stub's fixed /metrics payload while `up` reports 1 and every proxy alert is
# silently dead. The guard prints the resolved path on success so a deploy can
# record which file is actually serving /metrics.
_prometheus_guard_check() {
  # The guard module ships with the proxy package. A sandboxed copy of this
  # script that mirrors only the helpers it exercises will not have it; a real
  # checkout always does (and proxy/server.py imports it in the lifespan, so a
  # proxy cannot start without it either). Skip with a notice in that case.
  if [ ! -f "$REPO_ROOT/proxy/prometheus_guard.py" ]; then
    echo "Notice: prometheus_client import guard unavailable; skipping preflight." >&2
    return 0
  fi
  # Fail closed on a *shadowing* module (the repo-root stub): that is what makes
  # /metrics serve a fixed fake payload while `up` stays 1. Honest absence (the
  # client is not installed) is not fake data — /metrics then says metrics are
  # disabled, and the monitoring/metrics_health_alerts.yaml alert fires because
  # llama_slots_busy is absent while the target is up. Requiring the dependency
  # here would break sandboxed launches with an isolated HOME, so absence is a
  # loud warning, not a refusal.
  #
  # Invoke the guard as a FILE, not `python -m proxy.prometheus_guard`: the `-m`
  # form imports proxy/__init__.py -> server.py -> httpx, so a sandbox or a
  # partially provisioned interpreter would crash the guard itself. The file is
  # stdlib-only and never imports the proxy package.
  local guard_rc=0
  "$PY_BIN" "$REPO_ROOT/proxy/prometheus_guard.py" || guard_rc=$?
  if [ "$guard_rc" -eq 0 ]; then
    return 0
  fi
  if [ "$guard_rc" -ne 2 ]; then
    # Not a shadow verdict (2): the guard itself could not run (e.g. a missing
    # stdlib dependency in a minimal interpreter). Continue — the server
    # lifespan guard still fails closed on a shadow in a real deployment.
    echo "WARNING: prometheus_client preflight could not run (exit $guard_rc); continuing." >&2
    return 0
  fi
  echo "ERROR: refusing to start — prometheus_client resolved to a shadowing module, not the installed distribution." >&2
  echo "The proxy would otherwise serve a fake /metrics payload: every proxy" >&2
  echo "alert and the GPU-workload recording rule would silently go dark." >&2
  echo "Fix one of:" >&2
  echo "  - launch through this script (it normalises the working directory)," >&2
  echo "  - remove any prometheus_client.py stub from the working directory or PYTHONPATH," >&2
  echo "  - install the declared dependency: $PY_BIN -m pip install -r $REPO_ROOT/requirements.txt" >&2
  return 1
}

_prometheus_guard_check || exit 1
if [ "$CHECK_PROMETHEUS" -eq 1 ]; then
  exit 0
fi

# Ports used by backend services (llama-server on 8080, TTS on 8081)
LLAMA_PORT=8080
TTS_PORT=8081

# ---------------------------------------------------------------------------
# Port helpers
# ---------------------------------------------------------------------------

# _port_in_use <port>  ->  0 if in use, 1 if free
_port_in_use() {
  local port="$1"
  if command -v ss >/dev/null 2>&1; then
    ss -ltn | awk '{print $4}' | grep -Eq ":$port$|\.$port$"
  elif command -v netstat >/dev/null 2>&1; then
    netstat -ltn 2>/dev/null | awk '{print $4}' | grep -Eq ":$port$|\.$port$"
  else
    "$PY_BIN" -c "
import socket, sys
s = socket.socket()
s.settimeout(0.5)
try:
    s.connect(('127.0.0.1', $port))
except Exception:
    sys.exit(1)
else:
    sys.exit(0)
" 2>/dev/null
  fi
}

# _wait_for_port_release <port> [timeout]  ->  0 on success, 1 on timeout
# Polls until the port is free (ECONNREFUSED), with a default 10s timeout.
_wait_for_port_release() {
  local port="$1"
  local timeout="${2:-10}"
  local deadline
  deadline="$(python3 -c "import time; print(time.monotonic() + $timeout)")"
  while true; do
    local now
    now="$(python3 -c "import time; print(time.monotonic())")"
    if python3 -c "import sys; sys.exit(0 if $now > $deadline else 1)" 2>/dev/null; then
      return 1  # timeout
    fi
    if ! _port_in_use "$port"; then
      return 0  # port is free
    fi
    sleep 0.5
  done
}

# _kill_matching <signal> <extended-regexp>
#
# Signal every process whose full command line matches <extended-regexp>,
# EXCEPT this launcher, its parent and any other copy of this script.
#
# LP-0MVZ810NG008A3EW D2: `pkill -f '<pattern>'` matches the CALLER's argv too,
# so a restart invoked with `--reason "... forced llama-server restart"`
# SIGTERMed the launcher itself (exit 143, before the start phase) and left the
# proxy down. Filtering by pid as well as by command line keeps the fix
# independent of what an operator happens to put in --reason. `pgrep` never
# matches itself, so only the ancestors and script copies need excluding.
_kill_matching() {
  local signal="$1" pattern="$2" pid cmdline
  local -a matches=() targets=()

  if ! command -v pgrep >/dev/null 2>&1; then
    echo "Warning: pgrep not available; cannot stop processes matching '$pattern'." >&2
    return 0
  fi

  while IFS= read -r pid; do
    [ -n "$pid" ] || continue
    matches+=("$pid")
  done < <(pgrep -f -- "$pattern" 2>/dev/null || true)

  for pid in ${matches[@]+"${matches[@]}"}; do
    # Never signal ourselves or our parent (a wrapper shell may carry the
    # pattern in its own argv as well).
    [ "$pid" = "$$" ] && continue
    [ "$pid" = "$PPID" ] && continue
    cmdline=""
    if [ -r "/proc/$pid/cmdline" ]; then
      cmdline="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)"
    fi
    case "$cmdline" in
      *start-proxy.sh*) continue ;;
    esac
    targets+=("$pid")
  done

  [ "${#targets[@]}" -eq 0 ] && return 0

  if command -v xargs >/dev/null 2>&1; then
    # `xargs kill` runs the external kill(1), not the shell builtin, so a test
    # harness can intercept it through PATH and no signal escapes the match set.
    printf '%s\n' "${targets[@]}" | xargs -r kill -s "$signal" 2>/dev/null || true
  else
    for pid in "${targets[@]}"; do
      kill -s "$signal" "$pid" 2>/dev/null || true
    done
  fi
}

# --restart: kill all running proxy-related processes before starting
if [ "$RESTART" -eq 1 ]; then
  # LP-0MVAPNC2900145RH: resolve the restart reason (--reason flag beats
  # LLAMA_PROXY_RESTART_REASON env, which beats the default) and export it so
  # the new server process can echo it into its startup log right before the
  # `Starting LLama Proxy Server` marker.
  RESTART_REASON="${RESTART_REASON:-${LLAMA_PROXY_RESTART_REASON:-manual (no reason provided)}}"
  export LLAMA_PROXY_RESTART_REASON="$RESTART_REASON"
  echo "Restart requested: stopping running proxy services..."
  echo "Restart reason: $RESTART_REASON"

  # LP-0MUCEFCL6001ZXYN: decide whether to preserve the co-located
  # llama-server. A proxy-only restart (unchanged local backend config) must
  # keep it running so the warm KV / prompt cache survives; a genuine
  # model/parallel change must restart it.
  KEEP_LLAMA=0
  if [ "$KEEP_LLAMA_SERVER" -eq 1 ]; then
    KEEP_LLAMA=1
  else
    _sig_sha=""
    _restart_cfg="$REPO_ROOT/config.yaml"
    # LP-0MUJRVYQH002IEHW: hash the MERGED config (base + overlay) via the
    # shared canonical helper — NOT the raw file — so a base-only
    # local-backend change (e.g. local_model_ctx_size, llama_server_port)
    # also changes the signature and forces a llama-server restart. With the
    # mode axis removed (LP-0MVDT94F0003VHUA AC4) the effective config is
    # the base alone. An empty hash (Python unavailable / helper failure)
    # means "do not preserve".
    _restart_sha="$("$PY_BIN" -c "
import sys
sys.path.insert(0, '$REPO_ROOT/proxy')
from config_merge import merged_config_sha256
print(merged_config_sha256('$REPO_ROOT/config.yaml', '$_restart_cfg'))
" 2>/dev/null || true)"
    _sig_file="$REPO_ROOT/.llama_server_signature.json"
    if [ -f "$_sig_file" ] && [ -n "$_restart_sha" ]; then
      _sig_sha="$("$PY_BIN" -c "import json,sys; print(json.load(open(sys.argv[1])).get('config_sha256',''))" "$_sig_file" 2>/dev/null || true)"
    fi
    if [ -n "$_sig_sha" ] && [ "$_sig_sha" = "$_restart_sha" ]; then
      KEEP_LLAMA=1
    fi
  fi

  if [ "$KEEP_LLAMA" -eq 1 ]; then
    echo "Preserving running llama-server (unchanged local backend config)."
  fi

  # Phase 1: graceful SIGTERM.
  #
  # LP-0MVZ810NG008A3EW D2: never use a bare `pkill -f '<pattern>'` here. The
  # launcher's own argv can contain the pattern — a `--reason` text such as
  # "... forced llama-server restart" made the launcher SIGTERM itself (exit
  # 143, mid phase 1), leaving the proxy stopped and the backend dying. The
  # helper above filters this process, its parent and any copy of this script
  # out of the match set before signalling (same failure family as
  # LP-0MS9LJIAE008Q3AK's os.killpg broadcast).
  _kill_matching TERM 'uvicorn proxy\.server'
  if [ "$KEEP_LLAMA" -eq 0 ]; then
    _kill_matching TERM 'llama-server'
  fi
  _kill_matching TERM 'qwentts'
  _kill_matching TERM 'tts-server'
  sleep 3

  # Phase 2: force-kill any survivors (graceful shutdown may hang — e.g.,
  # asyncio tasks that don't cancel cleanly leaving a zombie process).
  _kill_matching KILL 'uvicorn proxy\.server'
  if [ "$KEEP_LLAMA" -eq 0 ]; then
    _kill_matching KILL 'llama-server'
  fi
  _kill_matching KILL 'qwentts'
  _kill_matching KILL 'tts-server'
  sleep 2

  # Phase 3: fuser fallback — kill any leftover processes holding our ports.
  #
  # LP-0MW3PLEH8008O4I7: this is the only phase that kills by *port* instead of
  # by a selected process identity, so it signals whatever happens to hold the
  # port — including a live backend this process does not supervise. Phases 1-2
  # match on the command line and can be sandboxed with a `pgrep` stub; this
  # phase cannot, so a sandboxed/CI run sets START_PROXY_PORT_KILL_DISABLED=1
  # and it is skipped with a notice. The default (unset) keeps the production
  # behaviour unchanged.
  if [ "${START_PROXY_PORT_KILL_DISABLED:-0}" = "1" ]; then
    echo "Port-kill fallback disabled by START_PROXY_PORT_KILL_DISABLED=1."
  elif command -v fuser >/dev/null 2>&1; then
    if [ "$KEEP_LLAMA" -eq 0 ]; then
      fuser -k "$LLAMA_PORT/tcp" 2>/dev/null || true
    fi
    fuser -k "$TTS_PORT/tcp" 2>/dev/null || true
  fi

  # Phase 4: wait until all ports are confirmed free (blocking, up to 10s each)
  failed=0
  if [ "$KEEP_LLAMA" -eq 0 ] && ! _wait_for_port_release "$LLAMA_PORT"; then
    echo "Warning: llama-server port $LLAMA_PORT did NOT become free within 10s after kill" >&2
    failed=1
  fi
  if ! _wait_for_port_release "$TTS_PORT"; then
    echo "Warning: TTS port $TTS_PORT did NOT become free within 10s after kill" >&2
    failed=1
  fi
  if ! _wait_for_port_release "${PORT}"; then
    echo "Warning: proxy port $PORT did NOT become free within 10s after kill" >&2
    failed=1
  fi

  if [ "$failed" -eq 0 ]; then
    echo "All ports freed successfully."
  fi
  echo "Done. Starting fresh..."
fi

# Check if the proxy port is already in use
PORT_IN_USE=0
if _port_in_use "${PORT}"; then
  PORT_IN_USE=1
fi

if [ "$PORT_IN_USE" -eq 1 ]; then
  echo "Error: port $PORT is already in use. Is another proxy or service running?" >&2
  echo "If you intended to run in development mode, use --port <port> to specify a different port." >&2
  exit 1
fi

# LP-0MVLHMAWV008EKTI AC2: a proxy process that is alive but holds no listener
# on its port is a wedged twin. It never fails the port check above, so it
# survived every start on 2026-10-23 while keeping proxy.log open for write —
# a second writer that could rotate/truncate the live window. The port check
# has already refused when a *healthy* proxy owns the port, so any surviving
# proxy.server process for this port here is stale: reap it before launching so
# exactly one process owns the log. Killing it also releases its single-instance
# lock (``flock`` dies with the holder), so the new process can acquire it.
if [ "$RESTART" -eq 0 ]; then
  if [ -x "$SCRIPT_DIR/reap-stale-proxy.sh" ]; then
    bash "$SCRIPT_DIR/reap-stale-proxy.sh" --port "$PORT" >&2 || true
  else
    echo "Warning: $SCRIPT_DIR/reap-stale-proxy.sh not found; cannot reap a stale proxy twin." >&2
  fi
fi

CONFIG_FILE="$REPO_ROOT/config.yaml"
echo "Using config: $CONFIG_FILE" >&2

AUTH_FILE="$HOME/.pi/agent/auth.json"

# ---------------------------------------------------------------------------
# API-key resolution + stale-key detection (LP-0MVF7DRMK001NHT8)
# ---------------------------------------------------------------------------

# enumerate_api_key_envs
#
# Print every unique api_key_env declared by the effective config, sorted.
enumerate_api_key_envs() {
  "$PY_BIN" -c "
import sys
sys.path.insert(0, '$REPO_ROOT/proxy')
from config_merge import load_merged
cfg = load_merged('$REPO_ROOT/config.yaml', '$CONFIG_FILE')
keys = set()
for name, model in cfg.get('models', {}).items():
    for p in model.get('providers', []):
        env_key = p.get('api_key_env')
        if env_key:
            keys.add(env_key)
for k in sorted(keys):
    print(k)
"
}

# models_requiring <env_var>
#
# Print the comma-separated model names that declare <env_var>.
models_requiring() {
  "$PY_BIN" -c "
import sys
sys.path.insert(0, '$REPO_ROOT/proxy')
from config_merge import load_merged
cfg = load_merged('$REPO_ROOT/config.yaml', '$CONFIG_FILE')
models = []
for name, model in cfg.get('models', {}).items():
    for p in model.get('providers', []):
        if p.get('api_key_env') == '$1':
            models.append(name)
print(', '.join(models))
" 2>/dev/null || echo 'unknown'
}

# check_api_key <env_var>
#
# Run the resolver's ``--check`` mode and print ONE report line whose five
# fields are separated by the ASCII unit separator (0x1f). Tab is deliberately
# avoided: it is IFS whitespace, so ``read`` would collapse the empty fields an
# env-unset (``resolved``) or auth.json-less (``auth_missing``) check produces.
#
#   status <US> env fingerprint <US> auth.json fingerprint <US>
#   resolved key <US> auth.json key name(s) tried
#
# The resolver exit code is passed through (0 match/resolved/env_only,
# 3 stale mismatch, 4 unresolved/auth_missing). Callers MUST invoke this
# inside an ``if`` guard so ``set -e`` never aborts before the report is
# printed, and must never echo ``resolved_key``: only the 8-char fingerprints
# are ever logged (AC2).
check_api_key() {
  local env_var="$1"
  "$PY_BIN" -c "
import contextlib
import io
import json
import sys

sys.path.insert(0, '$REPO_ROOT/proxy')
from api_key_resolver import main as resolver_main

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc = resolver_main(['--check', '$AUTH_FILE', '$env_var'])
payload = json.loads(buf.getvalue().strip().splitlines()[-1])
print('\x1f'.join([
    payload.get('status', ''),
    payload.get('env_fingerprint', ''),
    payload.get('auth_fingerprint', ''),
    payload.get('resolved_key', ''),
    ', '.join(payload.get('candidate_names') or []),
]))
sys.exit(rc)
"
}

resolve_api_keys() {
  local missing=()
  local mismatched_vars=()
  local mismatch_lines=()
  local env_var="" status="" env_fp="" auth_fp="" resolved_key="" candidates=""
  local report="" check_rc=0 models_using=""

  while IFS='' read -r env_var; do
    [[ -z "$env_var" ]] && continue

    # Keep the resolver call inside the ``if`` condition: ``--check`` exits 3
    # (stale mismatch) and 4 (nothing usable), and a bare assignment would trip
    # ``set -e`` before the failure report below is printed.
    report=""
    check_rc=0
    if report="$(check_api_key "$env_var")"; then
      check_rc=0
    else
      check_rc=$?
    fi

    status="" env_fp="" auth_fp="" resolved_key="" candidates=""
    IFS=$'\x1f' read -r status env_fp auth_fp resolved_key candidates <<< "$report"

    case "$status" in
      match)
        # Environment key agrees with auth.json: keep it (no export needed) and
        # log the fingerprint so a stale key is diagnosable from the log alone.
        echo "[env] $env_var from environment (matches auth.json, fp=$env_fp)"
        ;;
      resolved)
        # Environment unset: export the auth.json key, log its fingerprint.
        export "$env_var=$resolved_key"
        echo "[env] $env_var resolved from ~/.pi/agent/auth.json (fp=$auth_fp)"
        ;;
      mismatch)
        if [ "$USE_ENV_KEYS" -eq 1 ]; then
          echo "WARNING: $env_var in the environment differs from ~/.pi/agent/auth.json (env fp=$env_fp, auth.json fp=$auth_fp) — keeping the environment key because the stale-key opt-out is set; a rotated auth.json is IGNORED for this restart." >&2
        else
          mismatched_vars+=("$env_var")
          mismatch_lines+=("$env_var  (environment fp=${env_fp:-<empty>}, auth.json fp=$auth_fp; auth.json key(s) tried: ${candidates:-unknown}) — stale environment key, MISMATCH")
        fi
        ;;
      env_only|unresolved|auth_missing)
        if [[ -n "$env_fp" ]]; then
          # auth.json unavailable / no matching entry: keep the env key but say
          # that staleness could not be verified.
          echo "WARNING: $env_var from environment only (fp=$env_fp) — ~/.pi/agent/auth.json has no matching entry, so key staleness cannot be verified." >&2
        else
          # Nothing usable anywhere: fall through to the aggregated error.
          models_using="$(models_requiring "$env_var")"
          missing+=("$env_var  (required by: $models_using)")
        fi
        ;;
      *)
        # Fail closed on an unparseable report rather than starting blind.
        echo "ERROR: key check failed for $env_var (resolver exit $check_rc, no report); cannot verify the API key source." >&2
        models_using="$(models_requiring "$env_var")"
        missing+=("$env_var  (key check failed; required by: $models_using)")
        ;;
    esac
  done < <(enumerate_api_key_envs)

  if [[ ${#mismatched_vars[@]} -gt 0 ]]; then
    echo "" >&2
    echo "ERROR: stale API key environment variable(s) detected — refusing to start." >&2
    echo "       The environment disagrees with $AUTH_FILE, so a rotated" >&2
    echo "       auth.json would be silently ignored:" >&2
    for line in "${mismatch_lines[@]}"; do
      echo "  - $line" >&2
    done
    echo "" >&2
    echo "Fix one of these, then restart:" >&2
    echo "  1. Unset the stale variable(s) so the auth.json key is used:" >&2
    for var in "${mismatched_vars[@]}"; do
      echo "       unset $var" >&2
    done
    echo "  2. Re-export the current key from $AUTH_FILE." >&2
    echo "  3. Explicitly keep the environment keys (stale-key detection is" >&2
    echo "     then disabled for this restart):" >&2
    echo "       --use-env-keys   or   LLAMA_PROXY_USE_ENV_KEYS=1" >&2
    echo "" >&2
    return 1
  fi

  if [[ ${#missing[@]} -gt 0 ]]; then
    echo ""
    echo "ERROR: The following API key environment variables are not set"
    echo "       and could not be resolved from ~/.pi/agent/auth.json:"
    for key in "${missing[@]}"; do
      echo "  - $key"
    done
    echo ""
    echo "Set each as an environment variable before starting the proxy, for example:"
    echo "  export GITHUB_TOKEN=ghp_..."
    echo "  export OPENCODE_API_KEY=sk-..."
    echo ""
    echo "Or add the key to \$AUTH_FILE under the matching provider name"
    return 1
  fi
}

echo "=== LLM Proxy API Key Check ==="
resolve_api_keys

echo ""
echo "=== Starting proxy server ==="

# ---------------------------------------------------------------------------
# Launch (LP-0MVGT0E6W000Q8CY)
#
# All synchronous validation (port free, provider API keys resolved, config
# readable, restart/cleanup phases) has already run by this point. The uvicorn
# command line itself is unchanged in both modes.
# ---------------------------------------------------------------------------

if [ "$FOREGROUND" -eq 1 ]; then
  # Explicit foreground opt-in: today's blocking behaviour, so Ctrl-C and the
  # caller's exit code still describe the server.
  echo "Foreground mode: uvicorn runs in this process group (interactive debugging only)." >&2
  exec "$PY_BIN" -m uvicorn proxy.server:app --host 0.0.0.0 --port "$PORT" "${UVICORN_ARGS[@]+${UVICORN_ARGS[@]}}"
fi

# Detached launch (default). The child runs THIS script again with
# --foreground, so it validates the same way and finally `exec`s uvicorn, but in
# its own session and with its stdio redirected to the log file — inheriting the
# caller's pipe would keep `... | tail -20` blocked until the tool timeout and
# recreate the original failure. --restart is dropped because the kill/cleanup
# and port-release phases already ran here; forwarding it would repeat the
# restart storm (and every port-release wait) inside the child.
SELF="$SCRIPT_DIR/$(basename "${BASH_SOURCE[0]}")"
CHILD_ARGS=("--foreground")
for arg in "$@"; do
  case "$arg" in
    --restart)
      # Already performed by this launcher; the child must not repeat it.
      ;;
    *)
      CHILD_ARGS+=("$arg")
      ;;
  esac
done

# Fail fast on an unusable log destination: a detached child whose stdio goes
# nowhere would die silently with no diagnosable output.
DETACH_LOG_DIR="$(dirname "$DETACH_LOG_FILE")"
if [ ! -d "$DETACH_LOG_DIR" ] && ! mkdir -p "$DETACH_LOG_DIR" 2>/dev/null; then
  echo "Error: cannot create the log directory $DETACH_LOG_DIR for the detached server." >&2
  echo "       Pass --log-file <path> pointing at a writable location." >&2
  exit 1
fi

# LP-0MVZ810NG008A3EW D3: the DEFAULT log path is per-invocation. A fixed
# `/tmp/proxy-startup.log` shared by the launcher and the test suite meant a
# pytest run at 12:03 on 2026-11-02 overwrote the real startup log of the OOM
# incident with `FAKE_UVICORN` output, destroying the forensic record. Each run
# now writes its own file and `proxy-startup.log` remains as a symlink to the
# newest, so `tail -f /tmp/proxy-startup.log` keeps working while older logs
# survive. An explicit `--log-file` is honoured verbatim (tests pass one).
if [ "$DETACH_LOG_FILE_EXPLICIT" -eq 0 ]; then
  _log_stem="$(basename "$DETACH_LOG_FILE" .log)"
  DETACH_RUN_LOG="$DETACH_LOG_DIR/${_log_stem}-$(date -u +%Y%m%dT%H%M%SZ)-$$.log"
else
  DETACH_RUN_LOG="$DETACH_LOG_FILE"
fi

if ! : > "$DETACH_RUN_LOG" 2>/dev/null; then
  echo "Error: cannot write the detached-startup log file $DETACH_RUN_LOG." >&2
  echo "       Pass --log-file <path> pointing at a writable location." >&2
  exit 1
fi

if [ "$DETACH_LOG_FILE_EXPLICIT" -eq 0 ]; then
  ln -sfn "$(basename "$DETACH_RUN_LOG")" "$DETACH_LOG_FILE" 2>/dev/null || true
fi

if command -v setsid >/dev/null 2>&1; then
  # setsid puts the child in its own session/process group, so a SIGKILL of the
  # launcher's group no longer reaches the server.
  setsid bash "$SELF" "${CHILD_ARGS[@]}" >"$DETACH_RUN_LOG" 2>&1 &
  CHILD_PID=$!
else
  # Fallback for hosts without setsid (coreutils only): detach from the shell's
  # job table with nohup + disown. Weaker than setsid (the child stays in the
  # launcher's process group), but still immune to SIGHUP and to the launcher's
  # exit.
  nohup bash "$SELF" "${CHILD_ARGS[@]}" >"$DETACH_RUN_LOG" 2>&1 &
  CHILD_PID=$!
fi
disown "$CHILD_PID" 2>/dev/null || true

# Exactly ONE handoff line: the child PID, the log path (where any post-handoff
# startup failure appears) and the health check callers must use instead of an
# exit code, since uvicorn now outlives this process.
echo "Proxy launched detached: child pid $CHILD_PID, output in $DETACH_RUN_LOG | health check: curl -sf http://127.0.0.1:$PORT/health"
exit 0
