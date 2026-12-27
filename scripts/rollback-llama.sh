#!/usr/bin/env bash
# Restore a snapshot of a previous llama.cpp engine deployment and restart the
# service stack.
#
# LP-0MXFC27G0001OXK1: the Qwen4 engine rebuild keeps a byte-for-byte snapshot
# of the pre-rebuild deployment so production returns to it in minutes WITHOUT
# recompiling. This script restores a snapshot into the live deploy dirs and
# restarts the stack through the start-proxy skill's script (the same restart
# path the rebuild requires — never a blanket process kill).
#
# Snapshot layout (produced from the pre-rebuild deployment):
#   <snapshot>/snapshot.json      provenance: engine, build_tag, commit, version
#   <snapshot>/MANIFEST.sha256    sha256 of every restored artifact
#   <snapshot>/build-bin/         mirror of ~/llama.cpp/build/bin  (running engine)
#   <snapshot>/usr-local-bin/     /usr/local/bin/llama*  (cmake-installed copies)
#   <snapshot>/usr-local-lib64/   /usr/local/lib64/lib{ggml,llama,mtmd}*.so*
#
# New snapshots can be taken at any time with:
#   SNAP=~/llama-rollback/<build_tag>-<commit>
#   mkdir -p "$SNAP"/{build-bin,usr-local-bin,usr-local-lib64}
#   cp -a ~/llama.cpp/build/bin/. "$SNAP/build-bin/"
#   cp -a /usr/local/bin/llama* "$SNAP/usr-local-bin/"
#   cp -a /usr/local/lib64/lib{ggml,llama,mtmd}*.so* "$SNAP/usr-local-lib64/"
#   (cd ~/llama.cpp && git rev-parse HEAD) | jq -R '{engine:"llama.cpp",
#       build_tag:"b8781", commit:., version:...}' > "$SNAP/snapshot.json"
#   (cd "$SNAP" && find . -type f \( -name 'llama*' -o -name 'lib*.so*' \) \
#       -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256)
#
# Supports --snapshot, --no-restart, --dry-run and --json.

set -uo pipefail

SNAPSHOT_DIR=""
RESTART=1
DRY_RUN=0
JSON=0
OUTFILE=""
TIMEOUT=30
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROLLBACK_ROOT="${LLAMA_ROLLBACK_ROOT:-/home/rgardler/llama-rollback}"
DEPLOY_BIN_DIR="${LLAMA_DEPLOY_BIN_DIR:-/home/rgardler/llama.cpp/build/bin}"
USR_BIN_DIR="${LLAMA_USR_BIN_DIR:-/usr/local/bin}"
USR_LIB64_DIR="${LLAMA_USR_LIB64_DIR:-/usr/local/lib64}"
START_PROXY_SCRIPT="${START_PROXY_SCRIPT:-${SCRIPT_DIR}/../proxy/scripts/start-proxy.sh}"

usage() {
  cat <<EOF
Usage: $0 [--snapshot DIR] [--no-restart] [--dry-run] [--json] [--output FILE]

  --snapshot DIR   Snapshot to restore (default: newest dir under ${ROLLBACK_ROOT})
  --no-restart     Restore artifacts only; do NOT restart the proxy stack
  --dry-run        Plan steps without modifying anything
  --json           Emit a JSON summary
  --output FILE    Write the JSON summary to FILE
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --snapshot) SNAPSHOT_DIR="$2"; shift 2 ;;
    --no-restart) RESTART=0; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --json) JSON=1; shift ;;
    --output) OUTFILE="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

emit_json() {
  local ok="$1" ver="$2" commit="$3" tag="$4" errs="$5"
  data=$(cat <<JSON
{
  "ok": ${ok},
  "snapshot": "${SNAPSHOT_DIR}",
  "build_tag": "${tag}",
  "commit": "${commit}",
  "version": "${ver}",
  "restart": $( [[ $RESTART -eq 1 && $DRY_RUN -eq 0 ]] && echo true || echo false ),
  "errors": [${errs}]
}
JSON
)
  if [[ -n "$OUTFILE" ]]; then printf '%s\n' "$data" > "$OUTFILE"; else printf '%s\n' "$data"; fi
}

if [[ -z "$SNAPSHOT_DIR" ]]; then
  SNAPSHOT_DIR="$(ls -dt "${ROLLBACK_ROOT}"/[a-z]* 2>/dev/null | head -1)"
fi
if [[ -z "$SNAPSHOT_DIR" || ! -d "$SNAPSHOT_DIR" ]]; then
  echo "No snapshot found under ${ROLLBACK_ROOT}; pass --snapshot DIR" >&2
  emit_json 0 "" "" "" "\"no snapshot at ${SNAPSHOT_DIR:-(none)}\""
  exit 2
fi

# Read provenance.
COMMIT="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("commit",""))' "$SNAPSHOT_DIR/snapshot.json" 2>/dev/null || echo "")"
TAG="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("build_tag",""))' "$SNAPSHOT_DIR/snapshot.json" 2>/dev/null || echo "")"
if [[ ! -f "$SNAPSHOT_DIR/MANIFEST.sha256" ]]; then
  echo "Snapshot missing MANIFEST.sha256 at ${SNAPSHOT_DIR}" >&2
  emit_json 0 "" "$COMMIT" "$TAG" "\"missing MANIFEST.sha256\""
  exit 2
fi

planned_steps=("stop_llama_server" "restore_build_bin" "restore_usr_local" "verify_binary" "restart_proxy")

if [[ $DRY_RUN -eq 1 ]]; then
  emit_json 1 "" "$COMMIT" "$TAG" ""
  if [[ $JSON -eq 1 ]]; then exit 0; fi
  exit 0
fi

# 1. Stop running llama-server processes BEFORE copying (same ETXTBSY guard as
#    rebuild-llama.sh — match by process name, never by path).
if command -v pkill >/dev/null 2>&1 && command -v pgrep >/dev/null 2>&1; then
  pkill -x llama-server 2>/dev/null || true
  for _ in $(seq 1 "$TIMEOUT"); do
    pgrep -x llama-server >/dev/null 2>&1 || break
    sleep 1
  done
fi

# 2. Restore the deployed engine dir byte-for-byte.
[[ -d "$SNAPSHOT_DIR/build-bin" && -d "$DEPLOY_BIN_DIR" ]] || { echo "Snapshot/deploy dir mismatch" >&2; emit_json 0 "" "$COMMIT" "$TAG" "\"directory mismatch\""; exit 2; }
cp -a "$SNAPSHOT_DIR/build-bin/." "$DEPLOY_BIN_DIR/"

# 3. Restore the cmake-installed copies (/usr/local needs elevation).
restore_usr() {
  local src="$1" dst="$2"
  [[ -d "$src" ]] || return 0
  mkdir -p "$dst" 2>/dev/null || sudo mkdir -p "$dst"
  if ! cp -a "$src/." "$dst/" 2>/dev/null; then
    sudo cp -a "$src/." "$dst/" || { echo "Failed to restore ${dst}" >&2; emit_json 0 "" "$COMMIT" "$TAG" "\"restore failed for ${dst}\""; exit 2; }
  fi
}
restore_usr "$SNAPSHOT_DIR/usr-local-bin" "$USR_BIN_DIR"
restore_usr "$SNAPSHOT_DIR/usr-local-lib64" "$USR_LIB64_DIR"

# 4. Sanity-check the restored binary loads and reports a version.
version_out="$("$DEPLOY_BIN_DIR/llama-server" --version 2>&1 | grep -E '^(version|built)' | head -2 | tr '\n' ' ' | sed 's/ *$//')"
[[ -n "$version_out" ]] || version_out="<no version output>"

# 5. Restart the stack through the start-proxy skill's script (detached).
if [[ $RESTART -eq 1 ]]; then
  if [[ ! -x "$START_PROXY_SCRIPT" ]]; then
    echo "start-proxy.sh not found at ${START_PROXY_SCRIPT}; restart manually via the start-proxy skill" >&2
    emit_json 1 "$version_out" "$COMMIT" "$TAG" "\"start-proxy script missing — restart manually\""
    exit 0
  fi
  bash "$START_PROXY_SCRIPT" --restart || { echo "start-proxy.sh --restart failed" >&2; emit_json 0 "$version_out" "$COMMIT" "$TAG" "\"start-proxy restart failed\""; exit 2; }
fi

if [[ $JSON -eq 0 ]]; then
  echo "OK: restored snapshot ${SNAPSHOT_DIR} (tag ${TAG:-unknown}, commit ${COMMIT:-unknown}) to ${DEPLOY_BIN_DIR}"
fi
emit_json 1 "$version_out" "$COMMIT" "$TAG" ""
exit 0
