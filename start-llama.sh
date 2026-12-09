#!/bin/bash
set -euo pipefail

model_arg="${1:-}"
model="$(printf '%s' "${model_arg}" | tr '[:upper:]' '[:lower:]')"
router_mode=0

if [[ -z "${model}" || "${model}" == "router" ]]; then
  router_mode=1
fi

##
# Helper: read global ngl (GPU layers) from models.ini [global] section
# Usage: get_global_ngl [models-ini-path]
# Returns the ngl value as a string (e.g., "99"), or empty string if not found.
##
get_global_ngl() {
  local ini_file="${1:-models.ini}"

  if [[ ! -f "$ini_file" ]]; then
    return 1
  fi

  # Use awk to find the [global] section and extract ngl
  awk 'BEGIN { found=0; val="" }
  /^\[/ {
    gsub(/\[|\]/, "")
    if (tolower($0) == "global") {
      found=1
    } else {
      found=0
    }
  }
  found && /^ngl[ \t]*=/ {
    gsub(/.*=/, "")
    gsub(/^[ \t]+|[ \t]+$/, "")
    val=$0
    exit
  }
  END { if (val != "") print val }' "$ini_file"
}

##
# Helper: read ctx-size from models.ini for a given model name
# Usage: get_ctx_size <model-name> [models-ini-path]
##
get_ctx_size() {
  local target_model="$1"
  local ini_file="${2:-models.ini}"

  if [[ ! -f "$ini_file" ]]; then
    return 1
  fi

  # Use awk to find the matching [section] and extract ctx-size
  # Case-insensitive section matching
  awk -v target="$target_model" 'BEGIN { found=0; ctx="" }
  /^\[/ {
    gsub(/\[|\]/, "")
    if (tolower($0) == tolower(target)) {
      found=1
    } else {
      found=0
    }
  }
  found && /^ctx-size/ {
    gsub(/.*=/, "")
    gsub(/^[ \t]+|[ \t]+$/, "")
    ctx=$0
    exit
  }
  END { if (ctx != "") print ctx }' "$ini_file"
}

##
# Helper: read a generic per-model key from models.ini (single value)
# Usage: get_model_key <model-name> <key> [models-ini-path]
# Returns the value, or empty string if not found.
##
get_model_key() {
  local target_model="$1"
  local target_key="$2"
  local ini_file="${3:-models.ini}"

  if [[ ! -f "$ini_file" ]]; then
    return 1
  fi

  # Use awk to find the matching [section] and extract the key
  # Case-insensitive section and key matching
  awk -v target="$target_model" -v key="$target_key" 'BEGIN { found=0; val="" }
  /^\[/ {
    gsub(/\[|\]/, "")
    if (tolower($0) == tolower(target)) {
      found=1
    } else {
      found=0
    }
  }
  found && tolower($1) == tolower(key) {
    sub(/^[^=]*=/, "")
    gsub(/^[ \t]+|[ \t]+$/, "")
    val=$0
    exit
  }
  END { if (val != "") print val }' "$ini_file"
}

##
# Helper: read hf-repo from models.ini for a given model name
# Usage: get_hf_repo <model-name> [models-ini-path]
##
get_hf_repo() {
  local target_model="$1"
  local ini_file="${2:-models.ini}"

  if [[ ! -f "$ini_file" ]]; then
    return 1
  fi

  # Use awk to find the matching [section] and extract hf-repo
  # Case-insensitive section matching
  awk -v target="$target_model" 'BEGIN { found=0; repo="" }
  /^\[/ {
    gsub(/\[|\]/, "")
    if (tolower($0) == tolower(target)) {
      found=1
    } else {
      found=0
    }
  }
  found && /^hf-repo/ {
    gsub(/.*=/, "")
    gsub(/^[ \t]+|[ \t]+$/, "")
    repo=$0
    exit
  }
  END { if (repo != "") print repo }' "$ini_file"
}

##
# Helper: the mmap-disable flag for the resolved llama-server binary.
#
# llama.cpp master (2026-12) replaced the boolean `--mmap/--no-mmap` pair with
# `-lm/--load-mode {auto,none,mmap,mlock,mmap+mlock,dio}`; passing `--no-mmap`
# to a new build aborts startup with "invalid argument: --no-mmap". Probe the
# binary's help so a rollback to a pre-rename engine (LLAMA_README "Rollback to
# a previous engine") keeps launching with its own flag spelling.
# Usage: no_mmap_switch <llama-server-binary>
##
no_mmap_switch() {
  local bin="$1"
  if "$bin" --help 2>&1 | grep -q -- '--load-mode'; then
    printf '%s' '--load-mode none'
  else
    printf '%s' '--no-mmap'
  fi
}

##
# Configure the server
##
: "${PORT:=8080}"
export HSA_OVERRIDE_GFX_VERSION=11.5.1
export ROCM_LLVM_PRE_VEGA=1
export IP_ADDRESS=$(ip addr show | grep "inet " | grep -v 127.0.0.1 | awk 'NR==1 {print $2}' | cut -d'/' -f1)

if [[ "$router_mode" -eq 1 ]]; then
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  MODELS_INI="${LLAMA_MODELS_PRESET:-${2:-"$SCRIPT_DIR/models.ini"}}"
  MODELS_MAX="${LLAMA_MODELS_MAX:-1}"

  # Per-period ctx-size override (LP-0MSLNK96T0018W4D). A global --ctx-size
  # on the router command line would override per-model INI ctx-size for
  # EVERY model (CLI args take highest precedence in llama.cpp's preset
  # merge — server-models.cpp) — ballooning the embed model's KV cache.
  # Instead, patch only the local model's ctx-size in a temp copy of the
  # preset and point --models-preset at it. The proxy lifecycle exports
  # LLAMA_CTX_SIZE (+ LLAMA_CTX_MODEL, default Qwen3) at slot transitions.
  if [[ -n "${LLAMA_CTX_SIZE:-}" ]]; then
    CTX_MODEL="${LLAMA_CTX_MODEL:-Qwen3}"
    # Remove stale preset variants from previous runs (single-instance
    # deployment; the running llama-server holds the file open while active).
    rm -f "${TMPDIR:-/tmp}"/llama-models-ctx.*.ini 2>/dev/null || true
    TMP_INI="$(mktemp "${TMPDIR:-/tmp}/llama-models-ctx.XXXXXX.ini")"
    if awk -v model="$CTX_MODEL" -v new_ctx="$LLAMA_CTX_SIZE" '
        BEGIN { in_section = 0; patched = 0 }
        /^[ \t]*\[/ {
          name = $0
          gsub(/^[ \t]*\[/, "", name)
          gsub(/\].*$/, "", name)
          gsub(/^[ \t]+|[ \t]+$/, "", name)
          if (in_section && !patched) {
            print "ctx-size = " new_ctx
            patched = 1
          }
          in_section = (tolower(name) == tolower(model))
          print
          next
        }
        in_section && /^[ \t]*ctx-size[ \t]*=/ {
          print "ctx-size = " new_ctx
          patched = 1
          next
        }
        { print }
        END {
          if (patched) exit 0
          if (in_section) { print "ctx-size = " new_ctx; exit 0 }
          exit 1
        }
      ' "$MODELS_INI" > "$TMP_INI"; then
      MODELS_INI="$TMP_INI"
      echo "LLAMA_CTX_SIZE=$LLAMA_CTX_SIZE (patched [$CTX_MODEL] ctx-size into $TMP_INI)"
    else
      echo "WARNING: [$CTX_MODEL] section not found in $MODELS_INI; LLAMA_CTX_SIZE ignored" >&2
      rm -f "$TMP_INI"
    fi
  fi

  echo "Server Environment"
  echo
  echo "IP_ADDRESS=$IP_ADDRESS"
  echo "PORT=$PORT"
  echo
  echo "ROUTER_MODE=true"
  echo "MODELS_INI=$MODELS_INI"
  echo "MODELS_MAX=$MODELS_MAX"
  echo
  echo
  echo

  # Prefer an explicit LLAMA_SERVER_BIN when provided (proxy exports this env var
  # to use a host-built binary). Fall back
  # to the system `llama-server` on PATH or the literal name.
  if [[ -n "${LLAMA_SERVER_BIN:-}" ]]; then
    LLAMA_BIN="${LLAMA_SERVER_BIN}"
  else
    LLAMA_BIN="$(command -v llama-server 2>/dev/null || true)"
    if [[ -z "$LLAMA_BIN" ]]; then
      LLAMA_BIN="llama-server"
    fi
  fi

  echo "Using llama-server binary: $LLAMA_BIN"

  # mmap-disable spelling differs across engine versions (see no_mmap_switch).
  NO_MMAP="$(no_mmap_switch "$LLAMA_BIN")"
  echo "Mmap-disable flag: $NO_MMAP"

  # Read GPU offload level from models.ini [global] ngl.
  # Supports LLAMA_NGL env var override for CPU-only rollback (LLAMA_NGL=0).
  # Falls back to ngl=0 (CPU-only) when models.ini is absent or lacks [global] ngl.
  GLOBAL_NGL="${LLAMA_NGL:-$(get_global_ngl "$MODELS_INI")}"
  : "${GLOBAL_NGL:=0}"
  echo "GPU layers (ngl): $GLOBAL_NGL"

  # Default parallelism. Can be overridden via LLAMA_PARALLEL env var (set
  # by the proxy lifecycle from server.session_slot_pool_size in config.yaml).
  # Keeping these values aligned is critical: mismatch causes slot exhaustion
  # or restore failures at runtime.
  : "${LLAMA_PARALLEL:=1}"
  # Batch window defaults — override via LLAMA_BATCH_SIZE / LLAMA_UBATCH_SIZE.
  : "${LLAMA_BATCH_SIZE:=8192}"
  # Prompt-processing micro-batch. LP-0MVIQ0FSX006HQOS tried 2048 and REVERTED
  # it: the >=1.3x p90 gate failed on the 20k+ batches that drive the local
  # tail (1.04x; the 1.62x win was confined to ~18k tokens). Keep this aligned
  # with models.ini [Qwen3] ubatch-size; see docs/dev/ubatch-ab-2026-10-22.md.
  : "${LLAMA_UBATCH_SIZE:=1024}"
  LLAMA_CMD=(
    "$LLAMA_BIN"
    --models-preset "$MODELS_INI"
    --models-max "$MODELS_MAX"
    --models-autoload
    --parallel "$LLAMA_PARALLEL"
    --host 0.0.0.0
    $NO_MMAP
    -ngl "$GLOBAL_NGL"
    --threads "${LLAMA_THREADS:-8}"
    --port $PORT
    --batch-size "$LLAMA_BATCH_SIZE"
    --ubatch-size "${LLAMA_UBATCH_SIZE}"
  )

  if [[ -n "${LLAMA_MODELS_DIR:-}" ]]; then
    LLAMA_CMD+=(--models-dir "$LLAMA_MODELS_DIR")
  fi

  if [[ -n "${LLAMA_SLOT_SAVE_PATH:-}" ]]; then
    mkdir -p "$LLAMA_SLOT_SAVE_PATH"
    LLAMA_CMD+=(--slot-save-path "$LLAMA_SLOT_SAVE_PATH")
  fi

  "${LLAMA_CMD[@]}"
  exit 0
fi

##
# Configure the model defaults
##
case "$model" in
  gpt120)
    # See https://github.com/ggml-org/llama.cpp/discussions/15396
    REPOID=Unsloth
    MODEL=gpt-oss-120b-GGUF
    QUANTIZATION=Q5_K_M
    CONTEXT=131072
    BATCH_SIZE=8192
    UBATCH_SIZE=1024
    # TODO --cache-type-k try q4_0, q8_0 and f16 (default)
    # TODO --cache-type-v try q4_0, q8_0 and f16 (default)

    #CHAT_TEMPLATE_FILE="~/projects/llama/templates/gpt-oss-120b-opencode.mustache"
    CHAT_TEMPLATE_KWARGS='{"reasoning_effort": "high"}'
    #REASONING_FORMAT=none

    TEMP=1.0
    TOP_P=1.0
    TOP_K=0
    MIN_P=0

    #EXTRA_CMD_SWITCHES="--jinja --no-context-shift --flash-attn off --reasoning-format=llama3"
    # For large GPT-oss models we recommend disabling mmap if you have
    # sufficient RAM. When tensor overrides place some tensors on CPU,
    # using mmap can cause additional page-fault overhead; the no-mmap flag
    # (added to LLAMA_CMD from no_mmap_switch) forces weights into memory.
    EXTRA_CMD_SWITCHES="--gpt-oss-120b-default"
    ;;
  qwen3)
    REPOID=unsloth
    MODEL=unsloth/Qwen3.6-35B-A3B-GGUF
    QUANTIZATION=Q8_0
    CONTEXT=131072 # 128k context window (canonical size; max supported is 262144)
    BATCH_SIZE=8192
    # Prompt-processing micro-batch: 2048 was tried and REVERTED by
    # LP-0MVIQ0FSX006HQOS (>=1.3x p90 gate failed on 20k+ batches). Keep in
    # step with models.ini [Qwen3] ubatch-size. See
    # docs/dev/ubatch-ab-2026-10-22.md.
    UBATCH_SIZE=1024
    CHAT_TEMPLATE_KWARGS=""
    REASONING_FORMAT=deepseek

    TEMP=0.6	
    TOP_P=0.95
    TOP_K=20
    MIN_P=0

    # --swa-full removed (LP-0MUPPAC7R0053J8L AC8): no-op on this hybrid
    # (attention+recurrent) arch; n_swa = 0, memory path is llama_memory_hybrid.
    EXTRA_CMD_SWITCHES="--presence-penalty 0.0 --min-p 0.0 --flash-attn on --no-mmproj --jinja"
    # recommended switched not included: -sm rows --no-context-shift -fa on -sm rows
    ;;
  qwen3-mtp)
    # MTP (Multi-Token Prediction) evaluation variant of Qwen3.6-35B-A3B
    # (LP-0MSNI1B68001VE6C). The MTP-converted GGUF carries the model's
    # built-in prediction heads; --spec-type draft-mtp / --spec-draft-n-max 2
    # enable speculative drafting via those heads (llama.cpp PR #22673).
    # Requires an MTP-capable llama-server build (>= post-2026-05-16 master;
    # build b8782/e97492369 does NOT support draft-mtp).
    # MTP currently requires single-slot mode: leave LLAMA_PARALLEL=1 (-np 1).
    REPOID=unsloth
    MODEL=unsloth/Qwen3.6-35B-A3B-MTP-GGUF
    QUANTIZATION=Q4_K_S
    CONTEXT=262144 # matches [Qwen3] and models.ini [Qwen3-MTP] (fair A/B, LP-0MSY0SDAS0031Y7F / LP-0MSYLL3LY004CANG)
    BATCH_SIZE=8192
    UBATCH_SIZE=1024
    CHAT_TEMPLATE_KWARGS=""
    REASONING_FORMAT=deepseek

    TEMP=0.6
    TOP_P=0.95
    TOP_K=20
    MIN_P=0

    # --swa-full removed (LP-0MUPPAC7R0053J8L AC8): no-op on this hybrid arch.
    EXTRA_CMD_SWITCHES="--spec-type draft-mtp --spec-draft-n-max 2 --presence-penalty 0.0 --min-p 0.0 --flash-attn on --no-mmproj --jinja"
    ;;
  mxbai-embed)
    REPOID=magicunicorn
    MODEL=mxbai-embed-large-v1-Q8_0-GGUF
    QUANTIZATION=Q8_0
    CONTEXT=2048
    BATCH_SIZE=8192
    UBATCH_SIZE=1024
    CHAT_TEMPLATE_KWARGS=""
    REASONING_FORMAT=deepseek

    TEMP=1.0
    TOP_P=0.95
    TOP_K=40
    MIN_P=0

    EXTRA_CMD_SWITCHES=""
    ;;
  gemma4)
    REPOID=ggml-org
    MODEL=gemma-4-31B-it-GGUF
    QUANTIZATION=Q8_0
    CONTEXT=262144
    BATCH_SIZE=8192
    UBATCH_SIZE=1024
    CHAT_TEMPLATE_KWARGS=""
    REASONING_FORMAT=none

    TEMP=1.0
    TOP_P=0.95
    TOP_K=64
    MIN_P=0

    EXTRA_CMD_SWITCHES="--jinja"
    ;;
  *)
    echo "Unrecognized model ('$model'). \nSupported models: GPT120, Qwen3, Qwen3-MTP, Qwen2.5, MXBAI-Embed, gemma4, Router"
    exit 1
    ;;
esac

##
# Override CONTEXT from models.ini if available (single source of truth)
##
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS_INI_FILE="${LLAMA_MODELS_PRESET:-${SCRIPT_DIR}/models.ini}"
INI_CTX=$(get_ctx_size "$model" "$MODELS_INI_FILE" 2>/dev/null || true)
if [[ -n "$INI_CTX" ]]; then
  echo "Read ctx-size=$INI_CTX from $MODELS_INI_FILE for model '$model' (overriding CONTEXT=$CONTEXT)"
  CONTEXT="$INI_CTX"
else
  echo "No ctx-size found in $MODELS_INI_FILE for model '$model'; using CONTEXT=$CONTEXT"
fi

##
# Per-period ctx-size override (LP-0MSLNK96T0018W4D): LLAMA_CTX_SIZE is
# exported by the proxy lifecycle at slot-schedule transitions and wins
# over the models.ini value.
##
if [[ -n "${LLAMA_CTX_SIZE:-}" ]]; then
  echo "LLAMA_CTX_SIZE=$LLAMA_CTX_SIZE (overriding CONTEXT=$CONTEXT)"
  CONTEXT="$LLAMA_CTX_SIZE"
fi

##
# Override QUANTIZATION from models.ini hf-repo suffix if available (single source of truth)
##
INI_HF_REPO=$(get_hf_repo "$model" "$MODELS_INI_FILE" 2>/dev/null || true)
if [[ -n "$INI_HF_REPO" ]]; then
  INI_QUANT=$(echo "$INI_HF_REPO" | awk -F: '{if (NF>1) print $NF}')
  if [[ -n "$INI_QUANT" ]]; then
    echo "Read quantization=$INI_QUANT from $MODELS_INI_FILE hf-repo suffix for model '$model' (overriding QUANTIZATION=$QUANTIZATION)"
    QUANTIZATION="$INI_QUANT"
  else
    echo "No quantization suffix in $MODELS_INI_FILE hf-repo for model '$model'; using QUANTIZATION=$QUANTIZATION"
  fi
else
  echo "No hf-repo found in $MODELS_INI_FILE for model '$model'; using QUANTIZATION=$QUANTIZATION"
fi

##
# Override CACHE_TYPE_K/V from models.ini if available (single source of truth)
# (LP-0MSDCLQ2W001LGWC: KV-cache quantization for decode speed)
# llama-server defaults to f16 when the flags are absent.
##
CACHE_TYPE_K=$(get_model_key "$model" "cache-type-k" "$MODELS_INI_FILE" 2>/dev/null || true)
CACHE_TYPE_V=$(get_model_key "$model" "cache-type-v" "$MODELS_INI_FILE" 2>/dev/null || true)
if [[ -n "$CACHE_TYPE_K" ]]; then
  echo "Read cache-type-k=$CACHE_TYPE_K from $MODELS_INI_FILE for model '$model'"
else
  CACHE_TYPE_K="f16 (default)"
  echo "No cache-type-k found in $MODELS_INI_FILE for model '$model'; using f16 (default)"
fi
if [[ -n "$CACHE_TYPE_V" ]]; then
  echo "Read cache-type-v=$CACHE_TYPE_V from $MODELS_INI_FILE for model '$model'"
else
  CACHE_TYPE_V="f16 (default)"
  echo "No cache-type-v found in $MODELS_INI_FILE for model '$model'; using f16 (default)"
fi

##
# Log the config
##
echo "Server Environment"
echo

echo "IP_ADDRESS=$IP_ADDRESS"
echo "PORT=$PORT"

echo "REPOID=$REPOID"
echo "MODEL=$MODEL"
echo "QUANTIZATION=$QUANTIZATION"
echo "CONTEXT=$CONTEXT"
echo "CACHE_TYPE_K=$CACHE_TYPE_K"
echo "CACHE_TYPE_V=$CACHE_TYPE_V"
echo "BATCH_SIZE=$BATCH_SIZE"
echo
echo "TEMP=$TEMP"
echo "TOP_P=$TOP_P"
echo "TOP_K=$TOP_K"
echo "MIN_P=$MIN_P"

echo
echo
echo

##
# Start the Server
##
##
## Determine which llama-server binary to use for single-model invocations
##
if [[ -n "${LLAMA_SERVER_BIN:-}" ]]; then
  LLAMA_BIN="${LLAMA_SERVER_BIN}"
else
  LLAMA_BIN="$(command -v llama-server 2>/dev/null || true)"
  if [[ -z "$LLAMA_BIN" ]]; then
    LLAMA_BIN="llama-server"
  fi
fi

echo "Using llama-server binary: $LLAMA_BIN"

# mmap-disable spelling differs across engine versions (see no_mmap_switch).
NO_MMAP="$(no_mmap_switch "$LLAMA_BIN")"
echo "Mmap-disable flag: $NO_MMAP"

  # Default parallelism. Can be overridden via LLAMA_PARALLEL env var (set
  # by the proxy lifecycle from server.session_slot_pool_size in config.yaml).
  # Keeping these values aligned is critical: mismatch causes slot exhaustion
  # or restore failures at runtime.
  : "${LLAMA_PARALLEL:=1}"
  # Env overrides (same names as router branch).
  BATCH_SIZE="${LLAMA_BATCH_SIZE:-$BATCH_SIZE}"
  UBATCH_SIZE="${LLAMA_UBATCH_SIZE:-$UBATCH_SIZE}"
  LLAMA_CMD=(
    "$LLAMA_BIN"
    -hf "$REPOID/$MODEL:$QUANTIZATION"
    --ctx-size "$CONTEXT"
    --batch-size $BATCH_SIZE
    --ubatch-size ${UBATCH_SIZE:-$BATCH_SIZE}
    -np "$LLAMA_PARALLEL"
    -ngl "${GLOBAL_NGL:-0}"
    $NO_MMAP
    --parallel "$LLAMA_PARALLEL"
    $EXTRA_CMD_SWITCHES
    --embeddings
    --pooling mean
    --host 0.0.0.0
    --port $PORT
  )

if [[ "$CACHE_TYPE_K" != "f16 (default)" ]]; then
  LLAMA_CMD+=(--cache-type-k "$CACHE_TYPE_K")
fi
if [[ "$CACHE_TYPE_V" != "f16 (default)" ]]; then
  LLAMA_CMD+=(--cache-type-v "$CACHE_TYPE_V")
fi

if [[ -n "${LLAMA_SLOT_SAVE_PATH:-}" ]]; then
  mkdir -p "$LLAMA_SLOT_SAVE_PATH"
  LLAMA_CMD+=(--slot-save-path "$LLAMA_SLOT_SAVE_PATH")
fi

if [[ -n "${CHAT_TEMPLATE_KWARGS:-}" ]]; then
  LLAMA_CMD+=(--chat-template-kwargs "$CHAT_TEMPLATE_KWARGS")
fi

if [[ -n "${CHAT_TEMPLATE_FILE:-}" ]]; then
  LLAMA_CMD+=(--chat-template "$CHAT_TEMPLATE_FILE")
fi

"${LLAMA_CMD[@]}"
