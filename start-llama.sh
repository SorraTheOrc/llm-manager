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
# Helper: the memory-map flag for the resolved llama-server binary.
#
# Qwen4 must be memory-mapped: at UD-Q8_K_XL the weights are 58 GiB and only
# the mapped, lazy Engram path keeps the resident set inside the host budget
# (LP-0MXFC28I70071WZQ). llama.cpp master (2026-12) replaced the boolean
# `--mmap/--no-mmap` pair with `-lm/--load-mode {auto,none,mmap,mlock,mmap+mlock,
# dio}`; a pre-rename engine (the b8781 rollback target) keeps `--mmap`. Both
# spellings below ENABLE mmap, so a rollback launch is still valid.
# Usage: mmap_switch <llama-server-binary>
##
mmap_switch() {
  local bin="$1"
  if "$bin" --help 2>&1 | grep -q -- '--load-mode'; then
    printf '%s' '--load-mode mmap'
  else
    printf '%s' '--mmap'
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
  # LLAMA_CTX_SIZE (+ LLAMA_CTX_MODEL, default Qwen) at slot transitions.
  if [[ -n "${LLAMA_CTX_SIZE:-}" ]]; then
    CTX_MODEL="${LLAMA_CTX_MODEL:-Qwen}"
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

  # Memory-map the weights (Qwen4 needs mmap + lazy Engram; see mmap_switch).
  MMAP_MODE="$(mmap_switch "$LLAMA_BIN")"
  echo "Mmap flag: $MMAP_MODE"

  # Read GPU offload level from models.ini [global] ngl.
  # Supports LLAMA_NGL env var override for CPU-only rollback (LLAMA_NGL=0).
  # Falls back to ngl=0 (CPU-only) when models.ini is absent or lacks [global] ngl.
  GLOBAL_NGL="${LLAMA_NGL:-$(get_global_ngl "$MODELS_INI")}"
  : "${GLOBAL_NGL:=0}"
  echo "GPU layers (ngl): $GLOBAL_NGL"

  # Launch-authority guard (router branch) — LP-0MW3EEAJ9002HQMQ: the proxy
  # lifecycle is the ONLY launch authority and exports LLAMA_PARALLEL from
  # server.session_slot_pool_size in proxy/config.yaml. Keeping these values
  # aligned is critical: a silent default of 1 would start a 1-slot server
  # while the proxy believes it has N, causing slot exhaustion and restore
  # failures at runtime with no error. Fail fast instead; the values must
  # come from the lifecycle (or an explicit operator setting).
  if [[ -z "${LLAMA_PARALLEL:-}" ]]; then
    if [[ "${LLAMA_PARALLEL_DEFAULT_OK:-}" == "1" ]]; then
      # Documented escape hatch for deliberate manual debugging only.
      echo "WARNING: LLAMA_PARALLEL unset; defaulting to 1 via LLAMA_PARALLEL_DEFAULT_OK=1 (manual debugging only — the proxy lifecycle is the only launch authority)" >&2
      LLAMA_PARALLEL=1
    else
      echo "FATAL: LLAMA_PARALLEL is unset (router branch). The proxy lifecycle is the only launch authority and exports LLAMA_PARALLEL from server.session_slot_pool_size in proxy/config.yaml. Launching with a guessed slot count causes slot exhaustion / restore failures at runtime. Launch via the proxy lifecycle, set LLAMA_PARALLEL explicitly, or — for deliberate manual debugging only — set LLAMA_PARALLEL_DEFAULT_OK=1." >&2
      exit 1
    fi
  fi
  # Batch window defaults — override via LLAMA_BATCH_SIZE / LLAMA_UBATCH_SIZE.
  : "${LLAMA_BATCH_SIZE:=8192}"
  # Prompt-processing micro-batch. LP-0MVIQ0FSX006HQOS tried 2048 and REVERTED
  # it: the >=1.3x p90 gate failed on the 20k+ batches that drive the local
  # tail (1.04x; the 1.62x win was confined to ~18k tokens). Keep this aligned
  # with models.ini [Qwen] ubatch-size; see docs/dev/ubatch-ab-2026-10-22.md.
  : "${LLAMA_UBATCH_SIZE:=1024}"
  LLAMA_CMD=(
    "$LLAMA_BIN"
    --models-preset "$MODELS_INI"
    --models-max "$MODELS_MAX"
    --models-autoload
    --parallel "$LLAMA_PARALLEL"
    --host 0.0.0.0
    $MMAP_MODE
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
  qwen)
    # Qwen4-35B-A3B at UD-Q8_K_XL (LP-0MXFC28I70071WZQ), served under the
    # version-free `qwen` case for the `[Qwen]` preset (LP-0MXFC2AGX003PAQV).
    REPOID=unsloth
    # MODEL is the repo id *without* the org: the launcher builds
    # `-hf "$REPOID/$MODEL:$QUANTIZATION"`, so repeating the org here produced
    # `unsloth/unsloth/...` (an unresolvable repo id) in single-model mode.
    MODEL=Qwen4-35B-A3B-GGUF
    QUANTIZATION=UD-Q8_K_XL
    # Last-resort fallback only: the live window comes from models.ini
    # [Qwen] ctx-size (655,360 since LP-0MXGHV50F002J7BU) and this value is
    # used only when the preset has no ctx-size for the model. It stays at the
    # previous, conservative 262,144 rather than tracking the preset:
    # a preset with a missing ctx-size is a broken preset, and serving the
    # smaller window is the safe failure, not the 2.5x one.
    CONTEXT=262144
    BATCH_SIZE=8192
    # Prompt-processing micro-batch: 2048 was tried and REVERTED by
    # LP-0MVIQ0FSX006HQOS (>=1.3x p90 gate failed on 20k+ batches). Keep in
    # step with models.ini [Qwen] ubatch-size. See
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
    #
    # Qwen4 load shape (single-model mode; the router applies the same three
    # keys per preset from models.ini): the Engram (per-layer-embedding) table
    # is the model's second file and stays in host memory, read from SSD on
    # demand rather than faulted in or offloaded to VRAM. Without these flags
    # the ~20 GiB table joins the resident set and the 58 GiB of weights no
    # longer fit beside the prompt cache (LP-0MXFC28I70071WZQ).
    EXTRA_CMD_SWITCHES="--presence-penalty 0.0 --min-p 0.0 --flash-attn on --no-mmproj --jinja --lazy-mode on -ot per_layer_token_embd=CPU"
    # recommended switched not included: -sm rows --no-context-shift -fa on -sm rows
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
  *)
    echo "Unrecognized model ('$model'). \nSupported models: Qwen, MXBAI-Embed, Router"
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
# Resolve the launch role from the preset's declared keys (LP-0MY6IJ0JR006FGXR).
# The embeddings switches come from the preset's own `embeddings` / `pooling`
# keys in models.ini, not from which branch of the script ran.
##
EMBEDDINGS_KEY=$(get_model_key "$model" "embeddings" "$MODELS_INI_FILE" 2>/dev/null || true)
POOLING_VALUE=$(get_model_key "$model" "pooling" "$MODELS_INI_FILE" 2>/dev/null || true)
if [[ "$(printf '%s' "$EMBEDDINGS_KEY" | tr '[:upper:]' '[:lower:]')" == "true" ]]; then
  MODE="embeddings"
else
  MODE="generation"
fi

##
# Resolve GPU layers explicitly (LP-0MY6IJ0JR006FGXR): LLAMA_NGL wins, else
# [global] ngl from models.ini, else fail loudly. No silent 0 default.
##
NGL="${LLAMA_NGL:-}"
if [[ -z "$NGL" ]]; then
  NGL=$(get_global_ngl "$MODELS_INI_FILE" 2>/dev/null || true)
fi
if [[ -z "$NGL" ]]; then
  echo "ERROR: cannot resolve GPU layers (-ngl): set LLAMA_NGL or add 'ngl' to models.ini [global] ngl (preset file: $MODELS_INI_FILE)" >&2
  exit 1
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
echo "MODE=$MODE"
echo "NGL=$NGL"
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

# Memory-map the weights (Qwen4 needs mmap + lazy Engram; see mmap_switch).
MMAP_MODE="$(mmap_switch "$LLAMA_BIN")"
echo "Mmap flag: $MMAP_MODE"

  # Launch-authority guard (single-model branch) — LP-0MW3EEAJ9002HQMQ: the
  # proxy lifecycle is the ONLY launch authority and exports LLAMA_PARALLEL
  # from server.session_slot_pool_size in proxy/config.yaml. A silent default
  # of 1 would start a 1-slot server while the proxy believes it has N,
  # causing slot exhaustion and restore failures at runtime with no error.
  # Fail fast instead; the values must come from the lifecycle (or an
  # explicit operator setting).
  if [[ -z "${LLAMA_PARALLEL:-}" ]]; then
    if [[ "${LLAMA_PARALLEL_DEFAULT_OK:-}" == "1" ]]; then
      # Documented escape hatch for deliberate manual debugging only.
      echo "WARNING: LLAMA_PARALLEL unset; defaulting to 1 via LLAMA_PARALLEL_DEFAULT_OK=1 (manual debugging only — the proxy lifecycle is the only launch authority)" >&2
      LLAMA_PARALLEL=1
    else
      echo "FATAL: LLAMA_PARALLEL is unset (single-model branch). The proxy lifecycle is the only launch authority and exports LLAMA_PARALLEL from server.session_slot_pool_size in proxy/config.yaml. Launching with a guessed slot count causes slot exhaustion / restore failures at runtime. Launch via the proxy lifecycle, set LLAMA_PARALLEL explicitly, or — for deliberate manual debugging only — set LLAMA_PARALLEL_DEFAULT_OK=1." >&2
      exit 1
    fi
  fi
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
    -ngl "$NGL"
    $MMAP_MODE
    --parallel "$LLAMA_PARALLEL"
    $EXTRA_CMD_SWITCHES
    --host 0.0.0.0
    --port $PORT
  )

if [[ "$MODE" == "embeddings" ]]; then
  LLAMA_CMD+=(--embeddings)
fi
if [[ -n "$POOLING_VALUE" ]]; then
  LLAMA_CMD+=(--pooling "$POOLING_VALUE")
fi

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
