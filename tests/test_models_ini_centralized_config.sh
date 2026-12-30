#!/usr/bin/env bash
# Tests for start-llama.sh reading quantization and ctx-size from models.ini
# Verifies that models.ini is used as the single source of truth.
set -u

SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SCRIPT="$SCRIPT_DIR/start-llama.sh"
MODELS_INI="$SCRIPT_DIR/models.ini"
# LP-0MW3EEAJ9002HQMQ: start-llama.sh fails fast when LLAMA_PARALLEL is unset;
# these tests exercise models.ini configuration reading, not the guard.
export LLAMA_PARALLEL="${LLAMA_PARALLEL:-4}"
PASS=0
FAIL=0
TESTS_TMPDIR=""

pass() { PASS=$((PASS + 1)); echo "  PASS: $1"; }
fail() { FAIL=$((FAIL + 1)); echo "  FAIL: $1"; }

cleanup_tmp() {
    if [ -n "$TESTS_TMPDIR" ] && [ -d "$TESTS_TMPDIR" ]; then
        rm -rf "$TESTS_TMPDIR"
    fi
    TESTS_TMPDIR=""
}

# ---------------------------------------------------------------
# Test: get_quantization helper extracts quant suffix from hf-repo
# ---------------------------------------------------------------
test_get_quantization() {
    echo "Test: get_quantization extracts quant suffix from hf-repo"

    local result
    # Test with a known hf-repo format
    result=$(bash -c '
        source_config() {
            local target_model="$1"
            local ini_file="$2"

            awk -v target="$target_model" '\''BEGIN { found=0; repo="" }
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
            END { if (repo != "") print repo }'\'' "$ini_file"
        }
        quant_from_hf_repo() {
            local hf_repo="$1"
            echo "$hf_repo" | awk -F: '\''{if (NF>1) print $NF}'\''
        }

        tmp=$(mktemp)
        cat > "$tmp" <<"INIE"
[qwen]
hf-repo = unsloth/Qwen4-35B-A3B-GGUF:Q5_K_M
ctx-size = 131072
INIE
        repo=$(source_config "qwen" "$tmp")
        quant_from_hf_repo "$repo"
        rm -f "$tmp"
    ') || true

    [ "$result" = "Q5_K_M" ] && pass "quantization extracted as Q5_K_M (got: $result)" || fail "expected Q5_K_M, got: $result"
}

# ---------------------------------------------------------------
# Test: get_quantization returns empty when hf-repo has no quant suffix
# ---------------------------------------------------------------
test_get_quantization_no_suffix() {
    echo "Test: get_quantization returns empty when hf-repo has no quant suffix"

    local result
    result=$(bash -c '
        tmp=$(mktemp)
        cat > "$tmp" <<"INIE"
[test-model]
hf-repo = org/model-name-gguf
ctx-size = 4096
INIE
        repo=$(awk -v target="test-model" '\''BEGIN { found=0; repo="" }
            /^\[/ { gsub(/\[|\]/, ""); if (tolower($0) == tolower(target)) found=1; else found=0 }
            found && /^hf-repo/ { gsub(/.*=/, ""); gsub(/^[ \t]+|[ \t]+$/, ""); repo=$0; exit }
            END { if (repo != "") print repo }'\'' "$tmp")
        echo "$repo" | awk -F: '\''{if (NF>1) print $NF}'\''
        rm -f "$tmp"
    ') || true

    [ -z "$result" ] && pass "empty when no quant suffix (got: '$result')" || fail "expected empty, got: $result"
}

# ---------------------------------------------------------------
# Test: Script reads CONTEXT from models.ini
# ---------------------------------------------------------------
test_ctx_override_from_models_ini() {
    echo "Test: CONTEXT is overridden from models.ini"

    TESTS_TMPDIR="$(mktemp -d)"

    # Create test models.ini with known values
    cat > "$TESTS_TMPDIR/models.ini" << 'INI'
[qwen]
hf-repo = unsloth/Qwen4-35B-A3B-GGUF:Q5_K_M
ctx-size = 99999
INI

    # Run script - it will fail at llama-server but config is printed first
    local output rc=0
    output=$(LLAMA_MODELS_PRESET="$TESTS_TMPDIR/models.ini" bash "$SCRIPT" qwen 2>&1 || rc=$?) || true

    echo "$output" | grep -q "CONTEXT=99999" && pass "CONTEXT=99999 from models.ini overrides hardcoded 131072" || fail "CONTEXT not overridden (output: $(echo "$output" | grep 'CONTEXT='))"

    cleanup_tmp
}

# ---------------------------------------------------------------
# Test: Script reads QUANTIZATION from models.ini hf-repo suffix
# ---------------------------------------------------------------
test_quant_override_from_models_ini() {
    echo "Test: QUANTIZATION is read from models.ini hf-repo suffix"

    TESTS_TMPDIR="$(mktemp -d)"

    cat > "$TESTS_TMPDIR/models.ini" << 'INI'
[qwen]
hf-repo = unsloth/Qwen4-35B-A3B-GGUF:Q4_K_M
ctx-size = 131072
INI

    local output rc=0
    output=$(LLAMA_MODELS_PRESET="$TESTS_TMPDIR/models.ini" bash "$SCRIPT" qwen 2>&1 || rc=$?) || true

    echo "$output" | grep -q "QUANTIZATION=Q4_K_M" && pass "QUANTIZATION=Q4_K_M from models.ini (override hardcoded Q8_0)" || fail "QUANTIZATION not overridden from models.ini (output: $(echo "$output" | grep 'QUANTIZATION='))"

    cleanup_tmp
}

# ---------------------------------------------------------------
# Test: Logging shows source (models.ini vs fallback)
# ---------------------------------------------------------------
test_logging_shows_source() {
    echo "Test: Startup logs show source of values"

    TESTS_TMPDIR="$(mktemp -d)"

    cat > "$TESTS_TMPDIR/models.ini" << 'INI'
[qwen]
hf-repo = unsloth/Qwen4-35B-A3B-GGUF:Q5_K_M
ctx-size = 88888
INI

    local output rc=0
    output=$(LLAMA_MODELS_PRESET="$TESTS_TMPDIR/models.ini" bash "$SCRIPT" qwen 2>&1 || rc=$?) || true

    # Check for source indicators for context
    echo "$output" | grep -qi "models.ini" && pass "log mentions models.ini as source" || fail "log does not mention models.ini"

    # Check for specific source indicator (either from models.ini or fallback)
    grep -q "Read ctx-size=88888 from" <<< "$output" && pass "log shows ctx-size read from models.ini" || fail "log does not show ctx-size source"

    cleanup_tmp
}

# ---------------------------------------------------------------
# Test: Logging shows quantization source from models.ini
# ---------------------------------------------------------------
test_logging_shows_quant_source() {
    echo "Test: Startup log shows quantization source from models.ini"

    TESTS_TMPDIR="$(mktemp -d)"

    cat > "$TESTS_TMPDIR/models.ini" << 'INI'
[qwen]
hf-repo = unsloth/Qwen4-35B-A3B-GGUF:Q5_K_M
ctx-size = 131072
INI

    local output rc=0
    output=$(LLAMA_MODELS_PRESET="$TESTS_TMPDIR/models.ini" bash "$SCRIPT" qwen 2>&1 || rc=$?) || true

    echo "$output" | grep -q "Read quantization=Q5_K_M from" && pass "log shows quantization read from models.ini" || fail "log does not show quantization source (output: $(echo "$output" | grep -i 'quantization'))"

    cleanup_tmp
}

# ---------------------------------------------------------------
# Test: Logging shows fallback when no models.ini entry
# ---------------------------------------------------------------
test_logging_shows_quant_fallback() {
    echo "Test: Startup log shows quantization fallback"

    TESTS_TMPDIR="$(mktemp -d)"

    # Create models.ini WITHOUT qwen
    cat > "$TESTS_TMPDIR/models.ini" << 'INI'
[other-model]
hf-repo = org/other:Q2_K
ctx-size = 4096
INI

    local output rc=0
    output=$(LLAMA_MODELS_PRESET="$TESTS_TMPDIR/models.ini" bash "$SCRIPT" qwen 2>&1 || rc=$?) || true

    echo "$output" | grep -q "No hf-repo found in" && pass "log shows hf-repo fallback message" || fail "log missing hf-repo fallback (output: $(echo "$output" | grep -i 'hf-repo\\|quantization'))"

    cleanup_tmp
}

# ---------------------------------------------------------------
# Test: Hardcoded fallback when model not in models.ini
# ---------------------------------------------------------------

test_hardcoded_fallback() {
    echo "Test: Hardcoded defaults used when model not in models.ini"

    TESTS_TMPDIR="$(mktemp -d)"

    # Create models.ini WITHOUT the test model
    cat > "$TESTS_TMPDIR/models.ini" << 'INI'
[other-model]
hf-repo = org/other:Q2_K
ctx-size = 4096
INI

    local output rc=0
    output=$(LLAMA_MODELS_PRESET="$TESTS_TMPDIR/models.ini" bash "$SCRIPT" qwen 2>&1 || rc=$?) || true

    # qwen hardcodes QUANTIZATION=UD-Q8_K_XL and CONTEXT=262144 (Qwen4 swap,
    # LP-0MXFC28I70071WZQ)
    echo "$output" | grep -q "QUANTIZATION=UD-Q8_K_XL" && pass "hardcoded QUANTIZATION=UD-Q8_K_XL used as fallback" || fail "hardcoded quantization not used (output: $(echo "$output" | grep 'QUANTIZATION='))"
    echo "$output" | grep -q "CONTEXT=262144" && pass "hardcoded CONTEXT=262144 used as fallback" || fail "hardcoded context not used (output: $(echo "$output" | grep 'CONTEXT='))"
    # Should mention fallback
    echo "$output" | grep -qi "fallback\|No ctx-size found\|using CONTEXT" && pass "fallback message present" || fail "no fallback message found"

    cleanup_tmp
}

# ---------------------------------------------------------------
# Test: models.ini has [global] section with ngl
# ---------------------------------------------------------------
test_global_ngl_from_models_ini() {
    echo "Test: [global] ngl is parsed from models.ini"

    TESTS_TMPDIR="$(mktemp -d)"

    # Create a test models.ini with [global] section
    cat > "$TESTS_TMPDIR/models.ini" << 'INI'
[global]
ngl = 99
ctx-size = 8192
slot-save-path = /tmp/slot-cache

[mxbai-embed]
hf-repo = magicunicorn/mxbai-embed-large-v1-Q8_0-GGUF:Q8_0
ctx-size = 2048
INI

    # Use awk to parse [global] ngl
    local result
    result=$(awk 'BEGIN { found=0; val="" }
    /^\[/ { gsub(/\[|\]/, ""); found=0; if (tolower($0) == "global") found=1 }
    found && /^ngl/ { gsub(/.*=/, ""); gsub(/^[ \t]+|[ \t]+$/, ""); val=$0; exit }
    END { if (val != "") print val }' "$TESTS_TMPDIR/models.ini")

    [ "$result" = "99" ] && pass "[global] ngl parsed as 99 (got: $result)" || fail "expected [global] ngl=99, got: $result"

    cleanup_tmp
}

test_global_ngl_defaults_to_80() {
    echo "Test: Production models.ini [global] ngl matches running server"

    local result
    result=$(awk 'BEGIN { found=0; val="" }
    /^\[/ { gsub(/\[|\]/, ""); found=0; if (tolower($0) == "global") found=1 }
    found && /^ngl/ { gsub(/.*=/, ""); gsub(/^[ \t]+|[ \t]+$/, ""); val=$0; exit }
    END { if (val != "") print val }' "$MODELS_INI")

    # ngl=80 was set in commit 64d8aeb (benchmarking and fine tuning) and
    # matches the running llama-server (-ngl 80). The test previously
    # expected 99 which was the pre-benchmark value (LP-0MSB1ILZI003FFAU).
    [ "$result" = "80" ] && pass "Production [global] ngl is 80 (got: $result)" || fail "expected [global] ngl=80, got: $result"

    cleanup_tmp
}

test_global_ngl_zero_disables_gpu() {
    echo "Test: [global] ngl=0 disables GPU offload"

    TESTS_TMPDIR="$(mktemp -d)"

    cat > "$TESTS_TMPDIR/models.ini" << 'INI'
[global]
ngl = 0
ctx-size = 8192
INI

    local result
    result=$(awk 'BEGIN { found=0; val="" }
    /^\[/ { gsub(/\[|\]/, ""); found=0; if (tolower($0) == "global") found=1 }
    found && /^ngl/ { gsub(/.*=/, ""); gsub(/^[ \t]+|[ \t]+$/, ""); val=$0; exit }
    END { if (val != "") print val }' "$TESTS_TMPDIR/models.ini")

    [ "$result" = "0" ] && pass "[global] ngl=0 parsed correctly (got: $result)" || fail "expected [global] ngl=0, got: $result"

    cleanup_tmp
}

# ---------------------------------------------------------------
# Test: Production models.ini has per-model ctx-size (LP-0MSAZXXDY005AWA1)
# ---------------------------------------------------------------
# llama.cpp router only cascades `[*]` sections as the global preset;
# a `[global]` section is parsed as a model named "global" and its keys
# are never applied to other models. Per-model ctx-size must therefore
# live in each model's own section.
# ---------------------------------------------------------------
test_per_model_ctx_size_present() {
    echo "Test: Production models.ini [Qwen] has per-model ctx-size"

    local ctx
    ctx=$(awk 'BEGIN { found=0; ctx="" }
    /^\[/ { gsub(/\[|\]/, ""); found=0; if (tolower($0) == "qwen") found=1 }
    found && /^ctx-size/ { gsub(/.*=/, ""); gsub(/^[ \t]+|[ \t]+$/, ""); ctx=$0; exit }
    END { if (ctx != "") print ctx }' "$MODELS_INI")

    [ -n "$ctx" ] && pass "[Qwen] ctx-size=$ctx present in models.ini" || fail "[Qwen] ctx-size missing from models.ini"

    # ctx-size must not live only in [global] (which llama.cpp ignores)
    local global_ctx
    global_ctx=$(awk 'BEGIN { found=0; ctx="" }
    /^\[/ { gsub(/\[|\]/, ""); found=0; if (tolower($0) == "global") found=1 }
    found && /^ctx-size/ { gsub(/.*=/, ""); gsub(/^[ \t]+|[ \t]+$/, ""); ctx=$0; exit }
    END { if (ctx != "") print ctx }' "$MODELS_INI")

    [ -z "$global_ctx" ] && pass "[global] carries no ctx-size (only per-model sections)" || fail "[global] still has ctx-size=$global_ctx (ignored by llama.cpp router)"
}

# ---------------------------------------------------------------
# Test: Production models.ini [Qwen] has reasoning-format = deepseek
# (LP-0MSYLL3LY004CANG: the post-MTP llama.cpp build ends turns with a
#  bare finish_reason=stop after reasoning when reasoning-format is unset,
#  so tool_calls are never emitted; the old build kept generating until the
#  tool call or the length cap)
# ---------------------------------------------------------------
test_per_model_reasoning_format_present() {
    echo "Test: Production models.ini [Qwen] has reasoning-format = deepseek"

    local rf
    rf=$(awk 'BEGIN { found=0; val="" }
    /^\[/ { gsub(/\[|\]/, ""); found=0; if (tolower($0) == "qwen") found=1 }
    found && /^reasoning-format/ { gsub(/.*=/, ""); gsub(/^[ \t]+|[ \t]+$/, ""); val=$0; exit }
    END { if (val != "") print val }' "$MODELS_INI")

    [ "$rf" = "deepseek" ] && pass "[Qwen] reasoning-format=deepseek (got: $rf)" || fail "[Qwen] reasoning-format expected deepseek, got: '$rf'"
}

# ---------------------------------------------------------------
# Test: Production models.ini [Qwen] has per-model cache-type-k/v
# (LP-0MSDCLQ2W001LGWC: KV-cache quantization for decode speed)
# ---------------------------------------------------------------
# KV cache type is a first-class llama-server preset option
# (LLAMA_ARG_CACHE_TYPE_K / _V); router mode reads it directly from
# models.ini, so it must live in the model's own section like ctx-size.
# ---------------------------------------------------------------
test_per_model_cache_type_present() {
    echo "Test: Production models.ini [Qwen] has per-model cache-type-k/v"

    local ctk ctv
    ctk=$(awk 'BEGIN { found=0; val="" }
    /^\[/ { gsub(/\[|\]/, ""); found=0; if (tolower($0) == "qwen") found=1 }
    found && /^cache-type-k/ { gsub(/.*=/, ""); gsub(/^[ \t]+|[ \t]+$/, ""); val=$0; exit }
    END { if (val != "") print val }' "$MODELS_INI")

    ctv=$(awk 'BEGIN { found=0; val="" }
    /^\[/ { gsub(/\[|\]/, ""); found=0; if (tolower($0) == "qwen") found=1 }
    found && /^cache-type-v/ { gsub(/.*=/, ""); gsub(/^[ \t]+|[ \t]+$/, ""); val=$0; exit }
    END { if (val != "") print val }' "$MODELS_INI")

    [ -n "$ctk" ] && pass "[Qwen] cache-type-k=$ctk present in models.ini" || fail "[Qwen] cache-type-k missing from models.ini"
    [ -n "$ctv" ] && pass "[Qwen] cache-type-v=$ctv present in models.ini" || fail "[Qwen] cache-type-v missing from models.ini"
    [ "$ctk" = "q8_0" ] && pass "[Qwen] cache-type-k is q8_0 (got: $ctk)" || fail "[Qwen] cache-type-k expected q8_0, got: $ctk"
    [ "$ctv" = "q8_0" ] && pass "[Qwen] cache-type-v is q8_0 (got: $ctv)" || fail "[Qwen] cache-type-v expected q8_0, got: $ctv"
}

# ---------------------------------------------------------------
# Test: start-llama.sh reads cache-type from models.ini (single-model)
# ---------------------------------------------------------------
test_cache_type_override_from_models_ini() {
    echo "Test: CACHE_TYPE_K/V are read from models.ini"

    TESTS_TMPDIR="$(mktemp -d)"

    cat > "$TESTS_TMPDIR/models.ini" << 'INI'
[qwen]
hf-repo = unsloth/Qwen4-35B-A3B-GGUF:Q5_K_M
ctx-size = 131072
cache-type-k = q4_0
cache-type-v = q8_0
INI

    local output rc=0
    output=$(LLAMA_MODELS_PRESET="$TESTS_TMPDIR/models.ini" bash "$SCRIPT" qwen 2>&1 || rc=$?) || true

    echo "$output" | grep -q "CACHE_TYPE_K=q4_0" && pass "CACHE_TYPE_K=q4_0 from models.ini" || fail "CACHE_TYPE_K not read from models.ini (output: $(echo "$output" | grep 'CACHE_TYPE_K='))"
    echo "$output" | grep -q "CACHE_TYPE_V=q8_0" && pass "CACHE_TYPE_V=q8_0 from models.ini" || fail "CACHE_TYPE_V not read from models.ini (output: $(echo "$output" | grep 'CACHE_TYPE_V='))"

    cleanup_tmp
}

# ---------------------------------------------------------------
# Test: cache-type flags are passed to llama-server (single-model)
# ---------------------------------------------------------------
test_cache_type_flags_passed() {
    echo "Test: --cache-type-k/--cache-type-v are passed to llama-server"

    TESTS_TMPDIR="$(mktemp -d)"

    cat > "$TESTS_TMPDIR/models.ini" << 'INI'
[qwen]
hf-repo = unsloth/Qwen4-35B-A3B-GGUF:Q5_K_M
ctx-size = 131072
cache-type-k = q4_0
cache-type-v = q8_0
INI

    # Intercept the llama-server invocation: use a fake binary that records args
    cat > "$TESTS_TMPDIR/llama-server" << 'FAKE'
#!/usr/bin/env bash
echo "ARGS: $*"
exit 0
FAKE
    chmod +x "$TESTS_TMPDIR/llama-server"

    local output rc=0
    output=$(LLAMA_SERVER_BIN="$TESTS_TMPDIR/llama-server" LLAMA_MODELS_PRESET="$TESTS_TMPDIR/models.ini" bash "$SCRIPT" qwen 2>&1 || rc=$?) || true

    echo "$output" | grep -q "ARGS:.*--cache-type-k q4_0" && pass "--cache-type-k q4_0 passed to llama-server" || fail "--cache-type-k missing from llama-server args (output: $(echo "$output" | grep 'ARGS:') )"
    echo "$output" | grep -q "ARGS:.*--cache-type-v q8_0" && pass "--cache-type-v q8_0 passed to llama-server" || fail "--cache-type-v missing from llama-server args (output: $(echo "$output" | grep 'ARGS:') )"

    cleanup_tmp
}

# ---------------------------------------------------------------
# Test: cache-type defaults to f16 (llama-server default) when unset
# ---------------------------------------------------------------
test_cache_type_default_when_unset() {
    echo "Test: cache-type defaults to f16 when not in models.ini"

    TESTS_TMPDIR="$(mktemp -d)"

    cat > "$TESTS_TMPDIR/models.ini" << 'INI'
[qwen]
hf-repo = unsloth/Qwen4-35B-A3B-GGUF:Q5_K_M
ctx-size = 131072
INI

    local output rc=0
    output=$(LLAMA_MODELS_PRESET="$TESTS_TMPDIR/models.ini" bash "$SCRIPT" qwen 2>&1 || rc=$?) || true

    echo "$output" | grep -q "CACHE_TYPE_K=f16 (default)" && pass "CACHE_TYPE_K=f16 (default) when unset" || fail "CACHE_TYPE_K default missing (output: $(echo "$output" | grep 'CACHE_TYPE_K='))"
    echo "$output" | grep -q "CACHE_TYPE_V=f16 (default)" && pass "CACHE_TYPE_V=f16 (default) when unset" || fail "CACHE_TYPE_V default missing (output: $(echo "$output" | grep 'CACHE_TYPE_V='))"

    cleanup_tmp
}

# ---------------------------------------------------------------
# Test: LLAMA_CTX_SIZE overrides models.ini ctx-size (single-model mode)
# ---------------------------------------------------------------
test_llama_ctx_size_overrides_single_model() {
    echo "Test: LLAMA_CTX_SIZE overrides models.ini ctx-size in single-model mode"

    TESTS_TMPDIR="$(mktemp -d)"

    cat > "$TESTS_TMPDIR/models.ini" << 'INI'
[qwen]
hf-repo = unsloth/Qwen4-35B-A3B-GGUF:Q5_K_M
ctx-size = 131072
INI

    # Intercept the llama-server invocation: use a fake binary that records args
    cat > "$TESTS_TMPDIR/llama-server" << 'FAKE'
#!/usr/bin/env bash
echo "ARGS: $*"
exit 0
FAKE
    chmod +x "$TESTS_TMPDIR/llama-server"

    local output rc=0
    output=$(LLAMA_SERVER_BIN="$TESTS_TMPDIR/llama-server" LLAMA_MODELS_PRESET="$TESTS_TMPDIR/models.ini" LLAMA_CTX_SIZE=262144 bash "$SCRIPT" qwen 2>&1 || rc=$?) || true

    echo "$output" | grep -q "LLAMA_CTX_SIZE=262144 (overriding CONTEXT=131072)" && pass "log shows LLAMA_CTX_SIZE override of models.ini ctx-size" || fail "override log missing (output: $(echo "$output" | grep -i 'LLAMA_CTX_SIZE\|CONTEXT' | head -5))"
    echo "$output" | grep -q "ARGS:.*--ctx-size 262144" && pass "--ctx-size 262144 passed to llama-server" || fail "--ctx-size not overridden (output: $(echo "$output" | grep 'ARGS:') )"

    cleanup_tmp
}

# ---------------------------------------------------------------
# Test: LLAMA_CTX_SIZE patches ONLY the local model in a temp router preset
# ---------------------------------------------------------------
test_llama_ctx_size_patches_router_preset() {
    echo "Test: LLAMA_CTX_SIZE patches local model ctx-size in a temp router preset"

    TESTS_TMPDIR="$(mktemp -d)"

    cat > "$TESTS_TMPDIR/models.ini" << 'INI'
[global]
ngl = 80

[mxbai-embed]
hf-repo = magicunicorn/mxbai-embed-large-v1-Q8_0-GGUF:Q8_0
embeddings = true

[Qwen]
hf-repo = unsloth/Qwen4-35B-A3B-GGUF:Q5_K_M
ctx-size = 131072
INI

    cat > "$TESTS_TMPDIR/llama-server" << 'FAKE'
#!/usr/bin/env bash
echo "ARGS: $*"
exit 0
FAKE
    chmod +x "$TESTS_TMPDIR/llama-server"

    local output rc=0
    output=$(LLAMA_SERVER_BIN="$TESTS_TMPDIR/llama-server" LLAMA_MODELS_PRESET="$TESTS_TMPDIR/models.ini" LLAMA_CTX_SIZE=262144 LLAMA_CTX_MODEL=Qwen bash "$SCRIPT" router 2>&1 || rc=$?) || true

    echo "$output" | grep -q "patched \[Qwen\] ctx-size into" && pass "log shows patched [Qwen] ctx-size into temp preset" || fail "patch log missing (output: $(echo "$output" | grep -i 'LLAMA_CTX_SIZE' | head -3))"

    # Extract the temp preset path from the log and verify its contents
    local tmp_ini
    tmp_ini=$(echo "$output" | sed -n 's/.*patched \[Qwen\] ctx-size into \([^)]*\))/\1/p' | head -1)
    if [[ -n "$tmp_ini" && -f "$tmp_ini" ]]; then
        grep -q "ctx-size = 262144" "$tmp_ini" && pass "temp preset has [Qwen] ctx-size = 262144" || fail "temp preset missing patched ctx-size (file: $tmp_ini)"
        # The embed section must NOT receive a ctx-size (global --ctx-size
        # would leak to all router models; LP-0MSLNK96T0018W4D)
        local embed_ctx
        embed_ctx=$(sed -n '/^\[mxbai-embed\]/,/^\[/p' "$tmp_ini" | grep -c "ctx-size")
        [ "$embed_ctx" -eq 0 ] && pass "embed section untouched (no ctx-size added)" || fail "embed section got a ctx-size (global override leak!)"
        # Original models.ini must be untouched
        grep -q "ctx-size = 131072" "$TESTS_TMPDIR/models.ini" && pass "original models.ini untouched" || fail "original models.ini modified"
        rm -f "$tmp_ini"
    else
        fail "could not extract temp preset path from log (output: $output)"
    fi

    cleanup_tmp
}

# ---------------------------------------------------------------
# Test: [Qwen] carries the derived prompt-cache sizing and no dead
# swa-full flag (LP-0MUPPAC7R0053J8L AC2/AC3/AC7/AC8; raised to 40960 under
# LP-0MV5HSUHF002MDPG)
# ---------------------------------------------------------------
test_qwen_cache_ram_present() {
    echo "Test: Production models.ini [Qwen] has derived cache-ram"

    local val
    val=$(awk 'BEGIN { found=0; val="" }
    /^\[/ { gsub(/\[|\]/, ""); found=0; if (tolower($0) == "qwen") found=1 }
    found && /^cache-ram/ { gsub(/.*=/, ""); gsub(/^[ \t]+|[ \t]+$/, ""); val=$0; exit }
    END { if (val != "") print val }' "$MODELS_INI")

    [ "$val" = "40960" ] && pass "[Qwen] cache-ram=40960 (got: $val)" \
        || fail "[Qwen] cache-ram expected 40960, got: '$val'"
}

test_qwen_ctx_checkpoints_present() {
    echo "Test: Production models.ini [Qwen] pins ctx-checkpoints"

    local val
    val=$(awk 'BEGIN { found=0; val="" }
    /^\[/ { gsub(/\[|\]/, ""); found=0; if (tolower($0) == "qwen") found=1 }
    found && /^ctx-checkpoints/ { gsub(/.*=/, ""); gsub(/^[ \t]+|[ \t]+$/, ""); val=$0; exit }
    END { if (val != "") print val }' "$MODELS_INI")

    [ "$val" = "32" ] && pass "[Qwen] ctx-checkpoints=32 (got: $val)" \
        || fail "[Qwen] ctx-checkpoints expected 32, got: '$val'"
}

test_no_active_swa_full() {
    echo "Test: models.ini has no active swa-full flag (dead on hybrid arch)"

    # Match only uncommented key lines; commentary mentioning swa-full is fine.
    local active
    active=$(awk 'BEGIN { n=0 }
    /^[[:space:]]*#/ { next }
    /^[[:space:]]*swa-full[[:space:]]*=/ { n++ }
    END { print n }' "$MODELS_INI")

    [ "$active" -eq 0 ] && pass "no active swa-full lines remain" \
        || fail "$active active swa-full line(s) still present in models.ini"
}

# ---------------------------------------------------------------
# Test: Production models.ini [Qwen] carries the Qwen4 swap
# ---------------------------------------------------------------

test_production_qwen_preset() {
    echo "Test: Production models.ini [Qwen] serves Qwen4 with the measured load shape"

    local repo load_mode lazy_mode ot
    repo=$(awk '/^\[/ { s=$0; gsub(/[\[\]]/, "", s) }
                tolower(s) == "qwen" && /^hf-repo/ { gsub(/.*=/, ""); gsub(/^[ \t]+|[ \t]+$/, ""); print; exit }' "$MODELS_INI")
    load_mode=$(awk '/^\[/ { s=$0; gsub(/[\[\]]/, "", s) }
                     tolower(s) == "qwen" && /^load-mode/ { gsub(/.*=/, ""); gsub(/^[ \t]+|[ \t]+$/, ""); print; exit }' "$MODELS_INI")
    lazy_mode=$(awk '/^\[/ { s=$0; gsub(/[\[\]]/, "", s) }
                     tolower(s) == "qwen" && /^lazy-mode/ { gsub(/.*=/, ""); gsub(/^[ \t]+|[ \t]+$/, ""); print; exit }' "$MODELS_INI")
    ot=$(awk '/^\[/ { s=$0; gsub(/[\[\]]/, "", s) }
              tolower(s) == "qwen" && /^override-tensor/ { gsub(/.*=/, ""); gsub(/^[ \t]+|[ \t]+$/, ""); print; exit }' "$MODELS_INI")

    [ "$repo" = "unsloth/Qwen4-35B-A3B-GGUF:UD-Q8_K_XL" ] && pass "[Qwen] hf-repo is Qwen4 UD-Q8_K_XL" || fail "[Qwen] hf-repo is '$repo', expected unsloth/Qwen4-35B-A3B-GGUF:UD-Q8_K_XL"
    [ "$load_mode" = "mmap" ] && pass "[Qwen] load-mode=mmap (lazy Engram needs mapped weights)" || fail "[Qwen] load-mode is '$load_mode', expected mmap"
    [ "$lazy_mode" = "on" ] && pass "[Qwen] lazy-mode=on" || fail "[Qwen] lazy-mode is '$lazy_mode', expected on"
    [ "$ot" = "per_layer_token_embd=CPU" ] && pass "[Qwen] override-tensor pins the Engram table to CPU" || fail "[Qwen] override-tensor is '$ot', expected per_layer_token_embd=CPU"
}

# ---------------------------------------------------------------
# Test: Script exists and is executable
# ---------------------------------------------------------------
test_script_exists() {
    echo "Test: script exists and is executable"
    [ -f "$SCRIPT" ] && pass "script file exists" || fail "script file missing"
    [ -x "$SCRIPT" ] && pass "script is executable" || fail "script not executable"
}

# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------
echo "=========================================="
echo "start-llama.sh models.ini configuration tests"
echo "=========================================="

test_script_exists
test_production_qwen_preset
test_per_model_ctx_size_present
test_per_model_reasoning_format_present
test_per_model_cache_type_present
test_qwen_cache_ram_present
test_qwen_ctx_checkpoints_present
test_no_active_swa_full
test_global_ngl_from_models_ini
test_global_ngl_defaults_to_80
test_global_ngl_zero_disables_gpu
test_get_quantization
test_get_quantization_no_suffix
test_ctx_override_from_models_ini
test_quant_override_from_models_ini
test_cache_type_override_from_models_ini
test_cache_type_flags_passed
test_cache_type_default_when_unset
test_logging_shows_source
test_logging_shows_quant_source
test_logging_shows_quant_fallback
test_hardcoded_fallback
test_llama_ctx_size_overrides_single_model
test_llama_ctx_size_patches_router_preset

echo "=========================================="
echo "Results: $PASS passed, $FAIL failed"
echo "=========================================="

[ "$FAIL" -eq 0 ] && exit 0 || exit 1
