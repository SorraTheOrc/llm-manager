#!/usr/bin/env bash
# Tests for scripts/release.sh — the repo-local release prelude for the
# keyless local LLM provider (LP-0MY63ELWA0006UT7).
#
# The harness sandboxes the wrapper:
#   * a fake `node` on PATH records the environment and arguments the
#     wrapper's `exec node <run-release.js> "$@"` actually delivers,
#   * a stub ship-skill directory (via SHIP_SKILL_DIR) supplies the
#     run-release.js entry point, so no real release is ever attempted.
#
# Covers:
#   AC1 — default exports (LLM_BASE_URL/LLM_MODEL) without overriding
#         explicit operator values, and argument pass-through.
#   AC3 — an unreachable local proxy is never a hard wrapper error (the
#         wrapper does not probe the proxy; the shared LLM caller degrades
#         to null on its own).
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WRAPPER="$REPO_ROOT/scripts/release.sh"

TESTS_TMPDIR=""
PASS=0
FAIL=0

pass() { PASS=$((PASS + 1)); echo "  PASS: $1"; }
fail() { FAIL=$((FAIL + 1)); echo "  FAIL: $1"; }

cleanup_tmp() {
    if [ -n "$TESTS_TMPDIR" ] && [ -d "$TESTS_TMPDIR" ]; then
        rm -rf "$TESTS_TMPDIR"
    fi
    TESTS_TMPDIR=""
}
trap cleanup_tmp EXIT

# ---------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------

# Install a fake `node` that records the args and LLM_* env it receives.
make_fake_node() {
    local bindir="$1"
    mkdir -p "$bindir"
    cat > "$bindir/node" <<'FAKE'
#!/usr/bin/env bash
{
    printf 'ARGS:'
    for a in "$@"; do printf ' [%s]' "$a"; done
    printf '\n'
    printf 'LLM_BASE_URL=%s\n' "${LLM_BASE_URL-<unset>}"
    printf 'LLM_MODEL=%s\n' "${LLM_MODEL-<unset>}"
} >> "$FAKE_NODE_LOG"
exit "${FAKE_NODE_EXIT:-0}"
FAKE
    chmod +x "$bindir/node"
}

# Create a stub ship-skill directory with the run-release.js entry point.
make_stub_skill() {
    local skilldir="$1"
    mkdir -p "$skilldir/scripts"
    echo '// stub' > "$skilldir/scripts/run-release.js"
}

# VAR=value environment overrides applied to the wrapper run (set per test;
# applied via export in a subshell — never through `env`, whose option parser
# rejects wrapper flags like --dry-run).
RUN_WRAPPER_ENV=()

# Run the wrapper with the fake node/skill in place; "$@" are the wrapper's
# own arguments, forwarded verbatim. Sets WRAPPER_RC, WRAPPER_OUT, WRAPPER_ERR.
run_wrapper() {
    local log="$1"; shift
    (
        unset LLM_BASE_URL LLM_MODEL
        export FAKE_NODE_LOG="$log"
        export PATH="$TESTS_TMPDIR/bin:$PATH"
        export SHIP_SKILL_DIR="$TESTS_TMPDIR/skill"
        local assign
        for assign in ${RUN_WRAPPER_ENV[@]+"${RUN_WRAPPER_ENV[@]}"}; do
            export "$assign"
        done
        bash "$WRAPPER" "$@" 2>"$TESTS_TMPDIR/err" > "$TESTS_TMPDIR/out"
        echo $? > "$TESTS_TMPDIR/rc"
    )
    WRAPPER_RC="$(cat "$TESTS_TMPDIR/rc")"
    WRAPPER_OUT="$(cat "$TESTS_TMPDIR/out")"
    WRAPPER_ERR="$(cat "$TESTS_TMPDIR/err")"
}

# ---------------------------------------------------------------
# Test: AC1 — default env exports reach the release script
# ---------------------------------------------------------------
test_defaults_exported() {
    echo "Test: wrapper exports local-proxy defaults when LLM_* unset"
    TESTS_TMPDIR="$(mktemp -d)"
    make_fake_node "$TESTS_TMPDIR/bin"
    make_stub_skill "$TESTS_TMPDIR/skill"
    local log="$TESTS_TMPDIR/node.log"

    run_wrapper "$log"
    if [ "$WRAPPER_RC" -eq 0 ] \
        && grep -q '^LLM_BASE_URL=http://localhost:8000/v1$' "$log" \
        && grep -q '^LLM_MODEL=author$' "$log"; then
        pass "defaults LLM_BASE_URL=http://localhost:8000/v1, LLM_MODEL=author"
    else
        fail "defaults not exported (rc=$WRAPPER_RC, log=$(cat "$log" 2>/dev/null))"
    fi
    cleanup_tmp
}

# ---------------------------------------------------------------
# Test: AC1 — explicit operator values are NOT overridden
# ---------------------------------------------------------------
test_explicit_env_preserved() {
    echo "Test: wrapper preserves explicit LLM_BASE_URL/LLM_MODEL"
    TESTS_TMPDIR="$(mktemp -d)"
    make_fake_node "$TESTS_TMPDIR/bin"
    make_stub_skill "$TESTS_TMPDIR/skill"
    local log="$TESTS_TMPDIR/node.log"

    RUN_WRAPPER_ENV=(
        LLM_BASE_URL="https://proxy.internal.example/v1"
        LLM_MODEL="custom-model"
    )
    run_wrapper "$log"
    if [ "$WRAPPER_RC" -eq 0 ] \
        && grep -q '^LLM_BASE_URL=https://proxy.internal.example/v1$' "$log" \
        && grep -q '^LLM_MODEL=custom-model$' "$log"; then
        pass "explicit env values pass through untouched"
    else
        fail "explicit env values were overridden (rc=$WRAPPER_RC, log=$(cat "$log" 2>/dev/null))"
    fi
    cleanup_tmp
}

# ---------------------------------------------------------------
# Test: AC1 — all arguments are forwarded verbatim
# ---------------------------------------------------------------
test_args_passthrough() {
    echo "Test: wrapper forwards all arguments to run-release.js"
    TESTS_TMPDIR="$(mktemp -d)"
    make_fake_node "$TESTS_TMPDIR/bin"
    make_stub_skill "$TESTS_TMPDIR/skill"
    local log="$TESTS_TMPDIR/node.log"

    run_wrapper "$log" --dry-run --bump minor --work-item-id LP-FAKE --force
    if [ "$WRAPPER_RC" -eq 0 ] \
        && grep -q '\[/run-release\.js\|run-release\.js\]' "$log" \
        && grep -q -- 'ARGS:.*\[--dry-run\] \[--bump\] \[minor\] \[--work-item-id\] \[LP-FAKE\] \[--force\]' "$log"; then
        pass "run-release.js path and all arguments forwarded in order"
    else
        fail "argument pass-through broken (rc=$WRAPPER_RC, log=$(cat "$log" 2>/dev/null))"
    fi
    cleanup_tmp
}

# ---------------------------------------------------------------
# Test: wrapper refuses loudly when the ship skill cannot be resolved
# ---------------------------------------------------------------
test_missing_skill_dir_fails() {
    echo "Test: wrapper fails with a clear error when run-release.js is missing"
    TESTS_TMPDIR="$(mktemp -d)"
    make_fake_node "$TESTS_TMPDIR/bin"
    # Deliberately no stub skill directory.
    local log="$TESTS_TMPDIR/node.log"
    : > "$log"

    (
        unset LLM_BASE_URL LLM_MODEL
        export FAKE_NODE_LOG="$log"
        export PATH="$TESTS_TMPDIR/bin:$PATH"
        export SHIP_SKILL_DIR="$TESTS_TMPDIR/no-such-skill"
        bash "$WRAPPER" 2>"$TESTS_TMPDIR/err" > "$TESTS_TMPDIR/out"
        echo $? > "$TESTS_TMPDIR/rc"
    )
    WRAPPER_RC="$(cat "$TESTS_TMPDIR/rc")"
    WRAPPER_OUT="$(cat "$TESTS_TMPDIR/out")"
    WRAPPER_ERR="$(cat "$TESTS_TMPDIR/err")"
    if [ "$WRAPPER_RC" -ne 0 ] && [ -n "$WRAPPER_ERR" ] && [ ! -s "$log" ]; then
        pass "non-zero exit with stderr diagnostic; child never executed"
    else
        fail "expected loud failure (rc=$WRAPPER_RC, err='$WRAPPER_ERR', log='$(cat "$log")')"
    fi
    cleanup_tmp
}

# ---------------------------------------------------------------
# Test: AC3 — an unreachable proxy is never a hard wrapper error
# ---------------------------------------------------------------
test_unreachable_proxy_not_fatal() {
    echo "Test: unreachable LLM_BASE_URL does not make the wrapper fail"
    TESTS_TMPDIR="$(mktemp -d)"
    make_fake_node "$TESTS_TMPDIR/bin"
    make_stub_skill "$TESTS_TMPDIR/skill"
    local log="$TESTS_TMPDIR/node.log"

    # Port 9 (discard) is closed; the wrapper must not probe or fail on it.
    RUN_WRAPPER_ENV=(LLM_BASE_URL="http://127.0.0.1:9/v1")
    run_wrapper "$log"
    if [ "$WRAPPER_RC" -eq 0 ] && grep -q '^LLM_BASE_URL=http://127.0.0.1:9/v1$' "$log"; then
        pass "wrapper execs through; proxy degradation is the caller's concern"
    else
        fail "wrapper treated an unreachable proxy as fatal (rc=$WRAPPER_RC)"
    fi
    cleanup_tmp
}

# ---------------------------------------------------------------
# Run all tests
# ---------------------------------------------------------------
echo "== test_release_prelude.sh =="
test_defaults_exported
test_explicit_env_preserved
test_args_passthrough
test_missing_skill_dir_fails
test_unreachable_proxy_not_fatal

echo
echo "Results: $PASS passed, $FAIL failed"
[ "$FAIL" -eq 0 ]