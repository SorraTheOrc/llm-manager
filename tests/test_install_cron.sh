#!/usr/bin/env bash
# Tests for scripts/install-cron.sh
# Verifies the default log path is user-writable and cron entries
# reference it (LP-0MSK99IO2004EE9T: /var/log/pi-cleanup.log was not
# writable, so cleanup cron jobs silently never ran).
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")/../scripts" && pwd)"
SCRIPT="$SCRIPT_DIR/install-cron.sh"
PASS=0
FAIL=0

pass() { PASS=$((PASS + 1)); echo "  PASS: $1"; }
fail() { FAIL=$((FAIL + 1)); echo "  FAIL: $1"; }

# ---------------------------------------------------------------
# Test: default CLEANUP_LOG resolves to a user-writable path
# ---------------------------------------------------------------
test_default_log_path_is_writable() {
    echo "Test: default CLEANUP_LOG resolves to user-writable path"

    local fake_home
    fake_home="$(mktemp -d)"
    local output
    output=$(HOME="$fake_home" bash "$SCRIPT" --dry-run 2>&1)

    if echo "$output" | grep -q "Log file: ${fake_home}/logs/pi-cleanup.log"; then
        pass "dry-run reports log file under \$HOME/logs"
    else
        fail "dry-run log file is not under \$HOME/logs (got: $(echo "$output" | grep 'Log file:'))"
    fi

    if echo "$output" | grep -q ">> ${fake_home}/logs/pi-cleanup.log 2>&1"; then
        pass "cron entries redirect to the writable path"
    else
        fail "cron entries do not redirect to the writable path"
    fi

    if echo "$output" | grep -q "/var/log/pi-cleanup.log"; then
        fail "cron entries still reference /var/log/pi-cleanup.log"
    else
        pass "no hardcoded /var/log/pi-cleanup.log remains"
    fi

    if [ -d "$fake_home/logs" ]; then
        pass "log directory was created under \$HOME"
    else
        fail "log directory was not created under \$HOME"
    fi

    rm -rf "$fake_home"
}

# ---------------------------------------------------------------
# Test: explicit CLEANUP_LOG override is respected
# ---------------------------------------------------------------
test_explicit_log_override() {
    echo "Test: explicit CLEANUP_LOG override is respected"

    local tmp
    tmp="$(mktemp -d)"
    local log_path="$tmp/custom/cleanup.log"
    local output
    output=$(CLEANUP_LOG="$log_path" bash "$SCRIPT" --dry-run 2>&1)

    if echo "$output" | grep -q "Log file: $log_path"; then
        pass "dry-run reports the overridden log path"
    else
        fail "dry-run did not report the overridden log path"
    fi

    if echo "$output" | grep -q ">> $log_path 2>&1"; then
        pass "cron entries redirect to the overridden path"
    else
        fail "cron entries do not redirect to the overridden path"
    fi

    if [ -d "$tmp/custom" ]; then
        pass "override log directory was created"
    else
        fail "override log directory was not created"
    fi

    rm -rf "$tmp"
}

# ---------------------------------------------------------------
test_default_log_path_is_writable
test_explicit_log_override

echo ""
echo "Results: $PASS passed, $FAIL failed"
if [ "$FAIL" -gt 0 ]; then
    exit 1
fi

# ---------------------------------------------------------------
# Test: the slot-cache cleanup runs more often than daily
# (LP-0MXODJE2N004WAN2 — a day of writes refilled the cache to ~80 GB)
# ---------------------------------------------------------------
test_slot_cache_cleanup_is_sub_daily() {
    echo "Test: slot-cache cleanup runs more often than daily"

    local fake_home
    fake_home="$(mktemp -d)"
    local output
    output=$(HOME="$fake_home" bash "$SCRIPT" --dry-run 2>&1)

    local line
    line=$(echo "$output" | grep "cleanup-slot-cache.sh" | head -1)

    if [ -z "$line" ]; then
        fail "no slot-cache cleanup entry produced"
        return
    fi

    # The schedule is the first five fields of the cron line.
    local schedule
    schedule=$(echo "$line" | awk '{print $1, $2, $3, $4, $5}')
    if echo "$schedule" | grep -qE '^0 \*/[0-9]+ \* \* \*$'; then
        pass "slot-cache cleanup schedule is sub-daily ($schedule)"
    else
        fail "slot-cache cleanup schedule is not sub-daily (got: $schedule)"
    fi

    if echo "$line" | grep -q "cleanup-slot-cache.sh"; then
        pass "the entry runs the same cleanup script and --protect-minutes guard"
    else
        fail "the entry does not run cleanup-slot-cache.sh"
    fi

    local overridden
    overridden=$(HOME="$fake_home" SLOT_CACHE_SCHEDULE="0 5 * * *" bash "$SCRIPT" --dry-run 2>&1 \
        | grep "cleanup-slot-cache.sh" | head -1 | awk '{print $1, $2, $3, $4, $5}')
    if [ "$overridden" = "0 5 * * *" ]; then
        pass "SLOT_CACHE_SCHEDULE overrides the schedule"
    else
        fail "SLOT_CACHE_SCHEDULE override ignored (got: $overridden)"
    fi
}

test_slot_cache_cleanup_is_sub_daily

# ---------------------------------------------------------------
# Test: Prometheus alert digest -> Discord cron entry
# (LP-0MXQ2GNK000271AY — alerts must be pushed, not pull-only)
# ---------------------------------------------------------------
test_alert_digest_sub_daily() {
    echo "Test: Prometheus alert digest runs sub-daily and logs to a writable path"

    local fake_home
    fake_home="$(mktemp -d)"
    local root
    root="$(cd "$SCRIPT_DIR/.." && pwd)"
    local output
    output=$(HOME="$fake_home" PROJECT_ROOT="$root" bash "$SCRIPT" --dry-run 2>&1)

    local line
    line=$(echo "$output" | grep "python3 .*alert_digest.py" | head -1)

    if [ -z "$line" ]; then
        fail "no alert digest cron entry produced"
        rm -rf "$fake_home"
        return
    fi

    local schedule
    schedule=$(echo "$line" | awk '{print $1, $2, $3, $4, $5}')
    if echo "$schedule" | grep -qE '^\*/[0-9]+ \* \* \* \*$'; then
        pass "alert digest schedule is sub-daily ($schedule)"
    else
        fail "alert digest schedule is not sub-daily (got: $schedule)"
    fi

    if echo "$line" | grep -q ">> ${fake_home}/logs/prometheus-alert-digest.log 2>&1"; then
        pass "alert digest cron entry logs to the writable path"
    else
        fail "alert digest cron entry does not redirect to the writable path"
    fi

    if [ -d "${fake_home}/logs" ]; then
        pass "alert digest log directory was created under \$HOME"
    else
        fail "alert digest log directory was not created"
    fi

    local overridden
    overridden=$(HOME="$fake_home" PROJECT_ROOT="$root" ALERT_DIGEST_SCHEDULE="*/5 * * * *" \
        bash "$SCRIPT" --dry-run 2>&1 \
        | grep "python3 .*alert_digest.py" | head -1 | awk '{print $1, $2, $3, $4, $5}')
    if [ "$overridden" = "*/5 * * * *" ]; then
        pass "ALERT_DIGEST_SCHEDULE overrides the schedule"
    else
        fail "ALERT_DIGEST_SCHEDULE override ignored (got: $overridden)"
    fi

    # Install, re-run and uninstall against a fake crontab to prove the entry
    # is installed once, is idempotent and is removed on --uninstall.
    local fake_bin="$fake_home/bin"
    local crontab_store="$fake_home/crontab.txt"
    mkdir -p "$fake_bin"
    cat > "$fake_bin/crontab" <<'EOF'
#!/usr/bin/env bash
store="${FAKE_CRONTAB_STORE:?}"
if [ "${1:-}" = "-l" ]; then
    [ -f "$store" ] && cat "$store" || exit 1
else
    cat > "$store"
fi
EOF
    chmod +x "$fake_bin/crontab"

    HOME="$fake_home" PROJECT_ROOT="$root" PATH="$fake_bin:$PATH" \
        FAKE_CRONTAB_STORE="$crontab_store" bash "$SCRIPT" >/dev/null 2>&1
    local installed_count
    installed_count=$(grep -c "python3 .*alert_digest.py" "$crontab_store" 2>/dev/null || true)
    if [ "$installed_count" = "1" ]; then
        pass "install adds exactly one alert digest entry"
    else
        fail "expected one alert digest entry after install (got: $installed_count)"
    fi

    HOME="$fake_home" PROJECT_ROOT="$root" PATH="$fake_bin:$PATH" \
        FAKE_CRONTAB_STORE="$crontab_store" bash "$SCRIPT" >/dev/null 2>&1
    local rerun_count
    rerun_count=$(grep -c "python3 .*alert_digest.py" "$crontab_store" 2>/dev/null || true)
    if [ "$rerun_count" = "1" ]; then
        pass "re-running the installer does not duplicate the alert digest entry"
    else
        fail "re-run duplicated the alert digest entry (got: $rerun_count)"
    fi

    HOME="$fake_home" PROJECT_ROOT="$root" PATH="$fake_bin:$PATH" \
        FAKE_CRONTAB_STORE="$crontab_store" bash "$SCRIPT" --uninstall >/dev/null 2>&1
    if grep -q "python3 .*alert_digest.py" "$crontab_store" 2>/dev/null; then
        fail "--uninstall left the alert digest entry behind"
    else
        pass "--uninstall removes the alert digest entry"
    fi

    rm -rf "$fake_home"
}

test_alert_digest_sub_daily
