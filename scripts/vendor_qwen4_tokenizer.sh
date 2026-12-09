#!/usr/bin/env bash
# vendor_qwen4_tokenizer.sh — Download and vendor Qwen4's tokenizer.json.
#
# Downloads `tokenizer-compat/tokenizer.json` from the official Qwen4 HF repo
# and writes it to proxy/proxy/tokenizer_data/qwen4/tokenizer.json with sha256
# checksum verification. The vendored file is committed to the repo so the
# proxy needs NO runtime network access to count native tokens.
#
# Why a separate entry instead of the Qwen3 one (LP-0MXFC28I70071WZQ): Qwen4
# reuses the Qwen3.5 BPE vocabulary (same 248,044 entries and 247,587 merges)
# but its tokenizer.json drops the NFC normalizer and marks the tool/thinking
# special tokens `special: true`. Measured against the Qwen4 server's own
# /tokenize, the Qwen3 file over-counts decomposed Unicode text by one token
# while this file matches exactly (docs/dev/qwen4-chat-preset-swap-
# LP-0MXFC28I70071WZQ.md).
#
# Usage:
#   scripts/vendor_qwen4_tokenizer.sh [--force]
#
#   --force   Re-download even if the vendored file already exists
#             (otherwise the script skips a checksum-verified file).
#
# Configuration (environment variables):
#   HF_TOKENIZER_URL   Override the download URL (default: Qwen4-35B-A3B
#                      tokenizer-compat/tokenizer.json on huggingface.co).
#   EXPECTED_SHA256    Override the expected sha256 checksum.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Resolve the current checkout root (worktree-aware): --show-toplevel
# returns the worktree root when run inside a worktree, the main checkout
# root otherwise. Falls back to the script's parent dir.
if [ -z "${PROJECT_ROOT:-}" ]; then
    TOPLEVEL="$(git rev-parse --show-toplevel 2>/dev/null)"
    if [ -n "$TOPLEVEL" ]; then
        PROJECT_ROOT="$TOPLEVEL"
    else
        PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
    fi
fi

TARGET_DIR="$PROJECT_ROOT/proxy/proxy/tokenizer_data/qwen4"
TARGET_FILE="$TARGET_DIR/tokenizer.json"
HF_TOKENIZER_URL="${HF_TOKENIZER_URL:-https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/tokenizer-compat/tokenizer.json}"
EXPECTED_SHA256="${EXPECTED_SHA256:-acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e}"

if [ "${1:-}" = "--force" ]; then
    FORCE=1
else
    FORCE=0
fi

if [ -f "$TARGET_FILE" ] && [ "$FORCE" -ne 1 ]; then
    ACTUAL="$(sha256sum "$TARGET_FILE" | awk '{print $1}')"
    if [ "$ACTUAL" = "$EXPECTED_SHA256" ]; then
        echo "Vendored tokenizer already present and checksum-verified: $TARGET_FILE"
        exit 0
    fi
    echo "Existing vendored tokenizer has unexpected checksum ($ACTUAL != $EXPECTED_SHA256); re-downloading" >&2
fi

echo "Downloading Qwen4 tokenizer.json from $HF_TOKENIZER_URL ..."
TMP_FILE="$(mktemp)"
trap 'rm -f "$TMP_FILE"' EXIT

if command -v curl >/dev/null 2>&1; then
    curl -fsSL --max-time 300 -o "$TMP_FILE" "$HF_TOKENIZER_URL"
else
    wget -q -O "$TMP_FILE" "$HF_TOKENIZER_URL"
fi

ACTUAL="$(sha256sum "$TMP_FILE" | awk '{print $1}')"
if [ "$ACTUAL" != "$EXPECTED_SHA256" ]; then
    echo "ERROR: checksum mismatch — expected $EXPECTED_SHA256, got $ACTUAL" >&2
    echo "If the upstream tokenizer legitimately changed, update EXPECTED_SHA256." >&2
    exit 1
fi

mkdir -p "$TARGET_DIR"
chmod 0644 "$TMP_FILE"
mv "$TMP_FILE" "$TARGET_FILE"
trap - EXIT

echo "Vendored Qwen4 tokenizer written to $TARGET_FILE (sha256 $ACTUAL)"
