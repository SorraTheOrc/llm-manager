#!/usr/bin/env bash
# scripts/release.sh — repo-local release prelude for the keyless local LLM
# provider (LP-0MY63ELWA0006UT7).
#
# The shared ship skill composes the release notes (project pitch and
# release-focus paragraph) through one LLM caller that reads its provider
# from the environment only. This wrapper points that caller at the
# keyless local proxy's `author` model by default, so release-focus
# generation works without ambient shell state or a paid API key, then
# execs the ship skill's run-release.js with all arguments forwarded.
#
# Usage: scripts/release.sh [run-release.js args…]
#   e.g. scripts/release.sh --dry-run --bump minor --work-item-id <id>
#
# Environment:
#   LLM_BASE_URL   base URL of the OpenAI-compatible endpoint
#                  (default: http://localhost:8000/v1 — the local proxy)
#   LLM_MODEL      model name for release-note generation
#                  (default: author — the local proxy's author model)
#   SHIP_SKILL_DIR explicit ship-skill directory (overrides resolution)
#
# Explicit LLM_BASE_URL/LLM_MODEL values are never overridden: the
# defaults use ${VAR:-default} semantics. When the local proxy is
# unreachable the release still completes — the shared LLM caller
# (ship skill llm.js) degrades to null and the pre-release check
# (scripts/check_release_notes.sh) surfaces the degraded notes; this
# wrapper never probes the proxy and never fails on its behalf.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

# Provider defaults for the keyless local proxy (explicit values win).
export LLM_BASE_URL="${LLM_BASE_URL:-http://localhost:8000/v1}"
export LLM_MODEL="${LLM_MODEL:-author}"

# Resolve the ship skill directory: explicit SHIP_SKILL_DIR, then a
# repo-local installation, then the installed global skill path.
if [ -z "${SHIP_SKILL_DIR:-}" ]; then
    for candidate in \
        "$REPO_ROOT/.pi/skills/ship" \
        "${HOME:-}/.pi/agent/skills/ship"; do
        if [ -f "$candidate/scripts/run-release.js" ]; then
            SHIP_SKILL_DIR="$candidate"
            break
        fi
    done
fi

RUN_RELEASE="${SHIP_SKILL_DIR:-}/scripts/run-release.js"
if [ ! -f "$RUN_RELEASE" ]; then
    echo "release.sh: ship skill not found — no run-release.js at:" >&2
    echo "  ${SHIP_SKILL_DIR:-<unresolved>}/scripts/run-release.js" >&2
    echo "Set SHIP_SKILL_DIR to the directory containing the ship skill." >&2
    exit 1
fi

exec node "$RUN_RELEASE" "$@"