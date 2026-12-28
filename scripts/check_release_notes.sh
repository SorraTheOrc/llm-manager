#!/usr/bin/env bash
# check_release_notes.sh — repo-local pre-release check for composed release notes.
#
# Verifies that the release notes about to ship carry BOTH paragraphs every
# released project provides (parent epic LP-0MXAYJ06B004OSYE, AC 4):
#
#   1. Change summary — the latest ``## vX.Y.Z`` section of CHANGELOG.md must
#      contain a non-empty ``> **Release focus:** …`` line (the marker shape
#      emitted by the shared ship skill's release/generate-changelog.js).
#   2. Project summary (pitch) — a non-empty pitch must resolve, in order:
#      ``projectDescription`` from .worklog/config.yaml, then
#      .worklog/config.defaults.yaml, then the leading README.md prose.
#
# Either miss fails loudly with a non-zero exit. The script is deterministic
# and offline (no LLM key, no network, no interactivity) and NEVER writes to
# the repository — release-time composition (ship skill) happens elsewhere;
# this check validates the composed result.
#
# Usage:
#   bash scripts/check_release_notes.sh [--repo <dir>]
#
#   --repo <dir>   Repository to check (default: the git top-level of the
#                  current directory, else the current directory).
#
# Exit codes: 0 = notes complete; 1 = degraded notes (missing paragraph);
#             2 = usage/environment error.

set -euo pipefail

REPO_DIR=""

usage() {
    sed -n '2,26p' "$0" | sed 's/^# \{0,1\}//'
}

while [ $# -gt 0 ]; do
    case "$1" in
        --repo)
            [ $# -ge 2 ] || { echo "ERROR: --repo requires a directory argument" >&2; exit 2; }
            REPO_DIR="$2"
            shift 2
            ;;
        --repo=*)
            REPO_DIR="${1#--repo=}"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [ -z "$REPO_DIR" ]; then
    REPO_DIR="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
fi

if [ ! -d "$REPO_DIR" ]; then
    echo "ERROR: --repo directory does not exist: $REPO_DIR" >&2
    exit 2
fi

CHANGELOG="$REPO_DIR/CHANGELOG.md"
if [ ! -f "$CHANGELOG" ]; then
    echo "ERROR: no CHANGELOG.md found in $REPO_DIR — cannot check release notes" >&2
    exit 2
fi

failures=0

# ── 1. Change summary: Release focus marker in the latest release section ──

# "Latest" = highest version among all `## vX.Y.Z` headings (numeric sort per
# dot-separated component), not merely the last occurrence in file order.
latest_version="$(
    grep -oE '^## v[0-9]+(\.[0-9]+)*' "$CHANGELOG" \
        | sed 's/^## v//' \
        | sort -t. -k1,1n -k2,2n -k3,3n -k4,4n \
        | tail -n 1
)" || true

if [ -z "$latest_version" ]; then
    echo "ERROR: no '## vX.Y.Z' release section found in $CHANGELOG —" >&2
    echo "       cannot locate the composed release notes to check." >&2
    exit 1
fi

section="$(
    awk -v ver="$latest_version" '
        index($0, "## v" ver " ") == 1 || $0 == "## v" ver { insec = 1; next }
        insec && /^## / { insec = 0 }
        insec { print }
    ' "$CHANGELOG"
)"

focus_line="$(printf '%s\n' "$section" | grep -m1 -E '^> \*\*Release focus:\*\*' || true)"
focus_text="${focus_line#'> **Release focus:**'}"
# Trim leading whitespace.
focus_text="${focus_text#"${focus_text%%[![:space:]]*}"}"

if [ -z "$focus_text" ]; then
    echo "FAIL: missing Release focus paragraph — the latest release section" >&2
    echo "      (## v$latest_version) of CHANGELOG.md carries no non-empty" >&2
    echo "      '> **Release focus:** …' change-summary line." >&2
    failures=$((failures + 1))
fi

# ── 2. Project summary (pitch) ─────────────────────────────────────────────

# Resolves a single-line `projectDescription:` value (quotes stripped);
# multi-line YAML block scalars are not supported — declare the pitch on one
# line so this check stays dependency-free (no yq/PyYAML required).
resolve_config_pitch() {
    local cfg="$1" value
    [ -f "$cfg" ] || return 1
    value="$(sed -n 's/^projectDescription:[[:space:]]*//p' "$cfg" | head -n 1)"
    value="${value%\"}"; value="${value#\"}"
    value="${value%\'}"; value="${value#\'}"
    value="${value#"${value%%[![:space:]]*}"}"
    value="${value%"${value##*[![:space:]]}"}"
    [ -n "$value" ] || return 1
    printf '%s\n' "$value"
}

# Leading prose of README.md: the first non-empty line after the first
# top-level `# ` heading that is not itself a heading.
resolve_readme_pitch() {
    local readme="$REPO_DIR/README.md"
    [ -f "$readme" ] || return 1
    awk '
        /^#[[:space:]]/ { seen_heading = 1; next }
        seen_heading && NF {
            gsub(/^[[:space:]]+|[[:space:]]+$/, "")
            if (length($0) > 0) { print; exit }
        }
    ' "$readme"
}

pitch=""
pitch_source=""
if pitch="$(resolve_config_pitch "$REPO_DIR/.worklog/config.yaml")"; then
    pitch_source=".worklog/config.yaml projectDescription"
elif pitch="$(resolve_config_pitch "$REPO_DIR/.worklog/config.defaults.yaml")"; then
    pitch_source=".worklog/config.defaults.yaml projectDescription"
elif pitch="$(resolve_readme_pitch)"; then
    pitch_source="README.md leading prose"
fi

if [ -z "$pitch" ]; then
    echo "FAIL: missing project summary (pitch) — no non-empty pitch resolved" >&2
    echo "      from .worklog/config.yaml projectDescription," >&2
    echo "      .worklog/config.defaults.yaml projectDescription, or the" >&2
    echo "      leading README.md prose. Declare a projectDescription so the" >&2
    echo "      project-summary paragraph can be composed." >&2
    failures=$((failures + 1))
fi

# ── Verdict ────────────────────────────────────────────────────────────────

if [ "$failures" -gt 0 ]; then
    echo "" >&2
    echo "Release notes check FAILED for $REPO_DIR ($failures missing paragraph(s))." >&2
    echo "A degraded release must not ship silently — fix the missing" >&2
    echo "paragraph(s) above before releasing." >&2
    exit 1
fi

echo "Release notes check passed for $REPO_DIR:"
echo "  - Release focus marker present in the latest release section (## v$latest_version)"
echo "  - Project summary (pitch) resolved from: $pitch_source"
exit 0