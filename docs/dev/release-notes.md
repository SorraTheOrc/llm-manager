# Release notes: provider requirement and verification

Every release carries **two** paragraphs, and both must be complete before
the release ships (parent epic LP-0MXAYJ06B004OSYE). This document explains
what they are, which LLM provider composes them, how to configure the
provider, and the exact command that verifies the result.

## The two paragraphs

1. **Project summary (pitch)** — the project description sent with the Discord
   release notification. It resolves in this order:
   1. `projectDescription` in `.worklog/config.yaml`
   2. `projectDescription` in `.worklog/config.defaults.yaml`
   3. the leading prose of `README.md` (first non-empty line after the first
      top-level heading)

   Declare a one-line `projectDescription:` in the worklog config so the
   paragraph is stable and deliberate. Multi-line YAML block scalars are not
   parsed by the check — keep the pitch on a single line.

2. **Change summary (release focus)** — a `> **Release focus:** …` line in
   the latest `## vX.Y.Z` section of `CHANGELOG.md`. It is also carried into
   the Discord notification. The line is composed by the shared ship skill's
   release-note generation.

Historical `CHANGELOG.md` sections are **never** retro-edited to add these
paragraphs — the requirement applies to newly composed releases only.

## Provider requirement

Release-note composition goes through the shared ship skill's LLM caller,
which reads its provider from the environment only. Use the repo-local
prelude wrapper:

```bash
scripts/release.sh [run-release.js args…]
```

`scripts/release.sh` exports the provider defaults and execs the ship
skill's `run-release.js`, forwarding all arguments.

### Configuration precedence

The provider is resolved in this order (first non-empty value wins):

| Precedence | Source | Typical value |
|---|---|---|
| 1 | Explicit `LLM_BASE_URL` / `LLM_MODEL` in the environment | any OpenAI-compatible endpoint |
| 2 | `scripts/release.sh` defaults | `LLM_BASE_URL=http://localhost:8000/v1`, `LLM_MODEL=author` (the keyless local proxy) |
| 3 | Ship-skill built-in defaults | `https://api.deepseek.com/chat/completions`, model `deepseek-chat`, authenticated via `DEEPSEEK_API_KEY` |

Recommended setup: run the **keyless local proxy** and let the defaults do
the work — no API key and no ambient shell state required. If the local
proxy is unavailable and no `DEEPSEEK_API_KEY` is set, the LLM call degrades
to `null`: the release still completes, but the composed notes are missing
the release-focus paragraph, and the pre-release check below fails loudly.

Explicit `LLM_BASE_URL`/`LLM_MODEL` values are never overridden by the
wrapper (`${VAR:-default}` semantics), so a paid endpoint or a different
model can be used per-invocation:

```bash
LLM_MODEL=some-model scripts/release.sh --dry-run
```

## Verification

Run the exact pre-release verification command before shipping:

```bash
bash scripts/check_release_notes.sh
```

The check is deterministic and offline (no LLM key, no network) and never
writes to the repository. It verifies:

- the latest `## vX.Y.Z` section of `CHANGELOG.md` contains a non-empty
  `> **Release focus:** …` line; and
- a non-empty project pitch resolves from `projectDescription` / README
  (see the resolution order above).

Exit codes: `0` = notes complete; `1` = degraded notes (missing paragraph);
`2` = usage/environment error. Use `--repo <dir>` to check another
checkout.

## Troubleshooting

### Missing Release focus marker

```
FAIL: missing Release focus paragraph — the latest release section
      (## vX.Y.Z) of CHANGELOG.md carries no non-empty
      '> **Release focus:** …' change-summary line.
```

Cause: the LLM call during composition degraded to `null` — typically the
local proxy was unreachable **and** no `DEEPSEEK_API_KEY` fallback was
available. Fix: start the proxy (see the start-proxy skill), or export a
`DEEPSEEK_API_KEY`, then re-run the release so the paragraph is composed.

### Missing project summary (pitch)

```
FAIL: missing project summary (pitch) — no non-empty pitch resolved
```

Cause: no `projectDescription` in `.worklog/config.yaml` or
`.worklog/config.defaults.yaml`, and no leading README prose found. Fix:
declare a one-line `projectDescription:` in `.worklog/config.yaml`.

### Check itself cannot run

`exit 2` with a usage/environment message usually means `CHANGELOG.md` is
missing (wrong `--repo` directory) or an argument was malformed. Point the
check at the intended checkout with `--repo <dir>`.
