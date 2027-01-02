# Llama launch authority — inspect the live backend before adopt-or-spawn

Owner: LP-0MW3EE9Y1001Q65O (child of LP-0MW1VDZTC00034S7).
Key files: `proxy/proxy/launch_authority.py` (new),
`proxy/proxy/lifecycle.py` (`ensure_model_loaded`),
`proxy/proxy/server.py` (`_startup_launch_default_model_loader`),
`proxy/proxy/handlers.py` (`/health`, `/llama/local/status`),
`proxy/tests/test_launch_authority.py`.

## What went wrong on 2026-11-04

`_try_adopt_running_llama_server()` decided ownership from
`proxy/.llama_server_signature.json` alone, and `start_llama_server()` spawned
unconditionally. When a container started outside the lifecycle held port
8080, the proxy adopted a server it did not start and then spawned doomed
host-side processes against the busy port (six `<defunct> llama-server`
entries).

## Policy: refuse and report

A backend **foreign** to the lifecycle is never adopted and never taken over.
The proxy refuses to spawn, reports the mismatch (port, pid/container,
physical slot count, live `--parallel`) and leaves the running process
untouched, so an operator decides what to do with it. Stopping a working
backend on a detection error is a worse failure than reporting it. Remote
providers keep serving; the local tier fails closed.

**Foreign is not the same as restarted.** A backend this proxy spawned and
that survived a proxy restart is lifecycle-owned: the existing adoption path
(signature + merged-config hash, LP-0MUPIIDPW009RMLB) stays in place. Foreign
means a container-launched or otherwise untracked listener, or a recorded
signature / merged-config-hash disagreement that cannot prove lifecycle
ownership.

## The authority check

`proxy.proxy.launch_authority` exposes:

- `inspect_running_backend(srv) -> BackendInspection` — discovers the pids
  holding the configured `llama_server_port` (union of
  `lifecycle._find_pid_on_port` and `backend_rss.discover_llama_pids`), reads
  the live process `cmdline` (works for host and container: the container
  shares the host pid namespace), parses `--parallel` / `-np` and
  `--slot-save-path`, resolves the container via `backend_rss.container_name`,
  and classifies the listener:

  | `source` | Meaning |
  |---|---|
  | `absent` | nothing listens on the port |
  | `lifecycle` | owned: the tracked `llama_process` handle, or a matching signature **plus** agreeing live flags |
  | `foreign` | anything else — refused |

  A signature match alone is never enough: the live process flags (`--model`,
  `--parallel`) and the merged-config hash must also agree with the recorded
  launch. `BackendInspection` carries `present`, `pids`, `container`,
  `parallel`, `slot_save_path`, `lifecycle_owned`, `source` plus the
  reporting context (port, physical pool, virtual pool).

- `check_launch_authority(srv) -> bool` — the gate called before any
  adopt-or-spawn decision (`ensure_model_loaded` and the router path of
  `_startup_launch_default_model_loader`). On `foreign` it logs one ERROR
  naming the port, pid/container, physical slot count
  (`session_slot_pool_size`, the pool `--parallel` encodes) and the live
  `--parallel` (plus `session_virtual_slot_pool_size` separately when
  `session_virtual_slot_enabled` is true), sets the sticky
  `local_backend_foreign` flag, and returns `False` so the caller returns
  without calling `subprocess.Popen` / `podman` — never leaving defunct
  children. Fail-open only when the inspection itself cannot run.

## Observability

`/health` and `/llama/local/status` publish the latest verdict:

- `llama_backend_source` — `absent` | `lifecycle` | `foreign` (or `null`
  before the first inspection)
- `llama_backend_container` — the container name when a container holds the
  port, else `null`
- `local_backend_foreign` — the sticky refusal flag

## Slot-geometry assertion (LP-0MW3EEAJ9002HQMQ)

A lifecycle-owned backend is still checked: the live `--parallel` must equal
`server.session_slot_pool_size` — the **physical** pool only. Since
LP-0MXNUGC3H006THEC the virtual-slot scheduler multiplexes 8 logical slots
over the 4 physical ones and `--parallel` encodes only the physical pool, so
`session_virtual_slot_pool_size` is never the comparison reference.

- `parallel_mismatch(inspection, config) -> str | None` — pure function (no
  processes, no logging). Returns a message naming the live `--parallel`, the
  configured `session_slot_pool_size`, the live pid(s) and the port when they
  disagree; `None` when aligned or when there is nothing to assert (absent
  listener, unknown live `--parallel`, or no configured pool).
- `check_parallel_authority(srv) -> bool` — inspects the live listener and
  applies `parallel_mismatch`. On disagreement: one ERROR, the sticky
  `local_backend_parallel_mismatch` flag, and `False` (local dispatch
  refused; remote providers keep serving). Consulted on the restart-adoption
  path (`_try_adopt_running_llama_server`) and by `check_launch_authority`.
- `server.llama_parallel_mismatch_policy` — `fail_local` (default) fails the
  local tier as above; `abort` (explicit operator opt-in) additionally raises
  `RuntimeError` at the assertion to fail the backend startup phase. There is
  no `adopt` value.
- `/health` publishes the sticky flag as `local_backend_parallel_mismatch`.

`./start-llama.sh` no longer defaults `LLAMA_PARALLEL` to 1: with
`LLAMA_PARALLEL` unset it prints a FATAL message naming the proxy lifecycle as
the only launch authority and exits non-zero (router and single-model
branches). `LLAMA_PARALLEL_DEFAULT_OK=1` is the documented escape hatch for
deliberate manual debugging.

## Log-path liveness check with container-aware resolution (LP-0MW3EEBX5008YA82)

After the 2026-11-04 00:26 kill the containerised llama-server wrote its log
*inside* the container, so the host's watched
`/var/log/llama-proxy/llama-server.log` froze and the 24 h report's Decode
speed / Prompt eval speed / Engine cross-check sections silently rendered
"no samples" for eight hours. `lifecycle.ensure_log_liveness(srv,
window_seconds=...)` now proves the watched path is actually receiving fresh
output.

- **Success requires growth or a live writer.** The watched log's size is
  captured, the check waits up to the configured window (polled in ≤5 s
  steps, early-exiting on growth), and re-checks. Growth alone passes — the
  direct-redirection design may open, write and close per line — or a live
  writable holder other than the proxy itself (`_log_has_live_writer`).
- **Bounded and non-destructive.** `server.llama_log_liveness_window_seconds`
  (default 90) caps the wait: the check never blocks longer than the window
  and never restarts llama-server (the warm prompt cache is deliberate).
- **Fail loudly, never silently.** A frozen log logs one ERROR and sets
  `llama_log_source_unhealthy = True` plus `llama_log_source_error` (a
  self-explaining string naming the watched path, the resolved actual-writer
  path from the backend's `/proc/<pid>/fd/1`, the container name when
  containerised, and the backend pid). `/health` returns both
  `llama_log_source_healthy` and `llama_log_source_error`.
- **Container-aware resolution.** When `backend_rss.container_name(srv)` is
  set, `_resolve_container_log_target` resolves the backend's real output
  target via `podman exec <container> readlink /proc/<pid>/fd/1` (isolated in
  `_podman_readlink_container_fd1` so tests can mock it), falling back to the
  repo-mount path `/work/llama-server.log`. The watched path is that resolved
  in-container path — mapped to its host-visible counterpart when the mount
  source is known — instead of the unmounted host path. The failure verdict
  names the container path and never the unmounted host path.

**Container mount topology.** `scripts/podman_start_llama.sh` creates the
container with `-v "$host_repo":/work:rw` (`host_repo` =
`${LLAMA_HOST_REPO:-/home/rgardler/projects/llm}`, container name
`${PODMAN_LC_CONTAINER:-llama}`). The in-container `/work/<file>` is therefore
the host's `<host_repo>/<file>`. The proxy maps `/work/...` to the host repo
from `server.llama_container_host_repo`, then the `LLAMA_HOST_REPO` env var;
when neither is set the resolved in-container path is watched directly and
reported unhealthy if it is not host-visible (fail loudly rather than pass
silently).

**Wiring.** The check runs at startup after the backend is ready (both the
router and default-model paths of `_load_default_model`) and after adoption
(`_try_adopt_running_llama_server`, after `_verify_adopted_log_relay`).

## Slot-persistence assertion (LP-0MW3EECKY0083S7L)

The 2026-11-04 container was launched outside the lifecycle: it skipped
`LLAMA_SLOT_SAVE_PATH`, so llama-server came up without `--slot-save-path`
and every `slot_save` answered 501 — fifteen times, each swallowed at debug
level. Slot persistence stays **enabled**; a backend without the flag is now
an explicit, one-shot, visible condition rather than a per-request warning.

- `check_slot_persistence_authority(srv) -> bool` — inspects the live
  backend (container-aware, via `inspect_running_backend`). When
  `server.session_slot_save_path` is configured and the live `--slot-save-path`
  is absent (or disagrees with the configured path): one WARNING naming the
  backend (port, holder, pid) and the expected path, and the
  `slot_persistence_disabled` latch is set. A matching flag leaves
  persistence enabled — the decided behaviour, pinned by a test. No live
  listener or no configured path means nothing to assert (the spawn path
  forwards the env var through `start_llama_server` → `start-llama.sh` /
  `scripts/podman_start_llama.sh`).
- **Wiring.** Consulted on the adoption path
  (`_try_adopt_running_llama_server`, after the OOM-protection re-apply).
  Adoption itself still succeeds — only slot save/restore are gated.
- **501 latch (`session._call_slot_endpoint`).** A 501 from a slot endpoint
  means "server does not support slot actions": exactly one WARNING carrying
  the remediation (`--slot-save-path` must be passed at launch),
  `slot_persistence_disabled` set, and every further save/restore returns
  `False` without contacting the server. A 501 is never logged as a routine
  per-request warning again.
- **Launch-path guard.** `tests/test_slot_persistence_policy.py` asserts
  `LLAMA_SLOT_SAVE_PATH` stays in `scripts/podman_start_llama.sh`'s
  forwarded `env_vars` set and that `start-llama.sh` still maps it to
  `--slot-save-path`, so a future edit cannot silently drop the flag.

## Live lifecycle verification (`scripts/verify_llama_lifecycle.py`)

The live-evidence verifier (LP-0MW3EEDSQ007ILTP) prints one verifiable block —
the live backend source and pid, live `--parallel` against the configured
physical pool, the `slot_save` result, readable per-slot detail, llama-server
log growth over a short wait, and the host-side defunct-process check — and
exits non-zero when any check fails.

- **Defunct-process check.** `discover_defunct_llama_pids()` scans
  `/proc/<pid>/stat` for zombie (`state == Z`) processes whose `(comm)` is
  `llama-server`; any match fails the run and is listed by pid. This is the
  residue the 2026-11-04 topology left (six defunct host-side spawns against a
  container-held port), and it is the evidence the parent AC's "no defunct
  host-side processes" clause requires. The fixture test
  `test_discover_defunct_llama_pids_from_proc_tree` drives it from a fake
  `/proc` tree; the pre-occupied-port lifecycle tests (host and container
  holders) in `proxy/tests/test_launch_authority.py` pin the zero-spawn
  guarantee itself.
