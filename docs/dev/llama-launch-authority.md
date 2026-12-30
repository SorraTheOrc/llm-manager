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
