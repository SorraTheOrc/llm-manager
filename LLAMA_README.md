# Configuration

```bash
# Install Podman
sudo apt install podman -y

# Ensure you can run containers
sudo loginctl enable-linger $USER
```

# Build the container image

```bash
podman build -t localhost/llama-rocm:gfx1151 -f Containerfile .
```

# Building llama.cpp with SSL support

The `-hf` flag for downloading models from Hugging Face requires SSL support. 
Build llama.cpp with one of the following SSL options:

```bash
# Navigate to llama.cpp source directory
cd ~/llama.cpp  # or wherever your llama.cpp source is located

# Pull latest changes
git pull

# Build with SSL support (OpenSSL - requires libssl-dev/openssl-devel)
cmake -B build -S . \
  -DGGML_HIP=ON \
  -DAMDGPU_TARGETS="gfx1151" \
  -DGGML_HIP_ROCWMMA_FATTN=ON \
  -DLLAMA_OPENSSL=ON

cmake --build build --config Release -j$(nproc)

# Install the binaries (optional; skip if you use build/bin directly)
# If sudo cannot write install_manifest.txt in the build dir, use --prefix ~/.local
sudo cmake --install build
```

# Benchmarking with llama-bench.sh

The project includes a benchmark wrapper (`scripts/llama-bench.sh`) around
llama.cpp's `llama-bench` tool for systematically measuring model performance
on Strix Halo (gfx1151) hardware.

## Usage

```bash
# Quick benchmark of a specific model with optimal defaults
./scripts/llama-bench.sh --model Qwen3

# Full parameter sweep on a model (GPU layers, threads, batch, flash-attn, KV cache)
./scripts/llama-bench.sh --sweep --model Qwen3

# Benchmark all discovered models (one run each)
./scripts/llama-bench.sh --all

# Full sweep across all models
./scripts/llama-bench.sh --all --sweep

# Preview commands without running
./scripts/llama-bench.sh --dry-run --all

# List discovered models
./scripts/llama-bench.sh --list-models

# List models as JSON
./scripts/llama-bench.sh --list-models-json
```

## Output

Results are output as JSON to stdout. In dry-run mode, planned commands are printed
to stderr so stdout remains clean for machine consumption.

```bash
# Save results to a file
./scripts/llama-bench.sh --model Qwen3 > benchmark-results.json

# Pipe through jq for analysis
./scripts/llama-bench.sh --model Qwen3 | jq '.results[].avg_ts'
```

## Benchmark Parameters

The script sweeps the following parameters (configurable in the script defaults):

| Parameter | Flag | Default | Sweep Values |
|-----------|------|---------|-------------|
| GPU layers | `-ngl` | 99 | 99, 80, 60 |
| Threads | `-t` | 16 | 16, 12, 8 |
| Batch size | `-b` | 2048 | 4096, 2048, 1024 |
| Micro batch | `-ub` | 512 | 512, 256 |
| Flash attn | `-fa` | 1 | 1, 0 |
| KV cache K | `-ctk` | f16 | f16, q8_0 |
| KV cache V | `-ctv` | f16 | f16, q8_0 |
| Prompt len | `-p` | 512 | 512, 1024 |
| Gen len | `-n` | 128 | 128, 256 |

## Model Discovery

The script automatically discovers GGUF models from:
1. HuggingFace cache (`~/.cache/huggingface/hub/`)
2. llama.cpp local cache (`~/.cache/llama.cpp/`)

Models can be filtered by name substring using `--model`. Incomplete downloads
are skipped with a warning.

## Library Path

The script automatically sets `LD_LIBRARY_PATH` to include
`~/llama.cpp/build/bin/` so that `llama-bench` can find its shared libraries
(`libllama.so.0`, `libggml*.so.0`).

## Custom Parameters

Override individual parameters via environment variables or by editing the
script defaults at the top of `scripts/llama-bench.sh`.

## Slot save/restore endpoints (KV persistence)

Slot persistence is required for stable KV cache reuse across requests. The
llama-server API exposes slot save/restore endpoints using a query parameter
syntax:

```bash
# Save slot 0 prompt cache
curl -X POST "http://127.0.0.1:55833/slots/0?action=save" \
  -H "Content-Type: application/json" \
  -d '{"filename":"slot_session.bin"}'

# Restore slot 0 prompt cache
curl -X POST "http://127.0.0.1:55833/slots/0?action=restore" \
  -H "Content-Type: application/json" \
  -d '{"filename":"slot_session.bin"}'
```

These files are stored under the directory supplied with `--slot-save-path`.
When running in router mode, the slot endpoints live on the **child model
ports** (not the router port). Use `GET /slots?model=<model-id>` on the router
port to find active slots.

**Note:** slot save/restore is not supported for multimodal models. If your
model downloads a `mmproj` file automatically, disable it with `--no-mmproj`
(or `no-mmproj = true` in `models.ini`) so slot persistence works.

### Rebuild recipe (reproducible)

This repo expects llama.cpp commit:

```bash
git -C ~/llama.cpp rev-parse HEAD
# 98c7da3730c48714ded9bb79cc74da276cebf0a0
```

That commit is the `origin/master` tip at the time of the Qwen4 promotion
(build `b13085`, upstream tag `v1.1.1`). It satisfies both Qwen4 landmarks —
the `qwen4` architecture (`ggml-org/llama.cpp#33626`, `74e7f4465`) and the
embedded MTP drafter (`ggml-org/llama.cpp#34117`, build `b13077`, `9b2d8001a`)
are ancestors — see [Qwen4 architecture support](#qwen4-architecture-support).

To reproduce the build:

```bash
cd ~/llama.cpp

git fetch --all --tags
git checkout 98c7da3730c48714ded9bb79cc74da276cebf0a0

cmake -B build -S . \
  -DGGML_HIP=ON \
  -DAMDGPU_TARGETS="gfx1151" \
  -DGGML_HIP_ROCWMMA_FATTN=ON \
  -DLLAMA_OPENSSL=ON

cmake --build build --config Release -j$(nproc)

# Install the binaries (optional; skip if you use build/bin directly)
# If sudo cannot write install_manifest.txt in the build dir, use --prefix ~/.local
sudo cmake --install build
```

Ensure the server is started with `--slot-save-path /home/rgardler/projects/llm/slot-cache`
(see `start-llama.sh` + `models.ini`) so the slot endpoints return 200.

Alternatively, `scripts/rebuild-llama.sh` automates clone + HIP build + deploy:
it stops any running `llama-server` first, copies the binary **and** its sibling
shared libraries, patches the deployed artifacts' `RUNPATH` to `$ORIGIN`, then
sanity-runs `--version`. Use `--deploy-only` to re-deploy an already-built
artifact without rebuilding (it needs `patchelf` but not `cmake`), and
`--rev <commit>` to pin the clone to the commit above instead of the fetched
HEAD (the pinned commit lands in the JSON summary and the provenance record).
See `UPGRADE_ROCM.md` step 5 for the full flags and ordering contract.

### Qwen4 architecture support

The engine must understand the `qwen4` architecture before any Qwen4 preset can
load. Two upstream landmarks matter:

- `ggml-org/llama.cpp#33626` (`74e7f4465 model: qwen4`) — mainline Qwen4
  architecture support. An older build cannot load a Qwen4 GGUF at all.
- build `b13077` / `ggml-org/llama.cpp#34117` (`9b2d8001a`) — the embedded MTP
  drafter is honoured. Older builds reject the Qwen4 MTP draft path.

Both are ancestors of the pinned commit above. Known upstream caveats on the
gfx1151 HIP backend:

- ROCm allocation failure: `ggml-org/llama.cpp#34093` (open). A Qwen4 load
  failure that surfaces this report must be recorded as a load-gate failure —
  never worked around by silently falling back to the pre-Qwen4 build.
- Vulkan/ROCm performance divergence: `ggml-org/llama.cpp#34069` (a performance
  note, not a correctness gate).

**Load gate (2026-12-09):** the rebuilt engine loads `Qwen4-35B-A3B`
(`unsloth/Qwen4-35B-A3B-GGUF:UD-Q8_K_XL`, both files hash-verified) on the
gfx1151 HIP backend and completes a generation without load or allocation
errors. The verified serve flags are
`--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU` (the Engram table
is the model's last file and is read from SSD on demand), and the surviving
presets — the chat preset and `mxbai-embed` — still load and answer.
`models.ini` `[Qwen3]` and `start-llama.sh` now carry exactly those load flags
for the live preset (LP-0MXFC28I70071WZQ). Evidence,
serving flags and the download-integrity caveat:
`docs/dev/qwen4-engine-load-gate-LP-0MXFC27G0001OXK1.md`.

> **CLI change:** this engine generation retired `--mmap`/`--no-mmap` in favour
> of `-lm/--load-mode {auto,none,mmap,mlock,mmap+mlock,dio}`. `start-llama.sh`
> probes the resolved binary, so the previous engine (whose only spelling is
> `--no-mmap`) still launches after a rollback.

### Rollback to a previous engine (no rebuild)

Every engine promotion keeps a byte-for-byte snapshot of the previous
deployment, so production can return to it in minutes:

- Snapshots live under `~/llama-rollback/<build_tag>-<commit>/` and contain
  `build-bin/` (mirror of `~/llama.cpp/build/bin`), the `cmake --install`
  copies (`usr-local-bin/`, `usr-local-lib64/`), `snapshot.json` (engine, build
  tag, full commit) and `MANIFEST.sha256` (sha256 of every artifact).
- Restore with `scripts/rollback-llama.sh [--snapshot DIR]`. The script stops
  `llama-server` by process name (the same ETXTBSY guard as the rebuild),
  restores the artifacts, sanity-runs `--version`, then restarts the stack via
  `proxy/scripts/start-proxy.sh --restart` (the start-proxy skill). Use
  `--no-restart` to restore artifacts only, and `--dry-run --json` to inspect.

Snapshot the current deployment before any promotion:

```bash
SNAP=~/llama-rollback/$(git -C ~/llama.cpp describe --tags --always)
mkdir -p "$SNAP"/{build-bin,usr-local-bin,usr-local-lib64}
cp -a ~/llama.cpp/build/bin/. "$SNAP/build-bin/"
cp -a /usr/local/bin/llama* "$SNAP/usr-local-bin/"
cp -a /usr/local/lib64/lib{ggml,llama,mtmd}*.so* "$SNAP/usr-local-lib64/"
printf '{"engine": "llama.cpp", "build_tag": "%s", "commit": "%s"}\n' \
  "$(git -C ~/llama.cpp describe --tags --always)" \
  "$(git -C ~/llama.cpp rev-parse HEAD)" > "$SNAP/snapshot.json"
(cd "$SNAP" && find . -type f \( -name 'llama*' -o -name 'lib*.so*' \) \
  -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256)
```

The fallback beyond the snapshot is source-level: the old commit stays in
`~/llama.cpp` history (the rebuild script builds in `/tmp/llama_rebuild` and
never rewrites the local clone), so `scripts/rebuild-llama.sh --rev <old>`
reproduces it.

If OpenSSL is not available, install it first:
```bash
# Fedora/RHEL
sudo dnf install openssl-devel
```

Alternative SSL options (use one):
- `-DLLAMA_OPENSSL=ON` - Use system OpenSSL (recommended)
- `-DLLAMA_BUILD_BORINGSSL=ON` - Build with BoringSSL
- `-DLLAMA_BUILD_LIBRESSL=ON` - Build with LibreSSL

# Running the Proxy

The recommended way to interact with llama-server is through the LLama Proxy Server, which provides a unified OpenAI-compatible API endpoint, web UI, and automatic model switching.

```bash
cd proxy
sudo ./install.sh
sudo systemctl start llama-proxy
```

Access the web UI at `http://localhost:8000/`. See [proxy/README.md](proxy/README.md) for full documentation.

# Session-Based Prompt Caching

The proxy supports session-based incremental prompt ingestion through `X-Session-Id` headers. When a session ID is provided or auto-generated, the proxy:

1. Tracks per-session message history
2. Sends only new messages (delta) on subsequent requests within the same session
3. Passes `session_id` and `cache_prompt` to llama-server for KV cache reuse

This significantly reduces CPU usage and latency for multi-turn conversations. See [proxy/README.md](proxy/README.md#session-based-incremental-ingestion) for detailed documentation and examples.

# Starting the LLM (Direct)

To run llama-server directly without the proxy:

```bash
~/project/llm/start-llama.sh [model]
```

See Llama on Evo X1 - [pablo-ross/strix-halo-gmktec-evo-x2 ](https://github.com/pablo-ross/strix-halo-gmktec-evo-x2)
