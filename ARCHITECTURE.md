# Technical Architecture Specification

## 1. System Vision & Core Problem

Existing local LLM runners (Ollama, LM Studio) and fine-tuning tools (Unsloth) require users to manually calculate hardware limits and frequently fail with Out of Memory (OOM) errors when a model plus a large coding-agent prompt (25–35+ KB system + tool schema) exceeds physical GPU VRAM.

VeloceRS is a pure-Rust, autonomous inference orchestrator that automatically profiles system hardware (GPU VRAM, System RAM, CPU SIMD, and `O_DIRECT` NVMe SSD read bandwidth), turns high-speed NVMe storage into a zero-copy (`mmap`) Virtual RAM tier with `/proc/self/io` physical I/O verification, provides a built-in Dark Tech Control Center WebUI, and exposes a security-hardened dual-protocol local API bridge for coding agents (Claude Code, Hermes, OpenCode, JCode).

## 2. Four-Tier Memory & Execution Hierarchy

To bypass consumer hardware bottlenecks (e.g., 4 GB VRAM + 32 GB RAM + Gen4 NVMe), VeloceRS distributes model weights and runtime memory across four tiers based on access frequency:

```text
+-------------------------------------------------------------------+
|  Tier 0: Cloud Storage (HuggingFace Hub)                          |
|  [Foundations Implemented / Live Streaming Planned]               |
|  - Pure-Rust HTTPS client, remote GGUF v2/v3 header parser &      |
|    strict HTTP Range tensor-slice primitive (fetch_tensor_slice)  |
+---------------------------------+---------------------------------+
                                  | Asynchronous Prefetch (Tokio)
                                  v
+---------------------------------+---------------------------------+
|  Tier 1: NVMe Virtual RAM (Zero-Copy mmap + LRU + /proc/self/io)  |
|  - Cold Mixture-of-Experts (MoE) slices & spilled decoder blocks  |
|  - Real .gguf / .safetensors / .uqff header indexing & O_DIRECT   |
+---------------------------------+---------------------------------+
                                  | On-Demand Page Mapping (madvise)
                                  v
+---------------------------------+---------------------------------+
|  Tier 2: System Memory (CPU RAM - AVX2 / AVX-512_VNNI + Rayon)    |
|  - Active MoE experts (tensor-offloaded / parallel GEMV), hot     |
|    intermediate layers & KV-Cache overflow                        |
|  - Planned: Offloaded QLoRA gradients and optimizer states        |
+---------------------------------+---------------------------------+
                                  | PCIe Transfer
                                  v
+---------------------------------+---------------------------------+
|  Tier 3: Accelerator Memory (GPU VRAM - CUDA)                     |
|  - CUDA/Engine runtime workspace & activation scratchpad          |
|  - Pinned Embedding, LM Head, Attention (GQA), FlashAttention &   |
|    MoE Router                                                     |
|  - Active Quantized KV-Cache (q8_0, up to 32K single-slot)        |
+-------------------------------------------------------------------+
```

## 3. Core Rust & Control Center Modules

The crate is split into a reusable library (`src/lib.rs`) and CLI binary (`src/main.rs`) so both the CLI/HTTP gateway and a future Tauri 2 desktop wrapper share the exact same Rust core.

- **`src/hub/` (HuggingFace Hub Foundations & Remote GGUF Inspector — Implemented):**
  - **`client.rs`:** Pure-Rust `rustls` + `ring` HTTPS client with strict HTTP `200`/`206` `Content-Range` and `416` validation, pure-Rust SHA-256/ETag integrity verification, `O_NOFOLLOW` `.part` resumable downloads, no-clobber protection requiring verified SHA-256 (`409 Conflict` when absent), and the `fetch_tensor_slice` HTTP-Range primitive.
  - **`gguf_header.rs`:** Remote GGUF v2/v3 header and tensor-index parser (including `MXFP4`) plus `analyze_fit_for_hardware`, supporting `--nvme-gb 0`, separating unmeasured VRAM from measured 0 free VRAM, and checking target disk free space before download.
- **`src/profiler/` (Hardware, Physical I/O & Cache Profiler — Implemented):**
  - Detects CPU cores and SIMD instruction sets (AVX2 / AVX-512 / NEON) via `sysinfo`.
  - Queries NVIDIA GPU models and VRAM via `nvml-wrapper` with automatic CPU+RAM fallback.
  - **Unified Single-GPU Selection (`select_usable_gpu_from_slice`):** Single rule shared across the static planner (`src/planner/`), remote GGUF analyzer (`src/hub/gguf_header.rs`), and `--nvme-gb 0` physical fit check (`src/engine/nvme_pool.rs`) — ignores driverless GPUs, never sums multi-GPU VRAM, and distinguishes unmeasured VRAM from measured `0` free bytes.
  - **True Disk Bandwidth Benchmark (`disk_bench.rs`):** Bypasses OS page cache using `O_DIRECT` (`4096`-byte aligned buffers) to measure real sequential and random read throughput (`MB/s`).
  - **Kernel Physical I/O (`proc_io.rs`) & Persistent `ProfileCache` (`cache.rs`):** Reads process-wide Linux `/proc/self/io` (`read_bytes`, covering readahead and concurrent process I/O) to separate process-level physical reads from logical accesses and best-effort page-cache estimates (with explicit `fuseblk`/FUSE detection notes), and persists optimal `mmap`/`O_DIRECT` chunk sizes per mount point in `~/.cache/velocers/hardware_profile.json`.
- **`src/planner/` (Autonomous Model & Runtime-Aware Tier Allocator — Implemented):**
  - Filters models (`Qwen3-Coder-30B-A3B`, `Qwen3-30B-A3B`, `gpt-oss-20B`, `Gemma-4-26B-A4B`, `Gemma-4-12B-it-UQFF`, etc.) by modality (Text vs. Multimodal), NVMe quota, and verified `tool_calling` support.
  - Explicitly models **non-weight runtime memory** (`RuntimeMemoryModel`: CUDA/engine workspace, prefill/decode activations & scratch buffers, and multi-sequence KV-Cache with ~10% PagedAttention fragmentation) alongside static weights, and persists the active plan to `~/.config/velocers/active_plan.json`.
- **`src/wizard/` & `src/i18n.rs` (Bilingual EN/TR Interactive TUI & CLI — Implemented):**
  - `dialoguer`-based interactive terminal wizard collecting modality, NVMe Virtual RAM quota (`0` disables NVMe layer when the model fits physical RAM/VRAM with safety margin), and coding agent target; full EN/TR localization via `src/i18n.rs`.
- **`src/bridge/` (Security-Hardened Dual-Protocol API Gateway, Hot-Swap Runtime & Control Center API — Implemented):**
  - `axum` HTTP server built on a unified `CanonicalRequest` / `CanonicalResponse` / `StreamEvent` core (including `TextDelta`, `ReasoningDelta`, `ToolCallDelta`):
    - **OpenAI-Compatible (`openai.rs` — `/v1/models`, `/v1/chat/completions`):** Live token-by-token SSE streaming, `reasoning_content` passthrough, and `tool_calls` for Hermes, OpenCode, JCode, and Cline.
    - **Anthropic-Compatible (`anthropic.rs` — `/v1/messages`):** Real-time schema & SSE translator for Claude Code CLI/Desktop (`system`, `tools`, `tool_use`, `tool_result`, `thinking_delta`).
    - **Managed Runtime & Rollback (`runtime.rs`):** `ActiveBackendSlot`, `BackendRestartSpec` (preserving initial `serve` config; explicit `NonRestartable` for external `--llama-url`/`--mistralrs-url`), `TransitioningBackend` (`409 swap_in_progress`), `UnavailableBackend`, automatic rollback on failed hot-swap, and `TrafficStore` (100-entry ring buffer).
    - **Hub & Control Center APIs (`hub_api.rs`, `dashboard.rs`):** Serves the compiled React UI (`GET /`, `/assets/{*path}`), core telemetry (`/api/telemetry`, `/api/memory/architecture`, `/api/models`, `/api/models/select`, `/api/agents/config`, `/api/bench`, `/api/bench/latest`), live Hub & local model endpoints (`/api/hub/{search,files,inspect,pull,downloads}`, `/api/models/{local,load,load/status}`), live benchmarking (`/api/bench/{inference,model-load}`), and `/api/traffic`. `resolve_effective_model` ensures explicit `--weights`/`--model` takes precedence over `active_plan.json` in `/health`, `/v1/models`, and telemetry.
    - **Hardened Local Security Guard (`security.rs`):** Fail-closed `ConnectInfo<SocketAddr>`, strict `Origin` + `Sec-Fetch-Site` + loopback/Tauri-only CORS (`403`), `Host` DNS-rebinding protection (`403`) + security headers, `HttpOnly; SameSite=Strict` WebUI session cookie + `getrandom` CSPRNG persistent `0600` local API key (`~/.config/velocers/api_key`, `--api-key`, `VELOCERS_API_KEY`, `--no-auth`), Hub manifest validation (`404` for unknown files in both inspect and pull), single-GGUF enforcement, size/disk/concurrency limits (`413`/`409`/`429`/`507`), `/api/bench` path traversal checks (`400`), and multimodal HTTP `400` rejection with `BridgeCapabilities`.
    - **Agent Launcher & Config Generator (`agent_launcher.rs`, `config_gen.rs`):** `velocers code` auto-detection, private `0700`/`0600` `O_NOFOLLOW` `serve.log`, `VELOCERS_API_KEY` env handoff (never `--api-key` in child argv), non-TTY API key masking, and atomic `0600` symlink-safe config writers for Claude Code, Hermes, OpenCode, and JCode (`~/.config/jcode/openai-compatible.env`).
- **`src/engine/` (Zero-Copy NVMe Pool & Triple Inference Backends):**
  - **`nvme_pool.rs` (`NvmeVirtualRamPool`, `ShardedNvmePool`, `NvmeVarBackend`, `AgingLfuTracker` — Implemented):** Zero-copy `memmap2` + advisory `madvise` + `AgingLfuTracker` (`BTreeMap` `O(log N)` eviction + bounded aged `census`) parsing real `.gguf` (`Q4_K`/`Q8_0`/`Q6_K`/`Q5_K`/`Q4_0`/`F16`/`F32`, plus `MXFP4` raw slab fallback), `.safetensors`, and `.uqff` headers into layers & MoE experts — including `read_packed_expert_qmatmul` for zero-copy per-expert byte slicing from packed 3D GGUF MoE tensors. Hardens `discover_weight_shards` with canonicalization and symlink-escape blocking on `model.safetensors.index.json`, unifies `--nvme-gb 0` via `detect_safe_physical_budget` + `required_runtime_memory_bytes_for_model` (KV-Cache/runtime margin), and reports distinct logical, tracked working-set, and process-wide `/proc/self/io` `read_bytes` accounting (`PoolTelemetrySemantics`).
  - **`candle_engine.rs` (`CandleEmbeddedBackend` — Implemented):** Single-binary pure-Rust `candle-core` / `candle-nn` engine binding `ShardedNvmePool` directly to live inference, featuring single-file GGUF & safetensors loading, `HybridDevicePlan` (Attention + KV-Cache on GPU, Sparse MoE Experts on CPU/NVMe), `Rayon` multi-core parallel MoE (`QTensor::gemv_fused_shared_lhs`), `CandleModelConfig::validate()` overflow/bounds guards, `PromptTooLongError` (`400 context_length_exceeded`), `CandleScheduler` (`max_concurrent=1`, `max_queued=4`, `503 Retry-After: 1`), and `ToolCallStreamParser` streaming/non-streaming parity (`--backend candle`).
  - **`llamacpp.rs` (`LlamaCppManagedBackend` — Implemented & Live-Benchmarked):** Managed `llama-server` orchestration (auto-discovering `~/.local/bin/llama-server`) applying tensor-level MoE offload (`-ngl 99 -ot "\.ffn_.*_exps\.=CPU" -fa on -ctk q8_0 -ctv q8_0 -t <physical_cores> --jinja`), 32K single-slot default (`-c 32768 -np 1`), opt-in `--moe-cache-mib` (default `0`) with capability-probed OOM step-down, live `reasoning_content` SSE streaming, and NVMe pool telemetry. **Verified (`909163e`, clean tree, default `--moe-cache-mib 0`, `RTX 3050 4 GiB`, `llama-server b13793`):** `gpt-oss-20b-MXFP4` at **`18.26 T/s`** cold full Rust code + unit tests (`1.96 GiB` VRAM) and **`18.58 T/s`** warm median (LCP prefix-reused reasoning, `354 ms` TTFT); earlier `16.4–20.4 T/s` runs are historical/unarchived (`--backend llamacpp`).
  - **`backend.rs` (`MistralRsManagedBackend` — Implemented):** Managed `mistralrs` bridge for pre-quantized `.uqff` repos with low-VRAM guards (`-n 0:3`, `--prefix-cache-n 2`, optional `--max-model-len`, full-GPU-only `--gpu-memory-utilization 0.80`), `--dtype f32` + `MISTRALRS_CPU_KV_F32=1` hybrid offload guard, and race-safe self-healing OOM retry (`0:3 -> 0:1 -> --cpu`) (`--backend mistralrs`).
  - **`bench.rs` (`velocers bench` — Implemented):** Variable `4K`–`16M` block-size benchmark (`O_DIRECT` vs. `mmap+fadvise`) verified via `/proc/self/io`.
  - **Planned:** In-process `MXFP4` & quantized UQFF matmul kernels inside `CandleEmbeddedBackend`, live Tier 0 HTTP-Range tensor streaming during inference, and offloaded QLoRA training (`src/engine/qlora.rs`).
- **`ui/` (VeloceRS Control Center Phase 2B — Implemented):**
  - Lightweight React + TypeScript + Tailwind CSS v4 Dark Tech dashboard (~105 kB gzipped, built via `ui/scripts/build.mjs` and verified by warning-free ESM + `tsc` test runner `ui/scripts/test.mjs`) with live EN/TR switching, GPU/RAM/NVMe gauges, interactive 3-tier **Memory Architecture** (`L0..LN` layer map), HF Hub search/inspect/pull, Local model scanner, live hot-swap `LoadModelModal` (opt-in `save_plan=false`/`sync_agent=false` defaults + server state re-hydration), Model Load & Inference benchmark tabs, SSE Inference Console + Agent Config tabs, and Agent Traffic & `tool_call` inspector.
  - **Final Milestone (Planned):** Thin `src-tauri/` desktop wrapper once core engines and WebUI reach maturity.

## 4. End-to-End Execution Pipeline

1. **System X-Ray & Chunk Optimization (`velocers scan` & `velocers bench`):** Measures CPU SIMD, GPU VRAM, RAM, `O_DIRECT` speed, and optimal `mmap` chunk size per mount point into `ProfileCache`.
2. **Constraint Collection (`velocers init`):** Bilingual EN/TR wizard captures modality, NVMe quota (`0` for physical RAM/VRAM only), and target coding agent; computes the runtime-aware 4-tier plan and writes `~/.config/velocers/active_plan.json`.
3. **Hardened Local Serving (`velocers serve` / `velocers run` / `velocers code`):** Auto-loads the saved plan (with explicit `--weights`/`--model` taking label precedence), starts the chosen inference engine (`--backend llamacpp | candle | mistralrs | auto`) with rollback-capable `BackendRestartSpec`, serves the Control Center at `http://127.0.0.1:8080` with `HttpOnly; SameSite=Strict` session auth, protects `/v1/*` and `/api/*` via fail-closed local security + `~/.config/velocers/api_key`, hands off keys via `VELOCERS_API_KEY` env (never argv), and writes private `0700`/`0600` logs/configs.
4. **Distribution & Verification (`install.sh`):** Downloads release archives with mandatory SHA-256 checksum verification plus configurable GitHub Artifact Attestation (`auto` / `required` / `skip`).
