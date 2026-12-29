# Technical Architecture Specification

## 1. System Vision & Core Problem

Existing local LLM runners (Ollama, LM Studio) and fine-tuning tools (Unsloth) require users to manually calculate hardware limits and frequently fail with Out of Memory (OOM) errors when a model plus a large coding-agent prompt (25–35+ KB system + tool schema) exceeds physical GPU VRAM.

VeloceRS is a pure-Rust, autonomous inference orchestrator that automatically profiles system hardware (GPU VRAM, System RAM, CPU SIMD, and `O_DIRECT` NVMe SSD read bandwidth), turns high-speed NVMe storage into a zero-copy (`mmap`) Virtual RAM tier with `/proc/self/io` physical I/O verification, provides a built-in Dark Tech Control Center WebUI, and exposes a security-hardened dual-protocol local API bridge for coding agents (Claude Code, Hermes, OpenCode, JCode).

## 2. Four-Tier Memory & Execution Hierarchy

To bypass consumer hardware bottlenecks (e.g., 4 GB VRAM + 32 GB RAM + Gen4 NVMe), VeloceRS distributes model weights and runtime memory across four tiers based on access frequency:

```text
+-------------------------------------------------------------------+
|  Tier 0: Cloud Storage (HuggingFace Hub / Buckets)  [Planned]     |
|  - Selective tensor slice streaming via HTTP Range requests       |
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

- **`src/profiler/` (Hardware, Physical I/O & Cache Profiler — Implemented):**
  - Detects CPU cores and SIMD instruction sets (AVX2 / AVX-512 / NEON) via `sysinfo`.
  - Queries NVIDIA GPU models and VRAM via `nvml-wrapper` with automatic CPU+RAM fallback.
  - **True Disk Bandwidth Benchmark (`disk_bench.rs`):** Bypasses OS page cache using `O_DIRECT` (`4096`-byte aligned buffers) to measure real sequential and random read throughput (`MB/s`).
  - **Kernel Physical I/O (`proc_io.rs`) & Persistent `ProfileCache` (`cache.rs`):** Reads process-wide Linux `/proc/self/io` (`read_bytes`, covering readahead and concurrent process I/O) to separate process-level physical reads from logical accesses and best-effort page-cache estimates (with explicit `fuseblk`/FUSE detection notes), and persists optimal `mmap`/`O_DIRECT` chunk sizes per mount point in `~/.cache/velocers/hardware_profile.json`.
- **`src/planner/` (Autonomous Model & Runtime-Aware Tier Allocator — Implemented):**
  - Filters models (`Qwen3-Coder-30B-A3B`, `Qwen3-30B-A3B`, `gpt-oss-20B`, `Gemma-4-26B-A4B`, `Gemma-4-12B-it-UQFF`, etc.) by modality (Text vs. Multimodal), NVMe quota, and verified `tool_calling` support.
  - Explicitly models **non-weight runtime memory** (`RuntimeMemoryModel`: CUDA/engine workspace, prefill/decode activations & scratch buffers, and multi-sequence KV-Cache with ~10% PagedAttention fragmentation) alongside static weights, and persists the active plan to `~/.config/velocers/active_plan.json`.
- **`src/wizard/` (Interactive TUI Wizard — Implemented):**
  - `dialoguer`-based interactive terminal wizard collecting modality, NVMe Virtual RAM quota, and coding agent target.
- **`src/bridge/` (Security-Hardened Dual-Protocol API Gateway & Control Center API — Implemented):**
  - `axum` HTTP server built on a unified `CanonicalRequest` / `CanonicalResponse` / `StreamEvent` core (including `TextDelta`, `ReasoningDelta`, `ToolCallDelta`):
    - **OpenAI-Compatible (`openai.rs` — `/v1/models`, `/v1/chat/completions`):** Live token-by-token SSE streaming, `reasoning_content` passthrough, and `tool_calls` for Hermes, OpenCode, JCode, and Cline.
    - **Anthropic-Compatible (`anthropic.rs` — `/v1/messages`):** Real-time schema & SSE translator for Claude Code CLI/Desktop (`system`, `tools`, `tool_use`, `tool_result`, `thinking_delta`).
    - **Control Center Telemetry & UI Serving (`dashboard.rs`):** Serves the compiled React UI (`GET /`, `/assets/{*path}`) and live REST endpoints (`/api/telemetry`, `/api/memory/architecture`, `/api/models`, `/api/models/select`, `/api/agents/config`, `/api/bench`, `/api/bench/latest`).
    - **4-Layer Local Security Guard (`security.rs`):** Strict `Origin` + `Sec-Fetch-Site` + loopback/Tauri-only CORS (`403`), `Host` DNS-rebinding protection (`403`) + security response headers, frictionless `HttpOnly; SameSite=Strict` WebUI session cookie + persistent `0600` local API key (`~/.config/velocers/api_key`, `--api-key`, `VELOCERS_API_KEY`, `--no-auth`), and `/api/bench` path traversal validation (`400`).
    - **Agent Config Generator (`config_gen.rs`):** Ready-to-use live-key snippets for Claude Code, Hermes, OpenCode, and JCode (`~/.config/jcode/openai-compatible.env`).
- **`src/engine/` (Zero-Copy NVMe Pool & Triple Inference Backends):**
  - **`nvme_pool.rs` (`NvmeVirtualRamPool`, `ShardedNvmePool`, `NvmeVarBackend` — Implemented):** Zero-copy `memmap2` + advisory `madvise` + application-level LRU `mmap` working-set budget (not a hard physical RAM/disk cap) parsing real `.gguf` (`Q4_K`/`Q8_0`/`Q6_K`/`Q5_K`/`Q4_0`/`F16`/`F32`), `.safetensors`, and `.uqff` headers into layers & MoE experts — including `read_packed_expert_qmatmul` for zero-copy per-expert byte slicing from packed 3D GGUF MoE tensors — with spillover telemetry and distinct logical, tracked working-set, and process-wide `/proc/self/io` `read_bytes` accounting (`PoolTelemetrySemantics`).
  - **`candle_engine.rs` (`CandleEmbeddedBackend` — Implemented):** Single-binary pure-Rust `candle-core` / `candle-nn` engine binding `ShardedNvmePool` directly to live inference, featuring single-file GGUF & safetensors loading, `HybridDevicePlan` (Attention + KV-Cache on GPU, Sparse MoE Experts on CPU/NVMe), and `Rayon` multi-core parallel MoE (`QTensor::gemv_fused_shared_lhs`) that never touches cold experts on disk (`--backend candle`).
  - **`llamacpp.rs` (`LlamaCppManagedBackend` — Implemented & Live-Benchmarked):** Managed `llama-server` orchestration (auto-discovering `~/.local/bin/llama-server`) applying tensor-level MoE offload (`-ngl 99 -ot "\.ffn_.*_exps\.=CPU" -fa on -ctk q8_0 -ctv q8_0 -t <physical_cores> --jinja`), 32K single-slot default (`-c 32768 -np 1`), live `reasoning_content` SSE streaming, NVMe pool telemetry, and self-healing OOM retry (`enable moe_offload -> reduce ngl`). Verified at **~16.4–20.4 T/s** with 20B–30.5B MoE models on 4 GB VRAM (`--backend llamacpp`).
  - **`backend.rs` (`MistralRsManagedBackend` — Implemented):** Managed `mistralrs` bridge for pre-quantized `.uqff` repos with low-VRAM guards (`-n 0:3`, `--prefix-cache-n 2`, optional `--max-model-len`, full-GPU-only `--gpu-memory-utilization 0.80`) and race-safe self-healing OOM retry (`0:3 -> 0:1 -> --cpu`) (`--backend mistralrs`).
  - **`bench.rs` (`velocers bench` — Implemented):** Variable `4K`–`16M` block-size benchmark (`O_DIRECT` vs. `mmap+fadvise`) verified via `/proc/self/io`.
  - **Planned:** In-process `MXFP4` & quantized UQFF matmul kernels inside `CandleEmbeddedBackend`, Tier 0 HTTP-Range tensor streamer, and offloaded QLoRA training (`src/engine/qlora.rs`).
- **`ui/` (VeloceRS Control Center — Implemented):**
  - Lightweight React + TypeScript + Tailwind CSS v4 Dark Tech dashboard (~97 kB gzipped, built via `ui/scripts/build.mjs`) with live GPU/RAM/NVMe gauges, interactive 3-tier **Memory Architecture** (`L0..LN` layer map), Model Manager, SSE Inference Console + Agent Config tabs, Performance Monitor, and Benchmark Lab.
  - **Final Milestone (Planned):** Thin `src-tauri/` desktop wrapper once core engines and WebUI reach maturity.

## 4. End-to-End Execution Pipeline

1. **System X-Ray & Chunk Optimization (`velocers scan` & `velocers bench`):** Measures CPU SIMD, GPU VRAM, RAM, `O_DIRECT` speed, and optimal `mmap` chunk size per mount point into `ProfileCache`.
2. **Constraint Collection (`velocers init`):** Captures modality, NVMe quota, and target coding agent; computes the runtime-aware 4-tier plan and writes `~/.config/velocers/active_plan.json`.
3. **Hardened Local Serving (`velocers serve` / `velocers run`):** Auto-loads the saved plan, starts the chosen inference engine (`--backend llamacpp | candle | mistralrs | auto`), serves the Control Center at `http://127.0.0.1:8080` with `HttpOnly; SameSite=Strict` session auth, protects `/v1/*` and `/api/*` via 4-layer security + `~/.config/velocers/api_key`, and prints ready-to-use agent configs.
