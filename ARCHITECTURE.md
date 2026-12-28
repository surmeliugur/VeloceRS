# Technical Architecture Specification

## 1. System Vision & Core Problem

Existing local LLM runners (Ollama, LM Studio, llama.cpp) and fine-tuning tools (Unsloth) require users to manually calculate hardware limits and frequently fail with Out of Memory (OOM) errors when a model plus a large coding-agent prompt exceeds physical GPU VRAM.

VeloceRS is a pure-Rust, autonomous inference orchestrator that automatically profiles system hardware (GPU VRAM, System RAM, and `O_DIRECT` NVMe SSD read bandwidth), turns high-speed NVMe storage into a zero-copy (`mmap`) Virtual RAM tier with `/proc/self/io` physical I/O verification, and exposes a dual-protocol local API bridge for coding agents (Claude Code, Hermes, OpenCode, JCode).

## 2. Four-Tier Memory & Execution Hierarchy

To bypass consumer hardware bottlenecks, VeloceRS distributes model weights and runtime memory across four tiers based on access frequency:

```text
+-------------------------------------------------------------------+
|  Tier 0: Cloud Storage (HuggingFace Hub / Buckets)  [Planned]     |
|  - Selective tensor slice streaming via HTTP Range requests       |
+---------------------------------+---------------------------------+
                                  | Asynchronous Prefetch (Tokio)
                                  v
+---------------------------------+---------------------------------+
|  Tier 1: NVMe Virtual RAM (Zero-Copy mmap + LRU + /proc/self/io)  |
|  - Cold Mixture-of-Experts (MoE) layers & spilled decoder blocks  |
|  - Real .safetensors / .uqff header indexing & O_DIRECT profiling |
+---------------------------------+---------------------------------+
                                  | On-Demand Page Mapping (madvise)
                                  v
+---------------------------------+---------------------------------+
|  Tier 2: System Memory (CPU RAM - AVX2 / AVX-512)                 |
|  - Active MoE experts, intermediate layers & KV-Cache overflow    |
|  - Planned: Offloaded QLoRA gradients and optimizer states        |
+---------------------------------+---------------------------------+
                                  | PCIe Transfer
                                  v
+---------------------------------+---------------------------------+
|  Tier 3: Accelerator Memory (GPU VRAM - CUDA)                     |
|  - CUDA/Engine runtime workspace & activation scratchpad          |
|  - Pinned Embedding, LM Head, Attention (GQA) & MoE Router        |
|  - Active KV-Cache (multi-sequence + ~10% PagedAttention margin)  |
+-------------------------------------------------------------------+
```

## 3. Core Rust Modules

- **`src/profiler/` (Hardware, Physical I/O & Cache Profiler — Implemented):**
  - Detects CPU cores and SIMD instruction sets (AVX2 / AVX-512 / NEON) via `sysinfo`.
  - Queries NVIDIA GPU models and VRAM via `nvml-wrapper` with automatic CPU+RAM fallback.
  - **True Disk Bandwidth Benchmark (`disk_bench.rs`):** Bypasses OS page cache using `O_DIRECT` (`4096`-byte aligned buffers) to measure real sequential and random read throughput (`MB/s`).
  - **Kernel Physical I/O (`proc_io.rs`) & Persistent `ProfileCache` (`cache.rs`):** Reads Linux `/proc/self/io` (`read_bytes`) to separate real physical NVMe reads from OS page-cache hits, and persists optimal `mmap`/`O_DIRECT` chunk sizes per mount point in `~/.cache/velocers/hardware_profile.json`.
- **`src/planner/` (Autonomous Model & Runtime-Aware Tier Allocator — Implemented):**
  - Filters models by modality (Text vs. Multimodal), NVMe quota, and verified `tool_calling` support.
  - Explicitly accounts for **non-weight runtime memory** (CUDA/engine workspace, prefill/decode activations & temporary scratch buffers, and multi-sequence KV-Cache with ~10% PagedAttention fragmentation) alongside static weights, and persists the active plan to `~/.config/velocers/active_plan.json`.
- **`src/wizard/` (Interactive TUI Wizard — Implemented):**
  - `dialoguer`-based interactive terminal wizard collecting modality, NVMe Virtual RAM quota, and coding agent target.
- **`src/bridge/` (Dual-Protocol Agent API Gateway — Implemented):**
  - `axum` HTTP server built on a unified `CanonicalRequest` / `CanonicalResponse` / `StreamEvent` core:
    - **OpenAI-Compatible (`/v1/models`, `/v1/chat/completions`):** Live token-by-token SSE streaming & `tool_calls` for Hermes, OpenCode, JCode, and Cline.
    - **Anthropic-Compatible (`/v1/messages`):** Real-time schema & SSE translator for Claude Code CLI/Desktop (`system`, `tools`, `tool_use`, `tool_result`).
  - Ready-to-use configuration generator (`config_gen.rs`) for Claude Code, Hermes, OpenCode, and JCode (`~/.config/jcode/openai-compatible.env`).
- **`src/engine/` (Zero-Copy NVMe Pool & Dual Inference Backends):**
  - **`nvme_pool.rs` (`NvmeVirtualRamPool`, `ShardedNvmePool`, `NvmeVarBackend` — Implemented):** Zero-copy `memmap2` + `madvise` + global LRU pool with real `.safetensors` and `.uqff` tensor/MoE-expert header parsing, spillover telemetry, and `/proc/self/io`-verified physical read accounting.
  - **`candle_engine.rs` (`CandleEmbeddedBackend` — Implemented):** Single-binary embedded `candle-core` / `candle-nn` engine binding `ShardedNvmePool::read_layer()` / `prefetch_layers()` directly to live tensor matmuls (lookahead layer streaming + sparse MoE expert routing that never reads cold experts).
  - **`backend.rs` (`MistralRsManagedBackend` — Implemented):** Managed `mistralrs` bridge for pre-quantized `.uqff` repos with validated low-VRAM flags (`-n 0:3`, `--max-model-len`, `--prefix-cache-n 2`, `--gpu-memory-utilization 0.80`) and race-safe self-healing OOM retry (`--cpu` fallback).
  - **`bench.rs` (`velocers bench` — Implemented):** Variable `4K`–`16M` block-size benchmark (`O_DIRECT` vs. `mmap+fadvise`) verified via `/proc/self/io`.
  - **Planned:** Native in-process quantized UQFF matmul kernels inside `CandleEmbeddedBackend`, Tier 0 HTTP-Range tensor streamer, and offloaded QLoRA training (`src/engine/qlora.rs`).

## 4. End-to-End Execution Pipeline

1. **System X-Ray (`velocers scan` & `velocers bench`):** Measures CPU, GPU VRAM, RAM, `O_DIRECT` speed, and optimal `mmap` chunk size per mount point.
2. **Constraint Collection (`velocers init`):** Captures modality, NVMe quota, and target coding agent; computes the runtime-aware 4-tier plan and writes `~/.config/velocers/active_plan.json`.
3. **One-Click Serving (`velocers serve` / `velocers run`):** Auto-loads the saved plan, starts either the embedded single-binary Candle engine (`--backend candle` or auto-detected safetensors directory) or the managed `mistralrs` UQFF backend (`--backend mistralrs`), and prints copy-pasteable agent configs.
