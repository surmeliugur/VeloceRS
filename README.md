# ⚡ VeloceRS

Zero-Python, Hardware-Aware Local LLM Engine & NVMe Virtual-RAM Orchestrator in Pure Rust.

![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Rust: Edition 2024](https://img.shields.io/badge/Rust-Edition%202024-orange.svg)
![CUDA / CPU](https://img.shields.io/badge/Backend-CUDA%20%7C%20CPU-green.svg)

Run 12B–30B+ parameter models on consumer hardware (e.g., 4 GB VRAM + 32 GB RAM + Gen4 NVMe) by profiling real disk bandwidth, optimizing block sizes, guarding low VRAM with self-healing OOM recovery, and exposing a dual-protocol local API bridge for Claude Code, Hermes, OpenCode, and JCode.

## ✨ Why VeloceRS?

Most local AI tools crash with `CUDA_ERROR_OUT_OF_MEMORY` when a model plus a 30+ KB coding-agent prompt exceeds physical GPU VRAM, or require fragile Python environments. VeloceRS is written in pure Rust and automates the entire pipeline from hardware X-ray to live agent serving:

- **🔍 Deep Hardware & `O_DIRECT` Disk Profiling (`velocers scan`):** Detects CPU cores & AVX2/AVX-512/NEON support (`sysinfo`), GPU VRAM (`nvml-wrapper` with automatic CPU+RAM fallback), and benchmarks true sequential & random NVMe bandwidth (`MB/s`) bypassing the OS page cache via Linux `O_DIRECT`.
- **📊 Variable Chunk-Size & Physical I/O Verification (`velocers bench`):** Benchmarks `4K`–`16M` block sizes across both `O_DIRECT` and `POSIX_FADV_DONTNEED + mmap` modes, verifies real physical storage reads via `/proc/self/io` (`read_bytes`), and saves the optimal chunk size per mount point into `~/.cache/velocers/hardware_profile.json`.
- **💾 NVMe Virtual RAM Pool (`memmap2` + `madvise` + LRU):** Zero-copy maps `.safetensors` and `.uqff` weight shards by parsing real safetensors/UQFF tensor headers into layers and MoE experts, enforces user-approved NVMe quotas with LRU eviction, distinguishes logical tensor access from Linux `/proc/self/io` `read_bytes` physical disk reads, and reports `nvme_spillover_bytes`.
- **🧠 Embedded Single-Binary Candle Engine (`--backend candle`):** Directly binds `ShardedNvmePool::read_layer()` / `prefetch_layers()` zero-copy `mmap` slices into live `candle-core`/`candle-nn` transformer computation (lookahead layer prefetching, GQA + RoPE + QK-Norm, and sparse MoE expert streaming that skips cold experts).
- **🛡️ Low-VRAM Protection & Self-Healing OOM Recovery (`--backend mistralrs`):** Automatically applies `-n 0:3`, `--max-model-len 16384`, `--prefix-cache-n 2`, and `--gpu-memory-utilization 0.80` on `<= 6 GiB` GPUs for pre-quantized `.uqff` models, and halves GPU layers (`None -> 0:3 -> 0:1 -> --cpu`) transparently on `CUDA_ERROR_OUT_OF_MEMORY`.
- **🤖 Dual-Protocol Coding Agent Bridge (`velocers serve`):** Built-in `axum` server supporting real token-by-token SSE streaming and `tool_calling` on both OpenAI (`/v1/models`, `/v1/chat/completions`) and Anthropic (`/v1/messages`) endpoints simultaneously.

## 🚀 Quick Start

### 1. Build from Source

```bash
git clone https://github.com/surmeliugur/VeloceRS.git
cd VeloceRS
cargo build --release
# Optional native CUDA support (requires nvcc / CUDA Toolkit):
cargo build --release --features cuda
```

*(Note: If building on a `noexec` NTFS/FUSE partition on Linux, pass `--target-dir /tmp/velocers-target`.)*

### 2. Profile Your Hardware & NVMe Speed

```bash
velocers scan --path .
velocers bench --path . --size-mb 512 --chunk-sizes 4K,64K,256K,1M,4M,16M
```

### 3. Run the Interactive Hardware Wizard

```bash
velocers init
```

`velocers init` profiles your machine, asks for modality (`Text & Code` / `Multimodal`), NVMe Virtual RAM quota (GB), and coding agent target, prints the 4-tier memory allocation table plus ready-to-use agent configuration, and saves your active plan to `~/.config/velocers/active_plan.json`.

### 4. Start the Dual-Protocol Agent Bridge

```bash
# Automatically loads ~/.config/velocers/active_plan.json
velocers serve

# True single-binary embedded Candle + zero-copy NVMe layer streaming (no external mistralrs binary)
velocers serve --backend candle --weights /path/to/huggingface-safetensors-model --port 8080

# Or use the managed mistralrs backend for pre-quantized UQFF repos (auto-adds --from-uqff q4k-0.uqff)
velocers serve --model mistralrs-community/gemma-4-12B-it-UQFF --port 8080 --agent jcode

# Protocol / integration test mode without a GPU or model weights
velocers serve --mock --port 8080
```

For direct terminal chat:

```bash
velocers run
```

## 🤖 Connecting Your Coding Agents

When `velocers init` or `velocers serve` runs, VeloceRS prints copy-pasteable configs for your chosen agent:

### Claude Code (Anthropic `/v1/messages`)

```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8080"
export ANTHROPIC_API_KEY="velocers-local"
export ANTHROPIC_MODEL="Qwen/Qwen3-30B-A3B"
claude
```

### OpenCode (`opencode.json` — OpenAI `/v1/chat/completions`)

```json
{
  "provider": {
    "velocers": {
      "npm": "@ai-sdk/openai-compatible",
      "options": {
        "baseURL": "http://127.0.0.1:8080/v1",
        "apiKey": "velocers-local"
      },
      "models": {
        "Qwen/Qwen3-30B-A3B": { "name": "Qwen/Qwen3-30B-A3B (VeloceRS)" }
      }
    }
  },
  "model": "velocers/Qwen/Qwen3-30B-A3B"
}
```

### JCode (`~/.config/jcode/openai-compatible.env`)

```bash
OPENAI_COMPAT_BASE_URL="http://127.0.0.1:8080/v1"
OPENAI_COMPAT_API_KEY="velocers-local"
OPENAI_COMPAT_MODEL="mistralrs-community/gemma-4-12B-it-UQFF"
```

```bash
jcode --provider openai-compatible --model mistralrs-community/gemma-4-12B-it-UQFF
```

### Hermes (`~/.hermes/config.yaml`)

```yaml
model:
  provider: openai
  base_url: "http://127.0.0.1:8080/v1"
  api_key: "velocers-local"
  name: "Qwen/Qwen3-30B-A3B"
```

## 🗺️ Roadmap & Current Implementation Status

- [x] **Phase 1 — Hardware & `O_DIRECT` NVMe Profiler (`velocers scan`):** CPU SIMD (AVX2/AVX-512/NEON), RAM, NVIDIA NVML VRAM (with CPU fallback), and 4 KiB-aligned `O_DIRECT` sequential/random read benchmark.
- [x] **Phase 2 — Interactive Wizard & Runtime-Aware Allocator (`velocers init`):** Modality, NVMe quota, and coding-agent wizard with explicit CUDA/engine runtime, activation scratchpad, and KV-cache fragmentation modeling.
- [x] **Phase 3 — Dual-Protocol Agent Bridge (`velocers serve`):** Concurrent OpenAI (`/v1/models`, `/v1/chat/completions`) and Anthropic (`/v1/messages`) gateway with live token-by-token SSE streaming, `tool_calling`, and agent config generators (Claude Code, Hermes, OpenCode, JCode).
- [x] **Phase 4 — Embedded Single-Binary Candle Engine & NVMe Pool (`src/engine/`):** `ShardedNvmePool` (`memmap2` + `madvise` + LRU + real `.safetensors`/`.uqff` layer/MoE tensor indexing) bound directly to embedded `candle-core`/`candle-nn` (`--backend candle`) for Dense layer-streaming & sparse MoE inference, alongside the managed `mistralrs` UQFF bridge (`--backend mistralrs`).
- [x] **Phase 5 — Kernel Physical I/O Verification & Chunk Benchmark (`velocers bench`):** Variable `4K`–`16M` block-size benchmark (`O_DIRECT` vs. `mmap+fadvise`) separating logical reads from real Linux `/proc/self/io` `read_bytes` physical NVMe reads.
- [x] **Phase 6 — Closed-Loop Optimization & Self-Healing OOM:** Persistent `ProfileCache` (`hardware_profile.json`), `active_plan.json` (`init` -> `serve`), NVMe spillover telemetry, low-VRAM guard (`-n 0:3`, `--max-model-len`, `--prefix-cache-n 2`, `--gpu-memory-utilization 0.80`), and race-safe self-healing OOM retry (`--cpu` fallback).
- [ ] **Planned — Native In-Process Quantized UQFF Kernels:** Execute pre-quantized `.uqff` matmuls directly inside `CandleEmbeddedBackend` (currently `.uqff` headers/experts are semantically parsed in `NvmeVirtualRamPool`, while quantized `.uqff` execution delegates to `--backend mistralrs`).
- [ ] **Planned — Tier 0 HuggingFace HTTP-Range Streamer:** On-demand selective tensor slice fetching from remote HuggingFace repositories.
- [ ] **Planned — Offloaded QLoRA Engine (`src/engine/qlora.rs`):** Zero-Python low-VRAM LoRA fine-tuning with RAM/NVMe base weight offloading.

## 🤝 Contributing
Contributions, benchmarks on low-VRAM setups, and PRs are warmly welcome! Check out [ARCHITECTURE.md](ARCHITECTURE.md) to dive into the 4-tier memory design.

## 📄 License

Licensed under the [MIT License](LICENSE).
