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
- **💾 NVMe Virtual RAM Pool (`memmap2` + `madvise` + LRU):** Zero-copy maps `.safetensors` and `.uqff` weight files using the cached optimal chunk size (or `--chunk-size`), enforces user-approved NVMe quotas with LRU eviction, and reports `nvme_spillover_bytes`.
- **🛡️ Low-VRAM Protection & Self-Healing OOM Recovery:** Automatically caps GPU layers (`-n 3`) on `<= 6 GiB` GPUs to reserve KV-Cache headroom for coding agents, and on `CUDA_ERROR_OUT_OF_MEMORY` halves GPU layers (`None -> 3 -> 1 -> 0`) and retries transparently.
- **🤖 Dual-Protocol Coding Agent Bridge (`velocers serve`):** Built-in `axum` server supporting real token-by-token SSE streaming and `tool_calling` on both OpenAI (`/v1/models`, `/v1/chat/completions`) and Anthropic (`/v1/messages`) endpoints simultaneously.

## 🚀 Quick Start

### 1. Build from Source

```bash
git clone https://github.com/ugur/VeloceRS.git
cd VeloceRS
cargo build --release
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

# Or override explicitly for a UQFF model (auto-adds --from-uqff q4k-0.uqff & low-VRAM protection)
velocers serve --model mistralrs-community/gemma-4-12B-it-UQFF --port 8080 --agent jcode

# Protocol / integration test mode without a GPU or mistralrs binary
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

## 🗺️ Roadmap

- [x] **Phase 1:** Hardware & `O_DIRECT` NVMe speed profiler (`velocers scan`)
- [x] **Phase 2:** Interactive TUI model recommendation wizard & 4-tier allocator (`velocers init`)
- [x] **Phase 3:** Dual OpenAI (`/v1/chat/completions`, `/v1/models`) & Anthropic (`/v1/messages`) agent bridge with `tool_calling` & live SSE streaming (`velocers serve`)
- [x] **Phase 4:** Zero-copy NVMe Virtual RAM pool (`memmap2` + `madvise` + LRU) & managed `mistralrs` inference backend (`velocers run` / `serve`)
- [x] **Phase 5:** Linux `/proc/self/io` physical I/O profiler & variable chunk-size benchmark (`velocers bench`)
- [x] **Phase 6:** Closed-loop `ProfileCache` chunk sizing, `active_plan.json` persistence, NVMe spillover telemetry, `--gpu-layers`, and self-healing OOM recovery
- [ ] Embedded `mistralrs-core` / `candle-core` single-binary tensor execution bound directly to `NvmeVirtualRamPool`
- [ ] Selective HuggingFace bucket HTTP-Range tensor streamer (Tier 0)
- [ ] Offloaded QLoRA fine-tuning engine (`src/engine/qlora.rs`)

## 🤝 Contributing

Contributions, benchmarks on low-VRAM setups, and PRs are warmly welcome! Check out [ARCHITECTURE.md](ARCHITECTURE.md) to dive into the 4-tier memory design.

## 📄 License

Licensed under the [MIT License](LICENSE).
