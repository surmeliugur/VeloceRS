Technical Architecture Specification


1. System Vision & Core Problem

Existing local LLM runners (Ollama, LM Studio, llama.cpp) and fine-tuning tools (Unsloth) require users to manually calculate hardware limits and frequently fail with Out of Memory (OOM) errors when a model exceeds physical GPU VRAM.
VeloceRS is a pure-Rust, autonomous inference and fine-tuning orchestrator that automatically profiles system hardware (GPU VRAM, System RAM, and NVMe SSD read bandwidth), turns high-speed NVMe storage into a zero-copy (mmap) Virtual RAM tier, and exposes a dual-protocol local API bridge for coding agents (Claude Code, Hermes, OpenCode, JCode).

2. Four-Tier Memory & Execution Hierarchy

To bypass consumer hardware bottlenecks, VeloceRS distributes model weights across four memory tiers based on access frequency:
```
+-------------------------------------------------------------------+
|  Tier 0: Cloud Storage (HuggingFace Hub / Buckets)                |
|  - Selective tensor slice streaming via HTTP Range requests       |
+---------------------------------+---------------------------------+
                                  | Asynchronous Prefetch (Tokio)
                                  v
+---------------------------------+---------------------------------+
|  Tier 1: NVMe Virtual RAM (Zero-Copy mmap + LRU Cache)            |
|  - Cold Mixture-of-Experts (MoE) layers                           |
|  - Direct block reads verified via O_DIRECT benchmarking          |
+---------------------------------+---------------------------------+
                                  | On-Demand Page Mapping
                                  v
+---------------------------------+---------------------------------+
|  Tier 2: System Memory (CPU RAM - AVX2 / AVX-512)                 |
|  - Frequently triggered experts & intermediate layers             |
|  - Offloaded QLoRA gradients and optimizer states                 |
+---------------------------------+---------------------------------+
                                  | Asynchronous PCIe Transfer
                                  v
+---------------------------------+---------------------------------+
|  Tier 3: Accelerator Memory (GPU VRAM - CUDA / Metal / Vulkan)    |
|  - Pinned Embedding, LM Head, Attention (GQA) & Router layers     |
|  - Active KV-Cache (16k–32k token context window for agents)      |
+-------------------------------------------------------------------+
```

3. Core Rust Modules

 • src/profiler/ (Hardware & I/O Profiler):  
	 • Detects CPU core count and vector instruction sets (AVX2 / AVX-512) via sysinfo. 
	 • Queries GPU device metadata and available VRAM via nvml-wrapper (with graceful CPU-only fallback).  
	 • True Disk Bandwidth Benchmark: Bypasses OS page cache using O_DIRECT (4096-byte aligned buffers) to measure real sequential and random read throughput (MB/s), classifying storage into Gen4/Gen5 NVMe, Gen3 NVMe, or SATA/HDD.  
 • src/planner/ (Autonomous Model & Tier Allocator):  
	 • Filters candidate models based on user modality (Text vs. Multimodal), NVMe Virtual RAM quota, and coding agent requirements (tool_calling capability).  
	 • Computes mathematically safe layer splits across VRAM -> RAM -> NVMe mmap -> Cloud HF while enforcing disk safety caps (90% of free space) and disabling NVMe streaming on slow SATA/HDD drives.  
 • src/wizard/ (Interactive TUI Wizard):  
	 • Terminal interface (dialoguer) guiding users through modality, NVMe Virtual RAM allocation, and agent selection without requiring manual quantization math.  
 • src/bridge/ (Dual-Protocol Agent API Gateway):  
	 • High-performance axum HTTP server translating requests through a unified CanonicalRequest / CanonicalResponse core:  
 		 • OpenAI-Compatible (/v1/chat/completions, /v1/models): For Hermes, OpenCode, JCode, and Cline.  
		 • Anthropic-Compatible (/v1/messages): Real-time schema translator supporting Claude Code CLI/Desktop (system, tools, tool_use, tool_result).  
	 • Built-in configuration generator (config_gen.rs) producing ready-to-use environment variables and YAML/JSON configs.  
 • src/engine/ (Inference & Offloaded QLoRA Core — Phase 4):  
	 • Zero-copy memmap2 tensor streamer coupled with Candle / mistral.rs execution backends (ISQ Q4K/Q6K quantization and offloaded QLoRA training).  

4. End-to-End Execution Pipeline

1. System X-Ray (velocers scan): Measures CPU, GPU VRAM, RAM, and O_DIRECT NVMe read throughput.
2. Constraint Collection (velocers init): Captures modality, NVMe Virtual RAM quota (e.g., 200 GB), and target coding agent.
3. Agent-Aware Optimization: Restricts selection to verified function-calling models with sufficient KV-Cache headroom (16k–32k tokens).
4. One-Click Serving (velocers serve): Launches the dual-protocol API server and outputs copy-pasteable agent connection configs.
