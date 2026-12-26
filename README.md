⚡ VeloceRS  

Zero-Python, Hardware-Aware Local LLM Engine & NVMe Virtual-RAM Orchestrator in Pure Rust.  

![License: MIT  
![CUDA / Metal / CPU  
Run 26B–70B+ parameter models on consumer hardware (e.g., 4GB VRAM + 32GB RAM) by turning your high-speed NVMe SSD into a zero-copy Virtual RAM tier—and connect them to Claude Code, Hermes, OpenCode, or JCode in one command.  

✨ Why VeloceRS?  

Most local AI tools crash with Out of Memory (OOM) if a model doesn't fit into your GPU VRAM, or force you into complex Python dependency nightmares.   VeloceRS ships as a single native binary that profiles your exact hardware and orchestrates model weights across GPU VRAM, System RAM, and NVMe SSD.  

• 🔍 Deep Hardware & Disk Profiling: Automatically detects CPU instructions (AVX2/AVX-512), GPU VRAM, available RAM, and benchmarks your real NVMe read speed (MB/s) using O_DIRECT.  

• 💾 NVMe Virtual RAM (mmap + MoE Streaming): Allocates user-approved SSD space (e.g., 200 GB) to stream cold Mixture-of-Experts (MoE) layers while keeping critical attention and router layers pinned in VRAM.  

• 🤖 1-Click Coding Agent Integration: Built-in dual-protocol server supporting both OpenAI (/v1/chat/completions) and Anthropic (/v1/messages) formats with native tool_calling support.  

• 🪶 Zero Python / Zero C++ Runtime: Built purely on top of the Rust ML ecosystem (Candle & mistral.rs architecture).  


🚀 Quick Start  


1. Install (Linux / macOS)  

bash  
curl -fsSL https://velocers.dev | sh  

(Or build from source with CUDA support: cargo install --path . --features cuda)  

2. Launch the Interactive Hardware Wizard  

bash  
velocers init  


Example Wizard Session:  

text  
⚡ Scanning hardware...  
   ├─ CPU: 16 Cores (AVX2 enabled)  
   ├─ GPU: NVIDIA RTX 3050 (4.0 GB VRAM)  
   ├─ RAM: 32.0 GB (26.4 GB available)  
   └─ Disk: NVMe Gen4 (/home) — Verified Read Speed: 5,420 MB/s 🚀  

? Select modality:  
  > Text & Coding Only  
    Multimodal (Text + Vision + Audio)  

? Allocate NVMe Virtual RAM space for large models? (Max available: 410 GB):  
  > 200 GB  

? Connect to a local coding agent?  
  > [x] Claude Code (Anthropic API Bridge)  
    [x] Hermes / OpenCode / JCode (OpenAI API Bridge)  
    [ ] Standalone CLI Chat  

✅ Optimal Match Found: Qwen/Qwen3-30B-A3B (Q4K - 18.4 GB)  
   ├─ GPU VRAM (3.5 GB): Embeddings, Attention & Router  
   ├─ System RAM (14.9 GB): Active MoE Experts  
   └─ NVMe Cache (200 GB): Cold Expert Pool & Context Overflow  
   └─ Tool Calling: Verified | Context Window: 32,768 tokens  


🤖 Connecting Your Coding Agents  

When agent mode is active, VeloceRS automatically exposes local endpoints and prints ready-to-use configurations:  

Claude Code  

bash  
export ANTHROPIC_BASE_URL="http://127.0.0.1:8080"  
export ANTHROPIC_API_KEY="velocers-local"  
claude  


Hermes / OpenCode / JCode  

yaml  
provider: openai-compatible  
base_url: http://127.0.0  
api_key: velocers-local  
model: auto-selected  


🗺️ Roadmap  

• [x] Hardware & O_DIRECT NVMe speed profiler  
• [x] Interactive TUI model recommendation wizard  
• [x] Dual OpenAI & Anthropic /v1/messages agent bridge  
• [x] NVMe Virtual RAM (memmap2 + madvise + LRU) & managed mistralrs inference engine  
• [ ] Selective HuggingFace bucket HTTP-Range tensor streamer  
• [ ] Offloaded QLoRA fine-tuning engine (Zero-Python Unsloth alternative)  

🤝 Contributing  

Contributions, benchmarks on low-VRAM setups, and PRs are warmly welcome! Check out ARCHITECTURE.md to dive into the memory tiering design.  
