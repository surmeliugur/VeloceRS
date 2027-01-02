# VeloceRS Reproducible Hardware Benchmark Guide

This guide defines the standard procedure, artifact layout, and reporting template for real-hardware LLM benchmarks published in [README.md](README.md).

> **CI Policy:** Hardware benchmarks are run **manually** on target machines. GitHub Actions CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) intentionally runs only deterministic, hardware-free synthetic unit and integration tests — it never downloads real model weights and never requires a GPU.

---

## 1. Provenance & Verification Status of Current `README.md` Numbers

Only runs executed from a **clean working tree** under this standardized `1 cold + 3 warm` protocol — with matching `/health` model labels, verified code output, and a **tracked scrubbed bundle** (or linked public Release/Issue artifact) — are labeled **Verified**. All earlier single-session development runs remain **Historical / Preliminary**.

| `README.md` Column / Scenario | Model Repo & Quantization | External Binaries / Features | Recorded Commit / Version | Protocol Status |
| :--- | :--- | :--- | :---: | :--- |
| **`gpt-oss-20B` (`--backend llamacpp`, default `--moe-cache-mib 0`, Workload A)** | `gpt-oss-20b-MXFP4.gguf` (`11.28 GiB`, MXFP4) | `llama-server 1.2.0-dev (b13793, e7cf04479)` (CUDA 13.2 driver, `-ngl 99 -fa on -c 32768`, KV `q8_0`, default `--moe-cache-mib 0`) | `909163e` *(clean tree; `velocers 0.2.0`)* | **Verified (1 cold + 3 warm)** — tracked scrubbed bundle: [`benchmarks/verified/2027-01-02_909163e_llamacpp_gpt-oss-20b/`](benchmarks/verified/2027-01-02_909163e_llamacpp_gpt-oss-20b/) *(cold: full Rust code + tests; warm: LCP reasoning loop transparently noted)* |
| **`gpt-oss-20B` (`--backend llamacpp`, Workload A — `--moe-cache-mib 1280`, reasoning only)** | `gpt-oss-20b-MXFP4.gguf` (`11.28 GiB`, MXFP4) | `llama-server 1.2.0-dev (b13793, e7cf04479)` (CUDA 13.2 driver, `--moe-cache-mib 1280 --moe-cache-cpu-share 0.50`, `-c 32768`) | `e8d2ca7` *(dirty tree; `velocers 0.1.0`)* | **Historical / Preliminary (dirty tree)** — tracked scrubbed bundle: [`benchmarks/preliminary/2027-01-02_e8d2ca7_llamacpp_gpt-oss-20b/`](benchmarks/preliminary/2027-01-02_e8d2ca7_llamacpp_gpt-oss-20b/) *(256 tok were `reasoning_content` only; not Verified)* |
| **`gpt-oss-20B` (`--backend llamacpp`, older pre-cache run)** | `ggml-org/gpt-oss-20b-GGUF` (MXFP4, ~12.1 GB) | `llama-server b13793`, `jcode v0.98.1-dev` | `216cf33` | **Historical / Preliminary** *(raw bundle not archived; single-session live run before `--moe-cache-mib`)* |
| **`Qwen3-Coder-30B-A3B` (`--backend llamacpp`)** | `unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_M` (Q4_K_M, 18.56 GB) | `llama-server b13793` (CUDA 12.8 + `libggml-cpu-icelake.so` AVX-512), `jcode v0.98.1-dev` | `216cf33` | **Historical / Preliminary** *(raw bundle not archived; single-session live run)* |
| **`Qwen3-Coder-30B-A3B` (`--backend candle`, CPU)** | `Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf` (18.56 GB, `ext4` NVMe) | Pure-Rust release build (no external binary, no `--features cuda`, 2 prompts: `is_prime` cold / `factorial` warm, `max_tokens=48`) | `0c8198f` | **Historical / Preliminary** *(stderr `/proc/self/io` telemetry observed live; raw logs not archived)* |
| **`mistralrs 0.9.5` Hybrid CPU MoE baseline** | 30B-A3B UQFF (17.65 GB) | `mistralrs 0.9.5` (hybrid `-n 0:3` / CPU MoE fallback) | `057b36a` / `2b80810` | **Historical / Preliminary** *(raw bundle not archived)* |
| **`Qwen3-Coder-30B-A3B` (`--backend candle --features cuda`)** | `Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf` | Requires `nvcc` / CUDA Toolkit | — | **Not Yet Measured** *(no `nvcc` installed on reference host; NOT inferred from CPU-only CI)* |
| **>32 GB RAM Real NVMe Spillover (`80B–120B` MoE)** | e.g., `Qwen3-Next-80B-A3B` / `gpt-oss-120b` | Requires >32 GB model on 32 GB RAM host | — | **Not Yet Measured** *(dedicated spillover test pending; NOT inferred from CPU-only CI)* |

### Latest Verified Run Summary (`2027-01-02`, `909163e` clean tree, `velocers 0.2.0`)

- **Tracked Scrubbed Bundle:** [`benchmarks/verified/2027-01-02_909163e_llamacpp_gpt-oss-20b/`](benchmarks/verified/2027-01-02_909163e_llamacpp_gpt-oss-20b/) *(clean `git status`, `0` PII/secret hits, `server.log` replaced with scrubbed `server_summary.txt`)*
- **Exact Server CLI:** `velocers serve --backend llamacpp --weights /media/<user>/D/VeloceRS.Models/gpt-oss-20b-MXFP4.gguf --nvme-gb 30 --ctx-size 32768 --max-seqs 1 --internal-port 18191 --port 18190 --no-auth --lang en` *(default `--moe-cache-mib 0`)*
- **Live Label Consistency:** `/health` and `/v1/models` both reported `gpt-oss-20b-MXFP4`.
- **Measured Workload A (`temperature=0.0`, `seed=42`, `max_tokens=1024`, `stream=true`):**
  - **Cold (full Rust code + unit tests, `940` tok, `finish_reason=stop`):** TTFT `3004.1 ms` (prompt eval `31.88 T/s`, `90` tok), pure decode **`18.26 T/s`** (`llama-server`; client `18.33 T/s`), end-to-end **`17.33 T/s`**, `content_len=2175`, `reasoning_len=817`, `fn is_prime=true`, `tests=true`.
  - **Warm (3×, `1024` tok, `finish_reason=length`):** TTFT **`354.0 ms`** (`350.6–358.8 ms`), decode **`18.58 T/s`** (`18.13–18.73 T/s` `llama-server`; client `18.64 T/s`), end-to-end **`18.54 T/s`**. *(Caveat: `llama-server` LCP prefix reuse triggered a `gpt-oss` Harmony reasoning loop in all 3 warm trials: `content_len=0`, `reasoning_len=3192`.)*
  - **Memory:** Peak GPU VRAM **`1.96 / 4.00 GiB`** (`2006 MiB`, `nvidia-smi`), process tree RSS **`10.91 GiB`**, system RAM used **`12.46–13.05 / 30.59 GiB`**.

### Earlier Archived Preliminary Run Summary (`2027-01-02`, `e8d2ca7` dirty tree, `velocers 0.1.0`)

- **Tracked Scrubbed Bundle:** [`benchmarks/preliminary/2027-01-02_e8d2ca7_llamacpp_gpt-oss-20b/`](benchmarks/preliminary/2027-01-02_e8d2ca7_llamacpp_gpt-oss-20b/) *(note: `server.log` is replaced with concise scrubbed `server_summary.txt`; `e8d2ca7` had 18 modified tracked files later committed in `cb59bf2`; published release is now `v0.2.0` / `6b21367`)*
- **Host:** Intel i7-11800H (8C/16T), `30.59 GiB` RAM, RTX 3050 Laptop GPU (`4096 MiB`, Driver `595.112.13`, CUDA `13.2`), `/media/<user>/D/VeloceRS.Models` (`fuseblk`, `O_DIRECT` optimal `256 KiB` = `4953.4 MB/s`, `mmap+fadvise` `1 MiB` = `4273.4 MB/s`).
- **Exact Server CLI:** `velocers serve --backend llamacpp --weights /media/<user>/D/VeloceRS.Models/gpt-oss-20b-MXFP4.gguf --nvme-gb 30 --ctx-size 32768 --max-seqs 1 --internal-port 18081 --port 18080 --no-auth` (auto-calibrated `--moe-cache-mib 1280 --moe-cache-cpu-share 0.50`).
- **Measured Workload A (`90` prompt / `256` output tokens, `temperature=0.0`, `stream=true` — reasoning tokens only):**
  - **Cold:** TTFT `7145.5 ms` (`llama-server` prompt eval `6636.25 ms`, `13.56 T/s`), **reasoning decode** **`8.52 T/s`** (`llama-server`; client post-TTFT `8.68 T/s`), end-to-end `6.99 T/s` (`36.63 s`).
  - **Warm (3 trials, median / min–max):** TTFT **`917.1 ms`** (`897.1–1009.4 ms`), **reasoning decode** **`9.09 T/s`** (`8.71–9.20 T/s` `llama-server`; client post-TTFT `9.24 T/s`, `8.87–9.35 T/s`), end-to-end **`8.94 T/s`** (`8.57–9.05 T/s`).
  - **Raw Code Decode:** `—` (not measured; all `256` output tokens were emitted in `reasoning_content`, `content_len=0`, `output_contains_is_prime=false`).
  - **Memory:** Peak GPU VRAM **`3.22 / 4.00 GiB`** (`nvidia-smi`), process tree RSS **`10.83 GiB`**, system RAM used **`11.04–12.69 / 30.59 GiB`**.
  - **Caveats (why not Verified):**
    1. Dirty tree (`e8d2ca7` with 18 modified files; see `env.txt`).
    2. All `256` tokens were `reasoning_content` (use higher `max_tokens` when running a verified code-output benchmark).
    3. Historical note: during that `e8d2ca7` run, `active_plan.json` leaked its stored model label (`unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M`) into `/health` and `/v1/models` while `llama-server` actually loaded `gpt-oss-20b-MXFP4.gguf` (confirmed in `server_summary.txt`). *(Fixed in `v0.2.0` / `6b21367` via `resolve_effective_model`.)*
    4. Auto-calibrated `--moe-cache-mib 1280` produced `~9.09 T/s` warm median vs. the earlier unarchived `~20.38 T/s` single-session run — **explained by the controlled A/B run below.**

### Controlled Diagnostic A/B: `--moe-cache-*` on `gpt-oss-20b-MXFP4.gguf` (`2027-01-02`, dirty tree on `cb59bf2`)

- **Status:** Diagnostic / Preliminary *(dirty working tree at run time: `cb59bf2` + changes subsequently released in `v0.2.0` / `6b21367`; NOT labeled Verified)*
- **Live Model-Label Fix Check:** `/health`, `/v1/models`, and startup logs all consistently reported `gpt-oss-20b-MXFP4` (no `active_plan.json` leak).
- **Controlled Setup:** `velocers 0.2.0` release binary, `llama-server b13793`, `--weights <model>/gpt-oss-20b-MXFP4.gguf --nvme-gb 30 --ctx-size 32768 --max-seqs 1 --no-auth`, same prompt (`is_prime(n: u64) -> bool`), `temperature=0.0`, `seed=42`, `max_tokens=256`, `stream=true`, `1 cold + 2 warm` per config. Default `--moe-cache-*` code was **not** changed yet.

| Config | Flags | Peak VRAM (`nvidia-smi`) | Warm TTFT | `llama-server` Decode (Cold / Warm 1 / Warm 2) | Client Decode (Cold / Warm 1 / Warm 2) | Output Note |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **A** | `--moe-cache-mib 0` | **2006 MiB** (`1.96 GiB`) | **345.1–346.6 ms** | **18.39 / 18.78 / 18.52 T/s** | 18.63 / 19.01 / 18.74 T/s | Cold: `content=89`, `reasoning=817`; Warm: `reasoning=844` |
| **B** | `--moe-cache-mib 1280 --moe-cache-cpu-share 0.0` | 3302 MiB (`3.22 GiB`) | 1308.9–1420.2 ms | 6.14 / 5.99 / 6.15 T/s | 6.21 / 6.08 / 6.23 T/s | `reasoning_content` only (`content=0`) |
| **C** | `--moe-cache-mib 1280 --moe-cache-cpu-share 0.50` | 3302 MiB (`3.22 GiB`) | 832.7–846.4 ms | 9.24 / 9.30 / 9.34 T/s | 9.35 / 9.43 / 9.47 T/s | `reasoning_content` only (`content=0`) |

- **Key Finding:** On this 4 GiB RTX 3050 + i7-11800H (`AVX-512`) machine, **`--moe-cache-mib 1280` slowed `gpt-oss-20b-MXFP4.gguf` down by ~2.0× (with `cpu_share 0.50`) and ~3.0× (with `cpu_share 0.0`)** compared to `--moe-cache-mib 0` (`18.5–18.8 T/s`, `1.96 GiB` VRAM, `~346 ms` warm TTFT). That accounts for the regression from the earlier pre-cache `~20.38 T/s` run to `~9.09 T/s`. Note that most tokens above were still `reasoning_content` (except Config A cold: `content=89`). Based on this measurement, **`--moe-cache-mib` now defaults to `0` (opt-in)** after `v0.2.0`.

### Reference Machine Used for Historical Runs

- **CPU:** Intel Core i7-11800H (8C/16T, `AVX-512F`, `AVX-512_VNNI`, `AVX2`)
- **RAM:** 32 GB DDR4 (`30.59 GiB` usable)
- **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (`4.0 GiB VRAM`, driver CUDA 13.2)
- **Storage #1:** SK hynix BC901 256 GB Gen4 NVMe (`/media/<user>/D`, NTFS `fuseblk`, `4.65 GB/s O_DIRECT`, `4.84 GB/s mmap`, 256 KiB optimal chunk)
- **Storage #2:** Crucial P2 500 GB NVMe (`/`, `ext4`, `2.22 GB/s O_DIRECT`, `1.08 GB/s mmap`, 4–16 MiB optimal chunk)

---

## 2. Reproducible Benchmark Procedure

### Step 1 — Capture Environment & Versions

Create a dedicated run directory (kept out of git):

```bash
RUN_DIR="benchmarks/runs/$(date +%Y-%m-%d)_$(git rev-parse --short HEAD)_<backend>_<model>"
mkdir -p "$RUN_DIR"

{
  echo "date_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "velocers_commit=$(git rev-parse HEAD)"
  git status --short
  uname -a
  lscpu | grep -E "Model name|CPU\(s\)|Thread|Core|Flags"
  free -b
  nvidia-smi 2>&1 || echo "no nvidia-smi"
  df -hT .
  rustc --version
  cargo --version
  llama-server --version 2>&1 | head -n 5 || echo "llama-server not installed"
  mistralrs --version 2>&1 | head -n 5 || echo "mistralrs not installed"
  jcode --version 2>&1 | head -n 3 || echo "jcode not installed"
} | tee "$RUN_DIR/env.txt"
```

Run the VeloceRS hardware and NVMe chunk-size benchmarks:

```bash
./target/release/velocers scan --path . --json > "$RUN_DIR/scan.json"
./target/release/velocers bench --path . --size-mb 512 --chunk-sizes 4K,64K,256K,1M,4M,16M | tee "$RUN_DIR/disk_bench.txt"
```

### Step 2 — Record Exact Server Launch Command

Start the target backend, redirecting combined stdout/stderr into `$RUN_DIR/server.log`:

```bash
# Managed llama-server (GPU Attention + 32K q8_0 KV-Cache, MoE experts on CPU/NVMe)
./target/release/velocers serve \
  --backend llamacpp \
  -m unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_M \
  --nvme-gb 50 \
  --ctx-size 32768 \
  --max-seqs 1 \
  --port 8080 2>&1 | tee "$RUN_DIR/server.log"

# Single-binary embedded Candle (CPU-only default, or compiled with --features cuda)
./target/release/velocers serve \
  --backend candle \
  --weights /path/to/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf \
  --nvme-gb 50 \
  --port 8080 2>&1 | tee "$RUN_DIR/server.log"

# Managed mistralrs baseline (UQFF)
./target/release/velocers serve \
  --backend mistralrs \
  --model mistralrs-community/gemma-4-12B-it-UQFF \
  --nvme-gb 50 \
  --max-seqs 1 \
  --port 8080 2>&1 | tee "$RUN_DIR/server.log"
```

### Step 3 — Run Standardized Workloads

Run **1 cold trial** (immediately after model start) and **3 warm trials** (same running process, no restart). Save every request payload to `$RUN_DIR/requests.jsonl` and every raw response / timing summary to `$RUN_DIR/responses.jsonl`.

#### Workload A — Deterministic Raw Code Decode
- Endpoint: `POST /v1/chat/completions` (`Authorization: Bearer $(cat ~/.config/velocers/api_key)`)
- Parameters: `temperature: 0.0`, `max_tokens: 256` (record exact `max_tokens` if shortened for slow CPU-only runs)
- Modes: record both `stream: true` (measure TTFT separately) and `stream: false`
- Fixed prompt:
  ```json
  {
    "model": "<active_served_model>",
    "temperature": 0.0,
    "max_tokens": 256,
    "stream": false,
    "messages": [
      {
        "role": "user",
        "content": "Write a concise, idiomatic Rust function `is_prime(n: u64) -> bool` with unit tests."
      }
    ]
  }
  ```

#### Workload B — Multi-Turn Coding Agent Tool-Calling (`jcode`)
- Fixed tool profile (record whether default or `--tool-profile minimal`) and prompt-schema byte size
- Command: `jcode --provider openai-compatible --model "<active_served_model>"`
- Fixed 2-turn task:
  1. **Turn 1 (Cold Prefill + Tool Call):** Ask the agent to read `Cargo.toml` and summarize the crate edition and main dependencies (verify structured `read(Cargo.toml)` tool call is emitted).
  2. **Turn 2 (Warm Prefix Cache + Final Answer):** Return the tool output and verify coherent final answer with zero OOM errors.

### Step 4 — Metric Definitions (Do Not Conflate)

| Metric | Definition & Source |
| :--- | :--- |
| **TTFT (ms)** | Wall-clock time from request send until the first non-empty SSE content/tool delta arrives (`stream: true`). |
| **Prefill (T/s)** | Prompt tokens divided by prompt evaluation duration (reported by `llama-server` / backend logs when available). |
| **Decode (T/s)** | Output tokens divided by generation time *after* prefill (pure decode). |
| **End-to-End (T/s)** | `output_tokens / total_wall_clock_seconds` (includes prefill; always label separately from pure decode). |
| **Peak GPU VRAM (GiB)** | Peak observed `memory.used` from `nvidia-smi` during the trial. |
| **Process RSS / System RAM** | `VmRSS` from `/proc/<pid>/status` and used RAM from `free -b`. |
| **NVMe Pool Telemetry** | Keep all three counters distinct (see [README.md](README.md#nvme-working-set-budget--telemetry-semantics)): `logical_bytes_accessed` (miss span bytes), `process_physical_read_bytes` (process-wide Linux `/proc/self/io` `read_bytes`, including readahead/concurrent I/O), and `tracked_working_set_bytes` (app-level LRU `mmap` working-set budget, **not** a hard physical RAM/disk cap). |

---

## 3. Raw Artifact Storage Convention

Do **not** commit multi-megabyte raw logs, model weights, or benchmark scratch files to git. Scratch/unscrubbed runs stay gitignored under `benchmarks/runs/`, while small scrubbed evidence bundles published in `README.md` are tracked under `benchmarks/preliminary/` (or `benchmarks/verified/` once clean-tree, full code-output runs exist).

```text
benchmarks/runs/<YYYY-MM-DD>_<short-sha>_<backend>_<model>/
├── env.txt           # Commit SHA, git status, CPU/RAM/GPU/FS specs, binary versions
├── scan.json         # Output of `velocers scan --json`
├── disk_bench.txt    # Output of `velocers bench`
├── server.log        # Full stdout/stderr of `velocers serve` + managed backend
├── requests.jsonl    # Exact JSON request payloads sent
├── responses.jsonl   # Raw JSON/SSE responses and per-trial timestamps
└── summary.md        # Filled-in report using the template below
```

When publishing a new **Verified** row in `README.md`, attach the zipped run bundle (or a trimmed non-sensitive copy with API keys scrubbed!) to the pull request, GitHub Release, or issue referenced by the commit SHA, and link that reference from the table.

---

## 4. Benchmark Report Template

Copy the block below into `summary.md` (and PR/issue notes when proposing a `README.md` update):

```markdown
### Benchmark Run Report

- **Date (UTC):** YYYY-MM-DDTHH:MM:SSZ
- **Status:** `[ ] Verified (raw bundle attached)` / `[ ] Preliminary`
- **VeloceRS Commit:** `<full-sha>` (`git status` clean: yes/no)
- **VeloceRS Build Command & Features:** `cargo build --release` (features: default / `cuda`)
- **Model Repo / File & Quantization:** `<org/repo:quant or filename>` (`<size GiB>`)
- **Backend & External Binary Versions:**
  - `llama.cpp` (`llama-server`): `<version / build tag, CPU-only or CUDA version, SIMD backend>`
  - `mistral.rs` (`mistralrs`): `<version / build tag, CPU-only or CUDA version>`
  - Agent client (`jcode` / `claude` / `opencode` / `hermes`): `<version + tool profile>`

#### Hardware & Storage
- **OS / Kernel:** `<distro, kernel>`
- **CPU / Cores / SIMD:** `<model, physical/logical, AVX2/AVX-512/NEON>`
- **RAM:** `<total GiB / usable GiB>`
- **GPU / VRAM / Driver:** `<model, GiB, driver / CUDA>`
- **NVMe / Filesystem / Mount:** `<model, ext4 / fuseblk, O_DIRECT MB/s, mmap MB/s, optimal chunk>`

#### Command Line & Workload
- **Server CLI:** `<exact command line>`
- **Context Length / Slots:** `--ctx-size <N> --max-seqs <M>`
- **Request Payload(s):** `<workload A/B, temperature, max_tokens, stream true/false, schema size>`
- **Trials:** `1 cold + 3 warm`

#### Results (Median / Range Across Warm Trials)
| Metric | Cold Trial | Warm Median (min–max) | Notes |
| :--- | :---: | :---: | :--- |
| TTFT (ms) | | | |
| Prefill (T/s) | | | |
| Pure Decode (T/s) | | | |
| End-to-End (T/s) | | | |
| Peak GPU VRAM (GiB) | | | |
| Process RSS / System RAM (GiB) | | | |
| `logical_bytes_accessed` | | | Pool miss span bytes |
| `process_physical_read_bytes` | | | Process-wide `/proc/self/io` |
| `tracked_working_set_bytes` | | | App LRU budget (not OS RSS) |

#### Raw Artifact Bundle & Checklist
- **Archive Location / Link:** `<PR/Release link or local path benchmarks/runs/...>`
- `[ ]` Secrets/API keys scrubbed from logs
- `[ ]` Clean `git status` recorded in `env.txt`
- `[ ]` `logical`, `process_physical`, and `tracked_working_set` kept separate
- `[ ]` Exact context length, tool profile, and `stream` mode recorded
```
