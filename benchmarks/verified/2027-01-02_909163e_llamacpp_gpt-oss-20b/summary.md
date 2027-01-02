### Benchmark Run Report

- **Date (UTC):** 2027-01-02T12:08:55Z
- **Status:** `[x] Verified (clean tree 909163e, scrubbed tracked bundle)`
- **VeloceRS Version:** `velocers 0.2.0`
- **VeloceRS Commit:** `909163e38db4c65a3ad19aa4fb4f0640ad9f526a` (`git status` clean: **yes**)
- **Model File & Quantization:** `gpt-oss-20b-MXFP4.gguf` (`11.28 GiB`, MXFP4)
- **Workload:** `BENCHMARKS.md` Workload A (`temperature=0.0`, `seed=42`, `max_tokens=1024`, `stream=true`)
- **Trials:** `1 cold + 3 warm`
  - **Cold trial:** full Rust code + unit tests (`940` tok, `finish_reason=stop`, `content_len=2175`, `reasoning_len=817`, `fn is_prime`: **true**, unit tests: **true**).
  - **Warm trials (3×):** `llama-server` LCP prefix reuse (`5` prompt tok) triggered a `gpt-oss` Harmony reasoning loop (`1024` tok, `finish_reason=length`, `content_len=0`, `reasoning_len=3192` identical across all 3 warm trials).
- **Server CLI:** `velocers serve --backend llamacpp --weights /media/<user>/D/VeloceRS.Models/gpt-oss-20b-MXFP4.gguf --nvme-gb 30 --ctx-size 32768 --max-seqs 1 --internal-port 18191 --port 18190 --no-auth --lang en` *(default `--moe-cache-mib 0`)*

| Metric | Cold Trial (Full Code) | Warm Median (min–max, LCP Reasoning) | Notes |
| :--- | :---: | :---: | :--- |
| TTFT (ms) | 3004.1 | 354.0 (350.6–358.8) | Wall-clock to first SSE delta |
| Prompt Eval — `llama-server` (T/s) | 31.88 (`90` tok) | 27.31 (27.03–27.47, `5` tok) | Warm trials reused LCP slot prefix |
| Pure Decode — `llama-server` (T/s) | **18.26** | **18.58** (18.13–18.73) | Cold: reasoning + full Rust code; Warm: reasoning only |
| Pure Decode — client post-TTFT (T/s) | 18.33 | 18.64 (18.18–18.78) | Post-TTFT SSE token rate |
| End-to-End (T/s) | 17.33 | 18.54 (18.09–18.68) | Includes prefill |
| Peak GPU VRAM (GiB) | **1.96** (`2006 MiB`) | **1.96** (`2006 MiB`) | `nvidia-smi` peak |
| Process Tree RSS (GiB) | 10.91 | 10.91 | `velocers` + `llama-server` peak |
| System RAM Used (GiB) | 12.46–13.05 / 30.59 | 12.46–13.05 / 30.59 | `/proc/meminfo` range |

#### Verification Checklist
- `[x]` Clean `git status` recorded in `env.txt` (`909163e`)
- `[x]` `/health` and `/v1/models` match actual loaded `--weights` (`gpt-oss-20b-MXFP4`)
- `[x]` Cold trial emitted complete Rust code + unit tests (`content_len=2175`, `fn is_prime=true`, `tests=true`, `finish_reason=stop`)
- `[x]` Warm-trial LCP reasoning loop transparently disclosed (not mislabeled as Raw Code Decode)
- `[x]` Secrets, hostname, and personal paths scrubbed (0 hits)
- `[x]` Raw `server.log` replaced with concise scrubbed `server_summary.txt`
