### Benchmark Run Report

- **Date (UTC):** 2027-01-02T07:11:17Z
- **Status:** `[x] Historical / Preliminary (dirty tree; NOT Verified)`
- **VeloceRS Version (at run time):** `velocers 0.1.0` *(current repo target is `0.2.0`)*
- **VeloceRS Commit:** `e8d2ca7e1f452cebe6832cca02e9ec46fca7257b` (`git status` clean: **no** — 18 modified tracked files, later committed in `cb59bf2`)
- **Model File & Quantization:** `gpt-oss-20b-MXFP4.gguf` (`11.28 GiB`, MXFP4)
- **Workload:** `BENCHMARKS.md` Workload A prompt (`temperature=0.0`, `max_tokens=256`, `stream=true`), **reasoning tokens only** (`content_len=0`, `reasoning_len=809..854`)
- **Trials:** `1 cold + 3 warm`
- **Backend & Auto-Calibrated Flags:** `llama-server 1.2.0-dev (b13793, e7cf04479)` with `-ngl 99 -fa on KV=q8_0 -ot \.ffn_.*_exps\.=CPU --moe-cache-mib 1280 --moe-cache-cpu-share 0.50`
- **Server CLI:** `velocers serve --backend llamacpp --weights /media/<user>/D/VeloceRS.Models/gpt-oss-20b-MXFP4.gguf --nvme-gb 30 --ctx-size 32768 --max-seqs 1 --internal-port 18081 --port 18080 --no-auth`

| Metric | Cold Trial | Warm Median (min–max) | Notes |
| :--- | :---: | :---: | :--- |
| TTFT (ms) | 7145.5 | 917.1 (897.1–1009.4) | Wall-clock to first SSE delta |
| Reasoning Decode — `llama-server` (T/s) | 8.52 | 9.09 (8.71–9.20) | `reasoning_content` only (`content_len=0`) |
| Reasoning Decode — client post-TTFT (T/s) | 8.68 | 9.24 (8.87–9.35) | `reasoning_content` only (`content_len=0`) |
| Raw Code Decode (T/s) | — | — | Not produced (`max_tokens=256` ended inside reasoning) |
| End-to-End (T/s) | 6.99 | 8.94 (8.57–9.05) | Includes prefill |
| Peak GPU VRAM (GiB) | 3.22 | 3.22 | `nvidia-smi` peak |
| Process Tree RSS (GiB) | 10.73 | 10.83 | `velocers` + `llama-server` |
| System RAM Used (GiB) | 12.48 | 11.39 (11.04–12.69) / 30.59 | `/proc/meminfo` |

#### Known Limitations (Why This Run Is NOT Labeled Verified)
1. **Dirty working tree:** Run executed on `e8d2ca7` with 18 modified files (see `env.txt`); those changes were later committed in `cb59bf2`.
2. **Reasoning tokens only:** All `256` generated tokens landed in `reasoning_content` (`output_contains_is_prime=false`). Do not cite this as Raw Code Decode speed.
3. **`/health` model-label mismatch:** `active_plan.json` leaked `unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M` into `/health`, `/v1/models`, and client request labels, while `llama-server` actually loaded `gpt-oss-20b-MXFP4.gguf` (confirmed in `server_summary.txt`).
4. **Speed delta vs. earlier unarchived run:** `--moe-cache-mib 1280 --moe-cache-cpu-share 0.50` yielded `~9.09 T/s` warm median here vs. an earlier unarchived `~20.38 T/s` single-session run.

#### Scrub Checklist
- `[x]` Secrets / API keys scrubbed (loopback `--no-auth`, zero `vrs_` tokens)
- `[x]` Hostname and personal paths scrubbed (`<host>`, `/media/<user>/...`, `/home/<user>/...`)
- `[x]` Raw `server.log` replaced with concise scrubbed `server_summary.txt`
- `[x]` Dirty `git status` preserved explicitly in `env.txt`
