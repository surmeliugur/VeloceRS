# Teknik Mimari Dokümanı

## 1. Sistem Vizyonu ve Temel Problem

Mevcut yerel LLM çalıştırıcıları (Ollama, LM Studio) ve ince ayar araçları (Unsloth), kullanıcıdan donanım sınırlarını manuel olarak hesaplamasını bekler ve VRAM sınırını aşan modelleri (özellikle 25–35+ KB sistem/araç şemalı kodlama ajanı isteklerinde) çalıştırmakta OOM hatasına düşer.

VeloceRS; saf Rust kullanarak donanım kaynaklarını (VRAM, RAM, CPU SIMD ve `O_DIRECT` NVMe SSD bant genişliğini) otomatik tarayan, NVMe depolama alanını `/proc/self/io` fiziksel I/O doğrulamalı sıfır kopyalı (`mmap`) Sanal RAM katmanı olarak kullanan, yerleşik Dark Tech Control Center WebUI sunan ve yerel kodlama ajanlarına (Claude Code, Hermes, OpenCode, JCode) güvenlik korumalı çift protokollü yerel ağ geçidiyle bağlanabilen otonom bir çıkarım orkestratörüdür.

## 2. Dört Katmanlı Bellek ve Yürütme Hiyerarşisi

Sistem, tüketici donanımı darboğazlarını (ör. 4 GB VRAM + 32 GB RAM + Gen4 NVMe) aşmak için ağırlıkları ve çalışma zamanı belleğini erişim sıklığına göre 4 katmana ayırır:

```text
+-------------------------------------------------------------------+
|  Katman 0: Bulut Depolama (HuggingFace Hub / Buckets) [Planlanan] |
|  - HTTP Range istekleri ile seçici tensör dilimi indirme          |
+---------------------------------+---------------------------------+
                                  | Asenkron Ön-Getirme (Tokio)
                                  v
+---------------------------------+---------------------------------+
|  Katman 1: NVMe Sanal RAM (Zero-Copy mmap + LRU + /proc/self/io)  |
|  - Soğuk MoE uzman dilimleri ve taşan çözücü blokları             |
|  - Gerçek .gguf / .safetensors / .uqff başlık indeksleme & O_DIR  |
+---------------------------------+---------------------------------+
                                  | Talep Üzerine Sayfa Eşleme (madvise)
                                  v
+---------------------------------+---------------------------------+
|  Katman 2: Sistem Belleği (CPU RAM - AVX2 / AVX-512_VNNI + Rayon) |
|  - Aktif MoE uzmanları (tensor-offload / paralel GEMV), sıcak     |
|    orta katmanlar ve taşan KV-Cache                               |
|  - Planlanan: Düşük VRAM QLoRA gradyan ve optimizer durumları     |
+---------------------------------+---------------------------------+
                                  | PCIe Transfer
                                  v
+---------------------------------+---------------------------------+
|  Katman 3: Hızlandırıcı Bellek (GPU VRAM - CUDA)                  |
|  - Motor/CUDA çalışma alanı ve aktivasyon/geçici tensör tamponu   |
|  - Embedding, LM Head, Attention (GQA), FlashAttention ve Router  |
|  - Aktif Nicelemeli KV-Cache (q8_0, tek slotta 32K bağlama kadar) |
+-------------------------------------------------------------------+
```

## 3. Çekirdek Modüller (Rust + Control Center Mimarisi)

Paket, hem CLI/HTTP ağ geçidinin hem de olgunluk sonrası eklenecek Tauri 2 masaüstü kabuğunun aynı çekirdeği paylaşabilmesi için kütüphane (`src/lib.rs`) ve ikili (`src/main.rs`) olarak ayrılmıştır.

- **`src/profiler/` (Donanım, Fiziksel I/O ve Önbellek Tarayıcı — Uygulandı):**
  - `sysinfo` ile CPU çekirdek/mimari (AVX2/AVX-512/NEON) ve boş sistem RAM tespiti.
  - `nvml-wrapper` ile GPU VRAM analizi (NVIDIA GPU yoksa otomatik CPU+RAM düşüşü).
  - **Gerçek Disk Bant Genişliği Ölçümü (`disk_bench.rs`):** `O_DIRECT` (`4096` bayt hizalı tampon) ile işletim sistemi sayfa önbelleğini atlayarak ardışık ve rastgele okuma hızını (`MB/s`) doğrular.
  - **Çekirdek Fiziksel I/O (`proc_io.rs`) & Kalıcı `ProfileCache` (`cache.rs`):** Süreç düzeyindeki Linux `/proc/self/io` (`read_bytes`; readahead ve eşzamanlı I/O dahil) sayacıyla mantıksal erişimleri ve tahmini sayfa önbelleği oranını süreç geneli fiziksel okumadan ayırır (`fuseblk`/FUSE uyarılarıyla birlikte); bağlama noktası bazlı en hızlı blok boyutunu `~/.cache/velocers/hardware_profile.json` dosyasında saklar.
- **`src/planner/` (Çalışma Zamanı Farkındalıklı Model ve Katman Eşleştirici — Uygulandı):**
  - Modalite, NVMe kotası ve doğrulanmış `tool_calling` desteğine göre aday modelleri (`Qwen3-Coder-30B-A3B`, `Qwen3-30B-A3B`, `gpt-oss-20B`, `Gemma-4-26B-A4B`, `Gemma-4-12B-it-UQFF` vb.) filtreler.
  - Statik ağırlıklara ek olarak **CUDA/motor çalışma alanını, aktivasyon + geçici tensör tamponlarını ve çoklu dizi + %10 PagedAttention parçalanma paylı KV-Cache'i** (`RuntimeMemoryModel`) açıkça hesaplar; aktif planı `~/.config/velocers/active_plan.json` dosyasına kaydeder.
- **`src/wizard/` (Etkileşimli Terminal Sihirbazı — Uygulandı):**
  - `dialoguer` tabanlı sihirbazla modalite, NVMe Sanal RAM kotası ve hedef kodlama ajanını toplar.
- **`src/bridge/` (Güvenlik Korumalı Çift Protokollü Ajan Ağ Geçidi & Control Center API — Uygulandı):**
  - Birleşik `CanonicalRequest` / `CanonicalResponse` / `StreamEvent` (`TextDelta`, `ReasoningDelta`, `ToolCallDelta`) çekirdeği üzerinde `axum` HTTP sunucusu:
    - **OpenAI Uyumlu (`openai.rs` — `/v1/models`, `/v1/chat/completions`):** Canlı token-by-token SSE akışı, `reasoning_content` aktarımı ve `tool_calls` (Hermes, OpenCode, JCode, Cline).
    - **Anthropic Uyumlu (`anthropic.rs` — `/v1/messages`):** Claude Code CLI / Desktop için anlık şema, `tool_use`/`tool_result` ve `thinking_delta` SSE dönüştürücü.
    - **Control Center Telemetri ve Statik Sunum (`dashboard.rs`):** Derlenmiş React arayüzünü (`GET /`, `/assets/{*path}`) ve canlı REST uç noktalarını (`/api/telemetry`, `/api/memory/architecture`, `/api/models`, `/api/models/select`, `/api/agents/config`, `/api/bench`, `/api/bench/latest`) sunar.
    - **4 Katmanlı Yerel Güvenlik Koruması (`security.rs`):** Sıkı `Origin` + `Sec-Fetch-Site` + yalnızca loopback/Tauri CORS kilidi (`403`), `Host` DNS Rebinding koruması (`403`) + güvenlik başlıkları, WebUI için şifresiz `HttpOnly; SameSite=Strict` oturum çerezi + ajanlar için kalıcı `0600` yerel API anahtarı (`~/.config/velocers/api_key`, `--api-key`, `VELOCERS_API_KEY`, `--no-auth`) ve `/api/bench` yol geçişi doğrulaması (`400`).
    - **Ajan Yapılandırma Üreteci (`config_gen.rs`):** Aktif yerel API anahtarını otomatik yerleştiren Claude Code, Hermes, OpenCode ve JCode (`~/.config/jcode/openai-compatible.env`) şablonları.
- **`src/engine/` (Sıfır-Kopyalı NVMe Havuzu ve Üçlü Çıkarım Motoru):**
  - **NVMe Sanal RAM Havuzu (`nvme_pool.rs` — Uygulandı):** `.gguf` (`Q4_K`/`Q8_0`/`Q6_K`/`Q5_K`/`Q4_0`/`F16`/`F32`), `.safetensors` ve `.uqff` başlıklarını gerçek katman ve MoE uzmanlarına ayrıştırır; kesin fiziksel RAM/disk kotası olmayan uygulama-düzeyi LRU `mmap` çalışma-seti bütçesi ve tavsiye niteliğinde `madvise` ipuçlarıyla çalışır. Paketli 3B GGUF MoE tensörlerinden yalnızca aktif uzmanı sıfır kopyayla dilimleyen `read_packed_expert_qmatmul`, mantıksal erişim, takip edilen çalışma-seti ve süreç geneli `/proc/self/io` `read_bytes` sayaçlarını birbirinden ayırarak (`PoolTelemetrySemantics`) raporlar.
  - **Gömülü Tek-Binary Candle Çekirdeği (`candle_engine.rs` — Uygulandı):** `ShardedNvmePool`'u doğrudan `candle-core`/`candle-nn` çıkarımına bağlar; tek-dosya GGUF ve safetensors yükleme, `HybridDevicePlan` (Attention + KV-Cache GPU'da, Seyrek MoE Uzmanları CPU/NVMe'de) ve `Rayon` çok-çekirdekli paralel MoE (`QTensor::gemv_fused_shared_lhs`) yürütmesi sağlar (`--backend candle`).
  - **Tensor-Offload MoE `llama.cpp` Motoru (`llamacpp.rs` — Uygulandı & Canlı Doğrulandı):** `~/.local/bin/llama-server` otomatik keşfiyle Attention, Router ve 32K `q8_0` KV-Cache + FlashAttention'ı 4 GB GPU'da tutup (`-ngl 99 -fa on -ctk q8_0 -ctv q8_0`) tüm MoE uzmanlarını çok çekirdekli AVX-512 RAM + NVMe `mmap` üzerine boşaltır (`-ot "\.ffn_.*_exps\.=CPU" -t <fiziksel_çekirdek> --jinja`), canlı `reasoning_content` SSE ve kendini iyileştiren OOM kurtarma sunar. 4 GB VRAM üzerinde 20B–30.5B MoE modellerde **~16.4–20.4 T/s** canlı doğrulandı (`--backend llamacpp`).
  - **Yönetilen `mistralrs` Köprüsü (`backend.rs` — Uygulandı):** Önceden nicelemeli `.uqff` depoları için düşük VRAM koruması (`-n 0:3`, `--prefix-cache-n 2`, isteğe bağlı `--max-model-len`, yalnızca tam-GPU modunda `--gpu-memory-utilization 0.80`) ve yarış-güvenli OOM kurtarma (`0:3 -> 0:1 -> --cpu`) sunar (`--backend mistralrs`).
  - **Değişken Blok Kıyaslayıcı (`bench.rs` — Uygulandı):** `4K`–`16M` blok boyutlarında `O_DIRECT` ile `mmap+fadvise` kiplerini `/proc/self/io` doğrulamasıyla kıyaslar.
  - **Planlanan:** Gömülü Candle motoru içinde `MXFP4` ve yerleşik nicelemeli `.uqff` matmul çekirdekleri, Katman 0 HTTP-Range seçici indirici ve Offloaded QLoRA eğitim döngüsü (`src/engine/qlora.rs`).
- **`ui/` (VeloceRS Control Center — Uygulandı):**
  - `ui/scripts/build.mjs` ile NTFS (`noexec`) uyumlu derlenen hafif React + TypeScript + Tailwind v4 Dark Tech kontrol merkezi (~97 kB gzip): canlı GPU/RAM/NVMe göstergeleri, etkileşimli 3 katmanlı **Memory Architecture** (`L0..LN`), Model Manager, SSE Inference Console + ajan sekmeleri, Performance Monitor ve Benchmark Lab.
  - **Son Aşama (Planlanan):** Çekirdek ve WebUI olgunluğa ulaştığında ince `src-tauri/` masaüstü sarmalayıcısı.

## 4. Uçtan Uca İş Akışı

1. **Sistem Röntgeni ve Blok Optimizasyonu (`velocers scan` / `velocers bench`):** Donanım SIMD + `O_DIRECT` hızı ve en verimli `mmap` blok boyutu ölçülüp `ProfileCache`'e kaydedilir.
2. **Etkileşimli Karar Sihirbazı (`velocers init`):** Modalite, NVMe Sanal RAM kotası ve ajan hedefi toplanır; çalışma zamanı payı dahil 4 katmanlı dağıtım planı hesaplanıp `active_plan.json` olarak kaydedilir.
3. **Güvenlik Korumalı Yayın (`velocers serve` / `velocers run`):** Kayıtlı plan otomatik yüklenir; seçilen motor (`--backend llamacpp | candle | mistralrs | auto`) başlatılır, `http://127.0.0.1:8080` üzerinde `HttpOnly; SameSite=Strict` çerez korumalı Control Center açılır, `/v1/*` ve `/api/*` 4 katmanlı güvenlik + `~/.config/velocers/api_key` ile korunur ve canlı ajan bağlantı komutları yazdırılır.
