# Teknik Mimari Dokümanı

## 1. Sistem Vizyonu ve Temel Problem

Mevcut yerel LLM çalıştırıcıları (Ollama, LM Studio) ve ince ayar araçları (Unsloth), kullanıcıdan donanım sınırlarını manuel olarak hesaplamasını bekler ve VRAM sınırını aşan modelleri (özellikle 25–35+ KB sistem/araç şemalı kodlama ajanı isteklerinde) çalıştırmakta OOM hatasına düşer.

VeloceRS; saf Rust kullanarak donanım kaynaklarını (VRAM, RAM, CPU SIMD ve `O_DIRECT` NVMe SSD bant genişliğini) otomatik tarayan, NVMe depolama alanını `/proc/self/io` fiziksel I/O doğrulamalı sıfır kopyalı (`mmap`) Sanal RAM katmanı olarak kullanan, yerleşik Dark Tech Control Center WebUI sunan ve yerel kodlama ajanlarına (Claude Code, Hermes, OpenCode, JCode) güvenlik korumalı çift protokollü yerel ağ geçidiyle bağlanabilen otonom bir çıkarım orkestratörüdür.

## 2. Dört Katmanlı Bellek ve Yürütme Hiyerarşisi

Sistem, tüketici donanımı darboğazlarını (ör. 4 GB VRAM + 32 GB RAM + Gen4 NVMe) aşmak için ağırlıkları ve çalışma zamanı belleğini erişim sıklığına göre 4 katmana ayırır:

```text
+-------------------------------------------------------------------+
|  Katman 0: Bulut Depolama (HuggingFace Hub)                       |
|  [Temelleri Uygulandı / Canlı Akış Planlanan]                     |
|  - Saf Rust HTTPS istemcisi, uzak GGUF v2/v3 başlık ayrıştırıcı   |
|    ve katı HTTP Range tensör dilimi ilkeli (fetch_tensor_slice)   |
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

- **`src/hub/` (HuggingFace Hub Temelleri ve Uzak GGUF İnceleyici — Uygulandı):**
  - **`client.rs`:** Katı HTTP `200`/`206` `Content-Range` ve `416` doğrulamalı saf Rust `rustls` + `ring` HTTPS istemcisi, saf Rust SHA-256/ETag bütünlük doğrulaması, `O_NOFOLLOW` `.part` devam ettirilebilir indirme, SHA-256 olmadan mevcut dosyanın üzerine yazmama/kabul etmeme koruması (`409 Conflict`) ve `fetch_tensor_slice` HTTP-Range ilkeli.
  - **`gguf_header.rs`:** Uzak GGUF v2/v3 başlık ve tensör-indeks ayrıştırıcısı (`MXFP4` dahil) ile `--nvme-gb 0` destekli `analyze_fit_for_hardware`; ölçülmemiş VRAM ile ölçülmüş `0` boş VRAM durumunu ayırır ve indirme öncesi hedef disk boş alanını kontrol eder.
- **`src/profiler/` (Donanım, Fiziksel I/O ve Önbellek Tarayıcı — Uygulandı):**
  - `sysinfo` ile CPU çekirdek/mimari (AVX2/AVX-512/NEON) ve boş sistem RAM tespiti.
  - `nvml-wrapper` ile GPU VRAM analizi (NVIDIA GPU yoksa otomatik CPU+RAM düşüşü).
  - **Birleşik Tek-GPU Seçim Kuralı (`select_usable_gpu_from_slice`):** Statik planlayıcı (`src/planner/`), uzak GGUF analizörü (`src/hub/gguf_header.rs`) ve `--nvme-gb 0` fiziksel sığma kontrolünün (`src/engine/nvme_pool.rs`) paylaştığı tek kaynak — sürücüsü olmayan GPU'ları yok sayar, çoklu GPU VRAM'ini asla birleştirmez ve ölçülmemiş VRAM ile ölçülmüş `0` boş baytı ayırır.
  - **Gerçek Disk Bant Genişliği Ölçümü (`disk_bench.rs`):** `O_DIRECT` (`4096` bayt hizalı tampon) ile işletim sistemi sayfa önbelleğini atlayarak ardışık ve rastgele okuma hızını (`MB/s`) doğrular.
  - **Çekirdek Fiziksel I/O (`proc_io.rs`) & Kalıcı `ProfileCache` (`cache.rs`):** Süreç düzeyindeki Linux `/proc/self/io` (`read_bytes`; readahead ve eşzamanlı I/O dahil) sayacıyla mantıksal erişimleri ve tahmini sayfa önbelleği oranını süreç geneli fiziksel okumadan ayırır (`fuseblk`/FUSE uyarılarıyla birlikte); bağlama noktası bazlı en hızlı blok boyutunu `~/.cache/velocers/hardware_profile.json` dosyasında saklar.
- **`src/planner/` (Çalışma Zamanı Farkındalıklı Model ve Katman Eşleştirici — Uygulandı):**
  - Modalite, NVMe kotası ve doğrulanmış `tool_calling` desteğine göre aday modelleri (`Qwen3-Coder-30B-A3B`, `Qwen3-30B-A3B`, `gpt-oss-20B`, `Gemma-4-26B-A4B`, `Gemma-4-12B-it-UQFF` vb.) filtreler.
  - Statik ağırlıklara ek olarak **CUDA/motor çalışma alanını, aktivasyon + geçici tensör tamponlarını ve çoklu dizi + %10 PagedAttention parçalanma paylı KV-Cache'i** (`RuntimeMemoryModel`) açıkça hesaplar; aktif planı `~/.config/velocers/active_plan.json` dosyasına kaydeder.
- **`src/wizard/` ve `src/i18n.rs` (İki Dilli EN/TR Etkileşimli Sihirbaz ve CLI — Uygulandı):**
  - `dialoguer` tabanlı sihirbazla modalite, NVMe Sanal RAM kotası (model güvenlik payıyla fiziksel RAM/VRAM'e sığıyorsa `0` NVMe katmanını devre dışı bırakır) ve hedef kodlama ajanını toplar; `src/i18n.rs` ile tam EN/TR yerelleştirme sunar.
- **`src/bridge/` (Güvenlik Korumalı Çift Protokollü Ağ Geçidi, Hot-Swap Çalışma Zamanı & Control Center API — Uygulandı):**
  - Birleşik `CanonicalRequest` / `CanonicalResponse` / `StreamEvent` (`TextDelta`, `ReasoningDelta`, `ToolCallDelta`) çekirdeği üzerinde `axum` HTTP sunucusu:
    - **OpenAI Uyumlu (`openai.rs` — `/v1/models`, `/v1/chat/completions`):** Canlı token-by-token SSE akışı, `reasoning_content` aktarımı ve `tool_calls` (Hermes, OpenCode, JCode, Cline).
    - **Anthropic Uyumlu (`anthropic.rs` — `/v1/messages`):** Claude Code CLI / Desktop için anlık şema, `tool_use`/`tool_result` ve `thinking_delta` SSE dönüştürücü.
    - **Yönetilen Çalışma Zamanı ve Geri Alma (`runtime.rs`):** `ActiveBackendSlot`, `BackendRestartSpec` (başlangıç `serve` yapılandırmasını korur; harici `--llama-url`/`--mistralrs-url` için açık `NonRestartable` işaretlemesi), `TransitioningBackend` (`409 swap_in_progress`), `UnavailableBackend`, başarısız hot-swap sonrası otomatik geri alma ve `TrafficStore` (100 girdilik halka tampon).
    - **Hub ve Control Center API'leri (`hub_api.rs`, `dashboard.rs`):** Derlenmiş React arayüzünü (`GET /`, `/assets/{*path}`), temel telemetri uç noktalarını (`/api/telemetry`, `/api/memory/architecture`, `/api/models`, `/api/models/select`, `/api/agents/config`, `/api/bench`, `/api/bench/latest`), canlı Hub ve yerel model uç noktalarını (`/api/hub/{search,files,inspect,pull,downloads}`, `/api/models/{local,load,load/status}`), canlı kıyaslama (`/api/bench/{inference,model-load}`) ve `/api/traffic` uçlarını sunar. `resolve_effective_model`, açık `--weights`/`--model` seçiminin `/health`, `/v1/models` ve telemetride `active_plan.json` etiketini ezmemesini sağlar.
    - **Sertleştirilmiş Yerel Güvenlik Koruması (`security.rs`):** Hata durumunda kapalı kalan (`fail-closed`) `ConnectInfo<SocketAddr>`, sıkı `Origin` + `Sec-Fetch-Site` + yalnızca loopback/Tauri CORS kilidi (`403`), `Host` DNS Rebinding koruması (`403`) + güvenlik başlıkları, `HttpOnly; SameSite=Strict` WebUI oturum çerezi + `getrandom` CSPRNG kalıcı `0600` yerel API anahtarı (`~/.config/velocers/api_key`, `--api-key`, `VELOCERS_API_KEY`, `--no-auth`), hem inspect hem pull için Hub manifest doğrulaması (bilinmeyen dosyada `404`), tek-GGUF zorunluluğu, boyut/disk/eşzamanlılık sınırları (`413`/`409`/`429`/`507`), `/api/bench` yol geçişi denetimi (`400`) ve `BridgeCapabilities` ile çok-modlu HTTP `400` reddi.
    - **Ajan Başlatıcı ve Yapılandırma Üreteci (`agent_launcher.rs`, `config_gen.rs`):** `velocers code` otomatik algılama, özel `0700`/`0600` `O_NOFOLLOW` `serve.log`, `VELOCERS_API_KEY` ortam değişkeni aktarımı (child argv içine `--api-key` yazılmaz), TTY olmayan çıktıda API anahtarı maskeleme ve Claude Code, Hermes, OpenCode ile JCode (`~/.config/jcode/openai-compatible.env`) için atomik `0600` symlink-güvenli yazıcılar.
- **`src/engine/` (Sıfır-Kopyalı NVMe Havuzu ve Üçlü Çıkarım Motoru):**
  - **NVMe Sanal RAM Havuzu (`nvme_pool.rs` — `NvmeVirtualRamPool`, `ShardedNvmePool`, `NvmeVarBackend`, `AgingLfuTracker` — Uygulandı):** `.gguf` (`Q4_K`/`Q8_0`/`Q6_K`/`Q5_K`/`Q4_0`/`F16`/`F32` ve `MXFP4` ham slab düşüşü), `.safetensors` ve `.uqff` başlıklarını gerçek katman ve MoE uzmanlarına ayrıştırır; sıfır-kopya `memmap2` + tavsiye niteliğinde `madvise` + `AgingLfuTracker` (`BTreeMap` `O(log N)` çıkarma ve sınırlı yaşlandırılmış `census`) kullanır. Paketli 3B GGUF MoE tensörlerinden yalnızca aktif uzmanı sıfır kopyayla dilimleyen `read_packed_expert_qmatmul`, `model.safetensors.index.json` üzerinde canonicalize + symlink kaçışı engelli `discover_weight_shards`, KV-Cache/çalışma zamanı paylı birleşik `--nvme-gb 0` kontrolü (`detect_safe_physical_budget` + `required_runtime_memory_bytes_for_model`) ve mantıksal/çalışma-seti/süreç geneli `/proc/self/io` `read_bytes` ayrımını (`PoolTelemetrySemantics`) sağlar.
  - **Gömülü Tek-Binary Candle Çekirdeği (`candle_engine.rs` — `CandleEmbeddedBackend` — Uygulandı):** `ShardedNvmePool`'u doğrudan `candle-core`/`candle-nn` çıkarımına bağlar; tek-dosya GGUF ve safetensors yükleme, `HybridDevicePlan` (Attention + KV-Cache GPU'da, Seyrek MoE Uzmanları CPU/NVMe'de), `Rayon` çok-çekirdekli paralel MoE (`QTensor::gemv_fused_shared_lhs`), `CandleModelConfig::validate()` taşma/sınır denetimleri, `PromptTooLongError` (`400 context_length_exceeded`), `CandleScheduler` (`max_concurrent=1`, `max_queued=4`, `503 Retry-After: 1`) ve akış/tekli eşdeğer `ToolCallStreamParser` sunar (`--backend candle`).
  - **Tensor-Offload MoE `llama.cpp` Motoru (`llamacpp.rs` — `LlamaCppManagedBackend` — Uygulandı & Canlı Doğrulandı):** `~/.local/bin/llama-server` otomatik keşfiyle Attention, Router ve 32K `q8_0` KV-Cache + FlashAttention'ı 4 GB GPU'da tutup (`-ngl 99 -fa on -ctk q8_0 -ctv q8_0`) tüm MoE uzmanlarını çok çekirdekli AVX-512 RAM + NVMe `mmap` üzerine boşaltır (`-ot "\.ffn_.*_exps\.=CPU" -t <fiziksel_çekirdek> --jinja`), varsayılanı `0` olan isteğe bağlı `--moe-cache-mib` + yetenek yoklamalı OOM kademeli düşüşü, canlı `reasoning_content` SSE ve NVMe havuz telemetrisi sunar. **Doğrulandı (`909163e`, temiz ağaç, varsayılan `--moe-cache-mib 0`, `RTX 3050 4 GiB`, `llama-server b13793`):** `gpt-oss-20b-MXFP4` ile soğuk tam Rust kodu + birim testlerde **`18.26 T/s`** (`1.96 GiB` VRAM) ve sıcak ortancada **`18.58 T/s`** (LCP önek tekrarlı muhakeme, `354 ms` TTFT); önceki `16.4–20.4 T/s` koşular tarihsel/arşivsizdir (`--backend llamacpp`).
  - **Yönetilen `mistralrs` Köprüsü (`backend.rs` — `MistralRsManagedBackend` — Uygulandı):** Önceden nicelemeli `.uqff` depoları için düşük VRAM koruması (`-n 0:3`, `--prefix-cache-n 2`, isteğe bağlı `--max-model-len`, yalnızca tam-GPU modunda `--gpu-memory-utilization 0.80`), hibrit boşaltma için `--dtype f32` + `MISTRALRS_CPU_KV_F32=1` koruması ve yarış-güvenli OOM kurtarma (`0:3 -> 0:1 -> --cpu`) sunar (`--backend mistralrs`).
  - **Değişken Blok Kıyaslayıcı (`bench.rs` — Uygulandı):** `4K`–`16M` blok boyutlarında `O_DIRECT` ile `mmap+fadvise` kiplerini `/proc/self/io` doğrulamasıyla kıyaslar.
  - **Planlanan:** Gömülü Candle motoru içinde `MXFP4` ve yerleşik nicelemeli `.uqff` matmul çekirdekleri, çıkarım sırasında canlı Katman 0 HTTP-Range tensör akışı ve Offloaded QLoRA eğitim döngüsü (`src/engine/qlora.rs`).
- **`ui/` (VeloceRS Control Center Aşama 2B — Uygulandı):**
  - `ui/scripts/build.mjs` ile NTFS (`noexec`) uyumlu derlenen ve uyarısız ESM + `tsc` koşucusu (`ui/scripts/test.mjs`) ile doğrulanan hafif React + TypeScript + Tailwind v4 Dark Tech kontrol merkezi (~105 kB gzip): canlı EN/TR dil geçişi, GPU/RAM/NVMe göstergeleri, etkileşimli 3 katmanlı **Memory Architecture** (`L0..LN`), HF Hub arama/inceleme/indirme, yerel model tarayıcı, isteğe bağlı kalıcılık (`save_plan=false`/`sync_agent=false`) ve sunucu durumu geri yüklemeli canlı hot-swap `LoadModelModal`, Model Load & Inference kıyaslama sekmeleri, SSE Inference Console + ajan sekmeleri ve Agent Traffic & `tool_call` inceleyici.
  - **Son Aşama (Planlanan):** Çekirdek ve WebUI olgunluğa ulaştığında ince `src-tauri/` masaüstü sarmalayıcısı.

## 4. Uçtan Uca İş Akışı

1. **Sistem Röntgeni ve Blok Optimizasyonu (`velocers scan` / `velocers bench`):** Donanım SIMD + `O_DIRECT` hızı ve en verimli `mmap` blok boyutu ölçülüp `ProfileCache`'e kaydedilir.
2. **Etkileşimli Karar Sihirbazı (`velocers init`):** İki dilli EN/TR sihirbazla modalite, NVMe Sanal RAM kotası (yalnızca fiziksel RAM/VRAM için `0`) ve ajan hedefi toplanır; çalışma zamanı payı dahil 4 katmanlı dağıtım planı hesaplanıp `active_plan.json` olarak kaydedilir.
3. **Güvenlik Korumalı Yayın (`velocers serve` / `velocers run` / `velocers code`):** Kayıtlı plan otomatik yüklenir (açık `--weights`/`--model` etikette önceliklidir); seçilen motor (`--backend llamacpp | candle | mistralrs | auto`) geri alınabilir `BackendRestartSpec` ile başlatılır, `http://127.0.0.1:8080` üzerinde `HttpOnly; SameSite=Strict` çerez korumalı Control Center açılır, `/v1/*` ve `/api/*` fail-closed yerel güvenlik + `~/.config/velocers/api_key` ile korunur, anahtarlar argv yerine `VELOCERS_API_KEY` env ile aktarılır ve özel `0700`/`0600` günlükler/yapılandırmalar yazılır.
4. **Dağıtım ve Doğrulama (`install.sh`):** Sürüm arşivleri zorunlu SHA-256 doğrulaması ve yapılandırılabilir GitHub Artifact Attestation (`auto` / `required` / `skip`) ile kurulur.
