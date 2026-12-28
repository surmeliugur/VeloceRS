# Teknik Mimari Dokümanı

## 1. Sistem Vizyonu ve Temel Problem

Mevcut yerel LLM çalıştırıcıları (Ollama, LM Studio, llama.cpp) ve ince ayar araçları (Unsloth), kullanıcıdan donanım sınırlarını manuel olarak hesaplamasını bekler ve VRAM sınırını aşan modelleri (özellikle 30+ KB sistem/araç şemalı kodlama ajanı isteklerinde) çalıştırmakta OOM hatasına düşer.

VeloceRS; saf Rust kullanarak donanım kaynaklarını (VRAM, RAM ve `O_DIRECT` NVMe SSD bant genişliğini) otomatik tarayan, NVMe depolama alanını `/proc/self/io` fiziksel I/O doğrulamalı sıfır kopyalı (`mmap`) Sanal RAM katmanı olarak kullanan ve yerel kodlama ajanlarına (Claude Code, Hermes, OpenCode, JCode) tek komutla bağlanabilen otonom bir çıkarım orkestratörüdür.

## 2. Dört Katmanlı Bellek ve Yürütme Hiyerarşisi

Sistem, donanım darboğazlarını aşmak için ağırlıkları ve çalışma zamanı belleğini erişim sıklığına göre 4 katmana ayırır:

```text
+-------------------------------------------------------------------+
|  Katman 0: Bulut Depolama (HuggingFace Hub / Buckets) [Planlanan] |
|  - HTTP Range istekleri ile seçici tensör dilimi indirme          |
+---------------------------------+---------------------------------+
                                  | Asenkron Ön-Getirme (Tokio)
                                  v
+---------------------------------+---------------------------------+
|  Katman 1: NVMe Sanal RAM (Zero-Copy mmap + LRU + /proc/self/io)  |
|  - Soğuk MoE uzman katmanları ve taşan çözücü blokları            |
|  - Gerçek .safetensors / .uqff tensör başlığı ve O_DIRECT ölçümü  |
+---------------------------------+---------------------------------+
                                  | Talep Üzerine Sayfa Eşleme
                                  v
+---------------------------------+---------------------------------+
|  Katman 2: Sistem Belleği (CPU RAM - AVX2 / AVX-512)              |
|  - Aktif MoE uzmanları, orta katmanlar ve taşan KV-Cache          |
|  - Planlanan: Düşük VRAM QLoRA gradyan ve optimizer durumları     |
+---------------------------------+---------------------------------+
                                  | PCIe Transfer
                                  v
+---------------------------------+---------------------------------+
|  Katman 3: Hızlandırıcı Bellek (GPU VRAM - CUDA)                  |
|  - Motor/CUDA çalışma alanı ve aktivasyon/geçici tensör tamponu   |
|  - Embedding, LM Head, Attention (GQA) ve MoE Router katmanları   |
|  - Aktif KV-Cache (çoklu dizi + ~%10 PagedAttention payı)         |
+-------------------------------------------------------------------+
```

## 3. Çekirdek Modüller (Rust Modül Mimarisi)

- **`src/profiler/` (Donanım, Fiziksel I/O ve Önbellek Tarayıcı — Uygulandı):**
  - `sysinfo` ile CPU çekirdek/mimari (AVX2/AVX-512/NEON) ve boş sistem RAM tespiti.
  - `nvml-wrapper` ile GPU VRAM analizi (NVIDIA GPU yoksa otomatik CPU+RAM düşüşü).
  - **Gerçek Disk Bant Genişliği Ölçümü (`disk_bench.rs`):** `O_DIRECT` (`4096` bayt hizalı tampon) ile işletim sistemi sayfa önbelleğini atlayarak ardışık ve rastgele okuma hızını (`MB/s`) doğrular.
  - **Çekirdek Fiziksel I/O (`proc_io.rs`) & Kalıcı `ProfileCache` (`cache.rs`):** Linux `/proc/self/io` (`read_bytes`) ile mantıksal okumayı gerçek fiziksel NVMe okumasından ayırır; bağlama noktası bazlı en hızlı blok boyutunu `~/.cache/velocers/hardware_profile.json` dosyasında saklar.
- **`src/planner/` (Çalışma Zamanı Farkındalıklı Model ve Katman Eşleştirici — Uygulandı):**
  - Modalite, NVMe kotası ve doğrulanmış `tool_calling` desteğine göre aday modelleri filtreler.
  - Statik ağırlıklara ek olarak **CUDA/motor çalışma alanını, aktivasyon + geçici tensör tamponlarını ve çoklu dizi + %10 PagedAttention parçalanma paylı KV-Cache'i** açıkça hesaplar; aktif planı `~/.config/velocers/active_plan.json` dosyasına kaydeder.
- **`src/engine/` (Sıfır-Kopyalı NVMe Havuzu ve Çıkarım Çekirdekleri):**
  - **NVMe Sanal RAM Havuzu (`nvme_pool.rs` — Uygulandı):** `.safetensors` ve `.uqff` dosyalarının gerçek tensör/MoE-uzman başlıklarını `memmap2` + `madvise` + global LRU ile eşler; mantıksal erişim ile Linux `/proc/self/io` `read_bytes` fiziksel disk okumasını ayrı ayrı raporlar.
  - **Gömülü Tek-Binary Candle Çekirdeği (`candle_engine.rs` — Uygulandı):** `ShardedNvmePool::read_layer()` / `prefetch_layers()` üzerinden doğrudan sıfır kopyalı tensörlerle Dense katman akışı ve seyrek MoE uzman yönlendirmesi çalıştırır (`--backend candle`).
  - **Yönetilen `mistralrs` Köprüsü (`backend.rs` — Uygulandı):** Önceden nicelemeli `.uqff` depoları için düşük VRAM koruması (`-n 0:3`, `--max-model-len`, `--prefix-cache-n 2`, `--gpu-memory-utilization 0.80`) ve yarış durumuna karşı güvenli kendini iyileştiren OOM kurtarma (`--cpu` fallback) sunar (`--backend mistralrs`).
  - **Değişken Blok Kıyaslayıcı (`bench.rs` — Uygulandı):** `4K`–`16M` blok boyutlarında `O_DIRECT` ile `mmap+fadvise` kiplerini `/proc/self/io` doğrulamasıyla kıyaslar.
  - **Planlanan:** Gömülü Candle motoru içinde doğrudan nicelemeli UQFF matris çekirdekleri, Katman 0 HTTP-Range seçici indirici ve Offloaded QLoRA eğitim döngüsü (`src/engine/qlora.rs`).
- **`src/bridge/` (Çift Protokollü Ajan API Ağ Geçidi — Uygulandı):**
  - `axum` tabanlı yüksek hızlı yerel HTTP sunucusu; canlı token-by-token SSE akışı ve `tool_calling`:
    - **OpenAI Uyumlu (`/v1/models`, `/v1/chat/completions`):** Hermes, OpenCode, JCode, Cline.
    - **Anthropic Uyumlu (`/v1/messages`):** Claude Code CLI / Desktop için anlık şema ve SSE dönüştürücü.
  - Otomatik ajan yapılandırma üreteci (`config_gen.rs` — Claude Code, Hermes, OpenCode ve JCode `~/.config/jcode/openai-compatible.env`).

## 4. Uçtan Uca İş Akışı

1. **Sistem Röntgeni ve Blok Optimizasyonu (`velocers scan` / `velocers bench`):** Donanım + `O_DIRECT` hızı ve en verimli `mmap` blok boyutu ölçülüp `ProfileCache`'e kaydedilir.
2. **Etkileşimli Karar Sihirbazı (`velocers init`):** Modalite, NVMe Sanal RAM kotası ve ajan hedefi toplanır; çalışma zamanı payı dahil 4 katmanlı dağıtım planı hesaplanıp `active_plan.json` olarak kaydedilir.
3. **Tek Komutla Yayın (`velocers serve` / `velocers run`):** Kayıtlı plan otomatik yüklenir; yerel safetensors dizininde gömülü tek-binary Candle motoru, UQFF depolarında yönetilen `mistralrs` motoru başlatılır ve ajan bağlantı komutları yazdırılır.
