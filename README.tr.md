# ⚡ VeloceRS

🌐 [English (EN)](README.md) | **Türkçe (TR)**

Python Bağımlılığı Olmayan, Donanım Farkındalıklı Yerel LLM Motoru & NVMe Sanal-RAM Orkestratörü (Saf Rust).

![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Rust: Edition 2024](https://img.shields.io/badge/Rust-Edition%202024-orange.svg)
![CUDA / CPU](https://img.shields.io/badge/Backend-CUDA%20%7C%20CPU-green.svg)
[![Crates.io](https://img.shields.io/crates/v/velocers.svg)](https://crates.io/crates/velocers)
[![GitHub Release](https://img.shields.io/github/v/release/surmeliugur/VeloceRS)](https://github.com/surmeliugur/VeloceRS/releases)

Tüketici donanımlarında (ör. 4 GB VRAM + 32 GB RAM + Gen4 NVMe) gerçek disk bant genişliğini ölçerek, blok boyutlarını optimize ederek, düşük VRAM'i kendi kendini onaran OOM korumasıyla güvenceye alarak ve Claude Code, Hermes, OpenCode ile JCode için çift protokollü yerel API köprüsü sunarak 12B–30B+ parametreli modelleri çalıştırın.

## ✨ Neden VeloceRS?

Çoğu yerel yapay zeka aracı, model ve 30+ KB kodlama ajanı istemi fiziksel GPU VRAM'ini aştığında `CUDA_ERROR_OUT_OF_MEMORY` ile çöker veya kırılgan Python ortamları ister. VeloceRS saf Rust ile yazılmıştır ve donanım röntgeninden canlı ajan sunumuna kadar tüm hattı otomatikleştirir:

- **🔍 Derin Donanım ve `O_DIRECT` Disk Profili (`velocers scan`):** CPU çekirdeklerini ve AVX2/AVX-512/NEON desteğini (`sysinfo`), GPU VRAM'ini (`nvml-wrapper`, otomatik CPU+RAM geri dönüşüyle) tespit eder ve Linux `O_DIRECT` ile işletim sistemi sayfa önbelleğini atlayarak gerçek ardışık/rastgele NVMe bant genişliğini (`MB/s`) ölçer.
- **📊 Değişken Blok Boyutu ve Fiziksel I/O Doğrulama (`velocers bench`):** `4K`–`16M` blok boyutlarını hem `O_DIRECT` hem `POSIX_FADV_DONTNEED + mmap` modlarında kıyaslar, gerçek fiziksel depolama okumalarını `/proc/self/io` (`read_bytes`) üzerinden doğrular ve bağlama noktası başına optimal blok boyutunu `~/.cache/velocers/hardware_profile.json` dosyasına kaydeder.
- **💾 NVMe Sanal RAM Havuzu (`memmap2` + `madvise` + LFU+Aging + Sınırlı Census):** `.gguf`, `.safetensors` ve `.uqff` ağırlık parçalarını gerçek tensör başlıklarını ayrıştırarak (paketli 3B GGUF MoE tensörlerinin uzman bazlı sıfır-kopya dilimlemesi dahil) katman ve MoE uzmanlarına böler; tahliye edilen sıcak uzmanların yaşlandırılmış sıklığını geri tohumlayan **sınırlı popülerlik sayımı** (`DEFAULT_MAX_CENSUS_ENTRIES = 16,384`) destekli `lfu_aging` politikasını (eşitlikte LRU) kullanır; kesin fiziksel RAM/disk sınırı değil uygulama düzeyinde `mmap` çalışma-seti bütçesi + tavsiye `madvise` ipuçları uygular; mantıksal erişim ile süreç geneli Linux `/proc/self/io` `read_bytes` okumalarını ayırır ve `nvme_spillover_bytes` raporlar.
- **🧠 Gömülü Tek-Binary Candle Motoru (`--backend candle`):** `ShardedNvmePool` havuzunu doğrudan `candle-core`/`candle-nn` ile bağlayan, `Rayon` çok çekirdekli paralel MoE uzmanları (`QTensor::gemv_fused_shared_lhs`) ve `HybridDevicePlan` (Attention + KV-Cache GPU'da, seyrek MoE CPU/NVMe'de) sunan, soğuk uzmanları hiç okumayan saf Rust GGUF (`Q4_K`/`Q8_0`) ve safetensors çıkarım motoru.
- **🚀 Tensor-Offload MoE Motoru (`--backend llamacpp`):** Attention, Router ve 32K `q8_0` KV-Cache + FlashAttention bileşenlerini 4 GB GPU'da (`-ngl 99 -fa on -ctk q8_0 -ctv q8_0`) tutarken tüm MoE uzmanlarını (`-ot "\.ffn_.*_exps\.=CPU"`) çok çekirdekli AVX-512 RAM + NVMe `mmap` üzerine ayıran yönetilen `llama-server` orkestrasyonu. Desteklendiğinde `llama-server --help` sorgusuyla dinamik `--moe-cache-mib`, `--moe-cache-host-mib` (**kullanılabilir** RAM'i aşan modellerde) ve `--moe-cache-cpu-share` ayarlarını otomatik kalibre eder; canlı `reasoning_content` SSE akışı ve önbellek-farkındalıklı kendi kendini onaran OOM kurtarması sunar.
  - **Açık MoE Önbellek Sözleşmesi:** `--moe-cache-mib 0` VRAM MoE önbelleğini (ve otomatik host/CPU-share ayarlarını) kapatır; `--moe-cache-host-mib 0` yalnızca host RAM katmanını kapatır; `--moe-cache-cpu-share 0.0` yalnızca CPU ıska planlamasını kapatır. Hem `--moe-cache-host-mib > 0` hem `--moe-cache-cpu-share > 0.0`, etkin bir VRAM önbelleği (`--moe-cache-mib > 0`) gerektirir. Aralık dışı/güvensiz değerler (`cpu-share` `0.0..=1.0` dışı, sonlu olmayan sayılar, `mib >= toplam VRAM`, `host-mib >= kullanılabilir RAM`) ve desteklenmeyen bayraklar (veya açık bayrak istendiğinde başarısız `--help` sorguları) sessizce kırpılmak/atlanmak yerine açık hata verir. `--llama-url` ile harici sunucuya bağlanıldığında uygulanmayan yerel bayraklar açıkça loglanır.
- **🛡️ Yönetilen `mistral.rs` UQFF Köprüsü (`--backend mistralrs`):** Önceden nicelemeli `.uqff` depoları için düşük VRAM koruması (`-n 0:3`, `--dtype f32`, `MISTRALRS_CPU_KV_F32=1`, `--prefix-cache-n 2`) ve yarış-güvenli OOM geri dönüşü (`0:3 -> 0:1 -> --cpu`).
- **🖥️ VeloceRS Control Center (Dark Tech WebUI, EN/TR):** `http://127.0.0.1:8080` üzerinde sunulan, anlık **English / Türkçe (`EN | TR`)** dil geçişli yerleşik React + TypeScript + Tailwind paneli: canlı GPU/RAM/NVMe göstergeleri, etkileşimli 3 katmanlı **Bellek Mimarisi** (`L0..LN` katman yerleşim haritası), **Model Yöneticisi** (`Katalog`, canlı **HF Hub** arama / HTTP-Range GGUF başlık analizi / iptal edilebilir `.part` indirme, **Yerel** tarayıcı ve **`+ Model Yükle`** canlı hot-swap modalı), **Çıkarım Konsolu** (canlı SSE Sohbet + kopyalanabilir ajan ayarları + gerçek zamanlı **Ajan Trafiği ve `tool_call` İzleyici**), Performans İzleyici ve **Benchmark Lab** (canlı `Disk` `O_DIRECT`/`mmap`, `Model Yükleme` ve `Çıkarım` TTFT/prefill/decode çalıştırıcıları).
- **🤖 Çift Protokollü Kodlama Ajanı Köprüsü (`velocers serve` & `velocers code`):** JCode (önerilen — hafif, Rust tabanlı ve canlı ajan testlerimizde kullandığımız istemci), Claude Code, OpenCode ve Hermes için canlı token bazlı SSE akışı, `reasoning_content`/`thinking_delta` aktarımı ve `tool_calling` destekli eşzamanlı OpenAI (`/v1/models`, `/v1/chat/completions`) ve Anthropic (`/v1/messages`) ağ geçidi — artı kurulu ajanların otomatik tespiti, `init` sırasında izinli resmi JCode kurulumu ve tek komutluk `velocers code` başlatıcısı.
- **🔎 HuggingFace Keşfi, HTTP-Range GGUF İnceleyici ve Sürdürülür İndirici (`velocers search` / `inspect` / `pull`):** Saf Rust HTTPS (`rustls` + `ring`, sıfır `cmake`) istemcisi; HuggingFace'te GGUF depolarını arar, gigabaytlar indirmeden yalnızca ikili GGUF v2/v3 başlığını (`256 KiB` → `16 MiB`, `MXFP4` dtype `39` dahil `0..=39+` tüm GGML tipleri) aşamalı indirip VRAM/RAM/NVMe yerleşimini hesaplar, `fetch_tensor_slice` HTTP-Range ilkelini sunar ve `.part` devamlı/atomik yeniden adlandırmayla güvenle indirir.
- **🔒 4 Katmanlı Yerel Güvenlik Koruması (`src/bridge/security.rs`):** Sıkı `Origin` / `Sec-Fetch-Site` / loopback CORS (`403`), `Host` DNS-rebinding koruması (`403`), WebUI için zahmetsiz `HttpOnly; SameSite=Strict` oturum çerezi + ajanlar için kalıcı `0600` API anahtarı (`~/.config/velocers/api_key`, `401`) ve `/api/bench` / model yolu geçiş doğrulaması (`400`).

## ⚡ Canlı Donanım Kıyaslamaları (4 GB VRAM + 32 GB RAM + Gen4 NVMe)

> **Doğrulama Durumu:** Aşağıdaki tabloda yalnızca **`gpt-oss-20B` Workload A (`1 cold + 3 warm`, varsayılan `--moe-cache-mib 0`)** sütunu temiz çalışma ağacından üretilen ve temizlenmiş git paketiyle desteklenen (`2027-01-02`, `909163e`, `velocers 0.2.0`, [`benchmarks/verified/2027-01-02_909163e_llamacpp_gpt-oss-20b/`](benchmarks/verified/2027-01-02_909163e_llamacpp_gpt-oss-20b/)) **Doğrulandı (Verified)** kaydıdır. Diğer tüm sütunlar (`Qwen3-Coder-30B-A3B` `llamacpp`, `candle` CPU, `mistralrs 0.9.5`) arşivsiz **Tarihsel / Ön Ölçüm** kayıtlarıdır. Önceki kirli ağaçlı `e8d2ca7` `--moe-cache-mib 1280` reasoning-only paketi [`benchmarks/preliminary/2027-01-02_e8d2ca7_llamacpp_gpt-oss-20b/`](benchmarks/preliminary/2027-01-02_e8d2ca7_llamacpp_gpt-oss-20b/) altında korunur. **Candle CUDA (`--features cuda`, `nvcc` gerektirir)** ve **32 GB RAM üstü gerçek NVMe taşma (`80B–120B` MoE)** **henüz ölçülmemiştir** ve CPU-only CI başarısından çıkarsanmaz. Ayrıntılar ve yeniden üretim adımları için [BENCHMARKS.md](BENCHMARKS.md) dosyasına bakın.

- **Test Makinesi:** Intel Core i7-11800H (8C/16T, `AVX-512_VNNI`), 32 GB DDR4 RAM (`30.59 GiB`), NVIDIA GeForce RTX 3050 Laptop GPU (`4.0 GiB VRAM`, CUDA 13.2), SK hynix BC901 Gen4 NVMe (`fuseblk`; `256 MiB` test: `4953.4 MB/s O_DIRECT` @ `256 KiB`, `4273.4 MB/s mmap+fadvise` @ `1 MiB`).
- **VeloceRS Ayarı (`2027-01-02` Doğrulanan koşu):** `--backend llamacpp --nvme-gb 30 --ctx-size 32768 --max-seqs 1` (varsayılan **`--moe-cache-mib 0`**, `llama-server b13793`).

| Metrik | `gpt-oss-20B` (`--backend llamacpp`, MXFP4, **Doğrulandı**) | `Qwen3-Coder-30B-A3B` (`--backend llamacpp`, Q4_K_M) | `Qwen3-Coder-30B-A3B` (`--backend candle`, saf Rust CPU) | Referans: `mistralrs 0.9.5` Hibrit CPU MoE (30B-A3B UQFF) |
| :--- | :---: | :---: | :---: | :---: |
| **Protokol Durumu** | **Doğrulandı** *(temiz ağaç `909163e`, `velocers 0.2.0`, [temizlenmiş paket](benchmarks/verified/2027-01-02_909163e_llamacpp_gpt-oss-20b/))* | Tarihsel *(`216cf33`; arşivsiz)* | Tarihsel *(`0c8198f`; arşivsiz)* | Tarihsel *(`057b36a`; arşivsiz)* |
| **Ağırlık Boyutu (Disk / mmap)** | 11.28 GiB | 18.56 GB | 18.56 GB | 17.65 GB |
| **Soğuk Tam Kod Decode (`is_prime` + testler)** | **18.26 T/s** *(`940` tok, `finish=stop`, `content=2175`)* | **~18.7–19.5 T/s** *(186 tok / 9.97 sn)* | **0.79–0.84 T/s** *(geçerli Rust, harici süreç yok)* | 0.20 T/s *(tek çekirdek CPU fallback)* |
| **Sıcak Reasoning Decode (LCP önek kullanımı)** | **18.58 T/s** medyan (`18.13–18.73 T/s`)* | — | — | — |
| **Workload A — TTFT (`stream=true`)** | `3004.1 ms` soğuk / **`354.0 ms`** sıcak medyan (`350.6–358.8 ms`) | — | — | — |
| **JCode Tur 1 — Soğuk Prefill** | Tarihsel: `231.45 T/s` *(arşivsiz `216cf33`)* | **169.07 T/s** (`12,495 tok` / 73.9 sn) | — *(48 tok / 60.5 sn soğuk)* | — |
| **JCode Tur 1 — Decode + Tool Call** | Tarihsel: `19.92 T/s` *(arşivsiz `216cf33`)* | **16.79 T/s** → `read(Cargo.toml)` ✅ | — | — |
| **JCode Tur 2 — Sıcak Önek Önbelleği** | Tarihsel: `186.25 T/s` *(arşivsiz `216cf33`)* | **113.45 T/s** (`+590 tok` / 5.2 sn) | — *(48 tok / 57.1 sn sıcak)* | — |
| **JCode Tur 2 — Decode + Nihai Yanıt** | Tarihsel: `19.82 T/s` *(arşivsiz `216cf33`)* | **16.43 T/s** *(6.9 sn toplam)* ✅ | — | — |
| **Aktif GPU VRAM (RTX 3050 4 GiB)** | **1.96 / 4.00 GiB** *(`2006 MiB` tepe, `nvidia-smi`)* | **3.13 / 4.00 GiB** *(0.87 GiB boş, 32K ctx)* | 0.00 GiB *(CPU; CUDA `nvcc` ölçülmedi)* | 2.71 / 4.00 GiB |
| **Aktif Sistem RAM** | **12.46–13.05 / 30.59 GiB** *(`10.91 GiB` süreç RSS)* | **8.70 / 30.59 GiB** *(21.9 GiB boş)* | 22.23 GiB RSS *(25.06 / 30.59 GiB sys)* | 23.9 / 30.6 GiB |

> **\*Doğrulanan Koşu Notu (`2027-01-02`, `909163e` temiz ağaç):** Soğuk denemede `gpt-oss-20b-MXFP4.gguf`, **`18.26 T/s`** hızla (`18.33 T/s` istemci, `17.33 T/s` uçtan uca) tam ve idiyomatik Rust `is_prime` + birim test çıktısı üretti (`940` tok, `finish_reason=stop`, `content_len=2175`, `reasoning_len=817`). 3 sıcak denemede `llama-server` LCP önek yeniden kullanımı (`5` prompt tok) bir `gpt-oss` Harmony reasoning döngüsü tetikledi (`1024` tok, `finish_reason=length`, `content_len=0`, `reasoning_len=3192`); bu nedenle sıcak decode (`18.58 T/s` medyan, `354.0 ms` TTFT) açıkça **Sıcak Reasoning Decode** olarak etiketlendi. Kontrollü A/B testinde `--moe-cache-mib 1280` hızı 2×–3× düşürdüğü için (`9.24–9.34` / `5.99–6.15 T/s`; bkz. [BENCHMARKS.md](BENCHMARKS.md)) varsayılan `--moe-cache-mib` artık **`0` (opt-in)** olarak ayarlıdır. **Candle `--features cuda`** ve **32 GB RAM üstü NVMe taşma (`80B–120B` MoE)** henüz ölçülmemiştir.

## 🚀 Hızlı Başlangıç

### Seçenek A: Tek Satırlık Hazır Kurulum (Linux `x86_64`, WebUI dahil)

```bash
curl -fsSL https://raw.githubusercontent.com/surmeliugur/VeloceRS/main/install.sh | sh
# Veya dili açıkça Türkçe / İngilizce seçmek için:
curl -fsSL https://raw.githubusercontent.com/surmeliugur/VeloceRS/main/install.sh | sh -s -- --lang tr
```

Kurulum betiği arşivi `SHA256SUMS` ile doğrular (her modda zorunludur) ve `gh attestation verify` üzerinden GitHub Artifact Attestation doğrulamasını destekler (`VELOCERS_VERIFY_ATTESTATION=auto|required|skip`):
- **`auto` (varsayılan):** `gh` kurulu ve oturum açıkken doğrular. Eski bir sürümde (ör. `v0.1.0`) attestation bulunamazsa, SHA-256 geçtiği için nedenini açıkça uyarıyla yazıp devam eder. Gerçek doğrulama hatalarında (imza/özet/depo uyuşmazlığı vb.) kurulumu durdurur.
- **`--verify-attestation` (`required`):** `gh` yoksa, attestation bulunamazsa veya doğrulama başarısız olursa kesin hata verir.
- **`--no-verify-attestation` (`skip`):** Attestation kontrolünü atlar; SHA-256 doğrulaması zorunlu kalır.

`velocers` ikilisini `~/.local/bin/velocers` ve derlenmiş Control Center WebUI dosyalarını `~/.local/share/velocers/ui/dist` konumuna atomik olarak kurar ve gerekirse `PATH` ipucu yazdırır. Sistem dilini (`LC_ALL`/`LC_MESSAGES`/`LANG`) otomatik algılar. Desteklenen bayraklar (`sh -s -- ...` ile): `--version <tag>`, `--bin-dir <dir>`, `--data-dir <dir>`, `--lang <en|tr>`, `--verify-attestation`, `--no-verify-attestation`, `--no-ui`.

### Seçenek B: `crates.io` Üzerinden Kurulum

```bash
cargo install velocers
```

*(CLI/sunucu ikilisini kaynaktan derler; Control Center WebUI'yi ayrıca istiyorsanız `cd ui && pnpm install && pnpm build` çalıştırın.)*

> **Sürüm Notu:** **`v0.2.0`** (`6b21367`) hem GitHub Releases (artifact provenance attestation dahil) hem `crates.io` üzerinde yayındadır; `e8d2ca7`/`cb59bf2` güvenlik sertleştirmelerini, başlangıç rollback korunmasını, Hub manifest/SHA-256 doğrulamalarını ve `/health` model-etiketi düzeltmesini içerir. Attestation olmayan eski sürümlerde (ör. `v0.1.0`), `install.sh` varsayılan `auto` modu `SHA256SUMS` doğrulandıktan sonra uyarıyla devam eder; zorunlu kılmak için `--verify-attestation` kullanın.

### 1. Kaynaktan Derleme (ve İsteğe Bağlı `PATH` Kurulumu)

```bash
git clone https://github.com/surmeliugur/VeloceRS.git
cd VeloceRS

# Varsayılan release derlemesi (gömülü --backend candle CPU üzerinde AVX2/AVX-512 + Rayon ile çalışır)
cargo build --release

# İsteğe bağlı: --backend candle içinde yerel CUDA desteği (nvcc / NVIDIA CUDA Toolkit gerekir)
cargo build --release --features cuda
```

> **İkili konumu ve `PATH`:** `cargo build --release` çıktıyı `./target/release/velocers` (veya `noexec` NTFS/FUSE bölümlerde `--target-dir /tmp/velocers-target` verdiyseniz `/tmp/velocers-target/release/velocers`) altına yazar; `PATH`'e otomatik eklemez. İsterseniz `cargo install --path .` ile `~/.cargo/bin` altına kurabilirsiniz.

### 2. İsteğe Bağlı: Control Center WebUI Derleme (`ui/dist/`)

`cargo build` React WebUI'yi derlemez ve `ui/dist/` git tarafından izlenmez. Derlenmediyse `GET /` (`http://127.0.0.1:8080`) aktif API uç noktalarını listeleyen kısa bir bilgi sayfası sunar; tüm REST/OpenAI/Anthropic API'leri çalışmaya devam eder.

```bash
cd ui && pnpm install && pnpm build && cd ..
```

*(Not: `pnpm build`, `noexec` NTFS/FUSE bölümlerde `esbuild` ikilisini güvenle kopyalayan `node scripts/build.mjs` betiğini çalıştırır.)*

### 3. Arka Uç Seçimi ve Ön Koşullar (CPU vs. CUDA)

| Mod | Harici İkili Gerekli mi? | CPU vs. CUDA Gereksinimi |
| :--- | :--- | :--- |
| **`--backend candle`** *(gömülü tek-binary)* | **Hayır** — `velocers` içinde çalışır (yerel `--weights` `.gguf` veya safetensors dizini gerekir) | Varsayılan `cargo build --release` **CPU** üzerinde (AVX2/AVX-512 + Rayon) çalışır. Hibrit GPU attention (`HybridDevicePlan`) için `--features cuda` (`nvcc` / CUDA Toolkit) gerekir. |
| **`--backend llamacpp`** *(yönetilen `llama-server`)* | **Evet** — `PATH` üzerinde, `~/.local/bin/llama-server` konumunda, `--llama-server-bin <YOL>` veya çalışan sunucu için `--llama-url <URL>` | `velocers` için `--features cuda` gerekmez. GPU offload (`-ngl 99`, FlashAttention, `q8_0` KV-Cache) için **CUDA destekli `llama-server`** gerekir; CPU derlemeleri CPU'da çalışır (`--gpu-layers 0`). |
| **`--backend mistralrs`** *(yönetilen `mistralrs`)* | **Evet** — `PATH` üzerinde, `--mistralrs-bin <YOL>` veya `--mistralrs-url <URL>` | `velocers` için `--features cuda` gerekmez. GPU katman eşlemesi (`-n 0:3` / `--gpu-layers`) için **CUDA destekli `mistralrs`** gerekir. |
| **`--mock`** *(protokol / UI testi)* | **Hayır** — harici ikili, GPU veya ağırlık gerekmez | Her yerde çalışır. |

### 4. Donanım Profilleme, Uzak Model Arama ve İnceleme

```bash
./target/release/velocers scan --path .
./target/release/velocers bench --path . --size-mb 512 --chunk-sizes 4K,64K,256K,1M,4M,16M

# HuggingFace üzerinde GGUF model arama (tüm depolar için --all ekleyin)
./target/release/velocers search qwen3-coder --limit 5

# Modeli tamamen indirmeden HTTP-Range ile uzak GGUF başlık analizi
./target/release/velocers inspect ggml-org/gpt-oss-20b-GGUF --nvme-gb 30 --path /path/to/models

# Otomatik .part HTTP-Range devam ve atomik yeniden adlandırma ile indirme
./target/release/velocers pull ggml-org/gpt-oss-20b-GGUF --dir /path/to/models --nvme-gb 30
```

### 5. Etkileşimli Donanım Sihirbazı (`velocers init`)

```bash
./target/release/velocers init
# Veya dili açıkça seçip (--lang tr|en / VELOCERS_LANG=tr) etkileşimsiz çalıştırma:
./target/release/velocers init --lang tr --modality text --nvme-gb 50 --agent jcode --sync-agent-config
```

Etkileşimli `velocers init` önce tercih ettiğiniz CLI dilini (**English / Türkçe**) sorar ve `~/.config/velocers/lang` dosyasına kaydeder (herhangi bir komutta `--lang <en|tr>` veya `VELOCERS_LANG` ile geçersiz kılınabilir). Ardından donanımınızı tarar, modalite (`Metin / Kod` / `Çok Modlu`), planlayıcı ve uygulama düzeyindeki LRU `mmap` çalışma-seti bütçesi (GB) ile kodlama ajanını sorar; 4 katmanlı bellek dağıtım tablosunu, güncel `~/.config/velocers/api_key` anahtarıyla hazır ajan ayarlarını yazdırır ve aktif planı `~/.config/velocers/active_plan.json` dosyasına kaydeder.

### 6. Tek Komutla Kodlamaya Başlama (`velocers code`) veya Köprüyü Manuel Başlatma

```bash
# Yapılandırılmış ajanı (veya kurulu ajanı) tespit eder, gerekirse yerel köprüyü başlatır,
# API anahtarı & model ayarlarını eşitler, ajanı açar ve çıkışta temizce kapatır:
./target/release/velocers code

# Ajan / model / ağırlık geçersiz kılma veya -- sonrası ek ajan argümanları:
./target/release/velocers code --agent jcode --weights /path/to/model.gguf -- --tool-profile minimal
```

`velocers init` sırasında kurulu kodlama ajanları (`jcode`, `claude`, `opencode`, `hermes`) ve `llama-server` otomatik algılanır. Hafif oluşu ve Rust tabanlı yapısı sebebiyle varsayılan olarak **JCode** önerilir; gerçek dünya kodlama ajanı testlerimiz de JCode ile yapılmıştır. **JCode** kurulu değilse `init` ve `velocers code` resmi yükleyiciyi (`curl -fsSL https://jcode.sh/install | bash`, etkileşimsiz onay için `--install-jcode`) çalıştırmadan önce izin ister. Başka bir ajan tercih ederseniz kurulu olanları öne çıkarır ve güvenli biçimde yapılandırır (JCode `config.toml`/`env`, OpenCode `opencode.json` birleştirme, Hermes ilk `config.yaml`, Claude Code ortam değişkenleri).

Manuel başlatma (`velocers serve` & `velocers run`):

```bash
# ~/.config/velocers/active_plan.json dosyasını otomatik yükler
./target/release/velocers serve

# Yönetilen llama-server + otomatik JCode API anahtarı eşitleme
./target/release/velocers serve --backend llamacpp -m unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_M --nvme-gb 50 --agent jcode --sync-agent-config

# Tek-binary gömülü Candle + GGUF Q4_K / safetensors + Rayon
./target/release/velocers serve --backend candle --weights /path/to/model.gguf --nvme-gb 50 --port 8080

# GPU, harici ikili veya ağırlık olmadan protokol / Control Center UI test modu
./target/release/velocers serve --mock --port 8080
```

Tarayıcınızda **http://127.0.0.1:8080** adresini açın (sağ üstteki **`EN | TR`** düğmesiyle dili anında değiştirebilirsiniz). Doğrudan terminal sohbeti için:

```bash
./target/release/velocers run
```

## 📏 NVMe Çalışma-Seti Bütçesi ve Telemetri Semantiği

- **Uygulama düzeyinde LRU çalışma-seti bütçesi (kesin fiziksel sınır değildir):** `--nvme-gb` / `quota_bytes` (`working_set_budget_bytes`) VeloceRS'in süreç içi LRU kümesinin izlediği bayt toplamını ve planlayıcı taşma tahminini sınırlar; cgroups/`mlock` gibi kesin bir çekirdek RAM sınırı veya disk kotası değildir. `--nvme-gb 0`, model fiziksel RAM/VRAM'e sığıyorsa NVMe çalışma-seti katmanını devre dışı bırakır; sığmıyorsa sessizce 1 GB'a yuvarlamak yerine açık hata verir.
- **Tavsiye niteliğinde `madvise` ipuçları:** Linux'ta `MADV_WILLNEED` ve `MADV_DONTNEED` yalnızca tavsiye ipuçlarıdır; global sayfa önbelleğinin anında boşaltılmasını garanti etmez.
- **Üç ayrı telemetri sayacı:**
  - `logical_bytes_accessed`: önbellek ıskalarında erişilen mantıksal tensör/blok baytları.
  - `physical_nvme_read_bytes` / `process_physical_read_bytes`: süreç genelindeki Linux `/proc/self/io` `read_bytes` farkı (çekirdek readahead ve eşzamanlı I/O dahil).
  - `active_resident_bytes` / `tracked_working_set_bytes`: havuzun LRU kümesinde uygulama tarafından izlenen bayt toplamı (OS RSS değildir).

## 🔒 Yerel Güvenlik ve Kimlik Doğrulama

1. **Yalnızca Loopback Bind ve Sıkı Origin/CORS Kilidi:** Loopback dışı bind adresleri (`0.0.0.0`, `::`, LAN IP'leri) ve loopback dışı `--no-auth` başlangıçta reddedilir. CORS `Origin` yalnızca bağlı kesin loopback portuna ve sabit Tauri kökenlerine izin verir (`VELOCERS_DEV_ORIGINS=1` ile Vite dev opt-in).
2. **Peer IP ve DNS Rebinding Koruması:** Gerçek istemci IP'sinin (`ConnectInfo<SocketAddr>`) loopback olduğu ve kesin portlu `Host` başlığının eşleştiği doğrulanır (`403 Forbidden`).
3. **Çift Kimlik Doğrulama:**
   - **Control Center WebUI:** `GET /`, yalnızca geçerli loopback isteklerine `HttpOnly; SameSite=Strict; Path=/` kapsamlı `velocers_session` çerezi verir (`/api/*` ve `/v1/chat/completions`, `X-VeloceRS-UI: 1` ile).
   - **Kodlama Ajanları ve API İstemcileri:** İlk çalışmada `~/.config/velocers/api_key` (`0600`) altında kalıcı `vrs_...` anahtarı üretilir (`--api-key`, `VELOCERS_API_KEY` veya yalnızca loopback'te `--no-auth`).
4. **API Anahtarı Hijyeni (Log, `argv`, Ajan Dosyaları):** TTY dışı `velocers serve` çıktısı (ör. arka plan `serve.log`) API anahtarını **maskeler**. `velocers code`, `serve.log` dosyasını özel izinlerle (`0700` dizin / `0600` dosya / `O_NOFOLLOW`) oluşturur ve anahtarı `--api-key` argv yerine `VELOCERS_API_KEY` ortam değişkeniyle aktarır. JCode/OpenCode/Hermes yapılandırma yazıcıları atomik `0600` oluşturma ve symlink reddi uygular.
5. **Hub ve Yol Doğrulaması:** `/api/bench`, `/api/models/load` ve `/api/bench/model-load` uçları `..` geçişini ve sistem dizinlerini (`/etc`, `/proc`, `/sys`, vb.) `400 Bad Request` ile reddeder. Hem `/api/hub/inspect` hem `/api/hub/pull` depo manifest üyeliğini zorunlu kılar (doğrulanmamış dosyada `404 file_not_found`). `/api/hub/pull` indirmeleri yapılandırılmış model dizinlerindeki tek-dosya `.gguf` dosyalarıyla sınırlar, `.part` dosyasını `O_NOFOLLOW`/`0600` açar, HTTP Range/`Content-Range`/`416` + saf Rust SHA-256/ETag doğrulaması yapar, no-clobber (`expected_sha256` yoksa aynı boyutlu dosyada dahi `409 Conflict`) ve dosya boyutu (`413`), boş disk alanı (`507`), eşzamanlı indirme (`429`) sınırları uygular.
6. **Güvenli `--nvme-gb 0` ve Model Etiketi Tutarlılığı:** `--nvme-gb 0`, yalnızca model (KV-Cache/runtime payı dahil) seçilen tek CUDA GPU + kullanılabilir RAM güvenlik payına sığıyorsa NVMe çalışma-seti katmanını kapatır (`select_usable_gpu_from_slice`); eksik RAM ölçümü toplam RAM'e düşmeden hata verir. Açık `--model`/`--weights` verildiğinde `/health`, `/v1/models` ve telemetri artık `active_plan.json` etiketini ezmez (tarihsel not: `2027-01-02` `e8d2ca7` ön ölçümü bu düzeltmeden öncedir).

## 🤖 Kodlama Ajanlarını Bağlama

`velocers init` veya `velocers serve` çalıştığında seçilen ajan için hazır yapılandırma (güncel `~/.config/velocers/api_key` anahtarıyla) terminale yazdırılır ve Control Center **Çıkarım Konsolu** sekmelerinden tek tıkla kopyalanabilir:

- **Claude Code (Anthropic `/v1/messages`):** `ANTHROPIC_BASE_URL="http://127.0.0.1:8080"`, `ANTHROPIC_API_KEY="$(cat ~/.config/velocers/api_key)"`
- **JCode (`~/.config/jcode/openai-compatible.env` & `~/.jcode/config.toml [providers.VeloceRS]`):** `OPENAI_COMPAT_BASE_URL="http://127.0.0.1:8080/v1"` *(önerilen — hafif ve Rust tabanlı; canlı ajan testlerimiz JCode ile yapılmıştır)*
- **OpenCode (`opencode.json`):** `@ai-sdk/openai-compatible` sağlayıcı bloku
- **Hermes (`~/.hermes/config.yaml`):** `provider: openai`, `base_url: "http://127.0.0.1:8080/v1"`

## 🗺️ Yol Haritası ve Mevcut Durum

- [x] **Faz 1–6:** Donanım & `O_DIRECT` tarama, etkileşimli sihirbaz, çift protokollü ajan köprüsü, NVMe `memmap2` havuzu, `/proc/self/io` blok kıyaslaması, `ProfileCache`, `active_plan.json`, gömülü Candle motoru ve kendi kendini onaran OOM kurtarması.
- [x] **Faz 7 & 8:** VeloceRS Control Center WebUI, GGUF `Q4_K`/`Q8_0` + Rayon Hibrit MoE, yönetilen `llama.cpp` tensor-offload MoE (`--moe-cache-*` kalibrasyonu dahil) ve 4 katmanlı yerel güvenlik koruması.
- [x] **Katman 0 Temelleri (`src/hub/`):** HuggingFace arama, HTTP-Range GGUF başlık analizi (`MXFP4` dahil), `fetch_tensor_slice` ve iptal edilebilir `.part` indirici.
- [x] **Aşama 2A:** GitHub Releases (`v0.1.0`), katı POSIX `install.sh` (`EN/TR`) ve `crates.io` yayını.
- [x] **Aşama 2B:** Control Center WebUI + `src/hub/` entegrasyonu, canlı hot-swap model yükleme (`+ Model Yükle`), canlı `Model Yükleme` & `Çıkarım` benchmark çalıştırıcıları, canlı ajan trafiği / `tool_call` izleyici ve **EN/TR** iki dilli WebUI + CLI + `install.sh` + `README`.
- [ ] **Planlanan — Aşama 3:** `--backend candle --features cuda` canlı testi (`nvcc` sonrası), 80B–120B gerçek NVMe taşma doğrulaması ve gömülü `MXFP4`/`.uqff` matmul çekirdekleri.
- [ ] **Planlanan — Katman 0 Canlı Uzak Çıkarım Akışı & QLoRA (`src/engine/qlora.rs`).**
- [ ] **Final Aşama — Tauri 2 Masaüstü Sarmalayıcısı (`src-tauri/`).**

## 🤝 Katkıda Bulunma
Katkılar, düşük VRAM benchmark sonuçları ve PR'lar memnuniyetle karşılanır! 4 katmanlı bellek tasarımı için [ARCHITECTURE.md](ARCHITECTURE.md) dosyasına göz atabilirsiniz.

## 📄 Lisans

[MIT Lisansı](LICENSE) ile lisanslanmıştır.
