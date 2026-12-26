Teknik Mimari Dokümanı


1. Sistem Vizyonu ve Temel Problem

Mevcut yerel LLM çalıştırıcıları (Ollama, LM Studio, llama.cpp) ve ince ayar araçları (Unsloth), kullanıcıdan donanım sınırlarını manuel olarak hesaplamasını bekler ve VRAM sınırını aşan modelleri çalıştırmakta yetersiz kalır.
Bu mimari; saf Rust kullanarak donanım kaynaklarını (VRAM, RAM ve NVMe SSD bant genişliğini) otomatik tarayan, NVMe depolama alanını sıfır kopyalı (mmap) Sanal RAM katmanı olarak kullanan ve yerel kodlama ajanlarına (Claude Code, Hermes, OpenCode, JCode) tek komutla bağlanabilen otonom bir çıkarım/ince ayar motorudur.

2. Dört Katmanlı Bellek ve Yürütme Hiyerarşisi

Sistem, donanım darboğazlarını aşmak için ağırlıkları erişim sıklığına göre 4 katmana ayırır:

```
+-------------------------------------------------------------------+
|  Katman 0: Bulut Depolama (HuggingFace Hub / Buckets)             |
|  - HTTP Range istekleri ile seçici tensör indirme                 |
+---------------------------------+---------------------------------+
                                  | Asenkron Ön-Getirme (Tokio)
                                  v
+---------------------------------+---------------------------------+
|  Katman 1: NVMe Sanal RAM (Zero-Copy mmap + LRU Cache)            |
|  - Soğuk MoE uzman katmanları (Cold Experts)                      |
|  - Gen4/Gen5 SSD üzerinde O_DIRECT blok okuma                     |
+---------------------------------+---------------------------------+
                                  | Talep Üzerine Sayfa Eşleme
                                  v
+---------------------------------+---------------------------------+
|  Katman 2: Sistem Belleği (CPU RAM - AVX2 / AVX-512)              |
|  - Sık tetiklenen uzman katmanları & orta katmanlar               |
|  - Düşük VRAM QLoRA gradyan ve optimizer durumları                |
+---------------------------------+---------------------------------+
                                  | PCIe Asenkron Transfer
                                  v
+---------------------------------+---------------------------------+
|  Katman 3: Hızlandırıcı Bellek (GPU VRAM - CUDA / Metal / Vulkan) |
|  - Embedding, LM Head, Attention (GQA) ve Router katmanları       |
|  - Aktif KV-Cache (Ajanlar için 16k-32k bağlam penceresi)         |
+-------------------------------------------------------------------+
```

3. Çekirdek Modüller (Rust Crate Mimarisi)

• veloce-profiler (Donanım ve I/O Tarayıcı):  
	• sysinfo ile CPU mimarisi (AVX2/AVX-512) ve boş sistem RAM tespiti.  
	• nvml-wrapper / wgpu ile GPU VRAM kapasitesi ve CUDA hesaplama yeteneği analizi.  
	• Gerçek Disk Bant Genişliği Ölçümü: Hedef diskte O_DIRECT (işletim sistemi önbelleğini atlayarak) 256 MB ardışık ve rastgele okuma testi yaparak NVMe hızını (MB/s) doğrular.  
• veloce-planner (Otonom Model ve Katman Eşleştirici):  
	• Kullanıcının seçtiği modaliteye (Text, Code, Multimodal), ayırdığı NVMe Sanal RAM kotasına ve ajan gereksinimlerine göre HuggingFace modellerini filtreler.  
	• safetensors başlıklarını (header) indirmeden okuyarak her katmanın VRAM/RAM/NVMe dağılımını matematiksel olarak planlar.
• veloce-engine (Çıkarım ve Hibrit QLoRA Çekirdeği):  
	• Çıkarım (Inference): Candle ve mistral.rs çekirdekleri üzerinde In-Situ Quantization (ISQ - Q4K/Q6K) ve MoE seçici uzman yükleme.  
	• Eğitim (Offloaded QLoRA): Temel ağırlıkları 4-bit donmuş halde RAM/NVMe üzerinde tutup yalnızca LoRA adaptörlerini VRAM üzerinde eğiten sıfır-Python eğitim döngüsü.  
• veloce-bridge (Ajan Uyumlu API Ağ Geçidi):  
	• axum tabanlı yüksek hızlı yerel HTTP sunucusu.  
	• OpenAI Uyumlu Uç Nokta: /v1/chat/completions (Hermes, OpenCode, JCode, Cline).  
	• Anthropic Uyumlu Uç Nokta: /v1/messages (Claude Code CLI / Desktop için anlık şema dönüştürücü).  
	• Otomatik tool_calling (JSON/XML fonksiyon çağırma) ayrıştırıcısı.  

4. Karar Sihirbazı İş Akışı

1. Sistem Röntgeni: Donanım + NVMe disk hızı ölçülür.
2. Etkileşimli Kısıt Toplama:
	• Modalite seçimi (Metin / Çok Modlu)
	• NVMe Sanal RAM izni (Örn: 200 GB)
	• Ajan bağlantısı (Claude Code, Hermes, OpenCode, JCode, Yok)
3. Ajan Odaklı Optimizasyon: Ajan seçildiyse yalnızca Function Calling yeteneği kanıtlanmış ve 16k+ bağlam penceresi destekleyen modeller önerilir.
4. Otomatik Konfigürasyon: Model ayağa kalktığında seçilen ajanın yapılandırma dosyası veya ortam değişkenleri otomatik üretilir.
