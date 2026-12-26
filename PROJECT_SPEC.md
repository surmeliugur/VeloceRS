VeloceRS — Proje Spesifikasyonu ve Geliştirme Rehberi


1. Proje Özeti ve Amaç  

VeloceRS, düşük donanımlı bilgisayarlarda (örneğin 4 GB GPU VRAM + 32 GB Sistem RAM) bile 26B – 70B+ parametreli büyük dil modellerini (LLM) çalıştırabilen ve ince ayar (QLoRA) yapabilen, saf Rust ile geliştirilmiş otonom bir yapay zeka orkestratörüdür.
Mevcut araçların (Ollama, LM Studio, Unsloth) aksine Python veya karmaşık sürücü bağımlılıkları içermez; tek bir yerel ikili dosya (single binary) olarak çalışır ve yüksek hızlı NVMe SSD diskleri sıfır kopyalı (mmap) bir Sanal RAM katmanı olarak kullanarak donanım sınırlarını aşar.

2. Temel Yetenekler ve Sistem Akışı  


A. Otomatik Donanım ve Disk Hızı Röntgeni (Profiler)  

Program başlatıldığında kullanıcıdan teknik bilgi istemeden donanımı ölçer:  
1. CPU Analizi: Çekirdek sayısı ve AVX2 / AVX-512 vektör komut seti desteği (sysinfo).  
2. GPU Analizi: Ekran kartı modeli, toplam ve boş VRAM kapasitesi (nvml-wrapper / wgpu).  
3. Gerçek NVMe Disk Hızı Testi: İşletim sistemi önbelleğini atlayarak (O_DIRECT / Linux libc) hedef disk üzerinde 256 MB'lık ardışık ve rastgele okuma testi yapar ve gerçek bant genişliğini (MB/s) ölçer:  
	• > 3500 MB/s (Gen4/Gen5 NVMe): Sanal RAM (Katman Akışı) İçin Uygun  
	• 1500 - 3500 MB/s (Gen3 NVMe): Orta Düzey MoE Akışı İçin Uygun  
	• < 600 MB/s (SATA/HDD): Sadece RAM + VRAM Sınırında Model Öner  

B. Etkileşimli Karar Sihirbazı (Interactive Wizard)  

Donanım taramasının ardından terminal arayüzünde (ratatui / dialoguer) kullanıcıya 3 temel soru yöneltir:  
1. Modalite Seçimi: Yalnızca Metin/Kod (Text & Code) mu, yoksa Çok Modlu (Multimodal: Vision/Audio) mu?  
2. NVMe Sanal RAM İzni: Hızlı SSD tespit edildiyse, "Model katmanları ve önbellek için diskten kaç GB alan ayırabilirsiniz?" (Örn: 200 GB).  
3. Yerel Ajan Bağlantısı: "Modeli yerel bir kodlama ajanına bağlayacak mısınız?" (Claude Code, Hermes, OpenCode, JCode, Hayır).  

C. 4 Katmanlı Bellek Hiyerarşisi (Memory Tiering)  

Seçilen modelin ağırlıkları (safetensors / UQFF), erişim sıklığına göre donanıma dağıtılır:  
• Katman 0 (Bulut - HuggingFace Hub): HTTP Range istekleri ile yalnızca gerekli tensör dilimlerinin asenkron (tokio) çekilmesi.  
• Katman 1 (NVMe Sanal RAM - memmap2): Soğuk MoE uzman katmanlarının (Cold Experts) SSD üzerinde tutularak talep anında sıfır kopyayla eşlenmesi.  
• Katman 2 (Sistem RAM - CPU): Aktif MoE uzmanları, orta katmanlar ve düşük VRAM QLoRA eğitim gradyanları.  
• Katman 3 (GPU VRAM - CUDA): Kritik katmanlar (Embedding, LM Head, Attention, MoE Router) ve ajanlar için 16k–32k token KV-Cache.  

D. Ajan Uyumlu Çift Protokollü API Köprüsü (Agent Bridge)  

Kullanıcı ajan entegrasyonunu seçtiğinde:  
• Yalnızca Function / Tool Calling yeteneği doğrulanmış modeller (örn. Qwen3-30B-A3B, Qwen3-Coder, GLM-4.7-Flash) önerilir.  
• Yerel sunucu (axum) iki protokolü aynı anda sunar:  
	• OpenAI Uyumlu (/v1/chat/completions): Hermes, OpenCode, JCode ve Cline için.  
	• Anthropic Uyumlu (/v1/messages): Claude Code CLI ve Desktop uygulamaları için anlık şema dönüştürücü.  
• Seçilen ajanın bağlantı komutlarını (ANTHROPIC_BASE_URL veya config.yaml) otomatik üretir.  

3. Hedef Klasör ve Modül Mimarisi  

```

VeloceRS/
├── Cargo.toml                 # Workspace ve çekirdek bağımlılıklar
├── PROJECT_SPEC.md            # Bu ana mimari spesifikasyon dosyası
├── README.md                  # GitHub vitrin dokümanı
└── src/
    ├── main.rs                # CLI giriş noktası (clap) ve alt komutlar (init, run, serve)
    ├── profiler/
    │   ├── mod.rs             # Donanım profili veri yapıları (HardwareProfile)
    │   ├── system.rs          # CPU, RAM (sysinfo) ve GPU VRAM (nvml-wrapper) tespiti
    │   └── disk_bench.rs      # O_DIRECT ile gerçek NVMe okuma hızı (MB/s) ölçümü
    ├── planner/
    │   ├── mod.rs             # Model katalog veritabanı ve filtreleme motoru
    │   └── allocator.rs       # VRAM + RAM + NVMe Sanal RAM katman dağıtım hesaplayıcı
    ├── wizard/
    │   └── tui.rs             # Etkileşimli terminal sihirbazı (dialoguer / ratatui)
    ├── engine/
    │   ├── mod.rs             # Çıkarım (Candle / mistral.rs) ve NVMe mmap akış yöneticisi
    │   └── qlora.rs           # (Faz 4) Düşük VRAM QLoRA ince ayar motoru
    └── bridge/
        ├── mod.rs             # Axum yerel HTTP sunucusu
        ├── openai.rs          # /v1/chat/completions uç noktası
        └── anthropic.rs       # /v1/messages (Claude Code) protokol dönüştürücü
        
```

4. Antigravity IDE İçin Geliştirme Yol Haritası (Fazlar)  


Faz 1: İskelet ve Donanım/NVMe Tarayıcı (İlk Adım)  

• Cargo.toml dosyasını oluştur (clap, tokio, sysinfo, nvml-wrapper, dialoguer, serde, serde_json, anyhow, libc).  
• src/profiler/ modülünü kodla: CPU, RAM, NVIDIA VRAM ve hedef dizinde O_DIRECT kullanarak gerçek disk okuma hızını (MB/s) ölçüp terminalde özet tablo basan velocers scan komutunu çalışır hale getir.  

Faz 2: Etkileşimli Sihirbaz ve Akıllı Model Eşleştirici  

• src/wizard/tui.rs ve src/planner/ modüllerini kodla.  
• Kullanıcının modalite (Text/Multimodal), NVMe kota (GB) ve ajan tercihlerine göre donanım profiline en uygun modeli ve katman dağıtım planını hesaplayan velocers init komutunu tamamla.  

Faz 3: Ajan API Köprüsü (Agent Bridge)  

• axum kullanarak /v1/chat/completions ve /v1/messages uç noktalarını oluştur.  
• Claude Code, Hermes, OpenCode ve JCode için hazır bağlantı yapılandırmalarını otomatik üreten mekanizmayı ekle.  

Faz 4: Çıkarım Motoru ve NVMe mmap Akışı  

• candle-core / mistralrs-core entegrasyonu ile safetensors / UQFF ağırlıklarını NVMe + RAM + VRAM hiyerarşisinde çalıştır.  

5. Kodlama Kuralları (IDE Ajanı İçin Talimatlar)  

• Dil ve Standart: Modern Rust (Edition 2021/2024), güvenli bellek yönetimi ve temiz hata yakalama (anyhow::Result).  
• Hata Toleransı: Sistemde NVIDIA GPU yoksa (nvml başarısız olursa) program çökmemeli, otomatik olarak CPU + RAM moduna düşmelidir.  
• Kullanıcı Deneyimi: Terminal çıktıları sade, okunabilir ve teknik terimleri anlaşılır biçimde özetleyen yapıda olmalıdır.  


