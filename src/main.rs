use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

use velocers::bridge::{
    self, CanonicalContentBlock, CanonicalMessage, CanonicalRole, InferenceBackend, MockBackend,
};
use velocers::engine::backend::{DEFAULT_MAX_OOM_RETRIES, DEFAULT_STARTUP_TIMEOUT_SECS, chat_once};
use velocers::engine::bench::{
    BenchConfig, BenchMode, format_chunk_size, parse_chunk_size, parse_chunk_sizes,
    print_bench_report, run_benchmark, save_report_to_cache,
};
use velocers::engine::llamacpp::{
    DEFAULT_LLAMACPP_CTX_SIZE, DEFAULT_LLAMACPP_KV_CACHE_TYPE, DEFAULT_LLAMACPP_PARALLEL_SLOTS,
};
use velocers::engine::{
    CandleEmbeddedBackend, CandleEmbeddedConfig, EngineConfig, LlamaCppConfig,
    LlamaCppManagedBackend, VeloceEngineBackend, is_candle_model_path,
};
use velocers::planner::{
    self, ActivePlan, AgentTarget, Modality, PreferredBackend, UserPreferences,
};
use velocers::profiler::{self, cache::ProfileCache, format_gib};
use velocers::wizard;

const DEFAULT_MODEL_ID: &str = "Qwen/Qwen3-30B-A3B";
const DEFAULT_PORT: u16 = 8080;
const DEFAULT_NVME_GB: u64 = 200;

#[derive(Debug, Parser)]
#[command(
    name = "velocers",
    version,
    about = "Düşük donanımlı sistemlerde NVMe Sanal RAM ile büyük dil modeli orkestratörü"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum ModalityArg {
    Text,
    Multimodal,
}

impl From<ModalityArg> for Modality {
    fn from(value: ModalityArg) -> Self {
        match value {
            ModalityArg::Text => Self::TextAndCode,
            ModalityArg::Multimodal => Self::Multimodal,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum AgentArg {
    #[value(name = "claude-code")]
    ClaudeCode,
    #[value(name = "hermes")]
    Hermes,
    #[value(name = "opencode")]
    OpenCode,
    #[value(name = "jcode")]
    JCode,
    #[value(name = "none")]
    None,
}

impl From<AgentArg> for AgentTarget {
    fn from(value: AgentArg) -> Self {
        match value {
            AgentArg::ClaudeCode => Self::ClaudeCode,
            AgentArg::Hermes => Self::Hermes,
            AgentArg::OpenCode => Self::OpenCode,
            AgentArg::JCode => Self::JCode,
            AgentArg::None => Self::None,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum, PartialEq, Eq)]
enum BackendArg {
    /// Kayıtlı planın tercih ettiği arka ucu veya yerel gguf/safetensors varsa Candle'ı seçer
    Auto,
    /// Harici alt süreç olmadan gömülü tek-binary Candle + GGUF Q4K/Rayon + NVMe katman akışı motoru
    Candle,
    /// Tensor-offload MoE (`-ot "\.ffn_.*_exps\.=CPU"`, AVX-512, Q8_0 KV) destekli llama.cpp (`llama-server`) köprüsü
    Llamacpp,
    /// Harici mistralrs serve alt süreci köprüsü
    Mistralrs,
    /// Protokol testi için sahte arka uç
    Mock,
}

impl BackendArg {
    fn to_preferred_backend(self) -> Option<PreferredBackend> {
        match self {
            Self::Auto => Some(PreferredBackend::Auto),
            Self::Candle => Some(PreferredBackend::Candle),
            Self::Llamacpp => Some(PreferredBackend::Llamacpp),
            Self::Mistralrs => Some(PreferredBackend::Mistralrs),
            Self::Mock => None,
        }
    }

    fn from_preferred_backend(pref: PreferredBackend) -> Self {
        match pref {
            PreferredBackend::Auto => Self::Auto,
            PreferredBackend::Llamacpp => Self::Llamacpp,
            PreferredBackend::Candle => Self::Candle,
            PreferredBackend::Mistralrs => Self::Mistralrs,
        }
    }
}

/// `--backend` CLI bayrağı, yerel Candle ağırlık yolu ve kayıtlı `ActivePlan` tercihi
/// üzerinden kullanılacak son arka ucu çözer.
fn resolve_effective_backend(
    cli_backend: BackendArg,
    weights: Option<&std::path::Path>,
    explicit_model: Option<&str>,
    saved: Option<&ActivePlan>,
) -> BackendArg {
    if cli_backend != BackendArg::Auto {
        return cli_backend;
    }
    if weights.is_some_and(is_candle_model_path) {
        return BackendArg::Auto;
    }
    if explicit_model.is_some_and(|m| is_candle_model_path(std::path::Path::new(m))) {
        return BackendArg::Auto;
    }
    if let Some(plan) = saved
        && plan.preferred_backend != PreferredBackend::Auto
    {
        return BackendArg::from_preferred_backend(plan.preferred_backend);
    }
    BackendArg::Auto
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// CPU, RAM, NVIDIA GPU VRAM ve hedef disk O_DIRECT hızını tarar
    Scan {
        /// Hız testinin çalıştırılacağı hedef dizin (NVMe/SSD yolu)
        #[arg(short, long, default_value = ".")]
        path: PathBuf,

        /// Geçici test dosyasının boyutu (MB, en az 4)
        #[arg(short, long, default_value_t = 256)]
        size_mb: u64,

        /// Çıktıyı JSON biçiminde yazdır
        #[arg(long)]
        json: bool,
    },
    /// Donanım taraması ve etkileşimli sihirbaz ile en uygun model ve katman planını oluşturur
    Init {
        /// Hız testinin çalıştırılacağı hedef dizin (NVMe/SSD yolu)
        #[arg(short, long, default_value = ".")]
        path: PathBuf,

        /// Geçici test dosyasının boyutu (MB, en az 4)
        #[arg(short, long, default_value_t = 256)]
        size_mb: u64,

        /// Modaliteyi doğrudan belirle (belirtilmezse sihirbaz sorar)
        #[arg(long, value_enum)]
        modality: Option<ModalityArg>,

        /// Planlayıcı NVMe taşma bütçesi ve uygulama düzeyinde LRU mmap çalışma-seti bütçesi (GB; kesin fiziksel RAM/disk kotası değildir)
        #[arg(long)]
        nvme_gb: Option<u64>,

        /// Yerel kodlama ajanını doğrudan belirle (belirtilmezse sihirbaz sorar)
        #[arg(long, value_enum)]
        agent: Option<AgentArg>,

        /// Yapılandırma çıktısında kullanılacak yerel API portu
        #[arg(long, default_value_t = 8080)]
        port: u16,

        /// Aktif plana kaydedilecek tercih edilen arka uç (verilmezse modele göre otomatik seçilir)
        #[arg(long, value_enum)]
        backend: Option<BackendArg>,

        /// Seçilen ajanın yerel yapılandırma dosyasını (ör. JCode `~/.config/jcode/openai-compatible.env`) güncel API anahtarıyla otomatik güncelle
        #[arg(long)]
        sync_agent_config: bool,

        /// Çıktıyı JSON biçiminde yazdır
        #[arg(long)]
        json: bool,
    },
    /// Seçilen modeli doğrudan terminal sohbetinde çalıştırır
    Run {
        /// Çalıştırılacak model kimliği (verilmezse `~/.config/velocers/active_plan.json` kullanılır)
        #[arg(short, long)]
        model: Option<String>,

        /// NVMe mmap havuzu için `.safetensors` veya `.uqff` ağırlık dosyası
        #[arg(long)]
        weights: Option<PathBuf>,

        /// Uygulama düzeyinde LRU mmap çalışma-seti bütçesi (GB; kesin fiziksel RAM/disk sınırı değildir, madvise tavsiye ipucu kullanır)
        #[arg(long)]
        nvme_gb: Option<u64>,

        /// NVMe mmap blok boyutunu manuel geçersiz kıl (ör. 256K, 1M, 4M; belirtilmezse ProfileCache kullanılır)
        #[arg(long)]
        chunk_size: Option<String>,

        /// Yönetilen `mistralrs` alt sürecinin iç portu
        #[arg(long, default_value_t = 8081)]
        internal_port: u16,

        /// `mistralrs` ikili dosya yolu
        #[arg(long, default_value = "mistralrs")]
        mistralrs_bin: String,

        /// Halihazırda çalışan bir OpenAI uyumlu uç nokta URL'si (alt süreç başlatmaz)
        #[arg(long)]
        mistralrs_url: Option<String>,

        /// `llama-server` ikili dosya yolu (`--backend llamacpp` için)
        #[arg(long, default_value = "llama-server")]
        llama_server_bin: String,

        /// Halihazırda çalışan bir `llama-server` uç nokta URL'si (`--backend llamacpp`)
        #[arg(long)]
        llama_url: Option<String>,

        /// `llama-server` bağlam penceresi boyutu (`-c`)
        #[arg(long, default_value_t = DEFAULT_LLAMACPP_CTX_SIZE)]
        ctx_size: usize,

        /// CPU iş parçacığı sayısı (verilmezse fiziksel çekirdek sayısı kullanılır)
        #[arg(long)]
        threads: Option<usize>,

        /// `llama-server` MoE uzmanlarını CPU/NVMe'ye ayır (`-ot "\.ffn_.*_exps\.=CPU"`; verilmezse düşük VRAM MoE'de otomatik)
        #[arg(long)]
        moe_cpu_offload: Option<bool>,

        /// `llama-server` KV-Cache niceleme tipi (`q8_0`, `q4_0`, `f16`)
        #[arg(long, default_value = DEFAULT_LLAMACPP_KV_CACHE_TYPE)]
        kv_cache_type: String,

        /// Niceleme (ISQ) biçimi (`--from-uqff` aktifse kullanılmaz)
        #[arg(long, default_value = "q4k")]
        isq: String,

        /// UQFF ağırlık dosya adı (ör. q4k-0.uqff; `-UQFF` ile biten modellerde otomatik eklenir)
        #[arg(long)]
        from_uqff: Option<String>,

        /// Maksimum eşzamanlı istek / slot sayısı (verilmezse: llamacpp=1 tam 32K bağlam, mistralrs=2)
        #[arg(long)]
        max_seqs: Option<usize>,

        /// İsteğe bağlı çalışma zamanı maksimum bağlam uzunluğu (destekleyen yükleyicilerde `--max-model-len`)
        #[arg(long)]
        max_model_len: Option<usize>,

        /// GPU VRAM'e yüklenecek katman sayısı (`0` -> `--cpu`, `N>0` -> `-n 0:<N>`; verilmezse <=6 GiB VRAM'de otomatik `3`)
        #[arg(long)]
        gpu_layers: Option<usize>,

        /// `mistralrs` ilk indirme/yükleme başlangıç zaman aşımı (saniye)
        #[arg(long, default_value_t = DEFAULT_STARTUP_TIMEOUT_SECS)]
        startup_timeout: u64,

        /// Çıkarım motoru seçimi (auto: yerel safetensors dizininde gömülü Candle başlatır)
        #[arg(long, value_enum, default_value_t = BackendArg::Auto)]
        backend: BackendArg,

        /// Gerçek motor yerine sahte (mock) arka ucu kullan
        #[arg(long)]
        mock: bool,
    },
    /// OpenAI (/v1/chat/completions, /v1/models) ve Anthropic (/v1/messages) API köprüsünü başlatır
    Serve {
        /// Dinlenecek yerel IP adresi
        #[arg(long, default_value = "127.0.0.1")]
        host: String,

        /// Dinlenecek port numarası (verilmezse kayıtlı plandan veya 8080'den okunur)
        #[arg(short, long)]
        port: Option<u16>,

        /// Sunulacak model kimliği (verilmezse `~/.config/velocers/active_plan.json` kullanılır)
        #[arg(short, long)]
        model: Option<String>,

        /// NVMe mmap havuzu için `.safetensors` veya `.uqff` ağırlık dosyası
        #[arg(long)]
        weights: Option<PathBuf>,

        /// Uygulama düzeyinde LRU mmap çalışma-seti bütçesi (GB; kesin fiziksel RAM/disk sınırı değildir, madvise tavsiye ipucu kullanır)
        #[arg(long)]
        nvme_gb: Option<u64>,

        /// NVMe mmap blok boyutunu manuel geçersiz kıl (ör. 256K, 1M, 4M; belirtilmezse ProfileCache kullanılır)
        #[arg(long)]
        chunk_size: Option<String>,

        /// Yönetilen `mistralrs` alt sürecinin iç portu
        #[arg(long, default_value_t = 8081)]
        internal_port: u16,

        /// `mistralrs` ikili dosya yolu
        #[arg(long, default_value = "mistralrs")]
        mistralrs_bin: String,

        /// Halihazırda çalışan bir OpenAI uyumlu uç nokta URL'si (alt süreç başlatmaz)
        #[arg(long)]
        mistralrs_url: Option<String>,

        /// `llama-server` ikili dosya yolu (`--backend llamacpp` için)
        #[arg(long, default_value = "llama-server")]
        llama_server_bin: String,

        /// Halihazırda çalışan bir `llama-server` uç nokta URL'si (`--backend llamacpp`)
        #[arg(long)]
        llama_url: Option<String>,

        /// `llama-server` bağlam penceresi boyutu (`-c`)
        #[arg(long, default_value_t = DEFAULT_LLAMACPP_CTX_SIZE)]
        ctx_size: usize,

        /// CPU iş parçacığı sayısı (verilmezse fiziksel çekirdek sayısı kullanılır)
        #[arg(long)]
        threads: Option<usize>,

        /// `llama-server` MoE uzmanlarını CPU/NVMe'ye ayır (`-ot "\.ffn_.*_exps\.=CPU"`; verilmezse düşük VRAM MoE'de otomatik)
        #[arg(long)]
        moe_cpu_offload: Option<bool>,

        /// `llama-server` KV-Cache niceleme tipi (`q8_0`, `q4_0`, `f16`)
        #[arg(long, default_value = DEFAULT_LLAMACPP_KV_CACHE_TYPE)]
        kv_cache_type: String,

        /// Niceleme (ISQ) biçimi (`--from-uqff` aktifse kullanılmaz)
        #[arg(long, default_value = "q4k")]
        isq: String,

        /// UQFF ağırlık dosya adı (ör. q4k-0.uqff; `-UQFF` ile biten modellerde otomatik eklenir)
        #[arg(long)]
        from_uqff: Option<String>,

        /// Maksimum eşzamanlı istek / slot sayısı (verilmezse: llamacpp=1 tam 32K bağlam, mistralrs=2)
        #[arg(long)]
        max_seqs: Option<usize>,

        /// İsteğe bağlı çalışma zamanı maksimum bağlam uzunluğu (destekleyen yükleyicilerde `--max-model-len`)
        #[arg(long)]
        max_model_len: Option<usize>,

        /// GPU VRAM'e yüklenecek katman sayısı (`0` -> `--cpu`, `N>0` -> `-n 0:<N>`; verilmezse <=6 GiB VRAM'de otomatik `3`)
        #[arg(long)]
        gpu_layers: Option<usize>,

        /// `mistralrs` ilk indirme/yükleme başlangıç zaman aşımı (saniye)
        #[arg(long, default_value_t = DEFAULT_STARTUP_TIMEOUT_SECS)]
        startup_timeout: u64,

        /// Çıkarım motoru seçimi (auto: yerel safetensors dizininde gömülü Candle başlatır)
        #[arg(long, value_enum, default_value_t = BackendArg::Auto)]
        backend: BackendArg,

        /// Gerçek motor yerine test amaçlı sahte (mock) arka ucu kullan
        #[arg(long)]
        mock: bool,

        /// Başlangıçta bağlantı yapılandırması gösterilecek ajan
        #[arg(long, value_enum)]
        agent: Option<AgentArg>,

        /// Derlenmiş WebUI (`ui/dist`) statik dosyalarının dizin yolu
        #[arg(long)]
        ui_dir: Option<PathBuf>,

        /// Yerel API anahtarı (verilmezse VELOCERS_API_KEY ortam değişkeni veya `~/.config/velocers/api_key` kullanılır)
        #[arg(long)]
        api_key: Option<String>,

        /// API anahtarı doğrulamasını kapat (yalnızca yerel test için; Host/Origin koruması yine aktiftir)
        #[arg(long)]
        no_auth: bool,

        /// Seçilen ajanın yerel yapılandırma dosyasını (ör. JCode `~/.config/jcode/openai-compatible.env`) aktif API anahtarı ve modelle otomatik güncelle
        #[arg(long)]
        sync_agent_config: bool,
    },
    /// Değişken blok boyutlarıyla (4K–16M) O_DIRECT ve mmap fiziksel NVMe okuma kıyaslaması yapar
    Bench {
        /// Test edilecek hedef dizin veya mevcut `.uqff`/`.safetensors` ağırlık dosyası
        #[arg(short, long, default_value = ".")]
        path: PathBuf,

        /// Okunacak toplam veri boyutu (MB)
        #[arg(short, long, default_value_t = 512)]
        size_mb: u64,

        /// Virgülle ayrılmış blok boyutları (K/M/G sonekleri desteklenir)
        #[arg(long, default_value = "4K,64K,256K,1M,4M,16M")]
        chunk_sizes: String,

        /// O_DIRECT ham blok okuma modunu çalıştır
        #[arg(long)]
        direct_io: bool,

        /// POSIX_FADV_DONTNEED + mmap akış modunu çalıştır
        #[arg(long)]
        mmap_mode: bool,

        /// Çıktıyı JSON biçiminde yazdır
        #[arg(long)]
        json: bool,
    },
}

#[allow(clippy::too_many_arguments)]
fn build_engine_config(
    model: String,
    weights: Option<PathBuf>,
    nvme_gb: u64,
    chunk_size: Option<String>,
    internal_port: u16,
    mistralrs_bin: String,
    external_url: Option<String>,
    isq: String,
    from_uqff: Option<String>,
    max_seqs: usize,
    max_model_len: Option<usize>,
    gpu_layers: Option<usize>,
    startup_timeout_secs: u64,
) -> Result<EngineConfig> {
    let chunk_size_override = match chunk_size {
        Some(raw) => Some(parse_chunk_size(&raw)?),
        None => None,
    };

    Ok(EngineConfig {
        model_id: model,
        weights_path: weights,
        nvme_quota_bytes: nvme_gb.saturating_mul(1_000_000_000),
        chunk_size_override,
        internal_port,
        mistralrs_bin,
        external_url,
        quantization: isq,
        from_uqff,
        max_seqs,
        max_model_len,
        gpu_layers,
        available_vram_bytes: None,
        startup_timeout_secs,
        max_oom_retries: DEFAULT_MAX_OOM_RETRIES,
        plan: None,
    })
}

fn print_spillover_summary(spill: &velocers::engine::nvme_pool::SpilloverSummary) {
    println!("NVMe Sanal RAM Havuzu Özeti");
    println!("────────────────────────────────────────────────────");
    println!(
        "  Aktif mmap Blok  : {} (toplam {} katman/tensör)",
        format_chunk_size(spill.slab_bytes),
        spill.total_layer_count
    );
    println!(
        "  Model Boyutu     : {} | Fiziksel VRAM+RAM: {}",
        format_gib(spill.total_model_bytes),
        format_gib(spill.physical_vram_plus_ram_bytes)
    );
    if spill.nvme_spillover_bytes > 0 {
        println!(
            "  NVMe Taşma       : {} ({}/{} katman NVMe üzerinden akacak)",
            format_gib(spill.nvme_spillover_bytes),
            spill.spillover_layer_count,
            spill.total_layer_count
        );
    } else {
        println!("  NVMe Taşma       : 0.00 GiB (model fiziksel VRAM + RAM sınırına sığıyor)");
    }
}

struct LlamaCliOpts {
    bin: String,
    url: Option<String>,
    ctx_size: usize,
    threads: Option<usize>,
    moe_cpu_offload: Option<bool>,
    kv_cache_type: String,
    parallel_slots: usize,
}

async fn init_backend(
    backend_mode: BackendArg,
    mock: bool,
    config: EngineConfig,
    llama_opts: LlamaCliOpts,
) -> Result<(Arc<dyn InferenceBackend>, &'static str)> {
    if mock || backend_mode == BackendArg::Mock {
        return Ok((Arc::new(MockBackend::new(config.model_id)), "mock"));
    }

    if backend_mode == BackendArg::Llamacpp {
        let model_path = config.weights_path.clone().or_else(|| {
            let p = PathBuf::from(&config.model_id);
            if p.is_file() { Some(p) } else { None }
        });
        let hf_repo = if model_path.is_none() {
            Some(config.model_id.clone())
        } else {
            None
        };
        let llama_cfg = LlamaCppConfig {
            model_id: config.model_id.clone(),
            model_path,
            hf_repo,
            nvme_quota_bytes: config.nvme_quota_bytes,
            chunk_size_override: config.chunk_size_override,
            internal_port: config.internal_port,
            llama_server_bin: llama_opts.bin,
            external_url: llama_opts.url,
            ctx_size: llama_opts.ctx_size,
            threads: llama_opts.threads,
            gpu_layers: config.gpu_layers,
            available_vram_bytes: config.available_vram_bytes,
            moe_cpu_offload: llama_opts.moe_cpu_offload,
            flash_attn: true,
            kv_cache_type: llama_opts.kv_cache_type,
            parallel_slots: llama_opts.parallel_slots,
            startup_timeout_secs: config.startup_timeout_secs,
            max_oom_retries: config.max_oom_retries,
            plan: config.plan,
        };
        let backend = LlamaCppManagedBackend::spawn_from_config(llama_cfg)?;
        if let Some(spill) = backend.spillover_summary() {
            print_spillover_summary(spill);
        }
        let timeout = backend.startup_timeout();
        println!(
            "llama.cpp motoruna bağlanılıyor ({}, -ngl {}, MoE CPU offload: {}, zaman aşımı: {} sn)...",
            backend.base_url(),
            backend.effective_gpu_layers(),
            backend.moe_cpu_offload_active(),
            timeout.as_secs(),
        );
        backend.wait_until_ready(timeout).await?;
        return Ok((Arc::new(backend), "llamacpp-moe"));
    }

    // Gömülü tek-binary Candle motoru seçimi:
    // `--backend candle` verildiğinde veya `--backend auto` modunda yerel bir .gguf veya
    // safetensors + config.json + tokenizer.json yolu bulunduğunda harici süreç olmadan çalışır.
    let candidate_candle_path = config
        .weights_path
        .clone()
        .filter(|p| is_candle_model_path(p))
        .or_else(|| {
            let p = PathBuf::from(&config.model_id);
            if is_candle_model_path(&p) {
                Some(p)
            } else {
                None
            }
        });

    if backend_mode == BackendArg::Candle
        || (backend_mode == BackendArg::Auto && candidate_candle_path.is_some())
    {
        let model_path = candidate_candle_path
            .or_else(|| config.weights_path.clone())
            .unwrap_or_else(|| PathBuf::from(&config.model_id));

        if !is_candle_model_path(&model_path) {
            anyhow::bail!(
                "Gömülü Candle motoru için bir `.gguf` dosyası veya `config.json` + `tokenizer.json` + `.safetensors` içeren yerel model dizini gerekir (verilen yol: {}).",
                model_path.display()
            );
        }

        let candle_cfg = CandleEmbeddedConfig {
            model_path,
            model_id: config.model_id.clone(),
            nvme_quota_bytes: config.nvme_quota_bytes,
            chunk_size_override: config.chunk_size_override,
            prefer_cuda: true,
            evict_cold_layers: false,
            split_moe_to_cpu: true,
        };

        let candle_backend = CandleEmbeddedBackend::load(candle_cfg)?;
        println!("VeloceRS Gömülü Tek-Binary Candle + NVMe Motoru Hazır");
        println!("────────────────────────────────────────────────────");
        println!("  Hesaplama Cihazı : {}", candle_backend.device_label());
        println!(
            "  Mimari / Format  : {} [{} / {}] ({} parça)",
            if candle_backend.is_moe() {
                "Seyrek MoE (Rayon çok-çekirdek + yalnızca aktif uzmanlar NVMe'den akar)"
            } else {
                "Dense Katman Akışı (Lookahead MADV_WILLNEED)"
            },
            candle_backend.model_type_label(),
            if candle_backend.is_gguf() {
                "GGUF"
            } else {
                "Safetensors"
            },
            candle_backend.shard_count()
        );
        print_spillover_summary(candle_backend.spillover_summary());

        return Ok((Arc::new(candle_backend), "candle-embedded"));
    }

    let engine = VeloceEngineBackend::new(config)?;
    if let Some(spill) = engine.spillover_summary() {
        print_spillover_summary(spill);
    }

    let timeout = engine.startup_timeout();
    let gpu_layers_note = match engine.effective_gpu_layers() {
        Some(0) => ", mod: --cpu (CPU+RAM)".to_string(),
        Some(n) => format!(", GPU katman sınırı: -n 0:{n}"),
        None => String::new(),
    };
    println!(
        "mistralrs motoruna bağlanılıyor ({}, zaman aşımı: {} sn{})...",
        engine.managed_base_url(),
        timeout.as_secs(),
        gpu_layers_note
    );
    engine.wait_until_ready(timeout).await?;
    Ok((Arc::new(engine), "velocers-engine"))
}

async fn run_terminal_chat(backend: Arc<dyn InferenceBackend>, model_id: &str) -> Result<()> {
    println!("VeloceRS Terminal Sohbet — Model: {model_id}");
    println!("Çıkmak için 'exit' veya 'quit' yazın (veya Ctrl+D).");
    println!("────────────────────────────────────────────────────");

    let stdin = io::stdin();
    let mut history: Vec<CanonicalMessage> = Vec::new();

    loop {
        print!("\n>>> ");
        io::stdout().flush()?;

        let mut line = String::new();
        let bytes = stdin.lock().read_line(&mut line)?;
        if bytes == 0 {
            break;
        }
        let prompt = line.trim();
        if prompt.is_empty() {
            continue;
        }
        if matches!(prompt, "exit" | "quit") {
            break;
        }

        history.push(CanonicalMessage {
            role: CanonicalRole::User,
            content: vec![CanonicalContentBlock::Text(prompt.to_string())],
        });

        let resp = chat_once(backend.as_ref(), model_id, &history).await?;
        let mut assistant_text = String::new();
        for block in &resp.content {
            if let CanonicalContentBlock::Text(t) = block {
                if !assistant_text.is_empty() {
                    assistant_text.push('\n');
                }
                assistant_text.push_str(t);
            }
        }

        println!("\n{assistant_text}");
        println!(
            "[tokens: in={} out={}]",
            resp.usage.input_tokens, resp.usage.output_tokens
        );

        history.push(CanonicalMessage {
            role: CanonicalRole::Assistant,
            content: resp.content,
        });
    }

    println!("\nOturum sonlandırıldı.");
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Scan {
            path,
            size_mb,
            json,
        } => {
            let profile = profiler::scan_hardware(&path, size_mb)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&profile)?);
            } else {
                profiler::print_summary(&profile);
            }
        }
        Commands::Init {
            path,
            size_mb,
            modality,
            nvme_gb,
            agent,
            port,
            backend,
            sync_agent_config,
            json,
        } => {
            let profile = profiler::scan_hardware(&path, size_mb)?;
            if !json {
                profiler::print_summary(&profile);
            }

            let prefs = match (modality, nvme_gb, agent) {
                (Some(m), Some(gb), Some(a)) => UserPreferences {
                    modality: m.into(),
                    nvme_quota_gb: gb,
                    agent: a.into(),
                },
                _ => {
                    let mut interactive = wizard::tui::run_wizard(&profile)?;
                    if let Some(m) = modality {
                        interactive.modality = m.into();
                    }
                    if let Some(gb) = nvme_gb {
                        interactive.nvme_quota_gb = gb;
                    }
                    if let Some(a) = agent {
                        interactive.agent = a.into();
                    }
                    interactive
                }
            };

            let plan = planner::allocator::select_best_model(&profile, &prefs)?;

            // Donanım profilindeki disk bilgisini kalıcı ProfileCache'e kaydet.
            let mount_point = profile
                .disk
                .mount_point
                .as_deref()
                .unwrap_or(profile.disk.target_path.as_path());
            let mut cache = ProfileCache::load_default();
            cache.upsert_mount(
                mount_point,
                profile.disk.file_system.clone(),
                None,
                Some((
                    profile.disk.sequential_block_size_bytes,
                    profile.disk.sequential_read_mb_s,
                )),
            );
            let _ = cache.save_default();

            // Seçilen model, önerilen arka uç ve GGUF eşlemesini `velocers serve` için kalıcı kaydet.
            let backend_override = backend.and_then(BackendArg::to_preferred_backend);
            let active_plan = ActivePlan::from_allocation_plan(&plan, port, backend_override);
            let saved_plan_path = active_plan.save_default().ok();

            // Faz 8 güvenlik katmanıyla tutarlı olması için kalıcı yerel API anahtarını yükle/üret.
            let api_key = bridge::security::load_or_create_persisted_api_key()
                .map(|(k, _)| k)
                .unwrap_or_else(|_| "velocers-local".to_string());

            let base_url = format!("http://127.0.0.1:{port}");
            let agent_config = bridge::config_gen::generate_agent_config_with_key(
                prefs.agent,
                &base_url,
                &active_plan.model_id,
                &api_key,
            );
            let synced_agent_path = if sync_agent_config {
                bridge::config_gen::sync_agent_config_file(
                    prefs.agent,
                    &base_url,
                    &active_plan.model_id,
                    &api_key,
                )?
            } else {
                None
            };

            if json {
                let output = serde_json::json!({
                    "profile": profile,
                    "plan": plan,
                    "active_plan": active_plan,
                    "agent_config": agent_config,
                    "synced_agent_config_path": synced_agent_path,
                });
                println!("{}", serde_json::to_string_pretty(&output)?);
            } else {
                planner::allocator::print_allocation_plan(&plan);
                bridge::config_gen::print_agent_config_with_key(
                    prefs.agent,
                    &base_url,
                    &active_plan.model_id,
                    &api_key,
                );
                if let Some(synced) = synced_agent_path {
                    println!(
                        "Ajan yapılandırması güncel API anahtarıyla eşitlendi: {}",
                        synced.display()
                    );
                }
                if let Some(plan_path) = saved_plan_path {
                    println!(
                        "Aktif plan kaydedildi: {} (motor: {}, model: {} — başlatmak için doğrudan `velocers serve` çalıştırabilirsiniz)",
                        plan_path.display(),
                        active_plan.preferred_backend,
                        active_plan.model_id
                    );
                }
            }
        }
        Commands::Run {
            model,
            weights,
            nvme_gb,
            chunk_size,
            internal_port,
            mistralrs_bin,
            mistralrs_url,
            llama_server_bin,
            llama_url,
            ctx_size,
            threads,
            moe_cpu_offload,
            kv_cache_type,
            isq,
            from_uqff,
            max_seqs,
            max_model_len,
            gpu_layers,
            startup_timeout,
            backend,
            mock,
        } => {
            let saved = ActivePlan::load_default();
            let effective_backend = resolve_effective_backend(
                backend,
                weights.as_deref(),
                model.as_deref(),
                saved.as_ref().map(|(_, p)| p),
            );
            let pref_backend = effective_backend
                .to_preferred_backend()
                .unwrap_or(PreferredBackend::Auto);
            let effective_model = model
                .clone()
                .or_else(|| {
                    saved
                        .as_ref()
                        .map(|(_, p)| p.model_for_backend(pref_backend).to_string())
                })
                .unwrap_or_else(|| DEFAULT_MODEL_ID.to_string());
            if let Some((ref path, ref p)) = saved
                && model.is_none()
            {
                println!(
                    "Aktif plan yüklendi: {} (model: {}, motor: {})",
                    path.display(),
                    effective_model,
                    effective_backend
                        .to_preferred_backend()
                        .unwrap_or(p.preferred_backend)
                );
            }
            let effective_nvme_gb = nvme_gb
                .or_else(|| saved.as_ref().map(|(_, p)| p.nvme_quota_gb))
                .unwrap_or(DEFAULT_NVME_GB);
            let effective_uqff =
                from_uqff.or_else(|| saved.as_ref().and_then(|(_, p)| p.from_uqff.clone()));

            let cfg = build_engine_config(
                effective_model.clone(),
                weights,
                effective_nvme_gb,
                chunk_size,
                internal_port,
                mistralrs_bin,
                mistralrs_url,
                isq,
                effective_uqff,
                max_seqs.unwrap_or(2),
                max_model_len,
                gpu_layers,
                startup_timeout,
            )?;
            let llama_opts = LlamaCliOpts {
                bin: llama_server_bin,
                url: llama_url,
                ctx_size,
                threads,
                moe_cpu_offload,
                kv_cache_type,
                parallel_slots: max_seqs.unwrap_or(DEFAULT_LLAMACPP_PARALLEL_SLOTS),
            };
            let (engine_backend, _label) =
                init_backend(effective_backend, mock, cfg, llama_opts).await?;
            run_terminal_chat(engine_backend, &effective_model).await?;
        }
        Commands::Serve {
            host,
            port,
            model,
            weights,
            nvme_gb,
            chunk_size,
            internal_port,
            mistralrs_bin,
            mistralrs_url,
            llama_server_bin,
            llama_url,
            ctx_size,
            threads,
            moe_cpu_offload,
            kv_cache_type,
            isq,
            from_uqff,
            max_seqs,
            max_model_len,
            gpu_layers,
            startup_timeout,
            backend,
            mock,
            agent,
            ui_dir,
            api_key,
            no_auth,
            sync_agent_config,
        } => {
            let saved = ActivePlan::load_default();
            let effective_backend = resolve_effective_backend(
                backend,
                weights.as_deref(),
                model.as_deref(),
                saved.as_ref().map(|(_, p)| p),
            );
            let pref_backend = effective_backend
                .to_preferred_backend()
                .unwrap_or(PreferredBackend::Auto);
            let effective_port = port
                .or_else(|| saved.as_ref().map(|(_, p)| p.port))
                .unwrap_or(DEFAULT_PORT);
            // Non-loopback bind ve non-loopback --no-auth kullanımını motor başlatmadan önce reddet.
            let bind_addr =
                bridge::security::parse_and_validate_bind_addr(&host, effective_port, no_auth)?;
            let effective_model = model
                .clone()
                .or_else(|| {
                    saved
                        .as_ref()
                        .map(|(_, p)| p.model_for_backend(pref_backend).to_string())
                })
                .unwrap_or_else(|| DEFAULT_MODEL_ID.to_string());
            let effective_nvme_gb = nvme_gb
                .or_else(|| saved.as_ref().map(|(_, p)| p.nvme_quota_gb))
                .unwrap_or(DEFAULT_NVME_GB);
            let effective_uqff =
                from_uqff.or_else(|| saved.as_ref().and_then(|(_, p)| p.from_uqff.clone()));
            let effective_agent = agent
                .map(Into::into)
                .or_else(|| saved.as_ref().map(|(_, p)| p.agent));
            if let Some((ref path, ref p)) = saved
                && model.is_none()
            {
                println!(
                    "Aktif plan yüklendi: {} (model: {}, motor: {}, ajan: {})",
                    path.display(),
                    effective_model,
                    effective_backend
                        .to_preferred_backend()
                        .unwrap_or(p.preferred_backend),
                    effective_agent.unwrap_or(p.agent)
                );
            }

            let cfg = build_engine_config(
                effective_model.clone(),
                weights,
                effective_nvme_gb,
                chunk_size,
                internal_port,
                mistralrs_bin,
                mistralrs_url,
                isq,
                effective_uqff,
                max_seqs.unwrap_or(2),
                max_model_len,
                gpu_layers,
                startup_timeout,
            )?;
            let llama_opts = LlamaCliOpts {
                bin: llama_server_bin,
                url: llama_url,
                ctx_size,
                threads,
                moe_cpu_offload,
                kv_cache_type,
                parallel_slots: max_seqs.unwrap_or(DEFAULT_LLAMACPP_PARALLEL_SLOTS),
            };
            let (engine_backend, label) =
                init_backend(effective_backend, mock, cfg, llama_opts).await?;
            let effective_api_key = api_key.or_else(|| {
                std::env::var("VELOCERS_API_KEY")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
            });

            if sync_agent_config && let Some(target_agent) = effective_agent {
                let key_for_sync = if no_auth {
                    "velocers-local".to_string()
                } else if let Some(ref k) = effective_api_key {
                    k.clone()
                } else {
                    bridge::security::load_or_create_persisted_api_key()?.0
                };
                let base_url = if bind_addr.ip().is_ipv6() {
                    format!("http://[{}]:{effective_port}", bind_addr.ip())
                } else {
                    format!("http://{host}:{effective_port}")
                };
                if let Some(synced) = bridge::config_gen::sync_agent_config_file(
                    target_agent,
                    &base_url,
                    &effective_model,
                    &key_for_sync,
                )? {
                    println!(
                        "Ajan yapılandırması güncel API anahtarıyla eşitlendi: {}",
                        synced.display()
                    );
                }
            }

            bridge::serve_with_backend(
                &host,
                effective_port,
                &effective_model,
                engine_backend,
                label,
                effective_agent,
                ui_dir,
                effective_api_key,
                no_auth,
            )
            .await?;
        }
        Commands::Bench {
            path,
            size_mb,
            chunk_sizes,
            direct_io,
            mmap_mode,
            json,
        } => {
            let parsed_chunks = parse_chunk_sizes(&chunk_sizes)?;
            let mode = match (direct_io, mmap_mode) {
                (true, false) => BenchMode::DirectIo,
                (false, true) => BenchMode::Mmap,
                _ => BenchMode::Both,
            };
            let cfg = BenchConfig {
                path,
                size_mb,
                chunk_sizes: parsed_chunks,
                mode,
            };
            let report = run_benchmark(&cfg)?;
            let saved_cache_path = save_report_to_cache(&report).ok();

            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print_bench_report(&report);
                if let Some(cache_path) = saved_cache_path {
                    println!(
                        "Donanım profili önbelleğe kaydedildi: {}",
                        cache_path.display()
                    );
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_saved_plan(pref: PreferredBackend) -> ActivePlan {
        ActivePlan {
            version: 2,
            model_id: "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_M".into(),
            model_name: "Qwen3-Coder-30B-A3B".into(),
            preferred_backend: pref,
            gguf_repo_id: Some("unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_M".into()),
            from_uqff: None,
            nvme_quota_gb: 50,
            agent: AgentTarget::JCode,
            port: 8080,
            context_tokens: 16_384,
            saved_unix_secs: 1_700_000_000,
        }
    }

    #[test]
    fn resolve_effective_backend_honors_saved_plan_and_explicit_overrides() {
        let saved = sample_saved_plan(PreferredBackend::Llamacpp);
        assert_eq!(
            resolve_effective_backend(BackendArg::Auto, None, None, Some(&saved)),
            BackendArg::Llamacpp
        );
        assert_eq!(
            resolve_effective_backend(BackendArg::Mistralrs, None, None, Some(&saved)),
            BackendArg::Mistralrs
        );
        assert_eq!(
            resolve_effective_backend(BackendArg::Auto, None, None, None),
            BackendArg::Auto
        );
    }
}
