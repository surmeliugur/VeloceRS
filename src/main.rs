use std::io::{self, BufRead, IsTerminal, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};

use velocers::bridge::agent_launcher::{
    agent_binary_name, agent_install_hint, build_agent_launch_spec, choose_default_agent,
    default_serve_log_path, detect_installed_agents, detect_llama_server, find_binary,
    install_jcode_official, official_jcode_install_command, open_private_serve_log,
    probe_running_velocers, read_tail_lines,
};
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
use velocers::hub::{
    HfHubClient, RemoteGgufInspection, analyze_fit_for_hardware, select_best_gguf_file,
};
use velocers::i18n::{self, CliLang, t};
use velocers::planner::{
    self, ActivePlan, AgentTarget, Modality, PreferredBackend, UserPreferences,
};
use velocers::profiler::{
    self, DiskBenchmark, DiskTier, HardwareProfile, cache::ProfileCache, format_gib,
};
use velocers::wizard;

const DEFAULT_MODEL_ID: &str = "Qwen/Qwen3-30B-A3B";
const DEFAULT_PORT: u16 = 8080;
const DEFAULT_NVME_GB: u64 = 200;

#[derive(Debug, Clone, Copy, ValueEnum, PartialEq, Eq)]
enum LangArg {
    En,
    Tr,
}

impl From<LangArg> for CliLang {
    fn from(value: LangArg) -> Self {
        match value {
            LangArg::En => Self::En,
            LangArg::Tr => Self::Tr,
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "velocers",
    version,
    about = "Zero-Python, hardware-aware local LLM engine & NVMe Virtual-RAM orchestrator (use --lang en|tr)"
)]
struct Cli {
    /// CLI output language (en or tr; overrides VELOCERS_LANG and saved preference)
    #[arg(long, global = true, value_enum)]
    lang: Option<LangArg>,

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

fn resolve_effective_model(
    cli_model: Option<&str>,
    cli_weights: Option<&std::path::Path>,
    saved: Option<&ActivePlan>,
    pref_backend: PreferredBackend,
) -> String {
    if let Some(m) = cli_model.map(str::trim).filter(|s| !s.is_empty()) {
        return m.to_string();
    }
    if let Some(path) = cli_weights {
        if let Some(stem) = path.file_stem().and_then(|s| s.to_str())
            && !stem.is_empty()
        {
            return stem.to_string();
        }
        if let Some(name) = path.file_name().and_then(|s| s.to_str())
            && !name.is_empty()
        {
            return name.to_string();
        }
        return path.display().to_string();
    }
    if let Some(plan) = saved {
        return plan.model_for_backend(pref_backend).to_string();
    }
    DEFAULT_MODEL_ID.to_string()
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

        /// Planlayıcı NVMe taşma bütçesi ve uygulama düzeyinde LRU mmap çalışma-seti bütçesi (GB; 0 = NVMe katmanını devre dışı bırakır, model fiziksel RAM/VRAM'e sığmalıdır)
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

        /// JCode seçili ve kurulu değilse resmi yükleyiciyle otomatik kurulum onayı ver
        #[arg(long)]
        install_jcode: bool,

        /// Çıktıyı JSON biçiminde yazdır
        #[arg(long)]
        json: bool,
    },
    /// VeloceRS köprüsünü (gerekirse) başlatır, ajan ayarlarını eşitler ve seçili kodlama ajanını doğrudan açar
    Code {
        /// Açılacak kodlama ajanı (verilmezse aktif plan veya kurulu ajanlar arasından otomatik seçilir)
        #[arg(long, value_enum)]
        agent: Option<AgentArg>,

        /// Çalıştırılacak model kimliği (verilmezse `~/.config/velocers/active_plan.json` kullanılır)
        #[arg(short, long)]
        model: Option<String>,

        /// Yerel `.gguf`, `.safetensors` veya `.uqff` ağırlık dosyası
        #[arg(long)]
        weights: Option<PathBuf>,

        /// Çıkarım motoru seçimi
        #[arg(long, value_enum, default_value_t = BackendArg::Auto)]
        backend: BackendArg,

        /// Yerel köprü dinleme adresi (yalnızca loopback)
        #[arg(long, default_value = "127.0.0.1")]
        host: String,

        /// Yerel köprü port numarası (verilmezse kayıtlı plandan veya 8080'den okunur)
        #[arg(short, long)]
        port: Option<u16>,

        /// NVMe mmap çalışma-seti bütçesi (GB; 0 = NVMe katmanını devre dışı bırakır, model fiziksel RAM/VRAM'e sığmalıdır)
        #[arg(long)]
        nvme_gb: Option<u64>,

        /// `llama-server` bağlam penceresi boyutu (`-c`)
        #[arg(long)]
        ctx_size: Option<usize>,

        /// GPU VRAM'e yüklenecek katman sayısı
        #[arg(long)]
        gpu_layers: Option<usize>,

        /// Köprü başlangıç bekleme süresi (saniye)
        #[arg(long, default_value_t = DEFAULT_STARTUP_TIMEOUT_SECS)]
        startup_timeout: u64,

        /// Gerçek motor yerine test amaçlı sahte (mock) arka ucu kullan
        #[arg(long)]
        mock: bool,

        /// Loopback üzerinde API anahtarı doğrulamasını kapat
        #[arg(long)]
        no_auth: bool,

        /// Yerel API anahtarı (verilmezse `VELOCERS_API_KEY` veya `~/.config/velocers/api_key` kullanılır)
        #[arg(long)]
        api_key: Option<String>,

        /// Köprü kapalıysa arka planda otomatik başlatma
        #[arg(long)]
        no_autostart: bool,

        /// JCode seçili ve kurulu değilse resmi yükleyiciyle kurulum onayı ver
        #[arg(long)]
        install_jcode: bool,

        /// Ajana doğrudan iletilecek ek argümanlar (`--` sonrasında)
        #[arg(last = true)]
        agent_args: Vec<String>,
    },
    /// Seçilen modeli doğrudan terminal sohbetinde çalıştırır
    Run {
        /// Çalıştırılacak model kimliği (verilmezse `~/.config/velocers/active_plan.json` kullanılır)
        #[arg(short, long)]
        model: Option<String>,

        /// NVMe mmap havuzu için `.safetensors` veya `.uqff` ağırlık dosyası
        #[arg(long)]
        weights: Option<PathBuf>,

        /// Uygulama düzeyinde LRU mmap çalışma-seti bütçesi (GB; 0 = NVMe katmanını devre dışı bırakır, model fiziksel RAM/VRAM'e sığmalıdır)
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

        /// `llama-server` VRAM MoE uzman önbelleği (MiB; `0` kapatır ve otomatik host/CPU share'i de kapatır; `< toplam VRAM` olmalı; `--llama-url` ile uygulanmaz)
        #[arg(long)]
        moe_cache_mib: Option<usize>,

        /// `llama-server` Host RAM MoE önbellek katmanı (MiB; etkin `--moe-cache-mib > 0` gerektirir; `0` yalnızca host katmanını kapatır; `< kullanılabilir RAM` olmalı; `--llama-url` ile uygulanmaz)
        #[arg(long)]
        moe_cache_host_mib: Option<usize>,

        /// `llama-server` VRAM önbellek ıskalarının CPU'da paralel hesaplanacak oranı (`0.0..=1.0`; etkin `--moe-cache-mib > 0` gerektirir; `0.0` kapatır; `--llama-url` ile uygulanmaz)
        #[arg(long)]
        moe_cache_cpu_share: Option<f32>,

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

        /// Uygulama düzeyinde LRU mmap çalışma-seti bütçesi (GB; 0 = NVMe katmanını devre dışı bırakır, model fiziksel RAM/VRAM'e sığmalıdır)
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

        /// `llama-server` VRAM MoE uzman önbelleği (MiB; `0` kapatır ve otomatik host/CPU share'i de kapatır; `< toplam VRAM` olmalı; `--llama-url` ile uygulanmaz)
        #[arg(long)]
        moe_cache_mib: Option<usize>,

        /// `llama-server` Host RAM MoE önbellek katmanı (MiB; etkin `--moe-cache-mib > 0` gerektirir; `0` yalnızca host katmanını kapatır; `< kullanılabilir RAM` olmalı; `--llama-url` ile uygulanmaz)
        #[arg(long)]
        moe_cache_host_mib: Option<usize>,

        /// `llama-server` VRAM önbellek ıskalarının CPU'da paralel hesaplanacak oranı (`0.0..=1.0`; etkin `--moe-cache-mib > 0` gerektirir; `0.0` kapatır; `--llama-url` ile uygulanmaz)
        #[arg(long)]
        moe_cache_cpu_share: Option<f32>,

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
    /// HuggingFace Hub üzerinde model (varsayılan olarak GGUF) arar
    Search {
        /// Arama sorgusu (ör. qwen3, gpt-oss, gemma, llama)
        query: String,

        /// Listelenecek en fazla sonuç sayısı
        #[arg(short, long, default_value_t = 10)]
        limit: usize,

        /// GGUF dışı (safetensors vb.) depoları da dahil et
        #[arg(long)]
        all: bool,

        /// Çıktıyı JSON biçiminde yazdır
        #[arg(long)]
        json: bool,
    },
    /// Tam dosyayı indirmeden HTTP-Range ile uzak GGUF başlığını analiz edip donanım uyum raporu çıkarır
    Inspect {
        /// HuggingFace depo kimliği (ör. ggml-org/gpt-oss-20b-GGUF)
        repo_id: String,

        /// İncelenecek belirli GGUF dosyası (verilmezse en uygun tek-dosya kuantizasyon seçilir)
        #[arg(short, long)]
        file: Option<String>,

        /// Model için ayrılan NVMe disk kotası (GB)
        #[arg(long, default_value_t = 30)]
        nvme_gb: u64,

        /// Hesaplanacak KV-Cache bağlam penceresi (token)
        #[arg(long, default_value_t = 16_384)]
        ctx_size: usize,

        /// Önbellekteki disk hızını eşleştirmek için hedef dizin
        #[arg(long, default_value = ".")]
        path: PathBuf,

        /// Çıktıyı JSON biçiminde yazdır
        #[arg(long)]
        json: bool,
    },
    /// Seçilen uzak GGUF modelini sürdürülür (.part resume) ve atomik olarak indirir
    Pull {
        /// HuggingFace depo kimliği (ör. ggml-org/gpt-oss-20b-GGUF)
        repo_id: String,

        /// İndirilecek belirli GGUF dosyası (verilmezse en uygun tek-dosya kuantizasyon seçilir)
        #[arg(short, long)]
        file: Option<String>,

        /// İndirme hedef dizini (verilmezse ./models veya aktif çalışma dizini)
        #[arg(short, long, default_value = ".")]
        dir: PathBuf,

        /// İndirme öncesi donanım kontrolünde kullanılacak NVMe disk kotası (GB)
        #[arg(long, default_value_t = 30)]
        nvme_gb: u64,

        /// İndirme öncesi HTTP-Range başlık analizini atla
        #[arg(long)]
        skip_inspect: bool,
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

fn quick_hardware_profile(target_dir: &std::path::Path) -> Result<(HardwareProfile, bool)> {
    let (cpu, memory) = profiler::system::detect_cpu_and_memory()?;
    let (gpus, gpu_fallback_reason) = profiler::system::detect_gpus();
    let disk_meta = profiler::system::find_disk_metadata(target_dir);
    let cache = ProfileCache::load_default();
    let cached = cache.lookup_for_path(target_dir);
    let (seq_mb_s, block_size, mount_point, fs_name, from_cache, fallback_note) = match cached {
        Some(m) => {
            let speed = m.optimal_direct_mb_s.or(m.optimal_mmap_mb_s).unwrap_or(0.0);
            let blk = m
                .optimal_direct_chunk_bytes
                .or(m.optimal_mmap_chunk_bytes)
                .unwrap_or(256 * 1024);
            let note = if speed <= 0.0 {
                Some(
                    "Disk hızı önbellekte bulunamadı; doğru NVMe akış tahmini için `velocers scan` çalıştırın."
                        .to_string(),
                )
            } else {
                None
            };
            (
                speed,
                blk,
                Some(m.mount_point.clone()).or_else(|| disk_meta.mount_point.clone()),
                m.file_system
                    .clone()
                    .or_else(|| disk_meta.file_system.clone()),
                speed > 0.0,
                note,
            )
        }
        None => (
            0.0,
            256 * 1024,
            disk_meta.mount_point.clone(),
            disk_meta.file_system.clone(),
            false,
            Some(
                "Disk hızı ölçülmedi; doğru NVMe akış tahmini için `velocers scan` çalıştırın."
                    .to_string(),
            ),
        ),
    };
    let profile = HardwareProfile {
        timestamp_unix_secs: 0,
        cpu,
        memory,
        gpus,
        gpu_fallback_reason,
        disk: DiskBenchmark {
            target_path: target_dir.to_path_buf(),
            mount_point,
            file_system: fs_name,
            disk_kind: disk_meta.disk_kind,
            total_space_bytes: disk_meta.total_space_bytes,
            available_space_bytes: disk_meta.available_space_bytes,
            test_file_size_bytes: 0,
            sequential_block_size_bytes: block_size,
            random_block_size_bytes: 4096,
            direct_io_used: false,
            fallback_note,
            sequential_write_mb_s: None,
            sequential_read_mb_s: seq_mb_s,
            random_read_mb_s: 0.0,
            tier: DiskTier::from_bandwidth_mb_s(seq_mb_s),
        },
    };
    Ok((profile, from_cache))
}

fn print_inspection_report(
    inspection: &RemoteGgufInspection,
    fit: &velocers::hub::DynamicModelAssessment,
    profile: &HardwareProfile,
    disk_from_cache: bool,
) {
    let h = &inspection.header;
    let lang = i18n::current_lang();
    println!(
        "{}",
        t(
            "VeloceRS Remote GGUF Inspection (HTTP-Range)",
            "VeloceRS Uzak GGUF Analizi (HTTP-Range)",
        )
    );
    println!("────────────────────────────────────────────────────────────");
    println!(
        "  {} : {} / {}",
        t("Repo / File      ", "Depo / Dosya     "),
        inspection.repo_id,
        inspection.filename
    );
    println!(
        "  {} : {:.1} KiB ({}: {})",
        t("Header Fetched   ", "Başlık Okuma     "),
        inspection.bytes_fetched_for_header as f64 / 1024.0,
        t("total file", "toplam dosya"),
        format_gib(inspection.total_file_size_bytes)
    );
    println!(
        "  {} : {} | {} | v{} | {}",
        t("Arch / Format    ", "Mimari / Format  "),
        h.architecture,
        h.dominant_quantization,
        h.version,
        if h.is_moe {
            match lang {
                CliLang::En => format!(
                    "MoE ({} experts, {} active/tok)",
                    h.expert_count.unwrap_or(0),
                    h.expert_used_count.unwrap_or(0)
                ),
                CliLang::Tr => format!(
                    "MoE ({} uzman, token başına {} aktif)",
                    h.expert_count.unwrap_or(0),
                    h.expert_used_count.unwrap_or(0)
                ),
            }
        } else {
            "Dense".to_string()
        }
    );
    if let Some(ref name) = h.model_name {
        println!("  {} : {name}", t("Model Name       ", "Model Adı        "));
    }
    println!(
        "  {} : {} | {}: {} | {}: {}",
        t("Layers / Context ", "Katman / Bağlam  "),
        h.block_count.unwrap_or(0),
        t("max ctx", "maks bağlam"),
        h.context_length
            .map(|c| c.to_string())
            .unwrap_or_else(|| "?".to_string()),
        t("tool calling", "araç çağrısı"),
        if h.supports_tool_calling {
            t("Yes", "Evet")
        } else {
            t("Unclear", "Belirsiz")
        }
    );
    println!(
        "  {} : Embd/LM {} | Attn {} | Router/Norm {} | MoE/MLP {}",
        t("Tensor Split     ", "Tensör Dağılımı  "),
        format_gib(h.tiers.embedding_and_lm_head_bytes),
        format_gib(h.tiers.attention_bytes),
        format_gib(h.tiers.norm_and_router_bytes),
        format_gib(h.tiers.moe_expert_bytes + h.tiers.dense_mlp_bytes)
    );
    println!("────────────────────────────────────────────────────────────");
    let disk_note = if disk_from_cache {
        match lang {
            CliLang::En => format!("{:.0} MB/s (cached)", profile.disk.sequential_read_mb_s),
            CliLang::Tr => format!(
                "{:.0} MB/s (önbellekten)",
                profile.disk.sequential_read_mb_s
            ),
        }
    } else {
        match lang {
            CliLang::En => format!(
                "{:.0} MB/s (estimated; run `velocers bench` to measure)",
                profile.disk.sequential_read_mb_s
            ),
            CliLang::Tr => format!(
                "{:.0} MB/s (tahmini; kesin ölçüm için `velocers bench`)",
                profile.disk.sequential_read_mb_s
            ),
        }
    };
    println!(
        "  {} : {}",
        t("Fit Verdict      ", "Donanım Kararı   "),
        fit.verdict.label()
    );
    println!(
        "  {} : VRAM {} | RAM {} | {}: {}",
        t("Placement Plan   ", "Yerleşim Planı   "),
        format_gib(fit.vram_allocated_bytes),
        format_gib(fit.ram_allocated_bytes),
        t("NVMe spill", "NVMe taşma"),
        format_gib(fit.nvme_spillover_bytes)
    );
    println!(
        "  KV-Cache ({} tok) : {} (Q8_0) | {}: {}",
        fit.ctx_size,
        format_gib(fit.kv_cache_bytes),
        t("Disk speed", "Disk hızı"),
        disk_note
    );
    println!(
        "  {} : {} | {} (-ngl): {} | MoE CPU offload: {}",
        t("Recommended      ", "Önerilen Motor   "),
        fit.recommended_backend,
        t("GPU layers", "GPU katman"),
        fit.recommended_gpu_layers,
        if fit.moe_cpu_offload {
            t("Yes", "Evet")
        } else {
            t("No", "Hayır")
        }
    );
    println!(
        "  {} : ~{:.1} tok/s ({})",
        t("Estimated Speed  ", "Tahmini Hız      "),
        fit.estimated_decode_tps,
        t("bandwidth bound", "bant genişliği sınırı")
    );
    for note in &fit.notes {
        println!("  • {note}");
    }
}

fn print_spillover_summary(spill: &velocers::engine::nvme_pool::SpilloverSummary) {
    let lang = i18n::current_lang();
    println!(
        "{}",
        t(
            "NVMe Virtual RAM Pool Summary",
            "NVMe Sanal RAM Havuzu Özeti"
        )
    );
    println!("────────────────────────────────────────────────────");
    println!(
        "  {} : {} ({} {})",
        t("Active mmap Slab", "Aktif mmap Blok "),
        format_chunk_size(spill.slab_bytes),
        spill.total_layer_count,
        t("layers/tensors total", "katman/tensör toplam")
    );
    println!(
        "  {} : {} | {}: {}",
        t("Model Size      ", "Model Boyutu    "),
        format_gib(spill.total_model_bytes),
        t("Physical VRAM+RAM", "Fiziksel VRAM+RAM"),
        format_gib(spill.physical_vram_plus_ram_bytes)
    );
    if spill.nvme_spillover_bytes > 0 {
        match lang {
            CliLang::En => println!(
                "  NVMe Spillover   : {} ({}/{} layers streamed from NVMe)",
                format_gib(spill.nvme_spillover_bytes),
                spill.spillover_layer_count,
                spill.total_layer_count
            ),
            CliLang::Tr => println!(
                "  NVMe Taşma       : {} ({}/{} katman NVMe üzerinden akacak)",
                format_gib(spill.nvme_spillover_bytes),
                spill.spillover_layer_count,
                spill.total_layer_count
            ),
        }
    } else {
        println!(
            "  {}",
            t(
                "NVMe Spillover   : 0.00 GiB (model fits within physical VRAM + RAM)",
                "NVMe Taşma       : 0.00 GiB (model fiziksel VRAM + RAM sınırına sığıyor)",
            )
        );
    }
}

struct LlamaCliOpts {
    bin: String,
    url: Option<String>,
    ctx_size: usize,
    threads: Option<usize>,
    moe_cpu_offload: Option<bool>,
    moe_cache_mib: Option<usize>,
    moe_cache_host_mib: Option<usize>,
    moe_cache_cpu_share: Option<f32>,
    kv_cache_type: String,
    parallel_slots: usize,
}

fn build_restart_spec_for_llama(cfg: &LlamaCppConfig) -> bridge::runtime::BackendRestartSpec {
    if let Some(ref url) = cfg.external_url {
        return bridge::runtime::BackendRestartSpec::NonRestartable {
            reason: format!(
                "Harici llama.cpp sunucusu ({url}) VeloceRS tarafından yönetilmiyor; otomatik geri yüklenemez."
            ),
        };
    }
    bridge::runtime::BackendRestartSpec::LlamaCpp(Box::new(cfg.clone()))
}

fn build_restart_spec_for_mistralrs(cfg: &EngineConfig) -> bridge::runtime::BackendRestartSpec {
    if let Some(ref url) = cfg.external_url {
        return bridge::runtime::BackendRestartSpec::NonRestartable {
            reason: format!(
                "Harici mistralrs sunucusu ({url}) VeloceRS tarafından yönetilmiyor; otomatik geri yüklenemez."
            ),
        };
    }
    bridge::runtime::BackendRestartSpec::MistralRs(Box::new(cfg.clone()))
}

async fn init_backend(
    backend_mode: BackendArg,
    mock: bool,
    config: EngineConfig,
    llama_opts: LlamaCliOpts,
) -> Result<(
    Arc<dyn InferenceBackend>,
    &'static str,
    bridge::runtime::BackendRestartSpec,
)> {
    if mock || backend_mode == BackendArg::Mock {
        return Ok((
            Arc::new(MockBackend::new(config.model_id)),
            "mock",
            bridge::runtime::BackendRestartSpec::KeepInMemory,
        ));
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
        let detected_available_ram_bytes = profiler::system::detect_cpu_and_memory()
            .ok()
            .map(|(_, mem)| mem.available_bytes)
            .filter(|&bytes| bytes > 0);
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
            available_ram_bytes: detected_available_ram_bytes,
            moe_cpu_offload: llama_opts.moe_cpu_offload,
            moe_cache_mib: llama_opts.moe_cache_mib,
            moe_cache_host_mib: llama_opts.moe_cache_host_mib,
            moe_cache_cpu_share: llama_opts.moe_cache_cpu_share,
            capabilities_override: None,
            capability_probe_error_override: None,
            flash_attn: true,
            kv_cache_type: llama_opts.kv_cache_type,
            parallel_slots: llama_opts.parallel_slots,
            startup_timeout_secs: config.startup_timeout_secs,
            max_oom_retries: config.max_oom_retries,
            plan: config.plan,
        };
        let restart_spec = build_restart_spec_for_llama(&llama_cfg);
        let backend = LlamaCppManagedBackend::spawn_from_config(llama_cfg)?;
        if let Some(spill) = backend.spillover_summary() {
            print_spillover_summary(spill);
        }
        let timeout = backend.startup_timeout();
        if let Some(notice) = backend.external_url_notice() {
            println!(
                "{} ({}, {}: {} s)...",
                t(
                    "Connecting to external llama.cpp server",
                    "Harici llama.cpp sunucusuna bağlanılıyor",
                ),
                backend.base_url(),
                t("timeout", "zaman aşımı"),
                timeout.as_secs(),
            );
            println!("  {}: {notice}", t("Note", "Not"));
        } else {
            let cache_note = if backend.moe_cache_mib() > 0 {
                let host_note = if backend.moe_cache_host_mib() > 0 {
                    format!(", host tier: {} MiB", backend.moe_cache_host_mib())
                } else {
                    String::new()
                };
                format!(
                    ", MoE VRAM cache: {} MiB{host_note}, CPU share: {:.2}",
                    backend.moe_cache_mib(),
                    backend.moe_cache_cpu_share()
                )
            } else {
                String::new()
            };
            println!(
                "{} ({}, -ngl {}, MoE CPU offload: {}{cache_note}, {}: {} s)...",
                t(
                    "Connecting to llama.cpp engine",
                    "llama.cpp motoruna bağlanılıyor",
                ),
                backend.base_url(),
                backend.effective_gpu_layers(),
                backend.moe_cpu_offload_active(),
                t("timeout", "zaman aşımı"),
                timeout.as_secs(),
            );
        }
        backend.wait_until_ready(timeout).await?;
        return Ok((Arc::new(backend), "llamacpp-moe", restart_spec));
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

        let restart_spec = bridge::runtime::BackendRestartSpec::Candle(candle_cfg.clone());
        let candle_backend = CandleEmbeddedBackend::load(candle_cfg)?;
        println!(
            "{}",
            t(
                "VeloceRS Embedded Single-Binary Candle + NVMe Engine Ready",
                "VeloceRS Gömülü Tek-Binary Candle + NVMe Motoru Hazır",
            )
        );
        println!("────────────────────────────────────────────────────");
        println!(
            "  {} : {}",
            t("Compute Device   ", "Hesaplama Cihazı "),
            candle_backend.device_label()
        );
        println!(
            "  {} : {} [{} / {}] ({} {})",
            t("Arch / Format    ", "Mimari / Format  "),
            if candle_backend.is_moe() {
                t(
                    "Sparse MoE (Rayon multi-core + active experts only from NVMe)",
                    "Seyrek MoE (Rayon çok-çekirdek + yalnızca aktif uzmanlar NVMe'den akar)",
                )
            } else {
                t(
                    "Dense Layer Streaming (Lookahead MADV_WILLNEED)",
                    "Dense Katman Akışı (Lookahead MADV_WILLNEED)",
                )
            },
            candle_backend.model_type_label(),
            if candle_backend.is_gguf() {
                "GGUF"
            } else {
                "Safetensors"
            },
            candle_backend.shard_count(),
            t("shards", "parça")
        );
        print_spillover_summary(candle_backend.spillover_summary());

        return Ok((Arc::new(candle_backend), "candle-embedded", restart_spec));
    }

    let restart_spec = build_restart_spec_for_mistralrs(&config);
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
        "{} ({}, {}: {} s{gpu_layers_note})...",
        t(
            "Connecting to mistralrs engine",
            "mistralrs motoruna bağlanılıyor",
        ),
        engine.managed_base_url(),
        t("timeout", "zaman aşımı"),
        timeout.as_secs(),
    );
    engine.wait_until_ready(timeout).await?;
    Ok((Arc::new(engine), "velocers-engine", restart_spec))
}

struct ManagedServeChild {
    child: Child,
}

impl Drop for ManagedServeChild {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[derive(Debug, Clone)]
struct AutostartServeOptions {
    host: String,
    port: u16,
    model: Option<String>,
    weights: Option<PathBuf>,
    backend: BackendArg,
    nvme_gb: Option<u64>,
    ctx_size: Option<usize>,
    gpu_layers: Option<usize>,
    startup_timeout: u64,
    mock: bool,
    no_auth: bool,
    api_key: Option<String>,
}

fn build_autostart_serve_args(opts: &AutostartServeOptions) -> Vec<String> {
    let mut args = vec![
        "serve".to_string(),
        "--host".to_string(),
        opts.host.clone(),
        "--port".to_string(),
        opts.port.to_string(),
        "--startup-timeout".to_string(),
        opts.startup_timeout.to_string(),
    ];
    if let Some(ref model) = opts.model {
        args.push("--model".to_string());
        args.push(model.clone());
    }
    if let Some(ref weights) = opts.weights {
        args.push("--weights".to_string());
        args.push(weights.to_string_lossy().into_owned());
    }
    match opts.backend {
        BackendArg::Auto => {}
        BackendArg::Candle => {
            args.push("--backend".to_string());
            args.push("candle".to_string());
        }
        BackendArg::Llamacpp => {
            args.push("--backend".to_string());
            args.push("llamacpp".to_string());
        }
        BackendArg::Mistralrs => {
            args.push("--backend".to_string());
            args.push("mistralrs".to_string());
        }
        BackendArg::Mock => {
            args.push("--backend".to_string());
            args.push("mock".to_string());
        }
    }
    if let Some(gb) = opts.nvme_gb {
        args.push("--nvme-gb".to_string());
        args.push(gb.to_string());
    }
    if let Some(ctx) = opts.ctx_size {
        args.push("--ctx-size".to_string());
        args.push(ctx.to_string());
    }
    if let Some(ngl) = opts.gpu_layers {
        args.push("--gpu-layers".to_string());
        args.push(ngl.to_string());
    }
    if opts.mock {
        args.push("--mock".to_string());
    }
    if opts.no_auth {
        args.push("--no-auth".to_string());
    }
    // Güvenlik: API anahtarı hiçbir zaman child process argv (`--api-key`) üzerinden aktarılmaz;
    // `build_autostart_serve_env` ile `VELOCERS_API_KEY` ortam değişkeni olarak verilir.
    args
}

fn build_autostart_serve_env(opts: &AutostartServeOptions) -> Vec<(String, String)> {
    if opts.no_auth {
        return Vec::new();
    }
    match opts.api_key.as_deref() {
        Some(key) if !key.trim().is_empty() => {
            vec![("VELOCERS_API_KEY".to_string(), key.to_string())]
        }
        _ => Vec::new(),
    }
}

async fn run_terminal_chat(backend: Arc<dyn InferenceBackend>, model_id: &str) -> Result<()> {
    println!(
        "{} — Model: {model_id}",
        t("VeloceRS Terminal Chat", "VeloceRS Terminal Sohbet")
    );
    println!(
        "{}",
        t(
            "Type 'exit' or 'quit' to leave (or press Ctrl+D).",
            "Çıkmak için 'exit' veya 'quit' yazın (veya Ctrl+D).",
        )
    );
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

    println!("\n{}", t("Session ended.", "Oturum sonlandırıldı."));
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let explicit_lang: Option<CliLang> = cli.lang.map(Into::into);
    i18n::set_current_lang(i18n::resolve_cli_lang(explicit_lang));
    if let Some(l) = explicit_lang {
        let _ = i18n::save_default_lang(l);
    }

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
            install_jcode,
            json,
        } => {
            let is_interactive = !(modality.is_some() && nvme_gb.is_some() && agent.is_some());
            if is_interactive && !json && explicit_lang.is_none() && io::stdin().is_terminal() {
                let _ = wizard::tui::prompt_language()?;
            }

            let profile = profiler::scan_hardware(&path, size_mb)?;
            if !json {
                profiler::print_summary(&profile);
            }

            let (prefs, wizard_install_jcode) = if !is_interactive {
                (
                    UserPreferences {
                        modality: modality.unwrap().into(),
                        nvme_quota_gb: nvme_gb.unwrap(),
                        agent: agent.unwrap().into(),
                    },
                    false,
                )
            } else {
                let mut outcome = wizard::tui::run_wizard_with_options(&profile, false)?;
                if let Some(m) = modality {
                    outcome.preferences.modality = m.into();
                }
                if let Some(gb) = nvme_gb {
                    outcome.preferences.nvme_quota_gb = gb;
                }
                if let Some(a) = agent {
                    outcome.preferences.agent = a.into();
                }
                (outcome.preferences, outcome.install_jcode_confirmed)
            };

            if prefs.agent == AgentTarget::JCode
                && find_binary("jcode").is_none()
                && (install_jcode || wizard_install_jcode)
            {
                let _ = install_jcode_official()?;
            }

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
            let should_sync =
                sync_agent_config || (is_interactive && !json && prefs.agent != AgentTarget::None);
            let synced_agent_path = if should_sync {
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
                        "{}: {}",
                        t(
                            "Agent configuration synced with active API key",
                            "Ajan yapılandırması güncel API anahtarıyla eşitlendi",
                        ),
                        synced.display()
                    );
                }
                if active_plan.preferred_backend == PreferredBackend::Llamacpp
                    && detect_llama_server().is_none()
                {
                    println!(
                        "{}",
                        t(
                            "Note: `llama-server` was not found on PATH/~/.local/bin. Install a CUDA/AVX build of llama-server for MoE, or use `--backend candle`.",
                            "Not: `llama-server` PATH/~/.local/bin üzerinde bulunamadı. MoE için CUDA/AVX destekli llama-server kurun veya `--backend candle` kullanın.",
                        )
                    );
                }
                if prefs.agent != AgentTarget::None {
                    println!(
                        "{}",
                        t(
                            "Start coding immediately with: velocers code",
                            "Hemen kodlamaya başlamak için: velocers code",
                        )
                    );
                }
                if let Some(plan_path) = saved_plan_path {
                    println!(
                        "{}: {} ({}: {}, model: {} — {})",
                        t("Active plan saved", "Aktif plan kaydedildi"),
                        plan_path.display(),
                        t("backend", "motor"),
                        active_plan.preferred_backend,
                        active_plan.model_id,
                        t(
                            "run `velocers serve` to start",
                            "başlatmak için doğrudan `velocers serve` çalıştırabilirsiniz",
                        )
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
            moe_cache_mib,
            moe_cache_host_mib,
            moe_cache_cpu_share,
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
            let effective_model = resolve_effective_model(
                model.as_deref(),
                weights.as_deref(),
                saved.as_ref().map(|(_, p)| p),
                pref_backend,
            );
            if let Some((ref path, ref p)) = saved
                && model.is_none()
                && weights.is_none()
            {
                println!(
                    "{}: {} (model: {}, {}: {})",
                    t("Loaded active plan", "Aktif plan yüklendi"),
                    path.display(),
                    effective_model,
                    t("backend", "motor"),
                    effective_backend
                        .to_preferred_backend()
                        .unwrap_or(p.preferred_backend)
                );
            }
            let effective_nvme_gb = nvme_gb
                .or_else(|| saved.as_ref().map(|(_, p)| p.nvme_quota_gb))
                .unwrap_or(DEFAULT_NVME_GB);
            let effective_uqff = from_uqff.or_else(|| {
                if model.is_none() && weights.is_none() {
                    saved.as_ref().and_then(|(_, p)| p.from_uqff.clone())
                } else {
                    None
                }
            });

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
                moe_cache_mib,
                moe_cache_host_mib,
                moe_cache_cpu_share,
                kv_cache_type,
                parallel_slots: max_seqs.unwrap_or(DEFAULT_LLAMACPP_PARALLEL_SLOTS),
            };
            let (engine_backend, _label, _restart_spec) =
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
            moe_cache_mib,
            moe_cache_host_mib,
            moe_cache_cpu_share,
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
            let effective_model = resolve_effective_model(
                model.as_deref(),
                weights.as_deref(),
                saved.as_ref().map(|(_, p)| p),
                pref_backend,
            );
            let effective_nvme_gb = nvme_gb
                .or_else(|| saved.as_ref().map(|(_, p)| p.nvme_quota_gb))
                .unwrap_or(DEFAULT_NVME_GB);
            let effective_uqff = from_uqff.or_else(|| {
                if model.is_none() && weights.is_none() {
                    saved.as_ref().and_then(|(_, p)| p.from_uqff.clone())
                } else {
                    None
                }
            });
            let effective_agent = agent
                .map(Into::into)
                .or_else(|| saved.as_ref().map(|(_, p)| p.agent));
            if let Some((ref path, ref p)) = saved
                && model.is_none()
                && weights.is_none()
            {
                println!(
                    "{}: {} (model: {}, {}: {}, {}: {})",
                    t("Loaded active plan", "Aktif plan yüklendi"),
                    path.display(),
                    effective_model,
                    t("backend", "motor"),
                    effective_backend
                        .to_preferred_backend()
                        .unwrap_or(p.preferred_backend),
                    t("agent", "ajan"),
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
                moe_cache_mib,
                moe_cache_host_mib,
                moe_cache_cpu_share,
                kv_cache_type,
                parallel_slots: max_seqs.unwrap_or(DEFAULT_LLAMACPP_PARALLEL_SLOTS),
            };
            let initial_weights_path = cfg.weights_path.clone().or_else(|| {
                let p = PathBuf::from(&effective_model);
                if p.exists() { Some(p) } else { None }
            });
            let spawn_defaults = bridge::runtime::RuntimeSpawnDefaults {
                internal_port,
                llama_server_bin: llama_opts.bin.clone(),
                mistralrs_bin: cfg.mistralrs_bin.clone(),
                ctx_size: llama_opts.ctx_size,
                threads: llama_opts.threads,
                kv_cache_type: llama_opts.kv_cache_type.clone(),
                gpu_layers,
                startup_timeout_secs: startup_timeout,
                nvme_quota_gb: effective_nvme_gb,
                default_models_dir: bridge::runtime::resolve_default_models_dir(false),
                agent: effective_agent.unwrap_or(AgentTarget::None),
            };
            let load_started = Instant::now();
            let (engine_backend, label, initial_restart_spec) =
                init_backend(effective_backend, mock, cfg, llama_opts).await?;
            let initial_load_ms = load_started.elapsed().as_secs_f64() * 1000.0;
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

            bridge::serve_with_backend_and_defaults(
                &host,
                effective_port,
                &effective_model,
                engine_backend,
                label,
                effective_agent,
                ui_dir,
                effective_api_key,
                no_auth,
                initial_weights_path,
                Some(initial_load_ms),
                Some(initial_restart_spec),
                spawn_defaults,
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
                        "{}: {}",
                        t(
                            "Hardware profile saved to cache",
                            "Donanım profili önbelleğe kaydedildi",
                        ),
                        cache_path.display()
                    );
                }
            }
        }
        Commands::Search {
            query,
            limit,
            all,
            json,
        } => {
            let client = HfHubClient::new();
            let entries =
                tokio::task::spawn_blocking(move || client.search_models(&query, limit, !all))
                    .await??;
            if json {
                println!("{}", serde_json::to_string_pretty(&entries)?);
            } else if entries.is_empty() {
                println!(
                    "{}",
                    t("No matching models found.", "Eşleşen model bulunamadı.")
                );
            } else {
                println!(
                    "{:<50} {:>10} {:>8}  {}",
                    t("REPO ID", "DEPO KIMLIGI"),
                    t("DOWNLOADS", "INDIRME"),
                    t("LIKES", "BEGENI"),
                    t("TYPE", "TUR")
                );
                println!("{}", "─".repeat(82));
                for e in &entries {
                    let kind = if e.is_gguf() {
                        "GGUF"
                    } else {
                        t("Other", "Diğer")
                    };
                    println!("{:<50} {:>10} {:>8}  {}", e.id, e.downloads, e.likes, kind);
                }
            }
        }
        Commands::Inspect {
            repo_id,
            file,
            nvme_gb,
            ctx_size,
            path,
            json,
        } => {
            let (profile, disk_from_cache) = quick_hardware_profile(&path)?;
            let client = HfHubClient::new();
            let repo_for_task = repo_id.clone();
            let inspection =
                tokio::task::spawn_blocking(move || -> Result<RemoteGgufInspection> {
                    let files = client.list_repo_files(&repo_for_task)?;
                    let (chosen_name, known_size) = if let Some(explicit) = file {
                        let sz = files
                            .iter()
                            .find(|f| f.rfilename == explicit)
                            .and_then(|f| f.size_bytes);
                        (explicit, sz)
                    } else {
                        let best = select_best_gguf_file(
                            &files,
                            Some(nvme_gb.saturating_mul(1_000_000_000)),
                        )
                        .or_else(|| select_best_gguf_file(&files, None))
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "Depoda uygun .gguf dosyası bulunamadı: {repo_for_task}"
                            )
                        })?;
                        (best.rfilename.clone(), best.size_bytes)
                    };
                    client.inspect_remote_gguf(&repo_for_task, &chosen_name, known_size)
                })
                .await??;

            let fit = analyze_fit_for_hardware(
                &inspection.header,
                inspection.total_file_size_bytes,
                &profile,
                nvme_gb,
                ctx_size,
            );
            if json {
                let out = serde_json::json!({
                    "inspection": inspection,
                    "assessment": fit,
                    "disk_speed_from_cache": disk_from_cache,
                });
                println!("{}", serde_json::to_string_pretty(&out)?);
            } else {
                print_inspection_report(&inspection, &fit, &profile, disk_from_cache);
            }
        }
        Commands::Pull {
            repo_id,
            file,
            dir,
            nvme_gb,
            skip_inspect,
        } => {
            let (profile, disk_from_cache) = quick_hardware_profile(&dir)?;
            let client = HfHubClient::new();
            let repo_for_task = repo_id.clone();
            let dir_for_task = dir.clone();
            let result =
                tokio::task::spawn_blocking(move || -> Result<velocers::hub::DownloadResult> {
                    let files = client.list_repo_files(&repo_for_task)?;
                    let (chosen_name, known_size) = if let Some(explicit) = file {
                        let sz = files
                            .iter()
                            .find(|f| f.rfilename == explicit)
                            .and_then(|f| f.size_bytes);
                        (explicit, sz)
                    } else {
                        let best = select_best_gguf_file(
                            &files,
                            Some(nvme_gb.saturating_mul(1_000_000_000)),
                        )
                        .or_else(|| select_best_gguf_file(&files, None))
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "Depoda uygun .gguf dosyası bulunamadı: {repo_for_task}"
                            )
                        })?;
                        (best.rfilename.clone(), best.size_bytes)
                    };

                    if !skip_inspect
                        && let Ok(inspection) =
                            client.inspect_remote_gguf(&repo_for_task, &chosen_name, known_size)
                    {
                        let fit = analyze_fit_for_hardware(
                            &inspection.header,
                            inspection.total_file_size_bytes,
                            &profile,
                            nvme_gb,
                            16_384,
                        );
                        print_inspection_report(&inspection, &fit, &profile, disk_from_cache);
                        println!();
                    }

                    println!(
                        "İndiriliyor: {repo_for_task} / {chosen_name} -> {}",
                        dir_for_task.display()
                    );
                    let mut last_reported_pct: u64 = 101;
                    let mut last_reported_mb: u64 = 0;
                    let dl = client.download_file_resumable(
                        &repo_for_task,
                        &chosen_name,
                        &dir_for_task,
                        known_size,
                        |done, total| {
                            if let Some(tot) = total
                                && tot > 0
                            {
                                let pct = done.saturating_mul(100) / tot;
                                if pct != last_reported_pct && (pct.is_multiple_of(5) || pct == 100)
                                {
                                    last_reported_pct = pct;
                                    print!(
                                        "\r  İlerleme: {pct:>3}% ({:.2} / {:.2} GiB)   ",
                                        done as f64 / (1024.0 * 1024.0 * 1024.0),
                                        tot as f64 / (1024.0 * 1024.0 * 1024.0)
                                    );
                                    let _ = io::stdout().flush();
                                }
                            } else {
                                let mb = done / (1024 * 1024);
                                if mb >= last_reported_mb + 16 {
                                    last_reported_mb = mb;
                                    print!("\r  İndirildi: {mb} MiB   ");
                                    let _ = io::stdout().flush();
                                }
                            }
                        },
                    )?;
                    println!();
                    Ok(dl)
                })
                .await??;

            if result.skipped_existing {
                println!(
                    "{}: {} ({})",
                    t(
                        "File already exists and is complete",
                        "Dosya zaten mevcut ve eksiksiz",
                    ),
                    result.dest_path.display(),
                    format_gib(result.total_bytes)
                );
            } else if result.resumed_from_bytes > 0 {
                println!(
                    "{} ({}): {} ({})",
                    t(
                        "Download resumed and completed from",
                        "İndirme sürdürülüp tamamlandı",
                    ),
                    format_gib(result.resumed_from_bytes),
                    result.dest_path.display(),
                    format_gib(result.total_bytes)
                );
            } else {
                println!(
                    "{}: {} ({})",
                    t("Download completed", "İndirme tamamlandı"),
                    result.dest_path.display(),
                    format_gib(result.total_bytes)
                );
            }
        }
        Commands::Code {
            agent,
            model,
            weights,
            backend,
            host,
            port,
            nvme_gb,
            ctx_size,
            gpu_layers,
            startup_timeout,
            mock,
            no_auth,
            api_key,
            no_autostart,
            install_jcode,
            agent_args,
        } => {
            let saved = ActivePlan::load_default();
            let effective_port = port
                .or_else(|| saved.as_ref().map(|(_, p)| p.port))
                .unwrap_or(DEFAULT_PORT);
            let bind_addr =
                bridge::security::parse_and_validate_bind_addr(&host, effective_port, no_auth)?;

            let detected = detect_installed_agents();
            let target_agent: AgentTarget = agent
                .map(Into::into)
                .or_else(|| {
                    saved
                        .as_ref()
                        .map(|(_, p)| p.agent)
                        .filter(|a| *a != AgentTarget::None)
                })
                .unwrap_or_else(|| choose_default_agent(&detected));

            let Some(bin_name) = agent_binary_name(target_agent) else {
                anyhow::bail!(
                    "Kayıtlı aktif planda kodlama ajanı seçilmemiş. `--agent <jcode|claude-code|opencode|hermes>` belirtin veya doğrudan sohbet için `velocers run` kullanın."
                );
            };

            let mut binary_path = find_binary(bin_name);
            if binary_path.is_none() && target_agent == AgentTarget::JCode {
                let confirmed = if install_jcode {
                    true
                } else if io::stdin().is_terminal() {
                    println!(
                        "{}: {}",
                        t("Official install command", "Resmi kurulum komutu"),
                        official_jcode_install_command()
                    );
                    dialoguer::Confirm::new()
                        .with_prompt(t(
                            "JCode is not installed. Install it now via the official installer?",
                            "JCode bilgisayarınızda kurulu değil. Resmi yükleyiciyle şimdi kurulsun mu?",
                        ))
                        .default(true)
                        .interact()?
                } else {
                    false
                };
                if confirmed {
                    binary_path = install_jcode_official()?;
                }
            }

            let Some(agent_bin) = binary_path else {
                let others: Vec<String> = detected
                    .iter()
                    .filter(|d| d.is_installed() && d.target != target_agent)
                    .map(|d| format!("{} (`--agent {}`)", d.target.label(), d.binary_name))
                    .collect();
                let others_hint = if others.is_empty() {
                    String::new()
                } else {
                    format!(" Kurulu diğer ajanlar: {}.", others.join(", "))
                };
                anyhow::bail!(
                    "{} (`{bin_name}`) kurulu bulunamadı. Kurulum komutu: {}.{}",
                    target_agent.label(),
                    agent_install_hint(target_agent),
                    others_hint
                );
            };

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
            let effective_weights = weights
                .clone()
                .or_else(|| saved.as_ref().and_then(|(_, p)| p.weights_path.clone()));
            let effective_api_key = api_key.clone().or_else(|| {
                std::env::var("VELOCERS_API_KEY")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
            });

            let probe_host = host.clone();
            let existing = tokio::task::spawn_blocking(move || {
                probe_running_velocers(&probe_host, effective_port)
            })
            .await?;

            let mut _managed_child: Option<ManagedServeChild> = None;
            let served_model = if let Some(running) = existing {
                let chosen = model.clone().unwrap_or_else(|| running.model.clone());
                println!(
                    "{} ({}:{effective_port}, {}: {}, model: {chosen})",
                    t(
                        "Connecting to running VeloceRS bridge",
                        "Çalışan VeloceRS köprüsüne bağlanılıyor",
                    ),
                    bind_addr.ip(),
                    t("backend", "motor"),
                    running.backend
                );
                chosen
            } else if no_autostart {
                anyhow::bail!(
                    "{}:{effective_port} üzerinde çalışan bir VeloceRS köprüsü bulunamadı (`--no-autostart` aktif). Önce `velocers serve` çalıştırın.",
                    bind_addr.ip()
                );
            } else {
                let exe = std::env::current_exe()
                    .context("Geçerli velocers çalıştırılabilir yolu alınamadı")?;
                let serve_opts = AutostartServeOptions {
                    host: host.clone(),
                    port: effective_port,
                    model: Some(effective_model.clone()),
                    weights: effective_weights,
                    backend: effective_backend,
                    nvme_gb,
                    ctx_size,
                    gpu_layers,
                    startup_timeout,
                    mock,
                    no_auth,
                    api_key: effective_api_key.clone(),
                };
                let serve_args = build_autostart_serve_args(&serve_opts);
                let serve_env = build_autostart_serve_env(&serve_opts);
                let log_path = default_serve_log_path();
                let log_out = open_private_serve_log(&log_path)?;
                let log_err = log_out.try_clone()?;

                println!(
                    "{} (model: {effective_model}, port: {effective_port}, {}: {})...",
                    t(
                        "Starting VeloceRS in the background",
                        "VeloceRS arka planda başlatılıyor",
                    ),
                    t("log", "günlük"),
                    log_path.display()
                );
                let mut serve_cmd = Command::new(&exe);
                serve_cmd
                    .args(&serve_args)
                    .env_remove("VELOCERS_API_KEY")
                    .stdin(Stdio::null())
                    .stdout(Stdio::from(log_out))
                    .stderr(Stdio::from(log_err));
                for (k, v) in &serve_env {
                    serve_cmd.env(k, v);
                }
                let mut child = serve_cmd.spawn().with_context(|| {
                    format!("`velocers serve` başlatılamadı: {}", exe.display())
                })?;

                let deadline = Instant::now() + Duration::from_secs(startup_timeout);
                let ready = loop {
                    if let Some(status) = child.try_wait()? {
                        let tail = read_tail_lines(&log_path, 25);
                        anyhow::bail!(
                            "`velocers serve` beklenmedik şekilde kapandı ({status}).\nGünlük sonu ({}):\n{tail}",
                            log_path.display()
                        );
                    }
                    let ph = host.clone();
                    if let Some(info) = tokio::task::spawn_blocking(move || {
                        probe_running_velocers(&ph, effective_port)
                    })
                    .await?
                    {
                        break info;
                    }
                    if Instant::now() >= deadline {
                        let _ = child.kill();
                        let _ = child.wait();
                        let tail = read_tail_lines(&log_path, 25);
                        anyhow::bail!(
                            "`velocers serve` {startup_timeout} sn içinde hazır olmadı.\nGünlük sonu ({}):\n{tail}",
                            log_path.display()
                        );
                    }
                    tokio::time::sleep(Duration::from_millis(300)).await;
                };

                _managed_child = Some(ManagedServeChild { child });
                if ready.model.is_empty() {
                    effective_model.clone()
                } else {
                    ready.model
                }
            };

            let base_url = if bind_addr.ip().is_ipv6() {
                format!("http://[{}]:{effective_port}", bind_addr.ip())
            } else {
                format!("http://{host}:{effective_port}")
            };
            let key_for_sync = if no_auth {
                "velocers-local".to_string()
            } else if let Some(ref k) = effective_api_key {
                k.clone()
            } else {
                bridge::security::load_or_create_persisted_api_key()?.0
            };

            if let Some(synced) = bridge::config_gen::sync_agent_config_file(
                target_agent,
                &base_url,
                &served_model,
                &key_for_sync,
            )? {
                println!(
                    "{}: {}",
                    t("Agent config synced", "Ajan yapılandırması eşitlendi"),
                    synced.display()
                );
            }

            let launch = build_agent_launch_spec(
                target_agent,
                agent_bin,
                &base_url,
                &served_model,
                &key_for_sync,
                &agent_args,
            )?;

            println!(
                "{}: {} -> {served_model} ({base_url})",
                t("Launching", "Başlatılıyor"),
                target_agent.label()
            );
            let mut cmd = Command::new(&launch.program);
            cmd.args(&launch.args)
                .stdin(Stdio::inherit())
                .stdout(Stdio::inherit())
                .stderr(Stdio::inherit());
            for (k, v) in &launch.env {
                cmd.env(k, v);
            }
            let status = cmd.status().with_context(|| {
                format!(
                    "{} başlatılamadı ({})",
                    target_agent.label(),
                    launch.program.display()
                )
            })?;
            drop(_managed_child);
            if !status.success() {
                std::process::exit(status.code().unwrap_or(1));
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
            weights_path: None,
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

    #[test]
    fn build_autostart_serve_args_includes_selected_options() {
        let opts = AutostartServeOptions {
            host: "127.0.0.1".into(),
            port: 8080,
            model: Some("ggml-org/gpt-oss-20b-GGUF".into()),
            weights: Some(PathBuf::from("/models/gpt-oss-20b.gguf")),
            backend: BackendArg::Llamacpp,
            nvme_gb: Some(30),
            ctx_size: Some(32_768),
            gpu_layers: Some(24),
            startup_timeout: 600,
            mock: false,
            no_auth: false,
            api_key: Some("vrs_test".into()),
        };
        let args = build_autostart_serve_args(&opts);
        assert_eq!(args[0], "serve");
        assert!(args.windows(2).any(|w| w == ["--host", "127.0.0.1"]));
        assert!(args.windows(2).any(|w| w == ["--port", "8080"]));
        assert!(
            args.windows(2)
                .any(|w| w == ["--model", "ggml-org/gpt-oss-20b-GGUF"])
        );
        assert!(
            args.windows(2)
                .any(|w| w == ["--weights", "/models/gpt-oss-20b.gguf"])
        );
        assert!(args.windows(2).any(|w| w == ["--backend", "llamacpp"]));
        assert!(args.windows(2).any(|w| w == ["--nvme-gb", "30"]));
        assert!(args.windows(2).any(|w| w == ["--ctx-size", "32768"]));
        assert!(args.windows(2).any(|w| w == ["--gpu-layers", "24"]));
        assert!(!args.iter().any(|a| a == "--api-key" || a == "vrs_test"));
        assert!(!args.iter().any(|a| a == "--mock" || a == "--no-auth"));

        let env = build_autostart_serve_env(&opts);
        assert_eq!(
            env,
            vec![("VELOCERS_API_KEY".to_string(), "vrs_test".to_string())]
        );
    }

    #[test]
    fn build_autostart_serve_args_never_exposes_api_key_in_argv() {
        let mut opts = AutostartServeOptions {
            host: "127.0.0.1".into(),
            port: 8080,
            model: Some("test-model".into()),
            weights: None,
            backend: BackendArg::Mock,
            nvme_gb: None,
            ctx_size: None,
            gpu_layers: None,
            startup_timeout: 30,
            mock: true,
            no_auth: false,
            api_key: Some("vrs_dummy_secret_not_real".into()),
        };

        let args = build_autostart_serve_args(&opts);
        assert!(!args.iter().any(|a| a == "--api-key"));
        assert!(!args.iter().any(|a| a.contains("vrs_dummy_secret_not_real")));
        assert_eq!(build_autostart_serve_env(&opts).len(), 1);

        // --no-auth aktifken VELOCERS_API_KEY geçirilmemeli.
        opts.no_auth = true;
        assert!(build_autostart_serve_env(&opts).is_empty());

        // Anahtar verilmediğinde child kendi ~/.config/velocers/api_key dosyasını okur.
        opts.no_auth = false;
        opts.api_key = None;
        assert!(build_autostart_serve_env(&opts).is_empty());
    }

    #[test]
    fn build_restart_spec_for_llama_preserves_custom_opts_and_marks_external_url_non_restartable() {
        let mut cfg = LlamaCppConfig {
            model_id: "custom-moe".into(),
            model_path: Some(PathBuf::from("/models/moe.gguf")),
            hf_repo: None,
            nvme_quota_bytes: 30 * 1_000_000_000,
            chunk_size_override: Some(256 * 1024),
            internal_port: 18081,
            llama_server_bin: "/opt/llama-server".into(),
            external_url: None,
            ctx_size: 16384,
            threads: Some(6),
            gpu_layers: Some(20),
            available_vram_bytes: Some(4 * 1024 * 1024 * 1024),
            available_ram_bytes: Some(20 * 1024 * 1024 * 1024),
            moe_cpu_offload: Some(true),
            moe_cache_mib: Some(1536),
            moe_cache_host_mib: Some(4096),
            moe_cache_cpu_share: Some(0.35),
            capabilities_override: None,
            capability_probe_error_override: None,
            flash_attn: true,
            kv_cache_type: "f16".into(),
            parallel_slots: 2,
            startup_timeout_secs: 90,
            max_oom_retries: 3,
            plan: None,
        };

        match build_restart_spec_for_llama(&cfg) {
            bridge::runtime::BackendRestartSpec::LlamaCpp(saved) => {
                assert_eq!(saved.moe_cache_mib, Some(1536));
                assert_eq!(saved.moe_cache_host_mib, Some(4096));
                assert_eq!(saved.moe_cache_cpu_share, Some(0.35));
                assert_eq!(saved.moe_cpu_offload, Some(true));
                assert_eq!(saved.parallel_slots, 2);
                assert_eq!(saved.kv_cache_type, "f16");
                assert_eq!(saved.ctx_size, 16384);
                assert_eq!(saved.threads, Some(6));
            }
            other => panic!("LlamaCpp spec bekleniyordu: {other:?}"),
        }

        cfg.external_url = Some("http://127.0.0.1:9999".into());
        match build_restart_spec_for_llama(&cfg) {
            bridge::runtime::BackendRestartSpec::NonRestartable { reason } => {
                assert!(reason.contains("http://127.0.0.1:9999"));
                assert!(reason.contains("otomatik geri yüklenemez"));
            }
            other => panic!("NonRestartable spec bekleniyordu: {other:?}"),
        }
    }

    #[test]
    fn build_restart_spec_for_mistralrs_preserves_fields_and_marks_external_url_non_restartable() {
        let mut cfg = EngineConfig {
            model_id: "org/model-uqff".into(),
            weights_path: Some(PathBuf::from("/models/uqff")),
            nvme_quota_bytes: 25 * 1_000_000_000,
            chunk_size_override: None,
            internal_port: 18082,
            mistralrs_bin: "/opt/mistralrs".into(),
            external_url: None,
            quantization: "q4k".into(),
            from_uqff: Some("model-q4k.uqff".into()),
            max_seqs: 4,
            max_model_len: Some(8192),
            gpu_layers: Some(12),
            available_vram_bytes: None,
            startup_timeout_secs: 120,
            max_oom_retries: 2,
            plan: None,
        };

        match build_restart_spec_for_mistralrs(&cfg) {
            bridge::runtime::BackendRestartSpec::MistralRs(saved) => {
                assert_eq!(saved.from_uqff.as_deref(), Some("model-q4k.uqff"));
                assert_eq!(saved.max_seqs, 4);
                assert_eq!(saved.gpu_layers, Some(12));
                assert_eq!(saved.nvme_quota_bytes, 25 * 1_000_000_000);
            }
            other => panic!("MistralRs spec bekleniyordu: {other:?}"),
        }

        cfg.external_url = Some("http://127.0.0.1:8888".into());
        match build_restart_spec_for_mistralrs(&cfg) {
            bridge::runtime::BackendRestartSpec::NonRestartable { reason } => {
                assert!(reason.contains("http://127.0.0.1:8888"));
                assert!(reason.contains("otomatik geri yüklenemez"));
            }
            other => panic!("NonRestartable spec bekleniyordu: {other:?}"),
        }
    }

    #[test]
    fn resolve_effective_model_prefers_cli_weights_over_active_plan() {
        let plan = ActivePlan {
            version: 2,
            model_id: "unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M".into(),
            model_name: "Qwen3-30B-A3B".into(),
            gguf_repo_id: Some("unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M".into()),
            preferred_backend: PreferredBackend::Llamacpp,
            from_uqff: Some("stale.uqff".into()),
            weights_path: None,
            nvme_quota_gb: 30,
            agent: AgentTarget::JCode,
            port: 8080,
            context_tokens: 32768,
            saved_unix_secs: 0,
        };

        // Aktif plan farklı model içerirken --weights geçilirse dosya adı etiketi kullanılmalı.
        assert_eq!(
            resolve_effective_model(
                None,
                Some(std::path::Path::new("/models/gpt-oss-20b-MXFP4.gguf")),
                Some(&plan),
                PreferredBackend::Llamacpp
            ),
            "gpt-oss-20b-MXFP4"
        );

        // Açık --model hem --weights hem active_plan.json değerini ezmeli.
        assert_eq!(
            resolve_effective_model(
                Some("custom-model-label"),
                Some(std::path::Path::new("/models/gpt-oss-20b-MXFP4.gguf")),
                Some(&plan),
                PreferredBackend::Llamacpp
            ),
            "custom-model-label"
        );

        // Dizin ağırlığı için dizin adı kullanılmalı.
        assert_eq!(
            resolve_effective_model(
                None,
                Some(std::path::Path::new("/models/Qwen3-30B-A3B")),
                Some(&plan),
                PreferredBackend::Candle
            ),
            "Qwen3-30B-A3B"
        );

        // Ne --model ne --weights verildiğinde active_plan.json kullanılmalı.
        assert_eq!(
            resolve_effective_model(None, None, Some(&plan), PreferredBackend::Llamacpp),
            "unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M"
        );
    }
}
