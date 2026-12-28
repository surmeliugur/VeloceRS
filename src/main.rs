mod bridge;
mod engine;
mod planner;
mod profiler;
mod wizard;

use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

use crate::bridge::{CanonicalContentBlock, CanonicalMessage, CanonicalRole, InferenceBackend, MockBackend};
use crate::engine::bench::{BenchConfig, BenchMode, parse_chunk_sizes, print_bench_report, run_benchmark};
use crate::engine::{EngineConfig, VeloceEngineBackend, backend::chat_once};
use crate::planner::{AgentTarget, Modality, UserPreferences};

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

        /// NVMe Sanal RAM kotasını GB olarak belirle (belirtilmezse sihirbaz sorar)
        #[arg(long)]
        nvme_gb: Option<u64>,

        /// Yerel kodlama ajanını doğrudan belirle (belirtilmezse sihirbaz sorar)
        #[arg(long, value_enum)]
        agent: Option<AgentArg>,

        /// Yapılandırma çıktısında kullanılacak yerel API portu
        #[arg(long, default_value_t = 8080)]
        port: u16,

        /// Çıktıyı JSON biçiminde yazdır
        #[arg(long)]
        json: bool,
    },
    /// Seçilen modeli doğrudan terminal sohbetinde çalıştırır
    Run {
        /// Çalıştırılacak model kimliği
        #[arg(short, long, default_value = "Qwen/Qwen3-30B-A3B")]
        model: String,

        /// NVMe mmap havuzu için `.safetensors` veya `.uqff` ağırlık dosyası
        #[arg(long)]
        weights: Option<PathBuf>,

        /// NVMe Sanal RAM kotası (GB)
        #[arg(long, default_value_t = 200)]
        nvme_gb: u64,

        /// Yönetilen `mistralrs` alt sürecinin iç portu
        #[arg(long, default_value_t = 8081)]
        internal_port: u16,

        /// `mistralrs` ikili dosya yolu
        #[arg(long, default_value = "mistralrs")]
        mistralrs_bin: String,

        /// Halihazırda çalışan bir OpenAI uyumlu uç nokta URL'si (alt süreç başlatmaz)
        #[arg(long)]
        mistralrs_url: Option<String>,

        /// Niceleme (ISQ) biçimi (`--from-uqff` aktifse kullanılmaz)
        #[arg(long, default_value = "q4k")]
        isq: String,

        /// UQFF ağırlık dosya adı (ör. q4k-0.uqff; `-UQFF` ile biten modellerde otomatik eklenir)
        #[arg(long)]
        from_uqff: Option<String>,

        /// Düşük VRAM'de eşzamanlı KV-Cache çoğalmasını önlemek için maksimum eşzamanlı istek sayısı
        #[arg(long, default_value_t = 2)]
        max_seqs: usize,

        /// Gerçek motor yerine sahte (mock) arka ucu kullan
        #[arg(long)]
        mock: bool,
    },
    /// OpenAI (/v1/chat/completions, /v1/models) ve Anthropic (/v1/messages) API köprüsünü başlatır
    Serve {
        /// Dinlenecek yerel IP adresi
        #[arg(long, default_value = "127.0.0.1")]
        host: String,

        /// Dinlenecek port numarası
        #[arg(short, long, default_value_t = 8080)]
        port: u16,

        /// Sunulacak model kimliği
        #[arg(short, long, default_value = "Qwen/Qwen3-30B-A3B")]
        model: String,

        /// NVMe mmap havuzu için `.safetensors` veya `.uqff` ağırlık dosyası
        #[arg(long)]
        weights: Option<PathBuf>,

        /// NVMe Sanal RAM kotası (GB)
        #[arg(long, default_value_t = 200)]
        nvme_gb: u64,

        /// Yönetilen `mistralrs` alt sürecinin iç portu
        #[arg(long, default_value_t = 8081)]
        internal_port: u16,

        /// `mistralrs` ikili dosya yolu
        #[arg(long, default_value = "mistralrs")]
        mistralrs_bin: String,

        /// Halihazırda çalışan bir OpenAI uyumlu uç nokta URL'si (alt süreç başlatmaz)
        #[arg(long)]
        mistralrs_url: Option<String>,

        /// Niceleme (ISQ) biçimi (`--from-uqff` aktifse kullanılmaz)
        #[arg(long, default_value = "q4k")]
        isq: String,

        /// UQFF ağırlık dosya adı (ör. q4k-0.uqff; `-UQFF` ile biten modellerde otomatik eklenir)
        #[arg(long)]
        from_uqff: Option<String>,

        /// Düşük VRAM'de eşzamanlı KV-Cache çoğalmasını önlemek için maksimum eşzamanlı istek sayısı
        #[arg(long, default_value_t = 2)]
        max_seqs: usize,

        /// Gerçek motor yerine test amaçlı sahte (mock) arka ucu kullan
        #[arg(long)]
        mock: bool,

        /// Başlangıçta bağlantı yapılandırması gösterilecek ajan
        #[arg(long, value_enum)]
        agent: Option<AgentArg>,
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
    internal_port: u16,
    mistralrs_bin: String,
    external_url: Option<String>,
    isq: String,
    from_uqff: Option<String>,
    max_seqs: usize,
) -> EngineConfig {
    EngineConfig {
        model_id: model,
        weights_path: weights,
        nvme_quota_bytes: nvme_gb.saturating_mul(1_000_000_000),
        internal_port,
        mistralrs_bin,
        external_url,
        quantization: isq,
        from_uqff,
        max_seqs,
        plan: None,
    }
}

async fn init_backend(
    mock: bool,
    config: EngineConfig,
) -> Result<(Arc<dyn InferenceBackend>, &'static str)> {
    if mock {
        return Ok((Arc::new(MockBackend::new(config.model_id)), "mock"));
    }

    let engine = VeloceEngineBackend::new(config)?;
    println!(
        "mistralrs motoruna bağlanılıyor ({})...",
        engine.managed_base_url()
    );
    engine.wait_until_ready(Duration::from_secs(120)).await?;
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
            let base_url = format!("http://127.0.0.1:{port}");
            let agent_config =
                bridge::config_gen::generate_agent_config(prefs.agent, &base_url, plan.model.id);

            if json {
                let output = serde_json::json!({
                    "profile": profile,
                    "plan": plan,
                    "agent_config": agent_config,
                });
                println!("{}", serde_json::to_string_pretty(&output)?);
            } else {
                planner::allocator::print_allocation_plan(&plan);
                bridge::config_gen::print_agent_config(prefs.agent, &base_url, plan.model.id);
            }
        }
        Commands::Run {
            model,
            weights,
            nvme_gb,
            internal_port,
            mistralrs_bin,
            mistralrs_url,
            isq,
            from_uqff,
            max_seqs,
            mock,
        } => {
            let cfg = build_engine_config(
                model.clone(),
                weights,
                nvme_gb,
                internal_port,
                mistralrs_bin,
                mistralrs_url,
                isq,
                from_uqff,
                max_seqs,
            );
            let (backend, _label) = init_backend(mock, cfg).await?;
            run_terminal_chat(backend, &model).await?;
        }
        Commands::Serve {
            host,
            port,
            model,
            weights,
            nvme_gb,
            internal_port,
            mistralrs_bin,
            mistralrs_url,
            isq,
            from_uqff,
            max_seqs,
            mock,
            agent,
        } => {
            let cfg = build_engine_config(
                model.clone(),
                weights,
                nvme_gb,
                internal_port,
                mistralrs_bin,
                mistralrs_url,
                isq,
                from_uqff,
                max_seqs,
            );
            let (backend, label) = init_backend(mock, cfg).await?;
            bridge::serve_with_backend(&host, port, &model, backend, label, agent.map(Into::into))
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
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print_bench_report(&report);
            }
        }
    }

    Ok(())
}
