mod bridge;
mod planner;
mod profiler;
mod wizard;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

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
    /// (Faz 4) Seçilen modeli NVMe + RAM + VRAM hiyerarşisinde çalıştırır
    Run,
    /// OpenAI (/v1/chat/completions, /v1/models) ve Anthropic (/v1/messages) API köprüsünü başlatır
    Serve {
        /// Dinlenecek yerel IP adresi
        #[arg(long, default_value = "127.0.0.1")]
        host: String,

        /// Dinlenecek port numarası
        #[arg(short, long, default_value_t = 8080)]
        port: u16,

        /// Sunulacak model kimliği (Faz 4'e kadar mock arka uçta kullanılır)
        #[arg(short, long, default_value = "qwen3-30b-a3b")]
        model: String,

        /// Başlangıçta bağlantı yapılandırması gösterilecek ajan
        #[arg(long, value_enum)]
        agent: Option<AgentArg>,
    },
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
        Commands::Run => {
            println!("velocers run henüz uygulanmadı (Faz 4: Çıkarım Motoru & NVMe mmap Akışı).");
        }
        Commands::Serve {
            host,
            port,
            model,
            agent,
        } => {
            bridge::serve(&host, port, &model, agent.map(Into::into)).await?;
        }
    }

    Ok(())
}
