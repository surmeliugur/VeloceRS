use anyhow::{Context, Result};
use dialoguer::{Confirm, Input, Select, theme::ColorfulTheme};

use crate::bridge::agent_launcher::{
    choose_default_agent, detect_installed_agents, detect_llama_server,
    official_jcode_install_command,
};
use crate::planner::{AgentTarget, Modality, UserPreferences};
use crate::profiler::{DiskTier, HardwareProfile};

const BYTES_PER_GB: f64 = 1_000_000_000.0;

/// Etkileşimli kurulum sihirbazının çıktısı (tercihler + isteğe bağlı JCode kurulum onayı).
#[derive(Debug, Clone)]
pub struct WizardOutcome {
    pub preferences: UserPreferences,
    pub install_jcode_confirmed: bool,
}

/// Donanım taramasının ardından kullanıcı tercihlerini döndüren geriye dönük uyumlu sihirbaz.
pub fn run_wizard(profile: &HardwareProfile) -> Result<UserPreferences> {
    Ok(run_wizard_with_agent_detection(profile)?.preferences)
}

/// Kurulu kodlama ajanlarını otomatik tespit ederek etkileşimli kurulum sihirbazını çalıştırır.
pub fn run_wizard_with_agent_detection(profile: &HardwareProfile) -> Result<WizardOutcome> {
    let theme = ColorfulTheme::default();

    println!();
    println!("VeloceRS Kurulum Sihirbazı");
    println!("──────────────────────────");

    // 1. Modalite Seçimi
    let modality_options = [
        "Yalnızca Metin / Kod (Text & Code)",
        "Çok Modlu (Multimodal: Vision / Audio)",
    ];
    let modality_idx = Select::with_theme(&theme)
        .with_prompt("1/3  Hangi kullanım modunu tercih edersiniz?")
        .items(modality_options)
        .default(0)
        .interact()
        .context("Modalite seçimi okunamadı")?;

    let modality = match modality_idx {
        0 => Modality::TextAndCode,
        _ => Modality::Multimodal,
    };

    // 2. NVMe Sanal RAM İzni
    let nvme_quota_gb = if profile.disk.tier == DiskTier::SataOrHdd {
        println!(
            "2/3  Disk hızı < 600 MB/s ({}) olduğu için NVMe Sanal RAM kotası otomatik 0 GB olarak ayarlandı.",
            profile.disk.tier.label()
        );
        0
    } else {
        let max_avail_gb = profile
            .disk
            .available_space_bytes
            .map(|b| ((b as f64 / BYTES_PER_GB) * 0.90).floor() as u64)
            .unwrap_or(200);
        let default_quota = max_avail_gb.min(200);

        Input::<u64>::with_theme(&theme)
            .with_prompt(format!(
                "2/3  Planlayıcı ve uygulama düzeyindeki LRU mmap çalışma-seti bütçesi için kaç GB ayırabilirsiniz? (kesin fiziksel RAM/disk kotası değildir; önerilen güvenli üst sınır: {} GB, kapatmak için 0)",
                max_avail_gb
            ))
            .default(default_quota)
            .validate_with(|value: &u64| -> std::result::Result<(), String> {
                if *value > max_avail_gb && max_avail_gb > 0 {
                    Err(format!(
                        "Lütfen {} GB veya daha küçük bir değer girin (boş disk alanını aşmamak için).",
                        max_avail_gb
                    ))
                } else {
                    Ok(())
                }
            })
            .interact_text()
            .context("NVMe kota girişi okunamadı")?
    };

    // 3. Kurulu Ajan Tespiti ve Yerel Ajan Bağlantısı
    let detected = detect_installed_agents();
    println!();
    println!("Tespit edilen kodlama ajanları:");
    for info in &detected {
        let rec = if info.is_recommended {
            " (Önerilen)"
        } else {
            ""
        };
        let status = match &info.installed_path {
            Some(path) => format!("Kurulu ✓ ({})", path.display()),
            None => "Kurulu değil".to_string(),
        };
        println!("  • {}{}: {}", info.target.label(), rec, status);
    }
    if detect_llama_server().is_none() {
        println!(
            "  • Not: `llama-server` PATH/~/.local/bin üzerinde bulunamadı (MoE için `--backend llamacpp` önerilir)."
        );
    }
    println!();

    let status_label = |target: AgentTarget| -> String {
        let found = detected.iter().find(|a| a.target == target);
        match (target, found.and_then(|a| a.installed_path.as_ref())) {
            (AgentTarget::JCode, Some(_)) => {
                "JCode (Önerilen — OpenAI /v1/chat/completions) [Kurulu ✓]".to_string()
            }
            (AgentTarget::JCode, None) => {
                "JCode (Önerilen — OpenAI /v1/chat/completions) [Kurulu değil — kurulum önerilir]"
                    .to_string()
            }
            (t, Some(_)) => format!("{} ({}) [Kurulu ✓]", t.label(), t.protocol_label()),
            (t, None) => format!("{} ({}) [Kurulu değil]", t.label(), t.protocol_label()),
        }
    };

    let ordered_targets = [
        AgentTarget::JCode,
        AgentTarget::ClaudeCode,
        AgentTarget::OpenCode,
        AgentTarget::Hermes,
        AgentTarget::None,
    ];
    let agent_options: Vec<String> = ordered_targets
        .iter()
        .map(|&t| {
            if t == AgentTarget::None {
                "Hayır (Sadece yerel kullanım)".to_string()
            } else {
                status_label(t)
            }
        })
        .collect();

    let default_target = choose_default_agent(&detected);
    let default_idx = ordered_targets
        .iter()
        .position(|&t| t == default_target)
        .unwrap_or(0);

    let agent_idx = Select::with_theme(&theme)
        .with_prompt("3/3  Modeli yerel bir kodlama ajanına bağlayacak mısınız?")
        .items(&agent_options)
        .default(default_idx)
        .interact()
        .context("Ajan seçimi okunamadı")?;

    let agent = ordered_targets[agent_idx];

    let jcode_installed = detected
        .iter()
        .any(|a| a.target == AgentTarget::JCode && a.is_installed());
    let install_jcode_confirmed = if agent == AgentTarget::JCode && !jcode_installed {
        println!();
        println!("Resmi kurulum komutu: {}", official_jcode_install_command());
        Confirm::with_theme(&theme)
            .with_prompt(
                "JCode bilgisayarınızda kurulu değil. Resmi yükleyiciyle şimdi kurulsun mu?",
            )
            .default(true)
            .interact()
            .context("JCode kurulum onayı okunamadı")?
    } else {
        false
    };

    Ok(WizardOutcome {
        preferences: UserPreferences {
            modality,
            nvme_quota_gb,
            agent,
        },
        install_jcode_confirmed,
    })
}
