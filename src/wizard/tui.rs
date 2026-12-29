use anyhow::{Context, Result};
use dialoguer::{Input, Select, theme::ColorfulTheme};

use crate::planner::{AgentTarget, Modality, UserPreferences};
use crate::profiler::{DiskTier, HardwareProfile};

const BYTES_PER_GB: f64 = 1_000_000_000.0;

/// Donanım taramasının ardından kullanıcıya 3 temel soruyu yönelten etkileşimli terminal sihirbazı.
pub fn run_wizard(profile: &HardwareProfile) -> Result<UserPreferences> {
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

    // 3. Yerel Ajan Bağlantısı
    let agent_options = [
        "Claude Code (Anthropic /v1/messages)",
        "Hermes (OpenAI /v1/chat/completions)",
        "OpenCode (OpenAI /v1/chat/completions)",
        "JCode (OpenAI /v1/chat/completions)",
        "Hayır (Sadece yerel kullanım)",
    ];
    let agent_idx = Select::with_theme(&theme)
        .with_prompt("3/3  Modeli yerel bir kodlama ajanına bağlayacak mısınız?")
        .items(agent_options)
        .default(0)
        .interact()
        .context("Ajan seçimi okunamadı")?;

    let agent = match agent_idx {
        0 => AgentTarget::ClaudeCode,
        1 => AgentTarget::Hermes,
        2 => AgentTarget::OpenCode,
        3 => AgentTarget::JCode,
        _ => AgentTarget::None,
    };

    Ok(UserPreferences {
        modality,
        nvme_quota_gb,
        agent,
    })
}
