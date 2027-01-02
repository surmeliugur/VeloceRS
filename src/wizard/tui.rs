use anyhow::{Context, Result};
use dialoguer::{Confirm, Input, Select, theme::ColorfulTheme};

use crate::bridge::agent_launcher::{
    choose_default_agent, detect_installed_agents, detect_llama_server,
    official_jcode_install_command,
};
use crate::i18n::{self, CliLang, t};
use crate::planner::{AgentTarget, Modality, UserPreferences};
use crate::profiler::{DiskTier, HardwareProfile};

const BYTES_PER_GB: f64 = 1_000_000_000.0;

/// Etkileşimli kurulum sihirbazının çıktısı (tercihler + seçilen dil + isteğe bağlı JCode kurulum onayı).
#[derive(Debug, Clone)]
pub struct WizardOutcome {
    pub preferences: UserPreferences,
    pub selected_lang: CliLang,
    pub install_jcode_confirmed: bool,
}

/// Etkileşimli kurulum öncesi kullanıcıdan dil (`English` / `Türkçe`) seçmesini ister ve kaydeder.
pub fn prompt_language() -> Result<CliLang> {
    let theme = ColorfulTheme::default();
    let current = i18n::current_lang();
    let default_idx = if current == CliLang::Tr { 1 } else { 0 };
    let options = ["English", "Türkçe"];

    let idx = Select::with_theme(&theme)
        .with_prompt("Language / Dil")
        .items(options)
        .default(default_idx)
        .interact()
        .context("Could not read language selection / Dil seçimi okunamadı")?;

    let chosen = if idx == 1 { CliLang::Tr } else { CliLang::En };
    i18n::set_current_lang(chosen);
    let _ = i18n::save_default_lang(chosen);
    Ok(chosen)
}

/// Donanım taramasının ardından kullanıcı tercihlerini döndüren geriye dönük uyumlu sihirbaz.
pub fn run_wizard(profile: &HardwareProfile) -> Result<UserPreferences> {
    Ok(run_wizard_with_agent_detection(profile)?.preferences)
}

/// Kurulu kodlama ajanlarını otomatik tespit ederek etkileşimli kurulum sihirbazını çalıştırır.
pub fn run_wizard_with_agent_detection(profile: &HardwareProfile) -> Result<WizardOutcome> {
    run_wizard_with_options(profile, false)
}

/// İsteğe bağlı dil seçimiyle (`ask_language`) etkileşimli kurulum sihirbazını çalıştırır.
pub fn run_wizard_with_options(
    profile: &HardwareProfile,
    ask_language: bool,
) -> Result<WizardOutcome> {
    let theme = ColorfulTheme::default();

    let selected_lang = if ask_language {
        prompt_language()?
    } else {
        i18n::current_lang()
    };

    println!();
    println!(
        "{}",
        t("VeloceRS Setup Wizard", "VeloceRS Kurulum Sihirbazı")
    );
    println!("──────────────────────────");

    // 1. Modality selection
    let modality_options = [
        t("Text & Code only", "Yalnızca Metin / Kod (Text & Code)"),
        t(
            "Multimodal (Vision / Audio)",
            "Çok Modlu (Multimodal: Vision / Audio)",
        ),
    ];
    let modality_idx = Select::with_theme(&theme)
        .with_prompt(t(
            "1/3  Which usage mode do you prefer?",
            "1/3  Hangi kullanım modunu tercih edersiniz?",
        ))
        .items(modality_options)
        .default(0)
        .interact()
        .context(t(
            "Could not read modality selection",
            "Modalite seçimi okunamadı",
        ))?;

    let modality = match modality_idx {
        0 => Modality::TextAndCode,
        _ => Modality::Multimodal,
    };

    // 2. NVMe working-set budget
    let nvme_quota_gb = if profile.disk.tier == DiskTier::SataOrHdd {
        let tier_label = profile.disk.tier.label_for(selected_lang);
        match selected_lang {
            CliLang::En => println!(
                "2/3  Disk speed < 600 MB/s ({tier_label}); NVMe working-set budget automatically set to 0 GB."
            ),
            CliLang::Tr => println!(
                "2/3  Disk hızı < 600 MB/s ({tier_label}) olduğu için NVMe Sanal RAM kotası otomatik 0 GB olarak ayarlandı."
            ),
        }
        0
    } else {
        let max_avail_gb = profile
            .disk
            .available_space_bytes
            .map(|b| ((b as f64 / BYTES_PER_GB) * 0.90).floor() as u64)
            .unwrap_or(200);
        let default_quota = max_avail_gb.min(200);

        let prompt = match selected_lang {
            CliLang::En => format!(
                "2/3  How many GB can you allocate for the planner & app-level LRU mmap working-set budget? (not a hard physical RAM/disk cap; recommended max: {max_avail_gb} GB, 0 to disable — model must fit in physical RAM/VRAM)"
            ),
            CliLang::Tr => format!(
                "2/3  Planlayıcı ve uygulama düzeyindeki LRU mmap çalışma-seti bütçesi için kaç GB ayırabilirsiniz? (kesin fiziksel RAM/disk kotası değildir; önerilen güvenli üst sınır: {max_avail_gb} GB, kapatmak için 0 — model fiziksel RAM/VRAM'e sığmalıdır)"
            ),
        };

        Input::<u64>::with_theme(&theme)
            .with_prompt(prompt)
            .default(default_quota)
            .validate_with(|value: &u64| -> std::result::Result<(), String> {
                if *value > max_avail_gb && max_avail_gb > 0 {
                    let msg = match selected_lang {
                        CliLang::En => format!(
                            "Please enter {max_avail_gb} GB or less (to avoid exceeding free disk space)."
                        ),
                        CliLang::Tr => format!(
                            "Lütfen {max_avail_gb} GB veya daha küçük bir değer girin (boş disk alanını aşmamak için)."
                        ),
                    };
                    Err(msg)
                } else {
                    Ok(())
                }
            })
            .interact_text()
            .context(t(
                "Could not read NVMe quota input",
                "NVMe kota girişi okunamadı",
            ))?
    };

    // 3. Installed agent detection & target agent
    let detected = detect_installed_agents();
    println!();
    println!(
        "{}",
        t("Detected coding agents:", "Tespit edilen kodlama ajanları:")
    );
    for info in &detected {
        let rec = if info.is_recommended {
            t(" (Recommended)", " (Önerilen)")
        } else {
            ""
        };
        let status = match &info.installed_path {
            Some(path) => match selected_lang {
                CliLang::En => format!("Installed ✓ ({})", path.display()),
                CliLang::Tr => format!("Kurulu ✓ ({})", path.display()),
            },
            None => t("Not installed", "Kurulu değil").to_string(),
        };
        println!("  • {}{}: {}", info.target.label(), rec, status);
    }
    if detect_llama_server().is_none() {
        println!(
            "{}",
            t(
                "  • Note: `llama-server` was not found on PATH/~/.local/bin (`--backend llamacpp` is recommended for MoE).",
                "  • Not: `llama-server` PATH/~/.local/bin üzerinde bulunamadı (MoE için `--backend llamacpp` önerilir).",
            )
        );
    }
    println!();

    let status_label = |target: AgentTarget| -> String {
        let found = detected.iter().find(|a| a.target == target);
        match (target, found.and_then(|a| a.installed_path.as_ref())) {
            (AgentTarget::JCode, Some(_)) => t(
                "JCode (Recommended — OpenAI /v1/chat/completions) [Installed ✓]",
                "JCode (Önerilen — OpenAI /v1/chat/completions) [Kurulu ✓]",
            )
            .to_string(),
            (AgentTarget::JCode, None) => t(
                "JCode (Recommended — OpenAI /v1/chat/completions) [Not installed — install suggested]",
                "JCode (Önerilen — OpenAI /v1/chat/completions) [Kurulu değil — kurulum önerilir]",
            )
            .to_string(),
            (tg, Some(_)) => format!(
                "{} ({}) [{}]",
                tg.label(),
                tg.protocol_label(),
                t("Installed ✓", "Kurulu ✓")
            ),
            (tg, None) => format!(
                "{} ({}) [{}]",
                tg.label(),
                tg.protocol_label(),
                t("Not installed", "Kurulu değil")
            ),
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
        .map(|&tg| {
            if tg == AgentTarget::None {
                t("No (Local usage only)", "Hayır (Sadece yerel kullanım)").to_string()
            } else {
                status_label(tg)
            }
        })
        .collect();

    let default_target = choose_default_agent(&detected);
    let default_idx = ordered_targets
        .iter()
        .position(|&tg| tg == default_target)
        .unwrap_or(0);

    let agent_idx = Select::with_theme(&theme)
        .with_prompt(t(
            "3/3  Connect the model to a local coding agent?",
            "3/3  Modeli yerel bir kodlama ajanına bağlayacak mısınız?",
        ))
        .items(&agent_options)
        .default(default_idx)
        .interact()
        .context(t("Could not read agent selection", "Ajan seçimi okunamadı"))?;

    let agent = ordered_targets[agent_idx];

    let jcode_installed = detected
        .iter()
        .any(|a| a.target == AgentTarget::JCode && a.is_installed());
    let install_jcode_confirmed = if agent == AgentTarget::JCode && !jcode_installed {
        println!();
        println!(
            "{}: {}",
            t("Official install command", "Resmi kurulum komutu"),
            official_jcode_install_command()
        );
        Confirm::with_theme(&theme)
            .with_prompt(t(
                "JCode is not installed. Install it now via the official installer?",
                "JCode bilgisayarınızda kurulu değil. Resmi yükleyiciyle şimdi kurulsun mu?",
            ))
            .default(true)
            .interact()
            .context(t(
                "Could not read JCode installation confirmation",
                "JCode kurulum onayı okunamadı",
            ))?
    } else {
        false
    };

    Ok(WizardOutcome {
        preferences: UserPreferences {
            modality,
            nvme_quota_gb,
            agent,
        },
        selected_lang,
        install_jcode_confirmed,
    })
}
