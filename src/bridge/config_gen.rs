use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use crate::planner::AgentTarget;

/// JCode `config.toml` içinde VeloceRS'in tanımlandığı adlandırılmış sağlayıcı profili.
pub const JCODE_VELOCERS_PROFILE_NAME: &str = "VeloceRS";
/// JCode `provider-velocers.env` dosya adı (`~/.config/jcode/` altında).
pub const JCODE_VELOCERS_ENV_FILE: &str = "provider-velocers.env";
/// JCode `VeloceRS` profilinin API anahtarını okuduğu ortam değişkeni.
pub const JCODE_VELOCERS_API_KEY_ENV: &str = "JCODE_PROVIDER_VELOCERS_API_KEY";

/// Seçilen yerel kodlama ajanı için hazır bağlantı komutlarını veya yapılandırma bloğunu üretir.
pub fn generate_agent_config(agent: AgentTarget, base_url: &str, model_id: &str) -> String {
    generate_agent_config_with_key(agent, base_url, model_id, "velocers-local")
}

/// Verilen API anahtarıyla seçilen yerel kodlama ajanı için hazır yapılandırmayı üretir.
pub fn generate_agent_config_with_key(
    agent: AgentTarget,
    base_url: &str,
    model_id: &str,
    api_key: &str,
) -> String {
    let clean_base = base_url.trim_end_matches('/');
    let openai_base = format!("{clean_base}/v1");

    match agent {
        AgentTarget::ClaudeCode => format!(
            "# Claude Code CLI / Desktop bağlantısı (Anthropic protokolü)\n\
             export ANTHROPIC_BASE_URL=\"{clean_base}\"\n\
             export ANTHROPIC_API_KEY=\"{api_key}\"\n\
             export ANTHROPIC_MODEL=\"{model_id}\"\n\
             claude"
        ),
        AgentTarget::Hermes => format!(
            "# Hermes (~/.hermes/config.yaml)\n\
             model:\n\
               provider: openai\n\
               base_url: \"{openai_base}\"\n\
               api_key: \"{api_key}\"\n\
               name: \"{model_id}\""
        ),
        AgentTarget::OpenCode => format!(
            "# OpenCode (opencode.json / config.json)\n\
             {{\n\
               \"provider\": {{\n\
                 \"velocers\": {{\n\
                   \"npm\": \"@ai-sdk/openai-compatible\",\n\
                   \"options\": {{\n\
                     \"baseURL\": \"{openai_base}\",\n\
                     \"apiKey\": \"{api_key}\"\n\
                   }},\n\
                   \"models\": {{\n\
                     \"{model_id}\": {{ \"name\": \"{model_id} (VeloceRS)\" }}\n\
                   }}\n\
                 }}\n\
               }},\n\
               \"model\": \"velocers/{model_id}\"\n\
             }}"
        ),
        AgentTarget::JCode => format!(
            "# JCode (~/.config/jcode/{JCODE_VELOCERS_ENV_FILE} & ~/.jcode/config.toml [{JCODE_VELOCERS_PROFILE_NAME}])\n\
             OPENAI_COMPAT_BASE_URL=\"{openai_base}\"\n\
             OPENAI_COMPAT_API_KEY=\"{api_key}\"\n\
             OPENAI_COMPAT_MODEL=\"{model_id}\"\n\
             \n\
             # JCode başlatma komutu (VeloceRS sağlayıcı profili):\n\
             jcode --provider-profile {JCODE_VELOCERS_PROFILE_NAME} --model {model_id}"
        ),
        AgentTarget::None => format!(
            "# Genel yerel API uç noktaları\n\
             # OpenAI uyumlu   : {openai_base}/chat/completions (GET {openai_base}/models)\n\
             # Anthropic uyumlu: {clean_base}/v1/messages\n\
             # API Anahtarı    : {api_key}\n\
             # Model ID        : {model_id}"
        ),
    }
}

/// Varsayılan JCode uygulama yapılandırma dizinini döndürür (`~/.config/jcode`).
pub fn default_jcode_config_dir() -> Option<PathBuf> {
    if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME")
        && !xdg.is_empty()
    {
        return Some(PathBuf::from(xdg).join("jcode"));
    }
    std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".config").join("jcode"))
}

/// Varsayılan JCode OpenAI-uyumlu ortam dosyasının yolunu döndürür
/// (`~/.config/jcode/openai-compatible.env`).
pub fn default_jcode_env_path() -> Option<PathBuf> {
    default_jcode_config_dir().map(|dir| dir.join("openai-compatible.env"))
}

/// Varsayılan JCode `VeloceRS` sağlayıcı API anahtarı dosyasını döndürür
/// (`~/.config/jcode/provider-velocers.env`).
pub fn default_jcode_velocers_env_path() -> Option<PathBuf> {
    default_jcode_config_dir().map(|dir| dir.join(JCODE_VELOCERS_ENV_FILE))
}

/// Varsayılan JCode `config.toml` yolunu döndürür (`~/.jcode/config.toml`).
pub fn default_jcode_config_toml_path() -> Option<PathBuf> {
    std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".jcode").join("config.toml"))
}

/// JCode `provider-velocers.env` dosyasını güncel API anahtarıyla (`0600`) yazar.
pub fn write_jcode_velocers_env_file(path: &Path, api_key: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).with_context(|| {
            format!(
                "JCode yapılandırma dizini oluşturulamadı: {}",
                parent.display()
            )
        })?;
    }

    let out = format!("{JCODE_VELOCERS_API_KEY_ENV}=\"{api_key}\"\n");
    std::fs::write(path, out)
        .with_context(|| format!("JCode VeloceRS env dosyası yazılamadı: {}", path.display()))?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    }

    Ok(())
}

fn escape_toml_basic_string(raw: &str) -> String {
    raw.replace('\\', "\\\\").replace('"', "\\\"")
}

fn is_velocers_profile_header(trimmed_line: &str) -> bool {
    let lower = trimmed_line.to_ascii_lowercase();
    lower == "[providers.velocers]"
        || lower.starts_with("[providers.velocers.")
        || lower == "[[providers.velocers.models]]"
}

/// JCode `config.toml` içindeki `[providers.VeloceRS]` ve `[[providers.VeloceRS.models]]`
/// bölümlerini diğer tüm ayarları koruyarak oluşturur veya aktif modelle günceller.
pub fn upsert_jcode_velocers_profile(
    config_toml_path: &Path,
    base_url: &str,
    model_id: &str,
) -> Result<()> {
    if let Some(parent) = config_toml_path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("JCode config dizini oluşturulamadı: {}", parent.display()))?;
    }

    let existing = if config_toml_path.is_file() {
        std::fs::read_to_string(config_toml_path).with_context(|| {
            format!(
                "JCode config.toml okunamadı: {}",
                config_toml_path.display()
            )
        })?
    } else {
        String::new()
    };

    let mut kept_lines: Vec<&str> = Vec::new();
    let mut skipping_velocers_section = false;
    for line in existing.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            skipping_velocers_section = is_velocers_profile_header(trimmed);
            if skipping_velocers_section {
                continue;
            }
        }
        if !skipping_velocers_section {
            kept_lines.push(line);
        }
    }

    while kept_lines.last().is_some_and(|l| l.trim().is_empty()) {
        kept_lines.pop();
    }

    let openai_base = escape_toml_basic_string(&format!("{}/v1", base_url.trim_end_matches('/')));
    let escaped_model = escape_toml_basic_string(model_id.trim());

    let mut out = kept_lines.join("\n");
    if !out.is_empty() {
        out.push_str("\n\n");
    }
    out.push_str(&format!(
        "[providers.{JCODE_VELOCERS_PROFILE_NAME}]\n\
         type = \"openai-compatible\"\n\
         base_url = \"{openai_base}\"\n\
         auth = \"bearer\"\n\
         api_key_env = \"{JCODE_VELOCERS_API_KEY_ENV}\"\n\
         env_file = \"{JCODE_VELOCERS_ENV_FILE}\"\n\
         default_model = \"{escaped_model}\"\n\
         requires_api_key = true\n\
         \n\
         [[providers.{JCODE_VELOCERS_PROFILE_NAME}.models]]\n\
         id = \"{escaped_model}\"\n"
    ));

    std::fs::write(config_toml_path, out).with_context(|| {
        format!(
            "JCode config.toml yazılamadı: {}",
            config_toml_path.display()
        )
    })?;

    Ok(())
}

/// JCode `openai-compatible.env` dosyasını güncel `base_url`, `model_id` ve `api_key` ile yazar.
///
/// Dosyada mevcut başka kullanıcı satırları varsa korunur; yalnızca
/// `OPENAI_COMPAT_BASE_URL`, `OPENAI_COMPAT_API_KEY` ve `OPENAI_COMPAT_MODEL` güncellenir.
/// Unix sistemlerde dosya izinleri `0600` olarak ayarlanır.
pub fn write_jcode_env_file(
    path: &Path,
    base_url: &str,
    model_id: &str,
    api_key: &str,
) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).with_context(|| {
            format!(
                "JCode yapılandırma dizini oluşturulamadı: {}",
                parent.display()
            )
        })?;
    }

    let clean_base = base_url.trim_end_matches('/');
    let openai_base = format!("{clean_base}/v1");

    let mut preserved_lines: Vec<String> = Vec::new();
    if path.is_file()
        && let Ok(existing) = std::fs::read_to_string(path)
    {
        for line in existing.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with("OPENAI_COMPAT_BASE_URL=")
                || trimmed.starts_with("OPENAI_COMPAT_API_KEY=")
                || trimmed.starts_with("OPENAI_COMPAT_MODEL=")
            {
                continue;
            }
            preserved_lines.push(line.to_string());
        }
    }

    let mut out = String::new();
    for line in preserved_lines {
        out.push_str(&line);
        out.push('\n');
    }
    out.push_str(&format!("OPENAI_COMPAT_BASE_URL=\"{openai_base}\"\n"));
    out.push_str(&format!("OPENAI_COMPAT_API_KEY=\"{api_key}\"\n"));
    out.push_str(&format!("OPENAI_COMPAT_MODEL=\"{model_id}\"\n"));

    std::fs::write(path, out)
        .with_context(|| format!("JCode env dosyası yazılamadı: {}", path.display()))?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    }

    Ok(())
}

/// Varsayılan OpenCode yapılandırma dosyası yolu (`~/.config/opencode/opencode.json`).
pub fn default_opencode_config_path() -> Option<PathBuf> {
    if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME")
        && !xdg.is_empty()
    {
        return Some(PathBuf::from(xdg).join("opencode").join("opencode.json"));
    }
    std::env::var_os("HOME").map(|home| {
        PathBuf::from(home)
            .join(".config")
            .join("opencode")
            .join("opencode.json")
    })
}

/// Varsayılan Hermes yapılandırma dosyası yolu (`~/.hermes/config.yaml`).
pub fn default_hermes_config_path() -> Option<PathBuf> {
    std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".hermes").join("config.yaml"))
}

/// OpenCode `opencode.json` dosyasında yalnızca `provider.velocers` ve `model` alanlarını
/// mevcut diğer sağlayıcı/ayarları koruyarak birleştirip `0600` izinleriyle yazar.
///
/// Mevcut dosya geçerli bir JSON nesnesi değilse kullanıcı dosyasını bozmamak için hata döndürür.
pub fn write_opencode_config_file(
    path: &Path,
    base_url: &str,
    model_id: &str,
    api_key: &str,
) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).with_context(|| {
            format!(
                "OpenCode yapılandırma dizini oluşturulamadı: {}",
                parent.display()
            )
        })?;
    }

    let mut root: serde_json::Value = if path.is_file() {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("OpenCode yapılandırması okunamadı: {}", path.display()))?;
        let parsed: serde_json::Value = serde_json::from_str(&raw).with_context(|| {
            format!(
                "Mevcut OpenCode yapılandırması geçerli JSON değil (dosya korunuyor): {}",
                path.display()
            )
        })?;
        if !parsed.is_object() {
            anyhow::bail!(
                "Mevcut OpenCode yapılandırması JSON nesnesi değil (dosya korunuyor): {}",
                path.display()
            );
        }
        parsed
    } else {
        serde_json::json!({})
    };

    let clean_base = base_url.trim_end_matches('/');
    let openai_base = format!("{clean_base}/v1");

    let root_obj = root.as_object_mut().expect("checked object");
    let providers_entry = root_obj
        .entry("provider")
        .or_insert_with(|| serde_json::json!({}));
    if !providers_entry.is_object() {
        anyhow::bail!(
            "OpenCode yapılandırmasında `provider` alanı JSON nesnesi değil (dosya korunuyor): {}",
            path.display()
        );
    }
    let providers_obj = providers_entry.as_object_mut().expect("checked object");
    providers_obj.insert(
        "velocers".to_string(),
        serde_json::json!({
            "npm": "@ai-sdk/openai-compatible",
            "options": {
                "baseURL": openai_base,
                "apiKey": api_key
            },
            "models": {
                model_id: {
                    "name": format!("{model_id} (VeloceRS)")
                }
            }
        }),
    );
    root_obj.insert(
        "model".to_string(),
        serde_json::Value::String(format!("velocers/{model_id}")),
    );

    let serialized = serde_json::to_string_pretty(&root)
        .context("OpenCode yapılandırması JSON'a dönüştürülemedi")?;
    std::fs::write(path, format!("{serialized}\n"))
        .with_context(|| format!("OpenCode yapılandırması yazılamadı: {}", path.display()))?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    }

    Ok(())
}

/// Seçilen ajan için desteklenen yerel yapılandırma dosyasını aktif API anahtarıyla eşitler.
///
/// - **JCode:** `openai-compatible.env`, `provider-velocers.env` (`0600`) ve `~/.jcode/config.toml`
///   içindeki `[providers.VeloceRS]` profilini günceller.
/// - **OpenCode:** `~/.config/opencode/opencode.json` içinde yalnızca `provider.velocers` ve
///   `model` alanlarını birleştirir (`0600`).
/// - **Hermes:** `~/.hermes/config.yaml` henüz yoksa oluşturur (`0600`); varsa kullanıcı dosyasını
///   ezmeden `Ok(None)` döner (`velocers code` ortam değişkenlerini doğrudan aktarır).
/// - **Claude Code / None:** Mevcut kullanıcı dosyalarını ezmemek için `Ok(None)` döner.
pub fn sync_agent_config_file(
    agent: AgentTarget,
    base_url: &str,
    model_id: &str,
    api_key: &str,
) -> Result<Option<PathBuf>> {
    match agent {
        AgentTarget::JCode => {
            let config_dir = default_jcode_config_dir().context(
                "HOME veya XDG_CONFIG_HOME bulunamadığı için JCode yapılandırma dosyası yazılamadı",
            )?;
            let env_path = config_dir.join("openai-compatible.env");
            write_jcode_env_file(&env_path, base_url, model_id, api_key)?;

            let velocers_env_path = config_dir.join(JCODE_VELOCERS_ENV_FILE);
            write_jcode_velocers_env_file(&velocers_env_path, api_key)?;

            if let Some(config_toml_path) = default_jcode_config_toml_path() {
                upsert_jcode_velocers_profile(&config_toml_path, base_url, model_id)?;
            }

            // Eski model adının /model seçicide takılı kalmaması için önbelleği temizle.
            let stale_catalog_cache = config_dir.join("remote_model_catalog_cache.json");
            if stale_catalog_cache.is_file() {
                let _ = std::fs::remove_file(&stale_catalog_cache);
            }

            Ok(Some(env_path))
        }
        AgentTarget::OpenCode => {
            let opencode_path = default_opencode_config_path().context(
                "HOME veya XDG_CONFIG_HOME bulunamadığı için OpenCode yapılandırması yazılamadı",
            )?;
            write_opencode_config_file(&opencode_path, base_url, model_id, api_key)?;
            Ok(Some(opencode_path))
        }
        AgentTarget::Hermes => {
            let Some(hermes_path) = default_hermes_config_path() else {
                return Ok(None);
            };
            if hermes_path.exists() {
                return Ok(None);
            }
            if let Some(parent) = hermes_path.parent() {
                std::fs::create_dir_all(parent).with_context(|| {
                    format!(
                        "Hermes yapılandırma dizini oluşturulamadı: {}",
                        parent.display()
                    )
                })?;
            }
            let openai_base = format!("{}/v1", base_url.trim_end_matches('/'));
            let yaml = format!(
                "model:\n  provider: openai\n  base_url: \"{openai_base}\"\n  api_key: \"{api_key}\"\n  name: \"{model_id}\"\n"
            );
            std::fs::write(&hermes_path, yaml).with_context(|| {
                format!(
                    "Hermes yapılandırması yazılamadı: {}",
                    hermes_path.display()
                )
            })?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ =
                    std::fs::set_permissions(&hermes_path, std::fs::Permissions::from_mode(0o600));
            }
            Ok(Some(hermes_path))
        }
        AgentTarget::ClaudeCode | AgentTarget::None => Ok(None),
    }
}

/// Seçilen ajana ait hazır yapılandırmayı terminalde düzenli bir bölüm halinde yazdırır.
pub fn print_agent_config(agent: AgentTarget, base_url: &str, model_id: &str) {
    print_agent_config_with_key(agent, base_url, model_id, "velocers-local");
}

/// Verilen API anahtarıyla seçilen ajana ait hazır yapılandırmayı terminalde yazdırır.
pub fn print_agent_config_with_key(
    agent: AgentTarget,
    base_url: &str,
    model_id: &str,
    api_key: &str,
) {
    let snippet = generate_agent_config_with_key(agent, base_url, model_id, api_key);
    println!();
    println!(
        "{} — {} ({})",
        crate::i18n::t("Agent Connection Config", "Ajan Bağlantı Yapılandırması"),
        agent.label(),
        agent.protocol_label()
    );
    println!("────────────────────────────────────────────────────────────");
    println!("{snippet}");
    println!("────────────────────────────────────────────────────────────");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_expected_configs_for_all_agents() {
        let claude = generate_agent_config(
            AgentTarget::ClaudeCode,
            "http://127.0.0.1:8080",
            "qwen3-30b-a3b",
        );
        assert!(claude.contains("ANTHROPIC_BASE_URL=\"http://127.0.0.1:8080\""));
        assert!(claude.contains("qwen3-30b-a3b"));

        let hermes = generate_agent_config(
            AgentTarget::Hermes,
            "http://127.0.0.1:8080",
            "qwen3-30b-a3b",
        );
        assert!(hermes.contains("config.yaml"));
        assert!(hermes.contains("http://127.0.0.1:8080/v1"));

        let opencode = generate_agent_config(
            AgentTarget::OpenCode,
            "http://127.0.0.1:8080",
            "gemma-4-26b-a4b",
        );
        assert!(opencode.contains("baseURL"));
        assert!(opencode.contains("velocers/gemma-4-26b-a4b"));

        let jcode =
            generate_agent_config(AgentTarget::JCode, "http://127.0.0.1:8080", "qwen3-30b-a3b");
        assert!(jcode.contains("provider-velocers.env"));
        assert!(jcode.contains("OPENAI_COMPAT_BASE_URL=\"http://127.0.0.1:8080/v1\""));
        assert!(jcode.contains("OPENAI_COMPAT_API_KEY=\"velocers-local\""));
        assert!(jcode.contains("OPENAI_COMPAT_MODEL=\"qwen3-30b-a3b\""));
        assert!(jcode.contains("jcode --provider-profile VeloceRS --model qwen3-30b-a3b"));

        let none =
            generate_agent_config(AgentTarget::None, "http://127.0.0.1:8080/", "qwen3-30b-a3b");
        assert!(none.contains("http://127.0.0.1:8080/v1/messages"));
        assert!(none.contains("http://127.0.0.1:8080/v1/chat/completions"));
    }

    #[test]
    fn write_jcode_env_file_updates_key_and_preserves_custom_lines() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "velocers_jcode_env_{}_{}.env",
            std::process::id(),
            nanos
        ));

        std::fs::write(
            &path,
            "# Kişisel yorum\nCUSTOM_FLAG=\"1\"\nOPENAI_COMPAT_API_KEY=\"velocers-local\"\n",
        )
        .unwrap();

        write_jcode_env_file(
            &path,
            "http://127.0.0.1:8080/",
            "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_M",
            "vrs_secret123",
        )
        .expect("JCode env güncellenmeli");

        let content = std::fs::read_to_string(&path).unwrap();
        assert!(content.contains("# Kişisel yorum"));
        assert!(content.contains("CUSTOM_FLAG=\"1\""));
        assert!(content.contains("OPENAI_COMPAT_BASE_URL=\"http://127.0.0.1:8080/v1\""));
        assert!(content.contains("OPENAI_COMPAT_API_KEY=\"vrs_secret123\""));
        assert!(
            content.contains(
                "OPENAI_COMPAT_MODEL=\"unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_M\""
            )
        );
        assert!(!content.contains("velocers-local"));

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn upsert_jcode_velocers_profile_creates_updates_and_preserves_other_sections() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "velocers_jcode_profile_{}_{}",
            std::process::id(),
            nanos
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let toml_path = dir.join("config.toml");
        let env_path = dir.join(JCODE_VELOCERS_ENV_FILE);

        std::fs::write(
            &toml_path,
            "[provider]\nmax_retries = 8\n\n[agents]\nswarm_spawn_mode = \"inline\"\n",
        )
        .unwrap();

        upsert_jcode_velocers_profile(
            &toml_path,
            "http://127.0.0.1:8080/",
            "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_M",
        )
        .unwrap();
        let first = std::fs::read_to_string(&toml_path).unwrap();
        assert!(first.contains("[provider]\nmax_retries = 8"));
        assert!(first.contains("[agents]\nswarm_spawn_mode = \"inline\""));
        assert!(first.contains("[providers.VeloceRS]"));
        assert!(
            first.contains("default_model = \"unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_M\"")
        );
        assert!(first.contains("[[providers.VeloceRS.models]]"));

        // Model değişiminde eski VeloceRS bloğu temizlenip yenisi yazılmalı.
        upsert_jcode_velocers_profile(
            &toml_path,
            "http://127.0.0.1:8080",
            "ggml-org/gpt-oss-20b-GGUF",
        )
        .unwrap();
        let second = std::fs::read_to_string(&toml_path).unwrap();
        assert_eq!(second.matches("[providers.VeloceRS]").count(), 1);
        assert_eq!(second.matches("[[providers.VeloceRS.models]]").count(), 1);
        assert!(second.contains("default_model = \"ggml-org/gpt-oss-20b-GGUF\""));
        assert!(second.contains("id = \"ggml-org/gpt-oss-20b-GGUF\""));
        assert!(!second.contains("Qwen3-Coder-30B-A3B-Instruct-GGUF"));
        assert!(second.contains("[provider]\nmax_retries = 8"));
        assert!(second.contains("[agents]\nswarm_spawn_mode = \"inline\""));

        write_jcode_velocers_env_file(&env_path, "vrs_test_key").unwrap();
        let env_content = std::fs::read_to_string(&env_path).unwrap();
        assert_eq!(
            env_content,
            "JCODE_PROVIDER_VELOCERS_API_KEY=\"vrs_test_key\"\n"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&env_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn write_opencode_config_file_merges_provider_and_sets_0600() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "velocers_opencode_cfg_{}_{}",
            std::process::id(),
            nanos
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg_path = dir.join("opencode.json");

        std::fs::write(
            &cfg_path,
            r#"{"theme":"dark","provider":{"other":{"options":{"baseURL":"https://example.com"}}}}"#,
        )
        .unwrap();

        write_opencode_config_file(
            &cfg_path,
            "http://127.0.0.1:8080/",
            "ggml-org/gpt-oss-20b-GGUF",
            "vrs_secret",
        )
        .unwrap();

        let raw = std::fs::read_to_string(&cfg_path).unwrap();
        let val: serde_json::Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(val["theme"], "dark");
        assert_eq!(
            val["provider"]["other"]["options"]["baseURL"],
            "https://example.com"
        );
        assert_eq!(
            val["provider"]["velocers"]["options"]["baseURL"],
            "http://127.0.0.1:8080/v1"
        );
        assert_eq!(
            val["provider"]["velocers"]["options"]["apiKey"],
            "vrs_secret"
        );
        assert_eq!(val["model"], "velocers/ggml-org/gpt-oss-20b-GGUF");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&cfg_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        // Bozuk JSON kullanıcı dosyası sessizce ezilmemeli.
        std::fs::write(&cfg_path, "{broken json").unwrap();
        assert!(write_opencode_config_file(&cfg_path, "http://127.0.0.1:8080", "m", "k").is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
