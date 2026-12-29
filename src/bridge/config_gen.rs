use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use crate::planner::AgentTarget;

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
            "# JCode (~/.config/jcode/openai-compatible.env)\n\
             OPENAI_COMPAT_BASE_URL=\"{openai_base}\"\n\
             OPENAI_COMPAT_API_KEY=\"{api_key}\"\n\
             OPENAI_COMPAT_MODEL=\"{model_id}\"\n\
             \n\
             # JCode başlatma komutu:\n\
             jcode --provider openai-compatible --model {model_id}"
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

/// Varsayılan JCode OpenAI-uyumlu ortam dosyasının yolunu döndürür
/// (`~/.config/jcode/openai-compatible.env`).
pub fn default_jcode_env_path() -> Option<PathBuf> {
    if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME")
        && !xdg.is_empty()
    {
        return Some(
            PathBuf::from(xdg)
                .join("jcode")
                .join("openai-compatible.env"),
        );
    }
    std::env::var_os("HOME").map(|home| {
        PathBuf::from(home)
            .join(".config")
            .join("jcode")
            .join("openai-compatible.env")
    })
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

/// Seçilen ajan için desteklenen yerel yapılandırma dosyasını aktif API anahtarıyla eşitler.
///
/// Şu an JCode (`~/.config/jcode/openai-compatible.env`) doğrudan dosyaya yazılır;
/// diğer ajanlarda mevcut kullanıcı dosyalarını ezmemek için `Ok(None)` döner.
pub fn sync_agent_config_file(
    agent: AgentTarget,
    base_url: &str,
    model_id: &str,
    api_key: &str,
) -> Result<Option<PathBuf>> {
    match agent {
        AgentTarget::JCode => {
            let path = default_jcode_env_path().context(
                "HOME veya XDG_CONFIG_HOME bulunamadığı için JCode env dosyası yazılamadı",
            )?;
            write_jcode_env_file(&path, base_url, model_id, api_key)?;
            Ok(Some(path))
        }
        AgentTarget::ClaudeCode
        | AgentTarget::Hermes
        | AgentTarget::OpenCode
        | AgentTarget::None => Ok(None),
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
        "Ajan Bağlantı Yapılandırması — {} ({})",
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
        assert!(jcode.contains("~/.config/jcode/openai-compatible.env"));
        assert!(jcode.contains("OPENAI_COMPAT_BASE_URL=\"http://127.0.0.1:8080/v1\""));
        assert!(jcode.contains("OPENAI_COMPAT_API_KEY=\"velocers-local\""));
        assert!(jcode.contains("OPENAI_COMPAT_MODEL=\"qwen3-30b-a3b\""));
        assert!(jcode.contains("jcode --provider openai-compatible --model qwen3-30b-a3b"));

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
}
