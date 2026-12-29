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
        let claude =
            generate_agent_config(AgentTarget::ClaudeCode, "http://127.0.0.1:8080", "qwen3-30b-a3b");
        assert!(claude.contains("ANTHROPIC_BASE_URL=\"http://127.0.0.1:8080\""));
        assert!(claude.contains("qwen3-30b-a3b"));

        let hermes =
            generate_agent_config(AgentTarget::Hermes, "http://127.0.0.1:8080", "qwen3-30b-a3b");
        assert!(hermes.contains("config.yaml"));
        assert!(hermes.contains("http://127.0.0.1:8080/v1"));

        let opencode =
            generate_agent_config(AgentTarget::OpenCode, "http://127.0.0.1:8080", "gemma-4-26b-a4b");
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
}
