use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use ureq::Agent;

use crate::bridge::config_gen::JCODE_VELOCERS_PROFILE_NAME;
use crate::planner::AgentTarget;

/// Resmi JCode Unix (macOS / Linux) kurulum komutu.
pub const JCODE_INSTALL_CMD_UNIX: &str = "curl -fsSL https://jcode.sh/install | bash";
/// Resmi JCode Windows PowerShell kurulum komutu.
pub const JCODE_INSTALL_CMD_WINDOWS: &str = "irm https://jcode.sh/install.ps1 | iex";

/// Geçerli platform için resmi JCode kurulum komutunu döndürür.
pub fn official_jcode_install_command() -> &'static str {
    if cfg!(windows) {
        JCODE_INSTALL_CMD_WINDOWS
    } else {
        JCODE_INSTALL_CMD_UNIX
    }
}

/// Desteklenen ajan hedefi için beklenen çalıştırılabilir dosya adını döndürür.
pub fn agent_binary_name(agent: AgentTarget) -> Option<&'static str> {
    match agent {
        AgentTarget::JCode => Some("jcode"),
        AgentTarget::ClaudeCode => Some("claude"),
        AgentTarget::OpenCode => Some("opencode"),
        AgentTarget::Hermes => Some("hermes"),
        AgentTarget::None => None,
    }
}

/// Bir ajan hedefi için kullanıcıya gösterilecek resmi kurulum ipucunu döndürür.
pub fn agent_install_hint(agent: AgentTarget) -> &'static str {
    match agent {
        AgentTarget::JCode => official_jcode_install_command(),
        AgentTarget::ClaudeCode => "npm install -g @anthropic-ai/claude-code",
        AgentTarget::OpenCode => "curl -fsSL https://opencode.ai/install | bash",
        AgentTarget::Hermes => "Hermes resmi kurulum dokümantasyonunu takip edin",
        AgentTarget::None => "",
    }
}

/// `PATH` ve yaygın kullanıcı ikili dizinlerini tekrarsız biçimde döndürür.
pub fn default_binary_search_dirs() -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    let mut push_unique = |p: PathBuf| {
        if !p.as_os_str().is_empty() && !dirs.iter().any(|existing| existing == &p) {
            dirs.push(p);
        }
    };

    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            push_unique(dir);
        }
    }

    if let Some(home) = std::env::var_os("HOME") {
        let home_dir = PathBuf::from(home);
        push_unique(home_dir.join(".local").join("bin"));
        push_unique(home_dir.join(".cargo").join("bin"));
        push_unique(home_dir.join("jcode").join("bin"));
    }

    #[cfg(unix)]
    {
        push_unique(PathBuf::from("/usr/local/bin"));
        push_unique(PathBuf::from("/usr/bin"));
    }

    dirs
}

/// Verilen dizin listesinde çalıştırılabilir `binary_name` dosyasını arar.
pub fn find_binary_in_dirs(binary_name: &str, dirs: &[PathBuf]) -> Option<PathBuf> {
    for dir in dirs {
        let candidate = dir.join(binary_name);
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
        #[cfg(windows)]
        {
            let exe_candidate = dir.join(format!("{binary_name}.exe"));
            if is_executable_file(&exe_candidate) {
                return Some(exe_candidate);
            }
        }
    }
    None
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        (meta.permissions().mode() & 0o111) != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Varsayılan arama dizinlerinde bir ikili dosyanın kurulu yolunu döndürür.
pub fn find_binary(binary_name: &str) -> Option<PathBuf> {
    let dirs = default_binary_search_dirs();
    find_binary_in_dirs(binary_name, &dirs)
}

/// Sistemde `llama-server` ikilisinin kurulu olup olmadığını kontrol eder.
pub fn detect_llama_server() -> Option<PathBuf> {
    find_binary("llama-server")
}

/// Bilgisayarda tespit edilen tek bir yerel kodlama ajanının durumu.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DetectedAgent {
    pub target: AgentTarget,
    pub binary_name: String,
    pub installed_path: Option<PathBuf>,
    pub is_recommended: bool,
}

impl DetectedAgent {
    pub fn is_installed(&self) -> bool {
        self.installed_path.is_some()
    }
}

/// Desteklenen tüm yerel kodlama ajanlarını verilen dizinlerde tarar.
/// Sıra: `JCode` (önerilen), `Claude Code`, `OpenCode`, `Hermes`.
pub fn detect_installed_agents_in_dirs(dirs: &[PathBuf]) -> Vec<DetectedAgent> {
    let specs = [
        (AgentTarget::JCode, "jcode", true),
        (AgentTarget::ClaudeCode, "claude", false),
        (AgentTarget::OpenCode, "opencode", false),
        (AgentTarget::Hermes, "hermes", false),
    ];

    specs
        .into_iter()
        .map(|(target, bin, is_recommended)| DetectedAgent {
            target,
            binary_name: bin.to_string(),
            installed_path: find_binary_in_dirs(bin, dirs),
            is_recommended,
        })
        .collect()
}

/// Varsayılan arama dizinlerinde desteklenen kodlama ajanlarını tespit eder.
pub fn detect_installed_agents() -> Vec<DetectedAgent> {
    let dirs = default_binary_search_dirs();
    detect_installed_agents_in_dirs(&dirs)
}

/// Tespit sonuçlarına göre en uygun varsayılan kodlama ajanını seçer:
/// 1. JCode kuruluysa `JCode`,
/// 2. Başka bir ajan kuruluysa ilk tespit edilen ajan,
/// 3. Hiçbiri kurulu değilse önerilen `JCode` (opsiyonel kurulum sorulabilmesi için).
pub fn choose_default_agent(detected: &[DetectedAgent]) -> AgentTarget {
    if detected
        .iter()
        .any(|a| a.target == AgentTarget::JCode && a.is_installed())
    {
        return AgentTarget::JCode;
    }
    if let Some(first_installed) = detected.iter().find(|a| a.is_installed()) {
        return first_installed.target;
    }
    AgentTarget::JCode
}

/// Kullanıcı açık onay verdiğinde JCode'u kendi resmi yükleyicisiyle kurar.
///
/// Bu işlev **asla** kullanıcı izni alınmadan çağrılmamalıdır.
pub fn install_jcode_official() -> Result<Option<PathBuf>> {
    let cmd = official_jcode_install_command();
    println!("Resmi JCode yükleyicisi çalıştırılıyor: {cmd}");

    #[cfg(unix)]
    let status = Command::new("bash")
        .args(["-c", cmd])
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .with_context(|| format!("JCode kurulum komutu başlatılamadı: {cmd}"))?;

    #[cfg(windows)]
    let status = Command::new("powershell")
        .args(["-NoProfile", "-Command", cmd])
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .with_context(|| format!("JCode kurulum komutu başlatılamadı: {cmd}"))?;

    if !status.success() {
        bail!("JCode resmi kurulumu başarısız oldu (çıkış kodu: {status}).");
    }

    Ok(find_binary("jcode"))
}

/// Bir kodlama ajanını VeloceRS'e bağlı şekilde başlatmak için tam süreç tanımı.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentLaunchSpec {
    pub program: PathBuf,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
}

/// Seçilen ajan için CLI argümanlarını ve ortam değişkenlerini oluşturur.
pub fn build_agent_launch_spec(
    agent: AgentTarget,
    binary_path: PathBuf,
    base_url: &str,
    model_id: &str,
    api_key: &str,
    extra_args: &[String],
) -> Result<AgentLaunchSpec> {
    let clean_base = base_url.trim_end_matches('/');
    let openai_base = format!("{clean_base}/v1");

    match agent {
        AgentTarget::JCode => {
            let mut args = vec![
                "--provider-profile".to_string(),
                JCODE_VELOCERS_PROFILE_NAME.to_string(),
                "--model".to_string(),
                model_id.to_string(),
            ];
            args.extend(extra_args.iter().cloned());
            Ok(AgentLaunchSpec {
                program: binary_path,
                args,
                env: Vec::new(),
            })
        }
        AgentTarget::ClaudeCode => Ok(AgentLaunchSpec {
            program: binary_path,
            args: extra_args.to_vec(),
            env: vec![
                ("ANTHROPIC_BASE_URL".to_string(), clean_base.to_string()),
                ("ANTHROPIC_API_KEY".to_string(), api_key.to_string()),
                ("ANTHROPIC_MODEL".to_string(), model_id.to_string()),
            ],
        }),
        AgentTarget::OpenCode => Ok(AgentLaunchSpec {
            program: binary_path,
            args: extra_args.to_vec(),
            env: vec![("OPENAI_API_KEY".to_string(), api_key.to_string())],
        }),
        AgentTarget::Hermes => Ok(AgentLaunchSpec {
            program: binary_path,
            args: extra_args.to_vec(),
            env: vec![
                ("OPENAI_BASE_URL".to_string(), openai_base),
                ("OPENAI_API_KEY".to_string(), api_key.to_string()),
                ("OPENAI_MODEL".to_string(), model_id.to_string()),
            ],
        }),
        AgentTarget::None => {
            bail!(
                "`velocers code` bir kodlama ajanı gerektirir. `--agent <jcode|claude-code|opencode|hermes>` belirtin veya doğrudan sohbet için `velocers run` kullanın."
            )
        }
    }
}

/// Halihazırda çalışan bir VeloceRS köprüsünün `/health` özeti.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunningBridgeInfo {
    pub model: String,
    pub backend: String,
    pub auth_required: bool,
}

fn format_loopback_base_url(host: &str, port: u16) -> String {
    let trimmed = host.trim();
    if trimmed.contains(':') && !trimmed.starts_with('[') {
        format!("http://[{trimmed}]:{port}")
    } else {
        format!("http://{trimmed}:{port}")
    }
}

/// Verilen yerel `host:port` üzerinde çalışan bir `velocers-bridge` örneği olup olmadığını yoklar.
/// Loopback isteklerinin `HTTP_PROXY` tarafından kesilmemesi için proxy devre dışıdır.
pub fn probe_running_velocers(host: &str, port: u16) -> Option<RunningBridgeInfo> {
    let url = format!("{}/health", format_loopback_base_url(host, port));
    let config = Agent::config_builder()
        .proxy(None)
        .timeout_connect(Some(Duration::from_secs(2)))
        .timeout_recv_response(Some(Duration::from_secs(2)))
        .timeout_recv_body(Some(Duration::from_secs(2)))
        .http_status_as_error(false)
        .build();
    let agent = Agent::new_with_config(config);

    let mut resp = agent.get(&url).call().ok()?;
    if resp.status().as_u16() != 200 {
        return None;
    }
    let body = resp.body_mut().read_to_string().ok()?;
    let json: serde_json::Value = serde_json::from_str(&body).ok()?;
    if json.get("service").and_then(|v| v.as_str()) != Some("velocers-bridge") {
        return None;
    }
    if json.get("status").and_then(|v| v.as_str()) != Some("ok") {
        return None;
    }
    Some(RunningBridgeInfo {
        model: json
            .get("model")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string(),
        backend: json
            .get("backend")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string(),
        auth_required: json
            .get("auth_required")
            .and_then(|v| v.as_bool())
            .unwrap_or(false),
    })
}

/// `velocers code` tarafından arka planda başlatılan `velocers serve` günlük dosyasının yolu.
pub fn default_serve_log_path() -> PathBuf {
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME")
        && !xdg.is_empty()
    {
        return PathBuf::from(xdg).join("velocers").join("serve.log");
    }
    if let Some(home) = std::env::var_os("HOME") {
        return PathBuf::from(home)
            .join(".cache")
            .join("velocers")
            .join("serve.log");
    }
    std::env::temp_dir().join("velocers-serve.log")
}

/// Arka plan sunucu günlüğünün son `max_lines` satırını hata teşhisi için okur.
pub fn read_tail_lines(path: &Path, max_lines: usize) -> String {
    let Ok(content) = fs::read_to_string(path) else {
        return String::new();
    };
    let lines: Vec<&str> = content.lines().collect();
    let start = lines.len().saturating_sub(max_lines);
    lines[start..].join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::get;
    use axum::{Json, Router};
    use serde_json::json;
    use tokio::net::TcpListener;

    fn make_temp_dir(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "velocers_agent_launcher_{tag}_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_fake_exec(dir: &Path, name: &str) -> PathBuf {
        let path = dir.join(name);
        fs::write(&path, "#!/bin/sh\nexit 0\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
        }
        path
    }

    #[test]
    fn detects_executable_binaries_and_skips_non_executable() {
        let dir = make_temp_dir("detect");
        let claude = write_fake_exec(&dir, "claude");
        let non_exec = dir.join("jcode");
        fs::write(&non_exec, "not executable").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&non_exec, fs::Permissions::from_mode(0o644)).unwrap();
        }

        let detected = detect_installed_agents_in_dirs(std::slice::from_ref(&dir));
        assert_eq!(detected.len(), 4);
        assert_eq!(detected[0].target, AgentTarget::JCode);
        assert!(detected[0].is_recommended);
        #[cfg(unix)]
        assert!(!detected[0].is_installed());
        assert_eq!(detected[1].target, AgentTarget::ClaudeCode);
        assert_eq!(
            detected[1].installed_path.as_deref(),
            Some(claude.as_path())
        );
        assert!(!detected[2].is_installed());
        assert!(!detected[3].is_installed());

        // JCode kurulu değilse tespit edilen Claude Code varsayılan seçilir.
        assert_eq!(choose_default_agent(&detected), AgentTarget::ClaudeCode);

        // JCode kurulduğunda öncelikli önerilen olarak JCode seçilir.
        write_fake_exec(&dir, "jcode");
        let detected_with_jcode = detect_installed_agents_in_dirs(std::slice::from_ref(&dir));
        assert_eq!(
            choose_default_agent(&detected_with_jcode),
            AgentTarget::JCode
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn choose_default_agent_falls_back_to_jcode_when_none_installed() {
        let dir = make_temp_dir("empty");
        let detected = detect_installed_agents_in_dirs(std::slice::from_ref(&dir));
        assert!(detected.iter().all(|a| !a.is_installed()));
        assert_eq!(choose_default_agent(&detected), AgentTarget::JCode);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn build_agent_launch_spec_formats_each_agent_correctly() {
        let extra = vec!["--verbose".to_string()];

        let jcode = build_agent_launch_spec(
            AgentTarget::JCode,
            PathBuf::from("/usr/bin/jcode"),
            "http://127.0.0.1:8080/",
            "ggml-org/gpt-oss-20b-GGUF",
            "vrs_secret",
            &extra,
        )
        .unwrap();
        assert_eq!(
            jcode.args,
            vec![
                "--provider-profile",
                "VeloceRS",
                "--model",
                "ggml-org/gpt-oss-20b-GGUF",
                "--verbose"
            ]
        );
        assert!(jcode.env.is_empty());

        let claude = build_agent_launch_spec(
            AgentTarget::ClaudeCode,
            PathBuf::from("/usr/local/bin/claude"),
            "http://127.0.0.1:8080/",
            "qwen3-30b-a3b",
            "vrs_secret",
            &[],
        )
        .unwrap();
        assert!(
            claude
                .env
                .contains(&("ANTHROPIC_BASE_URL".into(), "http://127.0.0.1:8080".into()))
        );
        assert!(
            claude
                .env
                .contains(&("ANTHROPIC_API_KEY".into(), "vrs_secret".into()))
        );
        assert!(
            claude
                .env
                .contains(&("ANTHROPIC_MODEL".into(), "qwen3-30b-a3b".into()))
        );

        let hermes = build_agent_launch_spec(
            AgentTarget::Hermes,
            PathBuf::from("/home/u/.local/bin/hermes"),
            "http://127.0.0.1:8080",
            "gpt-oss-20b",
            "vrs_secret",
            &[],
        )
        .unwrap();
        assert!(
            hermes
                .env
                .contains(&("OPENAI_BASE_URL".into(), "http://127.0.0.1:8080/v1".into()))
        );
        assert!(
            hermes
                .env
                .contains(&("OPENAI_MODEL".into(), "gpt-oss-20b".into()))
        );

        let opencode = build_agent_launch_spec(
            AgentTarget::OpenCode,
            PathBuf::from("/usr/bin/opencode"),
            "http://127.0.0.1:8080",
            "gpt-oss-20b",
            "vrs_secret",
            &[],
        )
        .unwrap();
        assert!(
            opencode
                .env
                .contains(&("OPENAI_API_KEY".into(), "vrs_secret".into()))
        );

        assert!(
            build_agent_launch_spec(
                AgentTarget::None,
                PathBuf::from("/bin/false"),
                "http://127.0.0.1:8080",
                "m",
                "k",
                &[]
            )
            .is_err()
        );
    }

    #[tokio::test]
    async fn probe_running_velocers_detects_mock_health_and_rejects_foreign_service() {
        let app = Router::new().route(
            "/health",
            get(|| async {
                Json(json!({
                    "status": "ok",
                    "service": "velocers-bridge",
                    "model": "ggml-org/gpt-oss-20b-GGUF",
                    "backend": "llamacpp-moe",
                    "auth_required": true
                }))
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let info = tokio::task::spawn_blocking(move || probe_running_velocers("127.0.0.1", port))
            .await
            .unwrap()
            .expect("expected velocers-bridge to be detected");
        assert_eq!(info.model, "ggml-org/gpt-oss-20b-GGUF");
        assert_eq!(info.backend, "llamacpp-moe");
        assert!(info.auth_required);

        // Farklı servis yanıtı None dönmeli.
        let foreign = Router::new().route(
            "/health",
            get(|| async { Json(json!({ "status": "ok", "service": "other-app" })) }),
        );
        let listener2 = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port2 = listener2.local_addr().unwrap().port();
        tokio::spawn(async move {
            let _ = axum::serve(listener2, foreign).await;
        });
        let info2 = tokio::task::spawn_blocking(move || probe_running_velocers("127.0.0.1", port2))
            .await
            .unwrap();
        assert!(info2.is_none());
    }
}
