use std::collections::VecDeque;
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::Result;
use axum::http::HeaderMap;
use serde::{Deserialize, Serialize};

use crate::engine::backend::{DEFAULT_STARTUP_TIMEOUT_SECS, EngineConfig};
use crate::engine::candle_engine::CandleEmbeddedConfig;
use crate::engine::llamacpp::{
    DEFAULT_LLAMACPP_CTX_SIZE, DEFAULT_LLAMACPP_KV_CACHE_TYPE, LlamaCppConfig,
};
use crate::planner::{ActivePlan, AgentTarget};

use super::{BackendOverloadedError, CanonicalRequest, CanonicalResponse, InferenceBackend};

const MAX_TRAFFIC_ENTRIES: usize = 100;
const MAX_PREVIEW_CHARS: usize = 240;

pub(crate) fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub(crate) fn truncate_utf8_chars(input: &str, max_chars: usize) -> String {
    if input.chars().count() <= max_chars {
        return input.to_string();
    }
    let mut out: String = input.chars().take(max_chars).collect();
    out.push('…');
    out
}

/// Başarısız `POST /api/models/load` sonrasında eski arka ucu tutarlı biçimde geri
/// yükleyebilmek veya yeniden başlatabilmek için saklanan yeniden başlatma bilgisi.
#[derive(Debug, Clone)]
pub enum BackendRestartSpec {
    KeepInMemory,
    Mock {
        model_id: String,
        weights_path: Option<PathBuf>,
    },
    LlamaCpp(Box<LlamaCppConfig>),
    Candle(CandleEmbeddedConfig),
    MistralRs(Box<EngineConfig>),
    NonRestartable {
        reason: String,
    },
    ReconstructFromDefaults {
        backend_kind: String,
        model_id: String,
        weights_path: Option<PathBuf>,
        nvme_quota_gb: u64,
        ctx_size: usize,
        gpu_layers: Option<usize>,
    },
}

/// Çalışan çıkarım arka ucunun sıcak-değiştirilebilir (hot-swappable) yuvası.
pub struct ActiveBackendSlot {
    pub backend: Arc<dyn InferenceBackend>,
    pub model_id: String,
    pub backend_label: &'static str,
    pub weights_path: Option<PathBuf>,
    pub loaded_at_unix_secs: u64,
    pub load_duration_ms: Option<f64>,
    pub restart_spec: Option<BackendRestartSpec>,
}

impl ActiveBackendSlot {
    pub fn new(
        backend: Arc<dyn InferenceBackend>,
        model_id: impl Into<String>,
        backend_label: &'static str,
        weights_path: Option<PathBuf>,
        load_duration_ms: Option<f64>,
    ) -> Self {
        let restart_spec = if backend_label == "mock" {
            Some(BackendRestartSpec::KeepInMemory)
        } else {
            None
        };
        Self {
            backend,
            model_id: model_id.into(),
            backend_label,
            weights_path,
            loaded_at_unix_secs: unix_now_secs(),
            load_duration_ms,
            restart_spec,
        }
    }

    pub fn with_restart_spec(mut self, spec: BackendRestartSpec) -> Self {
        self.restart_spec = Some(spec);
        self
    }

    /// Bu yuvanın yeni bir motor başlatılmadan önce bırakılması gereken özel VRAM/port
    /// kaynağı tutup tutmadığını döndürür.
    pub fn holds_exclusive_resources(&self) -> bool {
        if self.backend_label == "mock" {
            return false;
        }
        !matches!(
            self.restart_spec,
            Some(BackendRestartSpec::KeepInMemory | BackendRestartSpec::Mock { .. })
        )
    }

    /// Yuvanın geri başlatma (rollback) bilgisini döndürür; açık `restart_spec` yoksa
    /// mevcut etiket ve sunucu varsayılanlarından türetir.
    pub fn derive_restart_spec(&self, defaults: &RuntimeSpawnDefaults) -> BackendRestartSpec {
        if let Some(ref spec) = self.restart_spec {
            return spec.clone();
        }
        match self.backend_label {
            "mock" => BackendRestartSpec::KeepInMemory,
            "llamacpp-moe" => BackendRestartSpec::ReconstructFromDefaults {
                backend_kind: "llamacpp".to_string(),
                model_id: self.model_id.clone(),
                weights_path: self.weights_path.clone(),
                nvme_quota_gb: defaults.nvme_quota_gb,
                ctx_size: defaults.ctx_size.clamp(1024, 131_072),
                gpu_layers: defaults.gpu_layers,
            },
            "candle-embedded" => BackendRestartSpec::ReconstructFromDefaults {
                backend_kind: "candle".to_string(),
                model_id: self.model_id.clone(),
                weights_path: self.weights_path.clone(),
                nvme_quota_gb: defaults.nvme_quota_gb,
                ctx_size: defaults.ctx_size.clamp(1024, 131_072),
                gpu_layers: defaults.gpu_layers,
            },
            "velocers-engine" => BackendRestartSpec::ReconstructFromDefaults {
                backend_kind: "mistralrs".to_string(),
                model_id: self.model_id.clone(),
                weights_path: self.weights_path.clone(),
                nvme_quota_gb: defaults.nvme_quota_gb,
                ctx_size: defaults.ctx_size.clamp(1024, 131_072),
                gpu_layers: defaults.gpu_layers,
            },
            other => BackendRestartSpec::NonRestartable {
                reason: format!(
                    "Arka uç ({other}) için yeniden başlatma bilgisi yok; otomatik geri yüklenemez."
                ),
            },
        }
    }
}

/// Varsayılan model dizinini çözer (`VELOCERS_MODELS_DIR` → `active_plan.weights_path.parent()`
/// → `$XDG_DATA_HOME/velocers/models` → `$HOME/.local/share/velocers/models` → `./models`).
pub fn resolve_default_models_dir(skip_active_plan: bool) -> PathBuf {
    if let Some(env_dir) = std::env::var_os("VELOCERS_MODELS_DIR")
        && !env_dir.is_empty()
    {
        return PathBuf::from(env_dir);
    }
    if !skip_active_plan
        && let Some((_, plan)) = ActivePlan::load_default()
        && let Some(ref wp) = plan.weights_path
        && let Some(parent) = wp.parent()
        && !parent.as_os_str().is_empty()
    {
        return parent.to_path_buf();
    }
    if let Some(xdg) = std::env::var_os("XDG_DATA_HOME")
        && !xdg.is_empty()
    {
        return PathBuf::from(xdg).join("velocers").join("models");
    }
    if let Some(home) = std::env::var_os("HOME")
        && !home.is_empty()
    {
        return PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("velocers")
            .join("models");
    }
    PathBuf::from("models")
}

/// WebUI üzerinden canlı model başlatırken kullanılan varsayılan motor parametreleri.
#[derive(Debug, Clone)]
pub struct RuntimeSpawnDefaults {
    pub internal_port: u16,
    pub llama_server_bin: String,
    pub mistralrs_bin: String,
    pub ctx_size: usize,
    pub threads: Option<usize>,
    pub kv_cache_type: String,
    pub gpu_layers: Option<usize>,
    pub startup_timeout_secs: u64,
    pub nvme_quota_gb: u64,
    pub default_models_dir: PathBuf,
    pub agent: AgentTarget,
}

impl Default for RuntimeSpawnDefaults {
    fn default() -> Self {
        Self {
            internal_port: 8081,
            llama_server_bin: "llama-server".to_string(),
            mistralrs_bin: "mistralrs".to_string(),
            ctx_size: DEFAULT_LLAMACPP_CTX_SIZE,
            threads: None,
            kv_cache_type: DEFAULT_LLAMACPP_KV_CACHE_TYPE.to_string(),
            gpu_layers: None,
            startup_timeout_secs: DEFAULT_STARTUP_TIMEOUT_SECS,
            nvme_quota_gb: 200,
            default_models_dir: resolve_default_models_dir(false),
            agent: AgentTarget::None,
        }
    }
}

/// WebUI `/api/models/load` ve `/api/models/load/status` durum makinesi.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ModelLoadState {
    #[default]
    Idle,
    Loading {
        load_id: String,
        target_model: String,
        target_backend: String,
        phase: String,
        started_at_unix_secs: u64,
    },
    Ready {
        load_id: String,
        model_id: String,
        backend_label: String,
        weights_path: Option<String>,
        load_duration_ms: f64,
        completed_at_unix_secs: u64,
    },
    Failed {
        load_id: String,
        target_model: String,
        target_backend: String,
        error: String,
        failed_at_unix_secs: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        rollback_succeeded: Option<bool>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        rollback_error: Option<String>,
    },
}

/// Eski motor kapatılıp yenisi başlatılırken kısa geçiş penceresinde kullanılan geçici arka uç.
/// Gelen çıkarım istekleri temiz biçimde HTTP `503 Service Unavailable` + `Retry-After: 1` alır.
pub struct TransitioningBackend {
    target_model: String,
}

impl TransitioningBackend {
    pub fn new(target_model: impl Into<String>) -> Self {
        Self {
            target_model: target_model.into(),
        }
    }
}

impl InferenceBackend for TransitioningBackend {
    fn list_models(&self) -> Vec<String> {
        vec![self.target_model.clone()]
    }

    fn complete<'a>(
        &'a self,
        _req: CanonicalRequest,
    ) -> Pin<Box<dyn Future<Output = Result<CanonicalResponse>> + Send + 'a>> {
        Box::pin(async move {
            Err(BackendOverloadedError {
                backend: "model-swap",
                active: 1,
                queued: 0,
                max_concurrent: 1,
                max_queued: 0,
            }
            .into())
        })
    }
}

/// Hem yeni model yüklemesi hem de eski motoru geri başlatma (rollback) başarısız olduğunda
/// sunucunun kalıcı olarak `TransitioningBackend` ("loading") durumunda kalmasını önleyen arka uç.
pub struct UnavailableBackend {
    reason: String,
}

impl UnavailableBackend {
    pub fn new(reason: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
        }
    }
}

impl InferenceBackend for UnavailableBackend {
    fn list_models(&self) -> Vec<String> {
        Vec::new()
    }

    fn complete<'a>(
        &'a self,
        _req: CanonicalRequest,
    ) -> Pin<Box<dyn Future<Output = Result<CanonicalResponse>> + Send + 'a>> {
        let reason = self.reason.clone();
        Box::pin(async move {
            Err(anyhow::anyhow!(
                "Aktif çıkarım arka ucu kullanılamıyor: {reason}"
            ))
        })
    }
}

/// Canlı trafik izleyicisinde yakalanan tekil araç çağrısı (`tool_call`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrafficToolCall {
    pub id: String,
    pub name: String,
    pub arguments_preview: String,
}

/// `/v1/chat/completions` veya `/v1/messages` üzerinden geçen tekil canlı ajan isteği.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentTrafficEntry {
    pub id: u64,
    pub timestamp_unix_secs: u64,
    pub agent: String,
    pub protocol: String,
    pub endpoint: String,
    pub model: String,
    pub stream: bool,
    pub status: String,
    pub http_status: Option<u16>,
    pub message_count: usize,
    pub tool_defs_count: usize,
    pub prompt_preview: String,
    pub response_preview: String,
    pub tool_calls: Vec<TrafficToolCall>,
    pub input_tokens: Option<u32>,
    pub output_tokens: Option<u32>,
    pub ttft_ms: Option<f64>,
    pub latency_ms: Option<f64>,
    pub tokens_per_sec: Option<f64>,
    pub error: Option<String>,
}

/// İstek başlıkları ve protokole göre bağlanan kodlama ajanını tespit eder.
pub fn detect_agent_from_headers(headers: &HeaderMap, protocol: &str) -> &'static str {
    let is_ui = headers
        .get("x-velocers-ui")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.trim() == "1");
    if is_ui {
        return "webui";
    }

    let ua = headers
        .get(axum::http::header::USER_AGENT)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();

    if ua.contains("jcode") {
        return "jcode";
    }
    if ua.contains("claude") || ua.contains("anthropic") {
        return "claude_code";
    }
    if ua.contains("opencode") || ua.contains("ai-sdk") {
        return "opencode";
    }
    if ua.contains("hermes") {
        return "hermes";
    }
    if protocol.eq_ignore_ascii_case("anthropic") {
        return "claude_code";
    }
    "openai_client"
}

struct TrafficInner {
    next_id: u64,
    entries: VecDeque<AgentTrafficEntry>,
}

/// Canlı ajan isteklerini ve `tool_call` akışını sınırlı halka tamponunda (100 kayıt) tutar.
pub struct TrafficStore {
    inner: Mutex<TrafficInner>,
}

impl Default for TrafficStore {
    fn default() -> Self {
        Self::new()
    }
}

impl TrafficStore {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(TrafficInner {
                next_id: 1,
                entries: VecDeque::with_capacity(MAX_TRAFFIC_ENTRIES),
            }),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn start_request(
        &self,
        agent: &str,
        protocol: &str,
        endpoint: &str,
        model: &str,
        stream: bool,
        message_count: usize,
        tool_defs_count: usize,
        prompt_preview: &str,
    ) -> u64 {
        let Ok(mut guard) = self.inner.lock() else {
            return 0;
        };
        let id = guard.next_id;
        guard.next_id = guard.next_id.saturating_add(1);
        if guard.entries.len() >= MAX_TRAFFIC_ENTRIES {
            guard.entries.pop_front();
        }
        guard.entries.push_back(AgentTrafficEntry {
            id,
            timestamp_unix_secs: unix_now_secs(),
            agent: agent.to_string(),
            protocol: protocol.to_string(),
            endpoint: endpoint.to_string(),
            model: model.to_string(),
            stream,
            status: "streaming".to_string(),
            http_status: None,
            message_count,
            tool_defs_count,
            prompt_preview: truncate_utf8_chars(prompt_preview, MAX_PREVIEW_CHARS),
            response_preview: String::new(),
            tool_calls: Vec::new(),
            input_tokens: None,
            output_tokens: None,
            ttft_ms: None,
            latency_ms: None,
            tokens_per_sec: None,
            error: None,
        });
        id
    }

    pub fn record_ttft(&self, id: u64, ttft_ms: f64) {
        if id == 0 {
            return;
        }
        if let Ok(mut guard) = self.inner.lock()
            && let Some(entry) = guard.entries.iter_mut().find(|e| e.id == id)
            && entry.ttft_ms.is_none()
        {
            entry.ttft_ms = Some(ttft_ms);
        }
    }

    pub fn append_text_preview(&self, id: u64, delta: &str) {
        if id == 0 || delta.is_empty() {
            return;
        }
        if let Ok(mut guard) = self.inner.lock()
            && let Some(entry) = guard.entries.iter_mut().find(|e| e.id == id)
            && entry.response_preview.chars().count() < MAX_PREVIEW_CHARS
        {
            entry.response_preview.push_str(delta);
            if entry.response_preview.chars().count() > MAX_PREVIEW_CHARS {
                entry.response_preview =
                    truncate_utf8_chars(&entry.response_preview, MAX_PREVIEW_CHARS);
            }
        }
    }

    pub fn record_tool_call_start(&self, id: u64, call_id: &str, name: &str) {
        if id == 0 {
            return;
        }
        if let Ok(mut guard) = self.inner.lock()
            && let Some(entry) = guard.entries.iter_mut().find(|e| e.id == id)
        {
            if let Some(existing) = entry.tool_calls.iter_mut().find(|tc| tc.id == call_id) {
                existing.name = name.to_string();
            } else {
                entry.tool_calls.push(TrafficToolCall {
                    id: call_id.to_string(),
                    name: name.to_string(),
                    arguments_preview: String::new(),
                });
            }
        }
    }

    pub fn record_tool_call_complete(
        &self,
        id: u64,
        call_id: &str,
        name: &str,
        arguments_json: &str,
    ) {
        if id == 0 {
            return;
        }
        if let Ok(mut guard) = self.inner.lock()
            && let Some(entry) = guard.entries.iter_mut().find(|e| e.id == id)
        {
            let truncated = truncate_utf8_chars(arguments_json, MAX_PREVIEW_CHARS);
            if let Some(existing) = entry.tool_calls.iter_mut().find(|tc| tc.id == call_id) {
                existing.name = name.to_string();
                existing.arguments_preview = truncated;
            } else {
                entry.tool_calls.push(TrafficToolCall {
                    id: call_id.to_string(),
                    name: name.to_string(),
                    arguments_preview: truncated,
                });
            }
        }
    }

    pub fn append_tool_call_args_by_index(&self, id: u64, index: usize, delta: &str) {
        if id == 0 || delta.is_empty() {
            return;
        }
        if let Ok(mut guard) = self.inner.lock()
            && let Some(entry) = guard.entries.iter_mut().find(|e| e.id == id)
            && let Some(tc) = entry.tool_calls.get_mut(index)
            && tc.arguments_preview.chars().count() < MAX_PREVIEW_CHARS
        {
            tc.arguments_preview.push_str(delta);
            if tc.arguments_preview.chars().count() > MAX_PREVIEW_CHARS {
                tc.arguments_preview =
                    truncate_utf8_chars(&tc.arguments_preview, MAX_PREVIEW_CHARS);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn finish_request(
        &self,
        id: u64,
        status: &str,
        http_status: u16,
        input_tokens: Option<u32>,
        output_tokens: Option<u32>,
        latency_ms: f64,
        error: Option<String>,
    ) {
        if id == 0 {
            return;
        }
        if let Ok(mut guard) = self.inner.lock()
            && let Some(entry) = guard.entries.iter_mut().find(|e| e.id == id)
        {
            entry.status = status.to_string();
            entry.http_status = Some(http_status);
            if input_tokens.is_some() {
                entry.input_tokens = input_tokens;
            }
            if output_tokens.is_some() {
                entry.output_tokens = output_tokens;
            }
            entry.latency_ms = Some(latency_ms);
            if let Some(out) = output_tokens
                && out > 0
                && latency_ms > 0.0
            {
                entry.tokens_per_sec = Some(out as f64 / (latency_ms / 1000.0));
            }
            if error.is_some() {
                entry.error = error;
            }
        }
    }

    pub fn is_streaming(&self, id: u64) -> bool {
        if id == 0 {
            return false;
        }
        self.inner
            .lock()
            .ok()
            .and_then(|g| {
                g.entries
                    .iter()
                    .find(|e| e.id == id)
                    .map(|e| e.status == "streaming")
            })
            .unwrap_or(false)
    }

    pub fn list(&self, agent_filter: Option<&str>, limit: usize) -> (u64, Vec<AgentTrafficEntry>) {
        let Ok(guard) = self.inner.lock() else {
            return (0, Vec::new());
        };
        let normalized_filter = agent_filter
            .map(str::trim)
            .filter(|f| !f.is_empty() && !f.eq_ignore_ascii_case("all"));
        let filtered: Vec<AgentTrafficEntry> = guard
            .entries
            .iter()
            .rev()
            .filter(|e| match normalized_filter {
                Some(f) => e.agent.eq_ignore_ascii_case(f),
                None => true,
            })
            .cloned()
            .collect();
        let total = filtered.len() as u64;
        let clamped_limit = limit.clamp(1, MAX_TRAFFIC_ENTRIES);
        (total, filtered.into_iter().take(clamped_limit).collect())
    }

    pub fn clear(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.entries.clear();
        }
    }
}
