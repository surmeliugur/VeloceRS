pub mod agent_launcher;
pub mod anthropic;
pub mod config_gen;
pub mod dashboard;
pub mod hub_api;
pub mod openai;
pub mod runtime;
pub mod security;

use std::convert::Infallible;
use std::future::Future;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::task::{Context as TaskContext, Poll};
use std::time::Duration;

use anyhow::{Context, Result};
use axum::extract::State;
use axum::middleware;
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_core::Stream;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokio::sync::mpsc;

use crate::engine::nvme_pool::{PoolTelemetry, SpilloverSummary};
use crate::planner::AgentTarget;

/// Çıkarım arka ucu için protokolden bağımsız iç mesaj rolü.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CanonicalRole {
    System,
    User,
    Assistant,
    Tool,
}

/// Model tarafından çağrılabilecek araç (function/tool) tanımı.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanonicalTool {
    pub name: String,
    pub description: Option<String>,
    pub input_schema: Value,
}

/// Modelin ürettiği araç çağrısı.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanonicalToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

/// Mesaj içerik bloğu (metin, tool_use veya tool_result).
///
/// Not: Kanonik katman şu an yalnızca metin ve araç çağrısı bloklarını taşır;
/// görsel, ses veya diğer multimodal içerikler HTTP köprü sınırında açık `400`
/// hatasıyla reddedilir (sessizce atılmaz).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum CanonicalContentBlock {
    Text(String),
    ToolUse(CanonicalToolCall),
    ToolResult {
        tool_use_id: String,
        content: String,
        is_error: bool,
    },
}

/// Protokolden bağımsız tek bir konuşma mesajı.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanonicalMessage {
    pub role: CanonicalRole,
    pub content: Vec<CanonicalContentBlock>,
}

/// OpenAI ve Anthropic isteklerinin dönüştürüldüğü iç standart istek.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanonicalRequest {
    pub model: String,
    pub messages: Vec<CanonicalMessage>,
    pub tools: Vec<CanonicalTool>,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub stream: bool,
}

/// Model üretim durma nedeni.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StopReason {
    EndTurn,
    ToolUse,
    MaxTokens,
}

/// Token kullanım özeti.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct Usage {
    pub input_tokens: u32,
    pub output_tokens: u32,
}

/// Protokolden bağımsız iç standart yanıt.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanonicalResponse {
    pub id: String,
    pub model: String,
    pub content: Vec<CanonicalContentBlock>,
    pub stop_reason: StopReason,
    pub usage: Usage,
}

/// Token bazlı gerçek zamanlı SSE akışı için protokolden bağımsız olay akışı.
#[derive(Debug, Clone)]
pub enum StreamEvent {
    Start {
        id: String,
        model: String,
    },
    TextDelta(String),
    /// Reasoning modelleri (`gpt-oss-20B`, Qwen3 Thinking vb.) için düşünme akışı parçası.
    ReasoningDelta(String),
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
    },
    ToolCallArgsDelta {
        index: usize,
        arguments_delta: String,
    },
    Finish {
        stop_reason: StopReason,
        usage: Usage,
    },
    Error(String),
}

/// `tokio::sync::mpsc::Receiver`'ı `axum::body::Body::from_stream` ile uyumlu
/// `futures_core::Stream` akışına sarar (ek crate gerektirmez).
pub(crate) struct SseChannelStream {
    rx: mpsc::Receiver<Result<String, Infallible>>,
}

impl SseChannelStream {
    pub(crate) fn new(rx: mpsc::Receiver<Result<String, Infallible>>) -> Self {
        Self { rx }
    }
}

impl Stream for SseChannelStream {
    type Item = Result<String, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Option<Self::Item>> {
        self.rx.poll_recv(cx)
    }
}

/// Tekil `CanonicalResponse` çıktısını `StreamEvent` akışına dönüştüren yardımcı
/// (varsayılan `stream_complete` implementasyonu ve `MockBackend` için).
pub(crate) async fn emit_canonical_events(
    resp: &CanonicalResponse,
    tx: &mpsc::Sender<StreamEvent>,
) {
    if tx
        .send(StreamEvent::Start {
            id: resp.id.clone(),
            model: resp.model.clone(),
        })
        .await
        .is_err()
    {
        return;
    }

    let mut tool_idx = 0usize;
    for block in &resp.content {
        match block {
            CanonicalContentBlock::Text(text) => {
                for chunk in split_utf8_chunks(text, 48) {
                    if tx.send(StreamEvent::TextDelta(chunk)).await.is_err() {
                        return;
                    }
                }
            }
            CanonicalContentBlock::ToolUse(tc) => {
                if tx
                    .send(StreamEvent::ToolCallStart {
                        index: tool_idx,
                        id: tc.id.clone(),
                        name: tc.name.clone(),
                    })
                    .await
                    .is_err()
                {
                    return;
                }
                let args = serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".into());
                if tx
                    .send(StreamEvent::ToolCallArgsDelta {
                        index: tool_idx,
                        arguments_delta: args,
                    })
                    .await
                    .is_err()
                {
                    return;
                }
                tool_idx += 1;
            }
            CanonicalContentBlock::ToolResult { .. } => {}
        }
    }

    let _ = tx
        .send(StreamEvent::Finish {
            stop_reason: resp.stop_reason,
            usage: resp.usage,
        })
        .await;
}

pub(crate) fn split_utf8_chunks(text: &str, max_chars: usize) -> Vec<String> {
    if text.is_empty() {
        return Vec::new();
    }
    let mut chunks = Vec::new();
    let mut current = String::new();
    let mut count = 0usize;

    for ch in text.chars() {
        current.push(ch);
        count += 1;
        if count >= max_chars {
            chunks.push(std::mem::take(&mut current));
            count = 0;
        }
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

/// Aktif VeloceRS köprüsünün ve çıkarım arka ucunun gerçekte desteklediği girdi yetenekleri.
/// Modelin yerel (native) modalite yeteneğinden ayrı olarak raporlanır.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct BridgeCapabilities {
    pub text: bool,
    pub tool_calling: bool,
    pub image_input: bool,
    pub audio_input: bool,
    pub video_input: bool,
}

impl BridgeCapabilities {
    pub const fn text_and_tools_only() -> Self {
        Self {
            text: true,
            tool_calling: true,
            image_input: false,
            audio_input: false,
            video_input: false,
        }
    }

    pub const fn supports_multimodal(&self) -> bool {
        self.image_input || self.audio_input || self.video_input
    }

    pub fn supported_input_modalities(&self) -> Vec<&'static str> {
        let mut out = Vec::with_capacity(4);
        if self.text {
            out.push("text");
        }
        if self.image_input {
            out.push("image");
        }
        if self.audio_input {
            out.push("audio");
        }
        if self.video_input {
            out.push("video");
        }
        out
    }
}

/// Köprü giriş doğrulamasında desteklenmeyen multimodal veya geçersiz blok hatası.
/// HTTP köprüleri bu hatayı `400 Bad Request` (`invalid_request_error`) olarak döndürür.
#[derive(Debug, Clone)]
pub struct BridgeInputError {
    pub code: &'static str,
    pub message: String,
}

impl BridgeInputError {
    pub fn unsupported_content_block(
        protocol: &str,
        block_type: &str,
        location: &str,
        caps: BridgeCapabilities,
    ) -> Self {
        let supported = caps.supported_input_modalities().join(", ");
        Self {
            code: "unsupported_content_type",
            message: format!(
                "{protocol} isteğinde '{location}' konumundaki '{block_type}' içerik bloğu desteklenmiyor. \
                 Model yerel olarak multimodal olabilir; ancak aktif VeloceRS köprüsü/arka ucu şu an yalnızca \
                 [{supported}] girdilerini ve tool calling bloklarını kabul eder."
            ),
        }
    }

    pub fn unsupported_modality(protocol: &str, modality: &str, caps: BridgeCapabilities) -> Self {
        let supported = caps.supported_input_modalities().join(", ");
        Self {
            code: "unsupported_modality",
            message: format!(
                "{protocol} isteğinde '{modality}' modalitesi desteklenmiyor. \
                 Aktif VeloceRS köprüsü/arka ucu şu an yalnızca [{supported}] modalitesini kabul eder."
            ),
        }
    }

    pub fn invalid_block(location: &str, detail: &str) -> Self {
        Self {
            code: "invalid_content_block",
            message: format!("Geçersiz içerik bloğu ({location}): {detail}"),
        }
    }
}

impl std::fmt::Display for BridgeInputError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for BridgeInputError {}

/// Çıkarım arka ucunun eşzamanlılık/kuyruk kapasitesi dolduğunda dönülen tipli hata.
/// HTTP köprüleri bu hatayı `503 Service Unavailable` + `Retry-After: 1` olarak eşler.
#[derive(Debug, Clone)]
pub struct BackendOverloadedError {
    pub backend: &'static str,
    pub active: usize,
    pub queued: usize,
    pub max_concurrent: usize,
    pub max_queued: usize,
}

impl std::fmt::Display for BackendOverloadedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} arka ucu aşırı yüklü (aktif: {}/{}, kuyruk: {}/{}); lütfen kısa süre sonra tekrar deneyin",
            self.backend, self.active, self.max_concurrent, self.queued, self.max_queued
        )
    }
}

impl std::error::Error for BackendOverloadedError {}

/// Prompt token sayısı modelin desteklenen bağlam sınırını (`max_seq_len`) aştığında dönülen hata.
/// HTTP köprüleri bu hatayı `400 Bad Request` (`invalid_request_error`) olarak eşler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromptTooLongError {
    pub prompt_tokens: usize,
    pub max_seq_len: usize,
}

impl std::fmt::Display for PromptTooLongError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Prompt uzunluğu ({} token) modelin bağlam sınırını ({} token) aşıyor.",
            self.prompt_tokens, self.max_seq_len
        )
    }
}

impl std::error::Error for PromptTooLongError {}

/// Gelecek fazlardaki gerçek çıkarım motorlarının (Faz 4+) ve sahte arka ucun ortak arayüzü.
pub trait InferenceBackend: Send + Sync {
    fn list_models(&self) -> Vec<String>;

    fn complete<'a>(
        &'a self,
        req: CanonicalRequest,
    ) -> Pin<Box<dyn Future<Output = Result<CanonicalResponse>> + Send + 'a>>;

    /// Gerçek zamanlı token akışı (`stream: true`). Varsayılan olarak `complete()` sonucunu
    /// parçalayarak akıtır; gerçek çıkarım motorları bunu üst sunucu SSE akışıyla geçersiz kılar.
    fn stream_complete<'a>(
        &'a self,
        req: CanonicalRequest,
    ) -> Pin<Box<dyn Future<Output = Result<mpsc::Receiver<StreamEvent>>> + Send + 'a>> {
        Box::pin(async move {
            let resp = self.complete(req).await?;
            let (tx, rx) = mpsc::channel(32);
            tokio::spawn(async move {
                emit_canonical_events(&resp, &tx).await;
            });
            Ok(rx)
        })
    }

    /// Aktif köprü/arka ucun desteklediği girdi yeteneklerini döndürür.
    fn capabilities(&self) -> BridgeCapabilities {
        BridgeCapabilities::text_and_tools_only()
    }

    /// Etkin NVMe Sanal RAM havuzu telemetrisi (varsa).
    fn pool_telemetry(&self) -> Option<PoolTelemetry> {
        None
    }

    /// Modelin VRAM + RAM sınırını aşan NVMe taşma özeti (varsa).
    fn spillover_summary(&self) -> Option<SpilloverSummary> {
        None
    }
}

/// Faz 4 çıkarım motoru bağlanana kadar protokol dönüşümlerini ve `tool_use` akışını
/// doğrulayan deterministik sahte (mock) arka uç.
pub struct MockBackend {
    default_model: String,
    counter: AtomicU64,
}

impl MockBackend {
    pub fn new(default_model: impl Into<String>) -> Self {
        Self {
            default_model: default_model.into(),
            counter: AtomicU64::new(1),
        }
    }

    fn next_id(&self, prefix: &str) -> String {
        let n = self.counter.fetch_add(1, Ordering::Relaxed);
        format!("{prefix}_{n:06}")
    }

    fn synthesize_tool_args(schema: &Value) -> Value {
        let Some(props) = schema.get("properties").and_then(Value::as_object) else {
            return json!({});
        };

        let mut args = Map::new();
        for (key, prop) in props {
            let ty = prop.get("type").and_then(Value::as_str).unwrap_or("string");
            let val = match ty {
                "integer" => json!(1),
                "number" => json!(1.0),
                "boolean" => json!(true),
                "array" => json!([]),
                "object" => json!({}),
                _ => json!(format!("mock_{key}")),
            };
            args.insert(key.clone(), val);
        }
        Value::Object(args)
    }
}

impl InferenceBackend for MockBackend {
    fn list_models(&self) -> Vec<String> {
        vec![self.default_model.clone()]
    }

    fn complete<'a>(
        &'a self,
        req: CanonicalRequest,
    ) -> Pin<Box<dyn Future<Output = Result<CanonicalResponse>> + Send + 'a>> {
        Box::pin(async move {
            let id = self.next_id("msg_velocers");
            let model = if req.model.trim().is_empty() {
                self.default_model.clone()
            } else {
                req.model.clone()
            };

            // Son mesajda bir tool_result varsa özetleyen nihai metin yanıtı üret.
            let last_tool_result = req.messages.last().and_then(|msg| {
                msg.content.iter().find_map(|block| match block {
                    CanonicalContentBlock::ToolResult {
                        tool_use_id,
                        content,
                        ..
                    } => Some((tool_use_id.as_str(), content.as_str())),
                    _ => None,
                })
            });

            let (content, stop_reason) = if let Some((tool_use_id, result_text)) = last_tool_result
            {
                (
                    vec![CanonicalContentBlock::Text(format!(
                        "[VeloceRS Mock: {model}] Araç sonucu ({tool_use_id}) alındı: {result_text}"
                    ))],
                    StopReason::EndTurn,
                )
            } else if let Some(tool) = req.tools.first() {
                // Araç tanımlıysa protokol dönüşümünü test etmek için tool_use yanıtı üret.
                let call_id = self.next_id("call_mock");
                let arguments = Self::synthesize_tool_args(&tool.input_schema);
                (
                    vec![
                        CanonicalContentBlock::Text(format!(
                            "[VeloceRS Mock: {model}] '{}' aracı çağrılıyor.",
                            tool.name
                        )),
                        CanonicalContentBlock::ToolUse(CanonicalToolCall {
                            id: call_id,
                            name: tool.name.clone(),
                            arguments,
                        }),
                    ],
                    StopReason::ToolUse,
                )
            } else {
                let last_user_text = req
                    .messages
                    .iter()
                    .rev()
                    .filter(|m| m.role == CanonicalRole::User)
                    .find_map(|m| {
                        m.content.iter().find_map(|b| match b {
                            CanonicalContentBlock::Text(t) => Some(t.as_str()),
                            _ => None,
                        })
                    })
                    .unwrap_or("(boş mesaj)");

                (
                    vec![CanonicalContentBlock::Text(format!(
                        "[VeloceRS Mock: {model}] İstek alındı: {last_user_text}"
                    ))],
                    StopReason::EndTurn,
                )
            };

            let input_chars: usize = req
                .messages
                .iter()
                .flat_map(|m| &m.content)
                .map(|b| match b {
                    CanonicalContentBlock::Text(t) => t.len(),
                    CanonicalContentBlock::ToolUse(tc) => tc.arguments.to_string().len(),
                    CanonicalContentBlock::ToolResult { content, .. } => content.len(),
                })
                .sum();
            let output_chars: usize = content
                .iter()
                .map(|b| match b {
                    CanonicalContentBlock::Text(t) => t.len(),
                    CanonicalContentBlock::ToolUse(tc) => tc.arguments.to_string().len(),
                    CanonicalContentBlock::ToolResult { content, .. } => content.len(),
                })
                .sum();

            Ok(CanonicalResponse {
                id,
                model,
                content,
                stop_reason,
                usage: Usage {
                    input_tokens: (input_chars / 4).max(1) as u32,
                    output_tokens: (output_chars / 4).max(1) as u32,
                },
            })
        })
    }
}

#[cfg(test)]
pub type SwapLauncherHook = Arc<
    dyn Fn(
            runtime::BackendRestartSpec,
        ) -> Pin<Box<dyn Future<Output = Result<runtime::ActiveBackendSlot>> + Send>>
        + Send
        + Sync,
>;

/// Axum HTTP köprüsünün paylaşılan durumu.
#[derive(Clone)]
pub struct AppState {
    pub runtime: Arc<RwLock<runtime::ActiveBackendSlot>>,
    pub swap_lock: Arc<tokio::sync::Mutex<()>>,
    pub load_status: Arc<Mutex<runtime::ModelLoadState>>,
    pub spawn_defaults: Arc<Mutex<runtime::RuntimeSpawnDefaults>>,
    pub hub_base_url: Arc<Mutex<Option<String>>>,
    pub hub_downloads: Arc<Mutex<hub_api::HubDownloadManager>>,
    pub traffic: Arc<runtime::TrafficStore>,
    pub dashboard: Arc<Mutex<dashboard::DashboardState>>,
    pub security: security::SecurityConfig,
    #[cfg(test)]
    pub(crate) swap_launcher_override: Arc<Mutex<Option<SwapLauncherHook>>>,
}

impl AppState {
    /// Yalnızca testlerde kullanılan sahte (mock) arka uçlu ve izin verici yerel yapılandırmalı durum.
    /// Üretim derlemelerine dahil edilmez.
    #[cfg(test)]
    pub fn with_mock(default_model: impl Into<String>) -> Self {
        let model = default_model.into();
        let backend = Arc::new(MockBackend::new(model.clone()));
        let state = Self::with_backend_and_security(
            model,
            backend,
            "mock",
            "http://127.0.0.1:8080".to_string(),
            None,
            security::SecurityConfig::permissive_local(),
        );
        state.dashboard.lock().unwrap().apply_test_fixture();
        state
    }

    /// Yalnızca testlerde kullanılan izin verici (`permissive_local`) arka uç durumu.
    /// Üretim derlemelerine dahil edilmez; üretimde açık `SecurityConfig` ile [`Self::with_backend`]
    /// veya [`Self::with_backend_and_security`] kullanılmalıdır.
    #[cfg(test)]
    pub fn with_backend_for_test(
        default_model: impl Into<String>,
        backend: Arc<dyn InferenceBackend>,
        backend_label: &'static str,
    ) -> Self {
        let state = Self::with_backend_and_security(
            default_model,
            backend,
            backend_label,
            "http://127.0.0.1:8080".to_string(),
            None,
            security::SecurityConfig::permissive_local(),
        );
        state.dashboard.lock().unwrap().apply_test_fixture();
        state
    }

    /// Verilen açık `SecurityConfig` ile üretim-güvenli `AppState` oluşturur.
    /// Güvenli varsayılan sağlamak için `permissive_local` kullanmaz; temel URL `security`
    /// yapılandırmasından türetilir.
    pub fn with_backend(
        default_model: impl Into<String>,
        backend: Arc<dyn InferenceBackend>,
        backend_label: &'static str,
        security: security::SecurityConfig,
    ) -> Self {
        let base_url = security.base_url();
        Self::with_backend_and_security(
            default_model,
            backend,
            backend_label,
            base_url,
            None,
            security,
        )
    }

    pub fn with_backend_and_security(
        default_model: impl Into<String>,
        backend: Arc<dyn InferenceBackend>,
        backend_label: &'static str,
        base_url: String,
        ui_dir: Option<PathBuf>,
        security: security::SecurityConfig,
    ) -> Self {
        let model = default_model.into();
        let dashboard = Arc::new(Mutex::new(dashboard::DashboardState::new(
            &model, base_url, ui_dir,
        )));
        let slot = runtime::ActiveBackendSlot::new(backend, model, backend_label, None, None);
        Self {
            runtime: Arc::new(RwLock::new(slot)),
            swap_lock: Arc::new(tokio::sync::Mutex::new(())),
            load_status: Arc::new(Mutex::new(runtime::ModelLoadState::Idle)),
            spawn_defaults: Arc::new(Mutex::new(runtime::RuntimeSpawnDefaults::default())),
            hub_base_url: Arc::new(Mutex::new(None)),
            hub_downloads: Arc::new(Mutex::new(hub_api::HubDownloadManager::new())),
            traffic: Arc::new(runtime::TrafficStore::new()),
            dashboard,
            security,
            #[cfg(test)]
            swap_launcher_override: Arc::new(Mutex::new(None)),
        }
    }

    #[cfg(test)]
    pub fn set_swap_launcher_override(&self, hook: SwapLauncherHook) {
        if let Ok(mut guard) = self.swap_launcher_override.lock() {
            *guard = Some(hook);
        }
    }

    #[cfg(test)]
    pub fn has_swap_launcher_override(&self) -> bool {
        self.swap_launcher_override
            .lock()
            .ok()
            .is_some_and(|g| g.is_some())
    }

    pub fn active_slot_holds_exclusive_resources(&self) -> bool {
        self.runtime
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .holds_exclusive_resources()
    }

    pub fn active_backend(&self) -> Arc<dyn InferenceBackend> {
        self.runtime
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .backend
            .clone()
    }

    pub fn active_model_id(&self) -> String {
        self.runtime
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .model_id
            .clone()
    }

    pub fn active_backend_label(&self) -> &'static str {
        self.runtime
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .backend_label
    }

    pub fn active_weights_path(&self) -> Option<PathBuf> {
        self.runtime
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .weights_path
            .clone()
    }

    pub fn active_load_duration_ms(&self) -> Option<f64> {
        self.runtime
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .load_duration_ms
    }

    /// Çalışan çıkarım arka ucunu sıcak olarak değiştirir ve eski arka uç referansını döndürür
    /// (kilit dışında güvenle düşürülebilmesi için).
    pub fn swap_active_backend(
        &self,
        new_slot: runtime::ActiveBackendSlot,
    ) -> runtime::ActiveBackendSlot {
        let mut guard = self.runtime.write().unwrap_or_else(|e| e.into_inner());
        std::mem::replace(&mut *guard, new_slot)
    }

    pub fn model_load_status(&self) -> runtime::ModelLoadState {
        self.load_status
            .lock()
            .ok()
            .map(|s| s.clone())
            .unwrap_or_default()
    }

    pub fn set_model_load_status(&self, status: runtime::ModelLoadState) {
        if let Ok(mut guard) = self.load_status.lock() {
            *guard = status;
        }
    }

    pub fn set_hub_base_url(&self, url: impl Into<String>) {
        if let Ok(mut guard) = self.hub_base_url.lock() {
            *guard = Some(url.into());
        }
    }

    pub fn hub_client(&self) -> crate::hub::HfHubClient {
        let custom_url = self.hub_base_url.lock().ok().and_then(|g| g.clone());
        match custom_url {
            Some(url) => crate::hub::HfHubClient::with_base_url(url, None),
            None => crate::hub::HfHubClient::new(),
        }
    }

    pub fn is_test_fixture(&self) -> bool {
        #[cfg(test)]
        {
            self.dashboard
                .lock()
                .ok()
                .is_some_and(|d| d.hardware_profile_override.is_some())
        }
        #[cfg(not(test))]
        {
            false
        }
    }

    pub fn allowed_model_roots(&self) -> Vec<PathBuf> {
        let mut roots = Vec::new();
        if let Ok(defaults) = self.spawn_defaults.lock() {
            roots.push(defaults.default_models_dir.clone());
        }
        if let Some(wp) = self.active_weights_path()
            && let Some(parent) = wp.parent()
            && !parent.as_os_str().is_empty()
        {
            roots.push(parent.to_path_buf());
        }
        if !self.is_test_fixture()
            && let Some((_, plan)) = crate::planner::ActivePlan::load_default()
            && let Some(ref wp) = plan.weights_path
            && let Some(parent) = wp.parent()
            && !parent.as_os_str().is_empty()
        {
            roots.push(parent.to_path_buf());
        }
        roots
    }

    pub fn record_completion(&self, output_tokens: u32, elapsed: Duration) {
        if let Ok(mut dash) = self.dashboard.lock() {
            dash.record_completion(output_tokens, elapsed);
        }
    }
}

async fn health(State(state): State<Arc<AppState>>) -> Json<Value> {
    let backend = state.active_backend();
    let model = state.active_model_id();
    let backend_label = state.active_backend_label();
    Json(json!({
        "status": "ok",
        "service": "velocers-bridge",
        "auth_required": state.security.api_key.is_some(),
        "model": model,
        "backend": backend_label,
        "bridge_capabilities": backend.capabilities(),
        "model_load_status": state.model_load_status(),
        "endpoints": {
            "control_center": "/",
            "telemetry": "/api/telemetry",
            "memory_architecture": "/api/memory/architecture",
            "models_catalog": "/api/models",
            "models_local": "/api/models/local",
            "models_load": "/api/models/load",
            "models_load_status": "/api/models/load/status",
            "hub_search": "/api/hub/search",
            "hub_files": "/api/hub/files",
            "hub_inspect": "/api/hub/inspect",
            "hub_pull": "/api/hub/pull",
            "hub_downloads": "/api/hub/downloads",
            "agents_config": "/api/agents/config",
            "traffic": "/api/traffic",
            "benchmark": "/api/bench",
            "benchmark_inference": "/api/bench/inference",
            "benchmark_model_load": "/api/bench/model-load",
            "openai_models": "/v1/models",
            "openai_chat": "/v1/chat/completions",
            "anthropic_messages": "/v1/messages"
        }
    }))
}

/// OpenAI, Anthropic ve VeloceRS Control Center WebUI yönlendiricisini katmanlı yerel
/// güvenlik korumasıyla (`ConnectInfo` peer IP, `Host`, `Sec-Fetch-Site`, sıkı `Origin`/CORS,
/// API Key + kapsamlı WebUI çerezi) oluşturur.
///
/// **Önemli:** Üretim `SecurityConfig` (`SecurityConfig::for_server`) fail-closed
/// `ConnectInfo<SocketAddr>` doğrulaması uygular. Kütüphane üzerinden bu yönlendiriciyi
/// sunarken [`serve_with_backend`] kullanın veya
/// `axum::serve(listener, app.into_make_service_with_connect_info::<SocketAddr>())`
/// ile başlatın; aksi halde `ConnectInfo` taşımayan tüm istekler `403 Forbidden` ile reddedilir.
pub fn build_router(state: Arc<AppState>) -> Router {
    let cors = security::build_strict_cors(state.security.clone());

    Router::new()
        .route("/", get(dashboard::serve_index))
        .route("/assets/{*path}", get(dashboard::serve_asset))
        .route("/api/telemetry", get(dashboard::get_telemetry))
        .route(
            "/api/memory/architecture",
            get(dashboard::get_memory_architecture),
        )
        .route("/api/models", get(dashboard::get_models))
        .route("/api/models/local", get(hub_api::get_local_models))
        .route("/api/models/select", post(dashboard::select_model))
        .route("/api/models/load", post(dashboard::post_load_model))
        .route(
            "/api/models/load/status",
            get(dashboard::get_model_load_status),
        )
        .route("/api/hub/search", get(hub_api::hub_search))
        .route("/api/hub/files", get(hub_api::hub_files))
        .route("/api/hub/inspect", post(hub_api::hub_inspect))
        .route("/api/hub/pull", post(hub_api::hub_pull))
        .route("/api/hub/downloads", get(hub_api::hub_downloads))
        .route(
            "/api/hub/downloads/{job_id}/cancel",
            post(hub_api::hub_cancel_download),
        )
        .route("/api/agents/config", get(dashboard::get_agent_configs))
        .route("/api/traffic", get(dashboard::get_traffic))
        .route("/api/traffic/clear", post(dashboard::post_clear_traffic))
        .route("/api/bench", post(dashboard::post_run_benchmark))
        .route(
            "/api/bench/inference",
            post(dashboard::post_run_inference_bench),
        )
        .route(
            "/api/bench/model-load",
            post(dashboard::post_run_model_load_bench),
        )
        .route("/api/bench/latest", get(dashboard::get_latest_bench))
        .route("/health", get(health))
        .route("/v1/models", get(openai::list_models))
        .route("/v1/chat/completions", post(openai::chat_completions))
        .route("/v1/messages", post(anthropic::messages))
        .layer(cors)
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            security::security_middleware,
        ))
        .with_state(state)
}

/// Verilen `InferenceBackend` arka ucuyla yerel API köprü sunucusunu ve WebUI kontrol merkezini başlatır.
#[allow(clippy::too_many_arguments)]
pub async fn serve_with_backend(
    host: &str,
    port: u16,
    model_id: &str,
    backend: Arc<dyn InferenceBackend>,
    backend_label: &'static str,
    agent: Option<AgentTarget>,
    ui_dir: Option<PathBuf>,
    api_key: Option<String>,
    no_auth: bool,
) -> Result<()> {
    serve_with_backend_and_defaults(
        host,
        port,
        model_id,
        backend,
        backend_label,
        agent,
        ui_dir,
        api_key,
        no_auth,
        None,
        None,
        None,
        runtime::RuntimeSpawnDefaults::default(),
    )
    .await
}

/// Sunucu açılışında ilk aktif arka uç yuvasını gerçek `BackendRestartSpec` ile oluşturur.
pub fn build_initial_active_slot(
    backend: Arc<dyn InferenceBackend>,
    model_id: &str,
    backend_label: &'static str,
    initial_weights_path: Option<PathBuf>,
    initial_load_duration_ms: Option<f64>,
    initial_restart_spec: Option<runtime::BackendRestartSpec>,
) -> runtime::ActiveBackendSlot {
    let slot = runtime::ActiveBackendSlot::new(
        backend,
        model_id,
        backend_label,
        initial_weights_path,
        initial_load_duration_ms,
    );
    match initial_restart_spec {
        Some(spec) => slot.with_restart_spec(spec),
        None => slot,
    }
}

/// Verilen arka uç ve canlı model değiştirme varsayılanlarıyla (`RuntimeSpawnDefaults`) sunucuyu başlatır.
#[allow(clippy::too_many_arguments)]
pub async fn serve_with_backend_and_defaults(
    host: &str,
    port: u16,
    model_id: &str,
    backend: Arc<dyn InferenceBackend>,
    backend_label: &'static str,
    agent: Option<AgentTarget>,
    ui_dir: Option<PathBuf>,
    api_key: Option<String>,
    no_auth: bool,
    initial_weights_path: Option<PathBuf>,
    initial_load_duration_ms: Option<f64>,
    initial_restart_spec: Option<runtime::BackendRestartSpec>,
    spawn_defaults: runtime::RuntimeSpawnDefaults,
) -> Result<()> {
    let addr = security::parse_and_validate_bind_addr(host, port, no_auth)?;

    let security_cfg = security::SecurityConfig::for_server(host, port, api_key, no_auth)?;
    let display_key = security_cfg.display_api_key().to_string();
    let show_secret = std::io::IsTerminal::is_terminal(&std::io::stdout());
    let key_for_banner = if security_cfg.api_key.is_some() && !show_secret {
        config_gen::redacted_api_key_placeholder(security_cfg.api_key_path.as_deref())
    } else {
        display_key
    };
    let auth_summary = match (&security_cfg.api_key, &security_cfg.api_key_path) {
        (Some(_), Some(path)) => format!(
            "Sıkı Origin/Host kilidi + API Key ({}) + kapsamlı WebUI HttpOnly çerezi",
            path.display()
        ),
        (Some(_), None) => {
            "Sıkı Origin/Host kilidi + Özel API Key + kapsamlı WebUI HttpOnly çerezi".to_string()
        }
        (None, _) => "Sıkı Origin/Host kilidi (--no-auth: yalnızca loopback, API anahtarı kapalı)"
            .to_string(),
    };

    let base_url = if addr.ip().is_ipv6() {
        format!("http://[{}]:{port}", addr.ip())
    } else {
        format!("http://{host}:{port}")
    };
    let state = Arc::new(AppState::with_backend_and_security(
        model_id,
        backend.clone(),
        backend_label,
        base_url.clone(),
        ui_dir,
        security_cfg,
    ));
    state.swap_active_backend(build_initial_active_slot(
        backend,
        model_id,
        backend_label,
        initial_weights_path,
        initial_load_duration_ms,
        initial_restart_spec,
    ));
    if let Ok(mut defaults) = state.spawn_defaults.lock() {
        *defaults = spawn_defaults;
    }
    let app = build_router(state);

    let lang = crate::i18n::current_lang();
    println!(
        "{}",
        crate::i18n::pick(
            lang,
            "VeloceRS Control Center & Dual-Protocol Agent API Bridge started",
            "VeloceRS Control Center & Çift Protokollü Ajan API Köprüsü başlatıldı",
        )
    );
    println!("──────────────────────────────────────────────────────────────────────");
    println!("  Control Center : {base_url}");
    println!(
        "  {}       : {auth_summary}",
        crate::i18n::pick(lang, "Security", "Güvenlik")
    );
    println!(
        "  {}    : {model_id} ({}: {backend_label})",
        crate::i18n::pick(lang, "Active Model", "Aktif Model"),
        crate::i18n::pick(lang, "backend", "arka uç")
    );
    println!("  OpenAI         : GET  {base_url}/v1/models");
    println!("                   POST {base_url}/v1/chat/completions");
    println!("  Anthropic      : POST {base_url}/v1/messages");
    println!(
        "  {}  : GET  {base_url}/api/telemetry",
        crate::i18n::pick(lang, "Telemetry API", "Telemetri API")
    );
    println!(
        "  {}         : GET  {base_url}/health",
        crate::i18n::pick(lang, "Health", "Sağlık")
    );

    config_gen::print_agent_config_with_key(
        agent.unwrap_or(AgentTarget::None),
        &base_url,
        model_id,
        &key_for_banner,
    );
    println!(
        "{}",
        crate::i18n::pick(
            lang,
            "Press Ctrl+C to stop.",
            "Durdurmak için Ctrl+C tuşlayın.",
        )
    );

    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .with_context(|| format!("Port dinlenemedi: {addr}"))?;

    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(shutdown_signal())
    .await
    .context("API köprü sunucusu çalışırken hata oluştu")?;

    Ok(())
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
    println!(
        "\n{}",
        crate::i18n::t(
            "Shutting down VeloceRS API bridge...",
            "VeloceRS API köprüsü kapatılıyor...",
        )
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};

    async fn spawn_test_server(model: &str) -> SocketAddr {
        let state = Arc::new(AppState::with_mock(model));
        let app = build_router(state);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        addr
    }

    async fn send_http_full(
        addr: SocketAddr,
        method: &str,
        path: &str,
        body: Option<&str>,
    ) -> (u16, String, String) {
        let mut stream = TcpStream::connect(addr).await.unwrap();
        let req = match body {
            Some(b) => format!(
                "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
                b.len()
            ),
            None => {
                format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n")
            }
        };
        stream.write_all(req.as_bytes()).await.unwrap();
        let mut raw = String::new();
        stream.read_to_string(&mut raw).await.unwrap();

        let (headers, resp_body) = raw.split_once("\r\n\r\n").expect("Geçerli HTTP yanıtı");
        let status_line = headers.lines().next().unwrap();
        let status: u16 = status_line
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        let decoded = if headers
            .to_ascii_lowercase()
            .contains("transfer-encoding: chunked")
        {
            decode_chunked_http(resp_body)
        } else {
            resp_body.to_string()
        };
        (status, headers.to_string(), decoded)
    }

    fn decode_chunked_http(mut raw: &str) -> String {
        let mut out = String::new();
        while let Some((size_hex, rest)) = raw.split_once("\r\n") {
            let Ok(size) = usize::from_str_radix(size_hex.trim(), 16) else {
                break;
            };
            if size == 0 {
                break;
            }
            if rest.len() < size {
                out.push_str(rest);
                break;
            }
            out.push_str(&rest[..size]);
            raw = rest[size..].strip_prefix("\r\n").unwrap_or(&rest[size..]);
        }
        out
    }

    async fn send_http(
        addr: SocketAddr,
        method: &str,
        path: &str,
        body: Option<&str>,
    ) -> (u16, String) {
        let (status, _headers, resp_body) = send_http_full(addr, method, path, body).await;
        (status, resp_body)
    }

    #[tokio::test]
    async fn openai_models_and_chat_text_work() {
        let addr = spawn_test_server("qwen3-30b-a3b").await;

        let (status, body) = send_http(addr, "GET", "/v1/models", None).await;
        assert_eq!(status, 200);
        let models: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(models["object"], "list");
        assert_eq!(models["data"][0]["id"], "qwen3-30b-a3b");

        let req_body = json!({
            "model": "qwen3-30b-a3b",
            "messages": [
                {"role": "system", "content": "Kısa cevap ver."},
                {"role": "user", "content": "Merhaba VeloceRS"}
            ]
        })
        .to_string();
        let (status, body) = send_http(addr, "POST", "/v1/chat/completions", Some(&req_body)).await;
        assert_eq!(status, 200);
        let resp: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(resp["object"], "chat.completion");
        assert_eq!(resp["choices"][0]["finish_reason"], "stop");
        assert!(
            resp["choices"][0]["message"]["content"]
                .as_str()
                .unwrap()
                .contains("Merhaba VeloceRS")
        );
    }

    #[tokio::test]
    async fn openai_tool_calls_conversion_works() {
        let addr = spawn_test_server("qwen3-30b-a3b").await;

        let req_body = json!({
            "model": "qwen3-30b-a3b",
            "messages": [
                {"role": "user", "content": "Cargo.toml dosyasını oku"}
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "description": "Dosya okur",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string"}
                            },
                            "required": ["path"]
                        }
                    }
                }
            ]
        })
        .to_string();

        let (status, body) = send_http(addr, "POST", "/v1/chat/completions", Some(&req_body)).await;
        assert_eq!(status, 200);
        let resp: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(resp["choices"][0]["finish_reason"], "tool_calls");
        let tc = &resp["choices"][0]["message"]["tool_calls"][0];
        assert_eq!(tc["type"], "function");
        assert_eq!(tc["function"]["name"], "read_file");
        let args: Value =
            serde_json::from_str(tc["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args["path"], "mock_path");
    }

    #[tokio::test]
    async fn anthropic_messages_and_tool_use_roundtrip_work() {
        let addr = spawn_test_server("qwen3-30b-a3b").await;

        // 1. tool_use yanıtı
        let req_body = json!({
            "model": "claude-sonnet-4-20250514",
            "max_tokens": 1024,
            "system": "Sen bir kodlama ajanısın.",
            "messages": [
                {"role": "user", "content": "Projeyi listele"}
            ],
            "tools": [
                {
                    "name": "list_dir",
                    "description": "Dizin içeriğini listeler",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "depth": {"type": "integer"}
                        },
                        "required": ["path"]
                    }
                }
            ]
        })
        .to_string();

        let (status, body) = send_http(addr, "POST", "/v1/messages", Some(&req_body)).await;
        assert_eq!(status, 200);
        let resp: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(resp["type"], "message");
        assert_eq!(resp["role"], "assistant");
        assert_eq!(resp["stop_reason"], "tool_use");
        let blocks = resp["content"].as_array().unwrap();
        let tool_block = blocks
            .iter()
            .find(|b| b["type"] == "tool_use")
            .expect("tool_use bloğu bulunmalı");
        assert_eq!(tool_block["name"], "list_dir");
        assert_eq!(tool_block["input"]["path"], "mock_path");
        assert_eq!(tool_block["input"]["depth"], 1);
        let tool_use_id = tool_block["id"].as_str().unwrap().to_string();

        // 2. tool_result geri gönderimi
        let followup_body = json!({
            "model": "claude-sonnet-4-20250514",
            "max_tokens": 1024,
            "messages": [
                {"role": "user", "content": "Projeyi listele"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": tool_use_id,
                            "name": "list_dir",
                            "input": {"path": "."}
                        }
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": tool_use_id,
                            "content": "Cargo.toml src/"
                        }
                    ]
                }
            ]
        })
        .to_string();

        let (status, body) = send_http(addr, "POST", "/v1/messages", Some(&followup_body)).await;
        assert_eq!(status, 200);
        let resp2: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(resp2["stop_reason"], "end_turn");
        let text = resp2["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("Cargo.toml src/"));
    }

    #[tokio::test]
    async fn openai_sse_streams_content_and_tool_calls() {
        let addr = spawn_test_server("qwen3-30b-a3b").await;

        // 1. Metin SSE akışı
        let req_text = json!({
            "model": "qwen3-30b-a3b",
            "stream": true,
            "messages": [{"role": "user", "content": "OpenCode SSE testi"}]
        })
        .to_string();
        let (status, headers, body) =
            send_http_full(addr, "POST", "/v1/chat/completions", Some(&req_text)).await;
        assert_eq!(status, 200);
        assert!(headers.to_ascii_lowercase().contains("text/event-stream"));
        assert!(body.contains("chat.completion.chunk"));
        let reassembled: String = body
            .split("\n\n")
            .filter_map(|frame| frame.strip_prefix("data: "))
            .filter(|data| *data != "[DONE]")
            .filter_map(|data| serde_json::from_str::<Value>(data).ok())
            .filter_map(|chunk| {
                chunk["choices"][0]["delta"]["content"]
                    .as_str()
                    .map(str::to_string)
            })
            .collect();
        assert!(reassembled.contains("OpenCode SSE testi"));
        assert!(body.contains("\"finish_reason\":\"stop\""));
        assert!(body.ends_with("data: [DONE]\n\n"));

        // 2. tool_calls SSE akışı
        let req_tool = json!({
            "model": "qwen3-30b-a3b",
            "stream": true,
            "messages": [{"role": "user", "content": "Dosyayı oku"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}}
                    }
                }
            }]
        })
        .to_string();
        let (status, headers, body) =
            send_http_full(addr, "POST", "/v1/chat/completions", Some(&req_tool)).await;
        assert_eq!(status, 200);
        assert!(headers.to_ascii_lowercase().contains("text/event-stream"));
        assert!(body.contains("\"tool_calls\""));
        assert!(body.contains("\"name\":\"read_file\""));
        assert!(body.contains("mock_path"));
        assert!(body.contains("\"finish_reason\":\"tool_calls\""));
        assert!(body.ends_with("data: [DONE]\n\n"));
    }

    #[tokio::test]
    async fn anthropic_sse_streams_message_and_tool_use_events() {
        let addr = spawn_test_server("qwen3-30b-a3b").await;

        let req_body = json!({
            "model": "claude-sonnet-4-20250514",
            "stream": true,
            "max_tokens": 512,
            "messages": [{"role": "user", "content": "Araç çağır"}],
            "tools": [{
                "name": "list_dir",
                "input_schema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}}
                }
            }]
        })
        .to_string();

        let (status, headers, body) =
            send_http_full(addr, "POST", "/v1/messages", Some(&req_body)).await;
        assert_eq!(status, 200);
        assert!(headers.to_ascii_lowercase().contains("text/event-stream"));
        assert!(body.contains("event: message_start"));
        assert!(body.contains("event: content_block_start"));
        assert!(body.contains("event: content_block_delta"));
        assert!(body.contains("\"type\":\"text_delta\""));
        assert!(body.contains("\"type\":\"tool_use\""));
        assert!(body.contains("\"type\":\"input_json_delta\""));
        assert!(body.contains("event: message_delta"));
        assert!(body.contains("\"stop_reason\":\"tool_use\""));
        assert!(body.contains("event: message_stop"));
    }

    #[tokio::test]
    async fn dashboard_api_endpoints_return_live_telemetry_and_memory_architecture() {
        let addr = spawn_test_server("Qwen/Qwen2.5-Coder-3B-Instruct").await;

        // 1. Kök sayfa (HTML)
        let (status, headers, html) = send_http_full(addr, "GET", "/", None).await;
        assert_eq!(status, 200);
        assert!(headers.to_ascii_lowercase().contains("text/html"));
        assert!(html.contains("VeloceRS"));

        // 2. Telemetri
        let (status, body) = send_http(addr, "GET", "/api/telemetry", None).await;
        assert_eq!(status, 200);
        let tel: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(tel["service"], "velocers");
        assert_eq!(tel["backend"], "mock");
        assert!(tel["ram"]["total_gib"].as_f64().unwrap() > 0.0);
        assert!(tel["history"].as_array().unwrap().len() == 1);

        // 3. Memory Architecture (İmza özellik)
        let (status, body) = send_http(addr, "GET", "/api/memory/architecture", None).await;
        assert_eq!(status, 200);
        let mem: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(mem["preview_model"], "Qwen/Qwen2.5-Coder-3B-Instruct");
        assert_eq!(mem["active_served_model"], "Qwen/Qwen2.5-Coder-3B-Instruct");
        assert_eq!(
            mem["plan"]["model"]["repo_id"],
            "Qwen/Qwen2.5-Coder-3B-Instruct"
        );
        let ram_budget = mem["plan"]["summary"]["ram_budget_gib"]
            .as_f64()
            .expect("plan.summary.ram_budget_gib sayısal olmalı");
        assert!(ram_budget.is_finite() && ram_budget > 0.0);
        assert!(!mem["layer_strip"].as_array().unwrap().is_empty());

        // 4. Model Kataloğu + Önizleme Seçimi (düşük RAM'li CI runner'larda da sığan 3B model)
        let (status, body) = send_http(addr, "GET", "/api/models", None).await;
        assert_eq!(status, 200);
        let models: Value = serde_json::from_str(&body).unwrap();
        assert!(models["models"].as_array().unwrap().len() >= 4);

        let select_req = json!({
            "model_id": "qwen2.5-omni-3b",
            "nvme_quota_gb": 150
        })
        .to_string();
        let (status, body) = send_http(addr, "POST", "/api/models/select", Some(&select_req)).await;
        assert_eq!(status, 200);
        let selected: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(selected["plan"]["model"]["id"], "qwen2.5-omni-3b");
        assert_eq!(selected["preview_model"], "Qwen/Qwen2.5-Omni-3B");
        assert_eq!(
            selected["active_served_model"],
            "Qwen/Qwen2.5-Coder-3B-Instruct"
        );
        let selected_ram_budget = selected["plan"]["summary"]["ram_budget_gib"]
            .as_f64()
            .expect("seçim sonrası ram_budget_gib sayısal olmalı");
        assert!(selected_ram_budget.is_finite() && selected_ram_budget > 0.0);

        // 5. Ajan yapılandırmaları
        let (status, body) = send_http(addr, "GET", "/api/agents/config", None).await;
        assert_eq!(status, 200);
        let agents: Value = serde_json::from_str(&body).unwrap();
        assert!(
            agents["agents"]["claude_code"]
                .as_str()
                .unwrap()
                .contains("ANTHROPIC_BASE_URL")
        );
        assert!(
            agents["agents"]["jcode"]
                .as_str()
                .unwrap()
                .contains("OPENAI_COMPAT_BASE_URL")
        );

        // 6. Sohbet tamamlaması canlı token sayaçlarını artırmalı
        let chat_req = json!({
            "model": "Qwen/Qwen2.5-Coder-3B-Instruct",
            "messages": [{"role": "user", "content": "Telemetri sayacı testi"}]
        })
        .to_string();
        let (status, _) = send_http(addr, "POST", "/v1/chat/completions", Some(&chat_req)).await;
        assert_eq!(status, 200);

        let (status, body) = send_http(addr, "GET", "/api/telemetry", None).await;
        assert_eq!(status, 200);
        let tel2: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(tel2["inference"]["total_requests"], 1);
        assert!(tel2["inference"]["total_tokens"].as_u64().unwrap() > 0);

        // 7. Son benchmark önbelleği
        let (status, body) = send_http(addr, "GET", "/api/bench/latest", None).await;
        assert_eq!(status, 200);
        let latest: Value = serde_json::from_str(&body).unwrap();
        assert!(latest.get("profile_cache").is_some());

        // 8. Yol geçişi (path traversal) engellemesi
        let (status, _) = send_http(addr, "GET", "/assets/..%2F..%2FCargo.toml", None).await;
        assert!(status == 400 || status == 404);
    }

    #[tokio::test]
    async fn openai_rejects_multimodal_and_unsupported_content_blocks() {
        let addr = spawn_test_server("gemma-4-26b-a4b").await;

        let bad_cases = vec![
            (
                "image_url non-streaming",
                json!({
                    "model": "gemma-4-26b-a4b",
                    "stream": false,
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Bu görseli incele"},
                            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
                        ]
                    }]
                }),
                "image_url",
                "unsupported_content_type",
            ),
            (
                "image_url streaming",
                json!({
                    "model": "gemma-4-26b-a4b",
                    "stream": true,
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": "https://example.com/x.png"}}
                        ]
                    }]
                }),
                "image_url",
                "unsupported_content_type",
            ),
            (
                "input_image",
                json!({
                    "model": "gemma-4-26b-a4b",
                    "messages": [{
                        "role": "user",
                        "content": [{"type": "input_image", "image_url": "data:image/jpeg;base64,AA"}]
                    }]
                }),
                "input_image",
                "unsupported_content_type",
            ),
            (
                "input_audio",
                json!({
                    "model": "gemma-4-26b-a4b",
                    "messages": [{
                        "role": "user",
                        "content": [{"type": "input_audio", "input_audio": {"data": "AA", "format": "wav"}}]
                    }]
                }),
                "input_audio",
                "unsupported_content_type",
            ),
            (
                "unknown custom_media block",
                json!({
                    "model": "gemma-4-26b-a4b",
                    "messages": [{
                        "role": "user",
                        "content": [{"type": "custom_media", "payload": "x"}]
                    }]
                }),
                "custom_media",
                "unsupported_content_type",
            ),
            (
                "malformed text block missing text",
                json!({
                    "model": "gemma-4-26b-a4b",
                    "messages": [{
                        "role": "user",
                        "content": [{"type": "text"}]
                    }]
                }),
                "text",
                "invalid_content_block",
            ),
            (
                "tool message containing image_url",
                json!({
                    "model": "gemma-4-26b-a4b",
                    "messages": [{
                        "role": "tool",
                        "tool_call_id": "call_1",
                        "content": [
                            {"type": "text", "text": "screenshot"},
                            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}
                        ]
                    }]
                }),
                "image_url",
                "unsupported_content_type",
            ),
            (
                "top-level modalities with audio",
                json!({
                    "model": "gemma-4-26b-a4b",
                    "modalities": ["text", "audio"],
                    "messages": [{"role": "user", "content": "selam"}]
                }),
                "audio",
                "unsupported_modality",
            ),
            (
                "top-level audio object",
                json!({
                    "model": "gemma-4-26b-a4b",
                    "audio": {"voice": "alloy", "format": "wav"},
                    "messages": [{"role": "user", "content": "selam"}]
                }),
                "audio",
                "unsupported_modality",
            ),
        ];

        for (label, payload, expected_token, expected_code) in bad_cases {
            let body_str = payload.to_string();
            let (status, headers, resp_body) =
                send_http_full(addr, "POST", "/v1/chat/completions", Some(&body_str)).await;
            assert_eq!(
                status, 400,
                "{label} için 400 bekleniyordu, gelen: {resp_body}"
            );
            assert!(
                headers.to_ascii_lowercase().contains("application/json"),
                "{label} için JSON hata bekleniyordu"
            );
            let val: Value = serde_json::from_str(&resp_body).unwrap();
            assert_eq!(val["error"]["type"], "invalid_request_error", "{label}");
            assert_eq!(val["error"]["code"], expected_code, "{label}");
            assert!(
                val["error"]["message"]
                    .as_str()
                    .unwrap_or("")
                    .contains(expected_token),
                "{label} mesajı '{expected_token}' içermeli: {val}"
            );
        }

        // Geçerli metin dizisi + assistant content: null (tool_calls ile) çalışmaya devam etmeli.
        let valid_body = json!({
            "model": "gemma-4-26b-a4b",
            "modalities": ["text"],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Birinci satır"},
                        {"type": "text", "text": "İkinci satır"}
                    ]
                },
                {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{\"path\":\"Cargo.toml\"}"}
                    }]
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "content": "ok"
                }
            ]
        })
        .to_string();
        let (status, resp_body) =
            send_http(addr, "POST", "/v1/chat/completions", Some(&valid_body)).await;
        assert_eq!(status, 200, "Geçerli istek 200 dönmeli: {resp_body}");
    }

    #[tokio::test]
    async fn anthropic_rejects_image_audio_and_unsupported_blocks_everywhere() {
        let addr = spawn_test_server("gemma-4-26b-a4b").await;

        let bad_cases = vec![
            (
                "image alone non-streaming",
                json!({
                    "model": "gemma-4-26b-a4b",
                    "max_tokens": 128,
                    "stream": false,
                    "messages": [{
                        "role": "user",
                        "content": [{
                            "type": "image",
                            "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}
                        }]
                    }]
                }),
                "image",
            ),
            (
                "image mixed with text streaming",
                json!({
                    "model": "gemma-4-26b-a4b",
                    "max_tokens": 128,
                    "stream": true,
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Açıkla"},
                            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA"}}
                        ]
                    }]
                }),
                "image",
            ),
            (
                "audio non-streaming",
                json!({
                    "model": "gemma-4-26b-a4b",
                    "max_tokens": 128,
                    "stream": false,
                    "messages": [{
                        "role": "user",
                        "content": [{
                            "type": "audio",
                            "source": {"type": "base64", "media_type": "audio/wav", "data": "AA"}
                        }]
                    }]
                }),
                "audio",
            ),
            (
                "audio streaming",
                json!({
                    "model": "gemma-4-26b-a4b",
                    "max_tokens": 128,
                    "stream": true,
                    "messages": [{
                        "role": "user",
                        "content": [{"type": "audio", "data": "AA"}]
                    }]
                }),
                "audio",
            ),
            (
                "document block must not be silently dropped",
                json!({
                    "model": "gemma-4-26b-a4b",
                    "max_tokens": 128,
                    "messages": [{
                        "role": "user",
                        "content": [{"type": "document", "source": {"type": "text", "data": "pdf"}}]
                    }]
                }),
                "document",
            ),
            (
                "nested image inside tool_result",
                json!({
                    "model": "gemma-4-26b-a4b",
                    "max_tokens": 128,
                    "messages": [{
                        "role": "user",
                        "content": [{
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "content": [
                                {"type": "text", "text": "ok"},
                                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA"}}
                            ]
                        }]
                    }]
                }),
                "image",
            ),
            (
                "nested audio inside tool_result",
                json!({
                    "model": "gemma-4-26b-a4b",
                    "max_tokens": 128,
                    "messages": [{
                        "role": "user",
                        "content": [{
                            "type": "tool_result",
                            "tool_use_id": "toolu_2",
                            "content": [{"type": "audio", "data": "AA"}]
                        }]
                    }]
                }),
                "audio",
            ),
            (
                "image inside system array",
                json!({
                    "model": "gemma-4-26b-a4b",
                    "max_tokens": 128,
                    "system": [
                        {"type": "text", "text": "sys"},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA"}}
                    ],
                    "messages": [{"role": "user", "content": "selam"}]
                }),
                "image",
            ),
        ];

        for (label, payload, expected_token) in bad_cases {
            let body_str = payload.to_string();
            let (status, headers, resp_body) =
                send_http_full(addr, "POST", "/v1/messages", Some(&body_str)).await;
            assert_eq!(
                status, 400,
                "{label} için 400 bekleniyordu, gelen: {resp_body}"
            );
            assert!(
                headers.to_ascii_lowercase().contains("application/json"),
                "{label} için JSON hata bekleniyordu"
            );
            let val: Value = serde_json::from_str(&resp_body).unwrap();
            assert_eq!(val["type"], "error", "{label}");
            assert_eq!(val["error"]["type"], "invalid_request_error", "{label}");
            assert!(
                val["error"]["message"]
                    .as_str()
                    .unwrap_or("")
                    .contains(expected_token),
                "{label} mesajı '{expected_token}' içermeli: {val}"
            );
        }

        // Geçerli system dizisi + text + tool_use + tool_result çalışmaya devam etmeli.
        let valid_body = json!({
            "model": "gemma-4-26b-a4b",
            "max_tokens": 128,
            "system": [{"type": "text", "text": "Sen yardımcı bir asistansın."}],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Projeyi incele"}]},
                {
                    "role": "assistant",
                    "content": [{
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "list_dir",
                        "input": {"path": "."}
                    }]
                },
                {
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": [{"type": "text", "text": "ok"}]
                    }]
                }
            ]
        })
        .to_string();
        let (status, resp_body) = send_http(addr, "POST", "/v1/messages", Some(&valid_body)).await;
        assert_eq!(status, 200, "Geçerli istek 200 dönmeli: {resp_body}");
    }

    #[tokio::test]
    async fn api_separates_model_native_modality_from_active_bridge_capabilities() {
        let addr = spawn_test_server("qwen2.5-omni-3b").await;

        for path in [
            "/health",
            "/api/telemetry",
            "/api/memory/architecture",
            "/api/models",
        ] {
            let (status, body) = send_http(addr, "GET", path, None).await;
            assert_eq!(status, 200, "{path} 200 dönmeli");
            let val: Value = serde_json::from_str(&body).unwrap();
            let caps = &val["bridge_capabilities"];
            assert_eq!(caps["text"], true, "{path}");
            assert_eq!(caps["tool_calling"], true, "{path}");
            assert_eq!(caps["image_input"], false, "{path}");
            assert_eq!(caps["audio_input"], false, "{path}");
            assert_eq!(caps["video_input"], false, "{path}");
        }

        let (status, body) = send_http(addr, "GET", "/api/models", None).await;
        assert_eq!(status, 200);
        let models_resp: Value = serde_json::from_str(&body).unwrap();
        let models = models_resp["models"].as_array().unwrap();

        let gemma = models
            .iter()
            .find(|m| m["id"] == "gemma-4-26b-a4b")
            .expect("gemma-4-26b-a4b katalogda olmalı");
        assert_eq!(gemma["native_multimodal"], true);
        assert_eq!(gemma["bridge_multimodal_supported"], false);
        assert_eq!(gemma["bridge_supported_modalities"], json!(["text"]));
        assert!(
            gemma["multimodal_gap_note"]
                .as_str()
                .is_some_and(|s| !s.is_empty())
        );

        let qwen = models
            .iter()
            .find(|m| m["id"] == "qwen3-30b-a3b")
            .expect("qwen3-30b-a3b katalogda olmalı");
        assert_eq!(qwen["native_multimodal"], false);
        assert_eq!(qwen["bridge_multimodal_supported"], false);
        assert!(qwen["multimodal_gap_note"].is_null());
    }

    #[tokio::test]
    async fn preview_model_selection_keeps_active_served_model_and_agent_configs_unchanged() {
        let addr = spawn_test_server("Qwen/Qwen2.5-Coder-3B-Instruct").await;

        let select_req = json!({
            "model_id": "qwen2.5-omni-3b",
            "nvme_quota_gb": 150
        })
        .to_string();
        let (status, body) = send_http(addr, "POST", "/api/models/select", Some(&select_req)).await;
        assert_eq!(status, 200);
        let arch: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(arch["selection_mode"], "preview_only");
        assert_eq!(arch["preview_model"], "Qwen/Qwen2.5-Omni-3B");
        assert_eq!(
            arch["active_served_model"],
            "Qwen/Qwen2.5-Coder-3B-Instruct"
        );
        assert_eq!(arch["preview_differs_from_active"], true);
        assert_eq!(arch["plan"]["model"]["id"], "qwen2.5-omni-3b");
        assert_eq!(arch["plan"]["model"]["repo_id"], "Qwen/Qwen2.5-Omni-3B");
        assert!(
            arch["plan"]["summary"]["ram_budget_gib"]
                .as_f64()
                .is_some_and(|v| v.is_finite() && v > 0.0)
        );

        // Aynı model repo_id + boşlukla seçildiğinde de aynı katalog kaydına bağlanmalı.
        let select_repo_req = json!({
            "model_id": "  Qwen/Qwen2.5-Omni-3B  ",
            "nvme_quota_gb": 150
        })
        .to_string();
        let (status, body) =
            send_http(addr, "POST", "/api/models/select", Some(&select_repo_req)).await;
        assert_eq!(status, 200);
        let arch_repo: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(arch_repo["preview_model"], "Qwen/Qwen2.5-Omni-3B");
        assert_eq!(arch_repo["plan"]["model"]["id"], "qwen2.5-omni-3b");
        assert_eq!(
            arch_repo["active_served_model"],
            "Qwen/Qwen2.5-Coder-3B-Instruct"
        );

        // Gerçek OpenAI /v1/models listesi hâlâ sadece çalışan modeli döndürmeli.
        let (status, body) = send_http(addr, "GET", "/v1/models", None).await;
        assert_eq!(status, 200);
        let v1_models: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v1_models["data"].as_array().unwrap().len(), 1);
        assert_eq!(v1_models["data"][0]["id"], "Qwen/Qwen2.5-Coder-3B-Instruct");

        // /api/models hem serving hem preview durumlarını ayrı ayrı işaretlemeli.
        let (status, body) = send_http(addr, "GET", "/api/models", None).await;
        assert_eq!(status, 200);
        let cat: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(cat["active_served_model"], "Qwen/Qwen2.5-Coder-3B-Instruct");
        assert_eq!(cat["preview_model"], "Qwen/Qwen2.5-Omni-3B");
        assert_eq!(cat["preview_differs_from_active"], true);
        assert_eq!(cat["selection_mode"], "preview_only");
        let list = cat["models"].as_array().unwrap();
        let coder = list.iter().find(|m| m["id"] == "qwen2.5-coder-3b").unwrap();
        assert_eq!(coder["is_active_served"], true);
        assert_eq!(coder["is_preview"], false);
        assert_eq!(coder["status"], "Serving");
        let omni = list.iter().find(|m| m["id"] == "qwen2.5-omni-3b").unwrap();
        assert_eq!(omni["is_active_served"], false);
        assert_eq!(omni["is_preview"], true);
        assert_eq!(omni["status"], "Preview");

        // /api/telemetry çalışan model ile önizleme modelini ayrı raporlamalı.
        let (status, body) = send_http(addr, "GET", "/api/telemetry", None).await;
        assert_eq!(status, 200);
        let tel: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(tel["active_served_model"], "Qwen/Qwen2.5-Coder-3B-Instruct");
        assert_eq!(tel["preview_model"], "Qwen/Qwen2.5-Omni-3B");

        // /api/agents/config preview modelini DEĞİL çalışan backend modelini önermeli.
        let (status, body) = send_http(addr, "GET", "/api/agents/config", None).await;
        assert_eq!(status, 200);
        let agents: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(agents["model_id"], "Qwen/Qwen2.5-Coder-3B-Instruct");
        assert_eq!(
            agents["active_served_model"],
            "Qwen/Qwen2.5-Coder-3B-Instruct"
        );
        assert_eq!(agents["preview_model"], "Qwen/Qwen2.5-Omni-3B");
        for key in ["claude_code", "jcode", "opencode", "hermes"] {
            let text = agents["agents"][key].as_str().unwrap();
            assert!(
                text.contains("Qwen/Qwen2.5-Coder-3B-Instruct"),
                "{key} çalışan modeli içermeli: {text}"
            );
            assert!(
                !text.contains("Qwen2.5-Omni-3B"),
                "{key} preview modelini içermemeli: {text}"
            );
        }

        // Model belirtilmeyen çıkarım isteği de çalışan modeli kullanmaya devam etmeli.
        let chat_req = json!({
            "messages": [{"role": "user", "content": "Çalışan model kontrolü"}]
        })
        .to_string();
        let (status, body) = send_http(addr, "POST", "/v1/chat/completions", Some(&chat_req)).await;
        assert_eq!(status, 200);
        let chat_resp: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(chat_resp["model"], "Qwen/Qwen2.5-Coder-3B-Instruct");
    }

    async fn send_http_custom(
        addr: SocketAddr,
        method: &str,
        path: &str,
        extra_headers: &[(&str, &str)],
        body: Option<&str>,
    ) -> (u16, String, String) {
        let mut stream = TcpStream::connect(addr).await.unwrap();
        let has_host = extra_headers
            .iter()
            .any(|(k, _)| k.eq_ignore_ascii_case("host"));
        let mut req = format!("{method} {path} HTTP/1.1\r\n");
        if !has_host {
            req.push_str(&format!("Host: {addr}\r\n"));
        }
        for (k, v) in extra_headers {
            req.push_str(&format!("{k}: {v}\r\n"));
        }
        if let Some(b) = body {
            req.push_str("Content-Type: application/json\r\n");
            req.push_str(&format!("Content-Length: {}\r\n", b.len()));
            req.push_str("Connection: close\r\n\r\n");
            req.push_str(b);
        } else {
            req.push_str("Connection: close\r\n\r\n");
        }
        stream.write_all(req.as_bytes()).await.unwrap();
        let mut raw = String::new();
        stream.read_to_string(&mut raw).await.unwrap();
        let (headers, resp_body) = raw.split_once("\r\n\r\n").expect("Geçerli HTTP yanıtı");
        let status: u16 = headers
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        (status, headers.to_string(), resp_body.to_string())
    }

    async fn send_http_without_host(addr: SocketAddr, method: &str, path: &str) -> u16 {
        let mut stream = TcpStream::connect(addr).await.unwrap();
        let req = format!("{method} {path} HTTP/1.1\r\nConnection: close\r\n\r\n");
        stream.write_all(req.as_bytes()).await.unwrap();
        let mut raw = String::new();
        stream.read_to_string(&mut raw).await.unwrap();
        raw.lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap()
    }

    #[tokio::test]
    async fn serve_with_backend_rejects_non_loopback_and_non_loopback_no_auth() {
        for (host, no_auth) in [
            ("0.0.0.0", false),
            ("::", false),
            ("192.168.1.50", false),
            ("0.0.0.0", true),
            ("::", true),
        ] {
            let backend = Arc::new(MockBackend::new("gpt-oss-20b"));
            let res = serve_with_backend(
                host,
                0,
                "gpt-oss-20b",
                backend,
                "mock",
                None,
                None,
                Some("vrs_key".into()),
                no_auth,
            )
            .await;
            assert!(
                res.is_err(),
                "non-loopback bind reddedilmeli: host={host}, no_auth={no_auth}"
            );
            if no_auth {
                assert!(
                    res.unwrap_err().to_string().contains("--no-auth"),
                    "non-loopback --no-auth hatası açık olmalı: host={host}"
                );
            }
        }
    }

    #[tokio::test]
    async fn security_layers_block_external_sites_dns_rebinding_and_unauth_while_allowing_webui_and_agents()
     {
        let api_key = "vrs_test_secret_key_123456";
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let bound_origin = format!("http://127.0.0.1:{}", addr.port());
        let backend = Arc::new(MockBackend::new("gpt-oss-20b"));
        let state = Arc::new(AppState::with_backend_and_security(
            "gpt-oss-20b",
            backend,
            "mock",
            bound_origin.clone(),
            None,
            security::SecurityConfig::enforced_for_test_on_port(api_key, addr.port()),
        ));
        state.dashboard.lock().unwrap().apply_test_fixture();
        let app = build_router(state);
        tokio::spawn(async move {
            let _ = axum::serve(
                listener,
                app.into_make_service_with_connect_info::<SocketAddr>(),
            )
            .await;
        });

        let chat_payload = json!({
            "model": "gpt-oss-20b",
            "messages": [{"role": "user", "content": "Gizli test"}]
        })
        .to_string();

        // 1. Dış web sitesi Origin ile POST -> 403 Forbidden (ve ACAO başlığı YOK!)
        let (status, headers, _) = send_http_custom(
            addr,
            "POST",
            "/v1/chat/completions",
            &[
                ("Origin", "https://evil-site.example"),
                ("Authorization", &format!("Bearer {api_key}")),
            ],
            Some(&chat_payload),
        )
        .await;
        assert_eq!(status, 403);
        assert!(
            !headers
                .to_ascii_lowercase()
                .contains("access-control-allow-origin")
        );

        // 2. Üretimde rastgele localhost portları (3000) ve Vite dev (5173) varsayılan olarak reddedilmeli
        for origin in ["http://localhost:3000", "http://127.0.0.1:5173"] {
            let (status, headers, _) = send_http_custom(
                addr,
                "GET",
                "/api/telemetry",
                &[
                    ("Origin", origin),
                    ("Authorization", &format!("Bearer {api_key}")),
                ],
                None,
            )
            .await;
            assert_eq!(
                status, 403,
                "güvenilmeyen yerel origin reddedilmeli: {origin}"
            );
            assert!(
                !headers
                    .to_ascii_lowercase()
                    .contains("access-control-allow-origin")
            );
        }

        // 3. CORS preflight: kesin bağlı Origin izinli, farklı localhost portu reddedilir
        let (status, headers, _) = send_http_custom(
            addr,
            "OPTIONS",
            "/api/telemetry",
            &[
                ("Origin", &bound_origin),
                ("Access-Control-Request-Method", "GET"),
            ],
            None,
        )
        .await;
        assert_eq!(status, 200);
        assert!(
            headers
                .to_ascii_lowercase()
                .contains(&format!("access-control-allow-origin: {bound_origin}"))
        );

        let (status, headers, _) = send_http_custom(
            addr,
            "OPTIONS",
            "/api/telemetry",
            &[
                ("Origin", "http://localhost:3000"),
                ("Access-Control-Request-Method", "GET"),
            ],
            None,
        )
        .await;
        assert_eq!(status, 403);
        assert!(
            !headers
                .to_ascii_lowercase()
                .contains("access-control-allow-origin")
        );

        // 4. Modern tarayıcı Sec-Fetch-Site: cross-site ve Origin'siz same-site -> 403 Forbidden
        let (status, _, _) = send_http_custom(
            addr,
            "GET",
            "/api/telemetry",
            &[("Sec-Fetch-Site", "cross-site")],
            None,
        )
        .await;
        assert_eq!(status, 403);

        let (status, _, _) = send_http_custom(
            addr,
            "GET",
            "/api/telemetry",
            &[("Sec-Fetch-Site", "same-site")],
            None,
        )
        .await;
        assert_eq!(status, 403);

        // 5. DNS Rebinding (Host: evil.com), yanlış port ve eksik Host -> 403 Forbidden
        let (status, _, _) = send_http_custom(
            addr,
            "GET",
            "/api/telemetry",
            &[
                ("Host", &format!("evil.com:{}", addr.port())),
                ("Authorization", &format!("Bearer {api_key}")),
            ],
            None,
        )
        .await;
        assert_eq!(status, 403);

        let (status, _, _) = send_http_custom(
            addr,
            "GET",
            "/api/telemetry",
            &[
                ("Host", "127.0.0.1:9999"),
                ("Authorization", &format!("Bearer {api_key}")),
            ],
            None,
        )
        .await;
        assert_eq!(status, 403);

        assert_eq!(
            send_http_without_host(addr, "GET", "/api/telemetry").await,
            403
        );

        // 6. Kimliksiz yerel API isteği -> 401 Unauthorized
        let (status, _, _) = send_http_custom(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(&chat_payload),
        )
        .await;
        assert_eq!(status, 401);

        // 7. OpenAI / JCode ajan isteği (Bearer API key) -> 200 OK
        let (status, headers, body) = send_http_custom(
            addr,
            "POST",
            "/v1/chat/completions",
            &[("Authorization", &format!("Bearer {api_key}"))],
            Some(&chat_payload),
        )
        .await;
        assert_eq!(status, 200);
        assert!(body.contains("Gizli test"));
        assert!(
            headers
                .to_ascii_lowercase()
                .contains("x-frame-options: deny")
        );

        // 8. Claude Code ajan isteği (x-api-key) -> 200 OK
        let ant_payload = json!({
            "model": "gpt-oss-20b",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "Claude test"}]
        })
        .to_string();
        let (status, _, body) = send_http_custom(
            addr,
            "POST",
            "/v1/messages",
            &[("x-api-key", api_key)],
            Some(&ant_payload),
        )
        .await;
        assert_eq!(status, 200);
        assert!(body.contains("Claude test"));

        // 9. WebUI akışı: GET / HttpOnly + SameSite=Strict oturum çerezi ve Cache-Control: no-store verir
        let (status, headers, _) = send_http_custom(addr, "GET", "/", &[], None).await;
        assert_eq!(status, 200);
        assert!(
            headers
                .to_ascii_lowercase()
                .contains("cache-control: no-store")
        );
        let set_cookie = headers
            .lines()
            .find(|l| l.to_ascii_lowercase().starts_with("set-cookie:"))
            .expect("WebUI oturum çerezi dönmeli");
        assert!(set_cookie.contains("HttpOnly"));
        assert!(set_cookie.contains("SameSite=Strict"));
        let cookie_pair = set_cookie
            .split_once(':')
            .unwrap()
            .1
            .trim()
            .split(';')
            .next()
            .unwrap()
            .to_string();

        // 10. WebUI çerezi + X-VeloceRS-UI: 1 + exact Origin + same-origin -> /api/telemetry ve /v1/chat/completions 200 OK
        let (status, _, tel_body) = send_http_custom(
            addr,
            "GET",
            "/api/telemetry",
            &[
                ("Origin", &bound_origin),
                ("Sec-Fetch-Site", "same-origin"),
                ("X-VeloceRS-UI", "1"),
                ("Cookie", &cookie_pair),
            ],
            None,
        )
        .await;
        assert_eq!(status, 200);
        assert!(tel_body.contains("\"service\":\"velocers\""));

        let (status, _, _) = send_http_custom(
            addr,
            "POST",
            "/v1/chat/completions",
            &[
                ("Origin", &bound_origin),
                ("Sec-Fetch-Site", "same-origin"),
                ("X-VeloceRS-UI", "1"),
                ("Cookie", &cookie_pair),
            ],
            Some(&chat_payload),
        )
        .await;
        assert_eq!(status, 200);

        // 11. X-VeloceRS-UI: 1 olmadan yalnızca çerezle korunan API -> 401 Unauthorized
        let (status, _, _) = send_http_custom(
            addr,
            "GET",
            "/api/telemetry",
            &[("Cookie", &cookie_pair)],
            None,
        )
        .await;
        assert_eq!(status, 401);

        // 12. WebUI çerezi (X-VeloceRS-UI: 1 ile bile) ajan-özel /v1/messages ucunda kabul edilmemeli -> 401
        let (status, _, _) = send_http_custom(
            addr,
            "POST",
            "/v1/messages",
            &[
                ("Origin", &bound_origin),
                ("Sec-Fetch-Site", "same-origin"),
                ("X-VeloceRS-UI", "1"),
                ("Cookie", &cookie_pair),
            ],
            Some(&ant_payload),
        )
        .await;
        assert_eq!(status, 401);

        // 13. /api/bench sistem dizini (/etc) güvenlik reddi -> 400 Bad Request
        let bad_bench = json!({ "path": "/etc", "size_mb": 4 }).to_string();
        let (status, _, _) = send_http_custom(
            addr,
            "POST",
            "/api/bench",
            &[("X-VeloceRS-UI", "1"), ("Cookie", &cookie_pair)],
            Some(&bad_bench),
        )
        .await;
        assert_eq!(status, 400);
    }

    #[tokio::test]
    async fn non_loopback_peer_rejected_even_with_spoofed_loopback_host_and_no_cookie_issued() {
        let api_key = "vrs_peer_test_key";
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let backend = Arc::new(MockBackend::new("gpt-oss-20b"));
        let state = Arc::new(AppState::with_backend_and_security(
            "gpt-oss-20b",
            backend,
            "mock",
            format!("http://127.0.0.1:{}", addr.port()),
            None,
            security::SecurityConfig::enforced_for_test_on_port(api_key, addr.port()),
        ));
        state.dashboard.lock().unwrap().apply_test_fixture();
        let simulated_remote = SocketAddr::from(([192, 168, 1, 50], 54321));
        let app = build_router(state).layer(axum::Extension(axum::extract::ConnectInfo(
            simulated_remote,
        )));
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let spoofed_host = format!("127.0.0.1:{}", addr.port());
        let (status, headers, _) =
            send_http_custom(addr, "GET", "/", &[("Host", &spoofed_host)], None).await;
        assert_eq!(status, 403);
        assert!(!headers.to_ascii_lowercase().contains("set-cookie:"));

        let (status, _, _) = send_http_custom(
            addr,
            "GET",
            "/api/telemetry",
            &[
                ("Host", &spoofed_host),
                ("Authorization", &format!("Bearer {api_key}")),
            ],
            None,
        )
        .await;
        assert_eq!(status, 403);
    }

    #[tokio::test]
    async fn loopback_no_auth_allows_local_requests_while_enforcing_host_and_origin() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let backend = Arc::new(MockBackend::new("gpt-oss-20b"));
        let state = Arc::new(AppState::with_backend_and_security(
            "gpt-oss-20b",
            backend,
            "mock",
            format!("http://127.0.0.1:{}", addr.port()),
            None,
            security::SecurityConfig::for_server("127.0.0.1", addr.port(), None, true).unwrap(),
        ));
        state.dashboard.lock().unwrap().apply_test_fixture();
        let app = build_router(state);
        tokio::spawn(async move {
            let _ = axum::serve(
                listener,
                app.into_make_service_with_connect_info::<SocketAddr>(),
            )
            .await;
        });

        let (status, _, _) = send_http_custom(addr, "GET", "/api/telemetry", &[], None).await;
        assert_eq!(status, 200);

        let (status, _, _) = send_http_custom(
            addr,
            "GET",
            "/api/telemetry",
            &[("Host", &format!("evil.com:{}", addr.port()))],
            None,
        )
        .await;
        assert_eq!(status, 403);

        let (status, _, _) = send_http_custom(
            addr,
            "GET",
            "/api/telemetry",
            &[("Origin", "http://localhost:3000")],
            None,
        )
        .await;
        assert_eq!(status, 403);
    }

    #[tokio::test]
    async fn secure_router_without_connect_info_fails_closed_on_all_routes_and_never_issues_cookie()
    {
        let api_key = "vrs_missing_connect_info_key";
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let bound_origin = format!("http://127.0.0.1:{}", addr.port());
        let backend = Arc::new(MockBackend::new("gpt-oss-20b"));
        let state = Arc::new(AppState::with_backend(
            "gpt-oss-20b",
            backend,
            "mock",
            security::SecurityConfig::for_server(
                "127.0.0.1",
                addr.port(),
                Some(api_key.into()),
                false,
            )
            .unwrap(),
        ));
        state.dashboard.lock().unwrap().apply_test_fixture();
        let app = build_router(state);
        // Kasıtlı olarak into_make_service_with_connect_info OLMADAN sunuluyor.
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let (status, headers, _) = send_http_custom(addr, "GET", "/", &[], None).await;
        assert_eq!(status, 403);
        assert!(!headers.to_ascii_lowercase().contains("set-cookie:"));

        let (status, _, _) = send_http_custom(addr, "GET", "/health", &[], None).await;
        assert_eq!(status, 403);

        let (status, _, _) = send_http_custom(
            addr,
            "GET",
            "/api/telemetry",
            &[("Authorization", &format!("Bearer {api_key}"))],
            None,
        )
        .await;
        assert_eq!(status, 403);

        let chat_payload = json!({
            "model": "gpt-oss-20b",
            "messages": [{"role": "user", "content": "Merhaba"}]
        })
        .to_string();
        let (status, _, _) = send_http_custom(
            addr,
            "POST",
            "/v1/chat/completions",
            &[("Authorization", &format!("Bearer {api_key}"))],
            Some(&chat_payload),
        )
        .await;
        assert_eq!(status, 403);

        let ant_payload = json!({
            "model": "gpt-oss-20b",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "Merhaba"}]
        })
        .to_string();
        let (status, _, _) = send_http_custom(
            addr,
            "POST",
            "/v1/messages",
            &[("x-api-key", api_key)],
            Some(&ant_payload),
        )
        .await;
        assert_eq!(status, 403);

        let (status, headers, _) = send_http_custom(
            addr,
            "OPTIONS",
            "/api/telemetry",
            &[
                ("Origin", &bound_origin),
                ("Access-Control-Request-Method", "GET"),
            ],
            None,
        )
        .await;
        assert_eq!(status, 403);
        assert!(
            !headers
                .to_ascii_lowercase()
                .contains("access-control-allow-origin")
        );
    }

    #[tokio::test]
    async fn secure_router_with_loopback_no_auth_also_fails_closed_without_connect_info() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let backend = Arc::new(MockBackend::new("gpt-oss-20b"));
        let state = Arc::new(AppState::with_backend(
            "gpt-oss-20b",
            backend,
            "mock",
            security::SecurityConfig::for_server("127.0.0.1", addr.port(), None, true).unwrap(),
        ));
        let app = build_router(state);
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let (status, _, _) = send_http_custom(addr, "GET", "/health", &[], None).await;
        assert_eq!(status, 403);

        let (status, _, _) = send_http_custom(addr, "GET", "/api/telemetry", &[], None).await;
        assert_eq!(status, 403);
    }

    #[tokio::test]
    async fn secure_router_via_with_backend_allows_loopback_connect_info_and_rejects_non_loopback_peer()
     {
        let api_key = "vrs_with_backend_secure_key";

        // 1. Loopback ConnectInfo ile çalışan güvenli router
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let backend = Arc::new(MockBackend::new("gpt-oss-20b"));
        let state = Arc::new(AppState::with_backend(
            "gpt-oss-20b",
            backend,
            "mock",
            security::SecurityConfig::for_server(
                "127.0.0.1",
                addr.port(),
                Some(api_key.into()),
                false,
            )
            .unwrap(),
        ));
        state.dashboard.lock().unwrap().apply_test_fixture();
        let app = build_router(state);
        tokio::spawn(async move {
            let _ = axum::serve(
                listener,
                app.into_make_service_with_connect_info::<SocketAddr>(),
            )
            .await;
        });

        let (status, headers, _) = send_http_custom(addr, "GET", "/", &[], None).await;
        assert_eq!(status, 200);
        assert!(headers.to_ascii_lowercase().contains("set-cookie:"));

        let (status, _, _) = send_http_custom(addr, "GET", "/health", &[], None).await;
        assert_eq!(status, 200);

        let (status, _, _) = send_http_custom(
            addr,
            "GET",
            "/api/telemetry",
            &[("Authorization", &format!("Bearer {api_key}"))],
            None,
        )
        .await;
        assert_eq!(status, 200);

        // 2. Non-loopback ConnectInfo enjekte edilen güvenli router (spoofed Host + geçerli anahtar)
        let listener_remote = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr_remote = listener_remote.local_addr().unwrap();
        let backend_remote = Arc::new(MockBackend::new("gpt-oss-20b"));
        let state_remote = Arc::new(AppState::with_backend(
            "gpt-oss-20b",
            backend_remote,
            "mock",
            security::SecurityConfig::for_server(
                "127.0.0.1",
                addr_remote.port(),
                Some(api_key.into()),
                false,
            )
            .unwrap(),
        ));
        state_remote.dashboard.lock().unwrap().apply_test_fixture();
        let remote_peer: SocketAddr = "198.51.100.10:44321".parse().unwrap();
        let app_remote = build_router(state_remote)
            .layer(axum::Extension(axum::extract::ConnectInfo(remote_peer)));
        tokio::spawn(async move {
            let _ = axum::serve(listener_remote, app_remote).await;
        });

        let spoofed_host = format!("127.0.0.1:{}", addr_remote.port());
        let (status, headers, _) =
            send_http_custom(addr_remote, "GET", "/", &[("Host", &spoofed_host)], None).await;
        assert_eq!(status, 403);
        assert!(!headers.to_ascii_lowercase().contains("set-cookie:"));

        let (status, _, _) = send_http_custom(
            addr_remote,
            "GET",
            "/api/telemetry",
            &[
                ("Host", &spoofed_host),
                ("Authorization", &format!("Bearer {api_key}")),
            ],
            None,
        )
        .await;
        assert_eq!(status, 403);
    }

    #[tokio::test]
    async fn permissive_test_router_still_rejects_explicit_non_loopback_peer() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let backend = Arc::new(MockBackend::new("gpt-oss-20b"));
        let state = Arc::new(AppState::with_backend_for_test(
            "gpt-oss-20b",
            backend,
            "mock",
        ));
        let remote_peer: SocketAddr = "198.51.100.10:44321".parse().unwrap();
        let app =
            build_router(state).layer(axum::Extension(axum::extract::ConnectInfo(remote_peer)));
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let (status, _, _) = send_http_custom(addr, "GET", "/health", &[], None).await;
        assert_eq!(status, 403);
    }

    struct FixedPoolBudgetBackend {
        model: String,
        budget_bytes: u64,
    }

    impl InferenceBackend for FixedPoolBudgetBackend {
        fn list_models(&self) -> Vec<String> {
            vec![self.model.clone()]
        }

        fn pool_telemetry(&self) -> Option<crate::engine::nvme_pool::PoolTelemetry> {
            Some(crate::engine::nvme_pool::PoolTelemetry {
                quota_bytes: self.budget_bytes,
                working_set_budget_bytes: self.budget_bytes,
                total_layers: 32,
                resident_layers: 4,
                ..Default::default()
            })
        }

        fn complete<'a>(
            &'a self,
            req: CanonicalRequest,
        ) -> Pin<Box<dyn Future<Output = Result<CanonicalResponse>> + Send + 'a>> {
            let model = req.model;
            Box::pin(async move {
                Ok(CanonicalResponse {
                    id: "fixed-pool-test".into(),
                    model,
                    content: vec![CanonicalContentBlock::Text("ok".into())],
                    stop_reason: StopReason::EndTurn,
                    usage: Usage {
                        input_tokens: 1,
                        output_tokens: 1,
                    },
                })
            })
        }
    }

    #[tokio::test]
    async fn preview_budget_change_keeps_active_pool_budget_unchanged_and_flags_preview_diff() {
        let model_id = "Qwen/Qwen2.5-Coder-3B-Instruct";
        let active_budget: u64 = 50_000_000_000;
        let backend = Arc::new(FixedPoolBudgetBackend {
            model: model_id.to_string(),
            budget_bytes: active_budget,
        });
        let state = Arc::new(AppState::with_backend_for_test(
            model_id,
            backend,
            "fixed-pool-test",
        ));
        let app = build_router(state);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        // 1. Aynı model + aktif pool bütçesiyle eşleşen 50 GB önizleme -> fark yok
        let matching_req = json!({
            "model_id": "qwen2.5-coder-3b",
            "nvme_quota_gb": 50
        })
        .to_string();
        let (status, body) =
            send_http(addr, "POST", "/api/models/select", Some(&matching_req)).await;
        assert_eq!(status, 200);
        let arch_match: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(arch_match["preview_nvme_quota_gb"], 50);
        assert_eq!(arch_match["preview_nvme_budget_bytes"], active_budget);
        assert_eq!(
            arch_match["active_pool_working_set_budget_bytes"],
            active_budget
        );
        assert_eq!(arch_match["preview_model_differs_from_active"], false);
        assert_eq!(arch_match["preview_budget_differs_from_active"], false);
        assert_eq!(arch_match["preview_differs_from_active"], false);

        // 2. Aynı model + değiştirilmiş 200 GB önizleme bütçesi -> aktif pool değişmemeli ve uyarı aktif olmalı
        let changed_req = json!({
            "model_id": "qwen2.5-coder-3b",
            "nvme_quota_gb": 200
        })
        .to_string();
        let (status, body) =
            send_http(addr, "POST", "/api/models/select", Some(&changed_req)).await;
        assert_eq!(status, 200);
        let arch_changed: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(arch_changed["preview_nvme_quota_gb"], 200);
        assert_eq!(
            arch_changed["preview_nvme_budget_bytes"],
            200_000_000_000_u64
        );
        assert_eq!(
            arch_changed["active_pool_working_set_budget_bytes"],
            active_budget
        );
        assert_eq!(
            arch_changed["pool_telemetry"]["working_set_budget_bytes"],
            active_budget
        );
        assert_eq!(arch_changed["preview_model_differs_from_active"], false);
        assert_eq!(arch_changed["preview_budget_differs_from_active"], true);
        assert_eq!(arch_changed["preview_differs_from_active"], true);

        for path in ["/api/models", "/api/memory/architecture", "/api/telemetry"] {
            let (status, body) = send_http(addr, "GET", path, None).await;
            assert_eq!(status, 200, "{path}");
            let val: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(val["preview_nvme_quota_gb"], 200, "{path}");
            assert_eq!(
                val["preview_nvme_budget_bytes"], 200_000_000_000_u64,
                "{path}"
            );
            assert_eq!(
                val["active_pool_working_set_budget_bytes"], active_budget,
                "{path}"
            );
            assert_eq!(val["preview_model_differs_from_active"], false, "{path}");
            assert_eq!(val["preview_budget_differs_from_active"], true, "{path}");
            assert_eq!(val["preview_differs_from_active"], true, "{path}");
        }

        // 3. Aktif pool telemetrisi olmayan backend (MockBackend): aktif bütçe null kalmalı
        let mock_state = Arc::new(AppState::with_mock(model_id));
        let initial_quota = mock_state
            .dashboard
            .lock()
            .unwrap()
            .initial_preview_nvme_quota_gb;
        let next_quota = if initial_quota == 200 { 100 } else { 200 };
        let mock_app = build_router(mock_state);
        let mock_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mock_addr = mock_listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(mock_listener, mock_app).await;
        });

        let mock_req = json!({
            "model_id": "qwen2.5-coder-3b",
            "nvme_quota_gb": next_quota
        })
        .to_string();
        let (status, body) =
            send_http(mock_addr, "POST", "/api/models/select", Some(&mock_req)).await;
        assert_eq!(status, 200);
        let mock_arch: Value = serde_json::from_str(&body).unwrap();
        assert!(mock_arch["active_pool_working_set_budget_bytes"].is_null());
        assert_eq!(mock_arch["preview_nvme_quota_gb"], next_quota);
        assert_eq!(mock_arch["preview_model_differs_from_active"], false);
        assert_eq!(mock_arch["preview_budget_differs_from_active"], true);
        assert_eq!(mock_arch["preview_differs_from_active"], true);
    }

    #[tokio::test]
    async fn memory_architecture_returns_explicit_error_when_plan_cannot_be_generated() {
        // 1. Katalog dışı model servis edilirken GET /api/memory/architecture 422 dönmeli
        let unknown_addr = spawn_test_server("custom/not-in-catalog-model").await;
        let (status, body) = send_http(unknown_addr, "GET", "/api/memory/architecture", None).await;
        assert_eq!(status, 422);
        let err: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(err["error"]["type"], "plan_unavailable");
        assert!(err.get("plan").is_none());
        assert_eq!(err["preview_model"], "custom/not-in-catalog-model");
        assert_eq!(err["active_served_model"], "custom/not-in-catalog-model");

        // 2. Geçerli model servis edilirken başarısız POST /api/models/select mevcut önizlemeyi bozmamalı
        let addr = spawn_test_server("Qwen/Qwen2.5-Coder-3B-Instruct").await;
        let bad_select = json!({
            "model_id": "custom/not-in-catalog-model",
            "nvme_quota_gb": 150
        })
        .to_string();
        let (status, body) = send_http(addr, "POST", "/api/models/select", Some(&bad_select)).await;
        assert_eq!(status, 422);
        let sel_err: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(sel_err["error"]["type"], "plan_unavailable");
        assert!(sel_err.get("plan").is_none());
        assert_eq!(sel_err["preview_model"], "custom/not-in-catalog-model");
        assert_eq!(
            sel_err["active_served_model"],
            "Qwen/Qwen2.5-Coder-3B-Instruct"
        );

        let (status, body) = send_http(addr, "GET", "/api/memory/architecture", None).await;
        assert_eq!(status, 200);
        let mem: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(mem["preview_model"], "Qwen/Qwen2.5-Coder-3B-Instruct");
        assert_eq!(mem["active_served_model"], "Qwen/Qwen2.5-Coder-3B-Instruct");
        assert!(
            mem["plan"]["summary"]["ram_budget_gib"]
                .as_f64()
                .is_some_and(|v| v.is_finite() && v > 0.0)
        );

        // 3. Boş model_id -> 400 Bad Request, sığmayan katalog modeli -> 422 Unprocessable Entity
        let empty_select = json!({ "model_id": "   " }).to_string();
        let (status, body) =
            send_http(addr, "POST", "/api/models/select", Some(&empty_select)).await;
        assert_eq!(status, 400);
        let empty_err: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(empty_err["error"]["type"], "invalid_request");

        let oversized_select = json!({
            "model_id": "llama-3.3-70b-instruct",
            "nvme_quota_gb": 150
        })
        .to_string();
        let (status, body) =
            send_http(addr, "POST", "/api/models/select", Some(&oversized_select)).await;
        assert_eq!(status, 422);
        let over_err: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(over_err["error"]["type"], "plan_unavailable");
        assert!(over_err.get("plan").is_none());
        assert_eq!(
            over_err["preview_model"],
            "meta-llama/Llama-3.3-70B-Instruct"
        );
        assert_eq!(
            over_err["active_served_model"],
            "Qwen/Qwen2.5-Coder-3B-Instruct"
        );
    }

    async fn send_http_with_headers(
        addr: SocketAddr,
        method: &str,
        path: &str,
        extra_headers: &[(&str, &str)],
        body: Option<&str>,
    ) -> (u16, String) {
        let mut stream = TcpStream::connect(addr).await.unwrap();
        let mut hdrs = String::new();
        for (k, v) in extra_headers {
            hdrs.push_str(&format!("{k}: {v}\r\n"));
        }
        let req = match body {
            Some(b) => format!(
                "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\n{hdrs}Content-Length: {}\r\nConnection: close\r\n\r\n{b}",
                b.len()
            ),
            None => format!(
                "{method} {path} HTTP/1.1\r\nHost: {addr}\r\n{hdrs}Connection: close\r\n\r\n"
            ),
        };
        stream.write_all(req.as_bytes()).await.unwrap();
        let mut raw = String::new();
        stream.read_to_string(&mut raw).await.unwrap();
        let (headers, resp_body) = raw.split_once("\r\n\r\n").expect("Geçerli HTTP yanıtı");
        let status_line = headers.lines().next().unwrap();
        let status: u16 = status_line
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        let decoded = if headers
            .to_ascii_lowercase()
            .contains("transfer-encoding: chunked")
        {
            decode_chunked_http(resp_body)
        } else {
            resp_body.to_string()
        };
        (status, decoded)
    }

    fn build_synthetic_gguf_for_hub() -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());

        let push_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        push_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut buf, "qwen3moe");
        push_str(&mut buf, "qwen3moe.expert_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&64u32.to_le_bytes());

        push_str(&mut buf, "blk.0.ffn_gate_exps.weight");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&64u64.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&39u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());

        let aligned = buf.len().div_ceil(32) * 32;
        buf.resize(aligned, 0);
        for i in 0..34u8 {
            buf.push(i.wrapping_add(5));
        }
        buf
    }

    async fn spawn_mock_hf_for_bridge(payload: Vec<u8>) -> String {
        use axum::extract::Query;
        use axum::http::HeaderMap;
        use axum::response::IntoResponse;
        use std::collections::HashMap;

        let data = Arc::new(payload);
        let data_for_dl = Arc::clone(&data);
        let file_len = data.len();

        let app = Router::new()
            .route(
                "/api/models",
                get(|Query(q): Query<HashMap<String, String>>| async move {
                    let search = q.get("search").cloned().unwrap_or_default();
                    axum::Json(json!([
                        {
                            "id": format!("org/{search}-GGUF"),
                            "downloads": 42000,
                            "likes": 900,
                            "pipeline_tag": "text-generation",
                            "tags": ["gguf", "text-generation"],
                            "library_name": "gguf"
                        },
                        {
                            "id": "org/safetensors-only",
                            "downloads": 99999,
                            "likes": 10,
                            "tags": ["safetensors"]
                        }
                    ]))
                }),
            )
            .route(
                "/api/models/{org}/{repo}/tree/main",
                get(move || async move {
                    axum::Json(json!([
                        {"type": "file", "path": "mmproj-f16.gguf", "size": 500},
                        {"type": "file", "path": "model-Q4_K_M.gguf", "size": file_len},
                        {"type": "file", "path": "model-Q8_0.gguf", "size": file_len * 2}
                    ]))
                }),
            )
            .route(
                "/{org}/{repo}/resolve/main/{*file}",
                get(move |headers: HeaderMap| {
                    let data = Arc::clone(&data_for_dl);
                    async move {
                        let total = data.len();
                        if let Some(range) = headers
                            .get(axum::http::header::RANGE)
                            .and_then(|v| v.to_str().ok())
                            && let Some(spec) = range.strip_prefix("bytes=")
                        {
                            let (start_s, end_s) = spec.split_once('-').unwrap_or(("0", ""));
                            let start: usize = start_s.parse().unwrap_or(0);
                            if start >= total {
                                return (axum::http::StatusCode::RANGE_NOT_SATISFIABLE, Vec::new())
                                    .into_response();
                            }
                            let end = if end_s.is_empty() {
                                total - 1
                            } else {
                                end_s.parse::<usize>().unwrap_or(total - 1).min(total - 1)
                            };
                            let slice = data[start..=end].to_vec();
                            let cr = format!("bytes {start}-{end}/{total}");
                            return (
                                axum::http::StatusCode::PARTIAL_CONTENT,
                                [(axum::http::header::CONTENT_RANGE, cr)],
                                slice,
                            )
                                .into_response();
                        }
                        (axum::http::StatusCode::OK, data.as_ref().clone()).into_response()
                    }
                }),
            );

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn hub_api_search_files_inspect_pull_local_and_security_work() {
        let gguf_bytes = build_synthetic_gguf_for_hub();
        let mock_hf_url = spawn_mock_hf_for_bridge(gguf_bytes.clone()).await;

        let tmp_dir = std::env::temp_dir().join(format!(
            "velocers_hub_api_test_{}_{}",
            std::process::id(),
            runtime::unix_now_secs()
        ));
        let _ = std::fs::create_dir_all(&tmp_dir);

        let state = Arc::new(AppState::with_mock("Qwen/Qwen2.5-Coder-3B-Instruct"));
        state.set_hub_base_url(mock_hf_url);
        state.spawn_defaults.lock().unwrap().default_models_dir = tmp_dir.clone();

        let app = build_router(Arc::clone(&state));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        // 1. Boş arama -> 400
        let (st, _) = send_http(addr, "GET", "/api/hub/search?q=%20", None).await;
        assert_eq!(st, 400);

        // 2. GGUF araması
        let (st, body) = send_http(addr, "GET", "/api/hub/search?q=qwen3&limit=5", None).await;
        assert_eq!(st, 200);
        let search: Value = serde_json::from_str(&body).unwrap();
        let results = search["results"].as_array().unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0]["id"], "org/qwen3-GGUF");

        // 3. Depo dosyaları + önerilen GGUF
        let (st, body) =
            send_http(addr, "GET", "/api/hub/files?repo_id=org/qwen3-GGUF", None).await;
        assert_eq!(st, 200);
        let files_json: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(files_json["recommended_file"], "model-Q4_K_M.gguf");

        // 4. HTTP-Range inspect (kompakt başlık + donanım analizi)
        let inspect_req = json!({
            "repo_id": "org/qwen3-GGUF",
            "nvme_quota_gb": 50,
            "ctx_size": 8192
        })
        .to_string();
        let (st, body) = send_http(addr, "POST", "/api/hub/inspect", Some(&inspect_req)).await;
        assert_eq!(st, 200);
        let inspected: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(inspected["filename"], "model-Q4_K_M.gguf");
        assert_eq!(inspected["header"]["architecture"], "qwen3moe");
        assert_eq!(inspected["header"]["is_moe"], true);
        assert!(inspected["header"].get("tensors").is_none());
        assert!(inspected["assessment"]["verdict"].is_string());

        // 4b. Manifestte olmayan dosya adı hub/inspect üzerinde 404 dönmeli (fallback yok).
        let missing_inspect_req = json!({
            "repo_id": "org/qwen3-GGUF",
            "filename": "does-not-exist.gguf",
            "nvme_quota_gb": 50
        })
        .to_string();
        let (st, body) =
            send_http(addr, "POST", "/api/hub/inspect", Some(&missing_inspect_req)).await;
        assert_eq!(st, 404);
        let missing_json: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(missing_json["error"]["type"], "file_not_found");

        // 4c. nvme_quota_gb = 0 değeri .max(1) ile 1 GB'a zorlanmamalı.
        let zero_inspect_req = json!({
            "repo_id": "org/qwen3-GGUF",
            "nvme_quota_gb": 0,
            "ctx_size": 8192
        })
        .to_string();
        let (st, body) = send_http(addr, "POST", "/api/hub/inspect", Some(&zero_inspect_req)).await;
        assert_eq!(st, 200);
        let zero_json: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(zero_json["assessment"]["nvme_quota_bytes"], 0);
        assert_eq!(zero_json["assessment"]["fits_disk_quota"], true);

        // 5. Path traversal reddi
        let bad_pull = json!({
            "repo_id": "org/qwen3-GGUF",
            "filename": "model-Q4_K_M.gguf",
            "dest_dir": "/etc/velocers_bad"
        })
        .to_string();
        let (st, _) = send_http(addr, "POST", "/api/hub/pull", Some(&bad_pull)).await;
        assert_eq!(st, 400);

        let traversal_pull = json!({
            "repo_id": "org/qwen3-GGUF",
            "filename": "model-Q4_K_M.gguf",
            "dest_dir": "../escape"
        })
        .to_string();
        let (st, _) = send_http(addr, "POST", "/api/hub/pull", Some(&traversal_pull)).await;
        assert_eq!(st, 400);

        // 6. Sürdürülür indirme -> completed -> local listing
        let pull_req = json!({
            "repo_id": "org/qwen3-GGUF",
            "filename": "model-Q4_K_M.gguf",
            "dest_dir": tmp_dir.to_string_lossy()
        })
        .to_string();
        let (st, body) = send_http(addr, "POST", "/api/hub/pull", Some(&pull_req)).await;
        assert_eq!(st, 202);
        let job_id = serde_json::from_str::<Value>(&body).unwrap()["job"]["job_id"]
            .as_str()
            .unwrap()
            .to_string();

        let mut completed = false;
        for _ in 0..40 {
            let (st, dl_body) = send_http(addr, "GET", "/api/hub/downloads", None).await;
            assert_eq!(st, 200);
            let dl_json: Value = serde_json::from_str(&dl_body).unwrap();
            if let Some(job) = dl_json["downloads"]
                .as_array()
                .unwrap()
                .iter()
                .find(|j| j["job_id"] == job_id)
                && job["status"] == "completed"
            {
                completed = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert!(completed, "Mock indirme tamamlanmalı");

        // İptal uç noktası bilinmeyen iş için 404 dönmeli
        let (st, _) = send_http(
            addr,
            "POST",
            "/api/hub/downloads/nonexistent_job/cancel",
            None,
        )
        .await;
        assert_eq!(st, 404);

        // Yerel model listesi indirilen dosyayı bulmalı
        let (st, local_body) = send_http(addr, "GET", "/api/models/local", None).await;
        assert_eq!(st, 200);
        let local_json: Value = serde_json::from_str(&local_body).unwrap();
        assert!(
            local_json["files"]
                .as_array()
                .unwrap()
                .iter()
                .any(|f| f["name"] == "model-Q4_K_M.gguf" && f["format"] == "gguf")
        );

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[tokio::test]
    async fn live_model_load_benchmarks_and_agent_traffic_work() {
        let state = Arc::new(AppState::with_mock("Qwen/Qwen2.5-Coder-3B-Instruct"));
        let app = build_router(Arc::clone(&state));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        // 1. Geçersiz istekler -> 400
        let (st, _) = send_http(addr, "POST", "/api/models/load", Some("{}")).await;
        assert_eq!(st, 400);
        let bad_backend =
            json!({ "model_id": "test-model", "backend": "unknown_engine" }).to_string();
        let (st, _) = send_http(addr, "POST", "/api/models/load", Some(&bad_backend)).await;
        assert_eq!(st, 400);

        // 2. Canlı hot-swap (mock arka uç)
        let load_req = json!({
            "model_id": "Qwen/Qwen2.5-Omni-3B",
            "backend": "mock",
            "nvme_quota_gb": 100
        })
        .to_string();
        let (st, body) = send_http(addr, "POST", "/api/models/load", Some(&load_req)).await;
        assert_eq!(st, 202);
        let load_resp: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(load_resp["status"], "loading");

        let mut ready = false;
        for _ in 0..40 {
            let (st, st_body) = send_http(addr, "GET", "/api/models/load/status", None).await;
            assert_eq!(st, 200);
            let st_json: Value = serde_json::from_str(&st_body).unwrap();
            if st_json["state"]["status"] == "ready"
                && st_json["active_model"] == "Qwen/Qwen2.5-Omni-3B"
            {
                ready = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(ready, "Hot-swap işlemi ready durumuna geçmeli");

        // /v1/models ve /api/agents/config yeni modeli yansıtmalı
        let (st, models_body) = send_http(addr, "GET", "/v1/models", None).await;
        assert_eq!(st, 200);
        let models_json: Value = serde_json::from_str(&models_body).unwrap();
        assert_eq!(models_json["data"][0]["id"], "Qwen/Qwen2.5-Omni-3B");

        let (st, agents_body) = send_http(addr, "GET", "/api/agents/config", None).await;
        assert_eq!(st, 200);
        let agents_json: Value = serde_json::from_str(&agents_body).unwrap();
        assert_eq!(agents_json["active_served_model"], "Qwen/Qwen2.5-Omni-3B");

        // 3. Canlı Inference ve Model Load benchmarkları
        let inf_req =
            json!({ "prompt": "Hello benchmark", "max_tokens": 32, "runs": 1 }).to_string();
        let (st, inf_body) = send_http(addr, "POST", "/api/bench/inference", Some(&inf_req)).await;
        assert_eq!(st, 200);
        let inf_json: Value = serde_json::from_str(&inf_body).unwrap();
        assert!(inf_json["report"]["avg_ttft_ms"].as_f64().is_some());
        assert!(inf_json["report"]["total_output_tokens"].as_u64().unwrap() > 0);

        let tmp_gguf =
            std::env::temp_dir().join(format!("velocers_load_bench_{}.gguf", std::process::id()));
        std::fs::write(&tmp_gguf, build_synthetic_gguf_for_hub()).unwrap();
        let ml_req = json!({ "path": tmp_gguf.to_string_lossy() }).to_string();
        let (st, ml_body) = send_http(addr, "POST", "/api/bench/model-load", Some(&ml_req)).await;
        assert_eq!(st, 200);
        let ml_json: Value = serde_json::from_str(&ml_body).unwrap();
        assert_eq!(ml_json["report"]["format"], "gguf");
        assert!(ml_json["report"]["header_parse_ms"].as_f64().is_some());
        assert!(ml_json["report"]["cold_read_ms"].as_f64().is_some());
        assert!(ml_json["report"]["warm_read_ms"].as_f64().is_some());
        let _ = std::fs::remove_file(&tmp_gguf);

        // /api/bench/latest her iki raporu da döndürmeli
        let (st, latest_body) = send_http(addr, "GET", "/api/bench/latest", None).await;
        assert_eq!(st, 200);
        let latest_json: Value = serde_json::from_str(&latest_body).unwrap();
        assert!(latest_json["inference_report"].is_object());
        assert!(latest_json["model_load_report"].is_object());

        // 4. Canlı ajan trafiği & tool_call izleyici
        let jcode_body = json!({
            "model": "Qwen/Qwen2.5-Omni-3B",
            "messages": [{"role": "user", "content": "Read Cargo.toml"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file",
                    "parameters": {
                        "type": "object",
                        "properties": { "path": { "type": "string" } }
                    }
                }
            }]
        })
        .to_string();
        let (st, _) = send_http_with_headers(
            addr,
            "POST",
            "/v1/chat/completions",
            &[("User-Agent", "jcode/0.98.1")],
            Some(&jcode_body),
        )
        .await;
        assert_eq!(st, 200);

        let claude_body = json!({
            "model": "Qwen/Qwen2.5-Omni-3B",
            "max_tokens": 128,
            "messages": [{"role": "user", "content": "Hello from Claude Code"}]
        })
        .to_string();
        let (st, _) = send_http_with_headers(
            addr,
            "POST",
            "/v1/messages",
            &[("User-Agent", "claude-code/1.0")],
            Some(&claude_body),
        )
        .await;
        assert_eq!(st, 200);

        let (st, t_all) = send_http(addr, "GET", "/api/traffic", None).await;
        assert_eq!(st, 200);
        let all_json: Value = serde_json::from_str(&t_all).unwrap();
        assert_eq!(all_json["total"], 2);

        let (st, t_jcode) = send_http(addr, "GET", "/api/traffic?agent=jcode", None).await;
        assert_eq!(st, 200);
        let jcode_json: Value = serde_json::from_str(&t_jcode).unwrap();
        assert_eq!(jcode_json["total"], 1);
        assert_eq!(
            jcode_json["entries"][0]["tool_calls"][0]["name"],
            "read_file"
        );

        let (st, t_claude) = send_http(addr, "GET", "/api/traffic?agent=claude_code", None).await;
        assert_eq!(st, 200);
        let claude_json: Value = serde_json::from_str(&t_claude).unwrap();
        assert_eq!(claude_json["total"], 1);

        let (st, _) = send_http(addr, "POST", "/api/traffic/clear", None).await;
        assert_eq!(st, 200);
        let (st, t_after) = send_http(addr, "GET", "/api/traffic", None).await;
        assert_eq!(st, 200);
        assert_eq!(serde_json::from_str::<Value>(&t_after).unwrap()["total"], 0);
    }

    #[tokio::test]
    async fn phase2b_endpoints_require_auth_when_api_key_enabled() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let sec =
            security::SecurityConfig::enforced_for_test_on_port("secret-test-key", addr.port());
        let state = Arc::new(AppState::with_backend(
            "Qwen/Qwen2.5-Coder-3B-Instruct",
            Arc::new(MockBackend::new("Qwen/Qwen2.5-Coder-3B-Instruct")),
            "mock",
            sec,
        ));
        state.dashboard.lock().unwrap().apply_test_fixture();
        let app = build_router(state);
        tokio::spawn(async move {
            let _ = axum::serve(
                listener,
                app.into_make_service_with_connect_info::<SocketAddr>(),
            )
            .await;
        });

        for (method, path, body) in [
            ("GET", "/api/hub/search?q=qwen", None),
            ("GET", "/api/hub/downloads", None),
            ("GET", "/api/models/local", None),
            ("GET", "/api/models/load/status", None),
            (
                "POST",
                "/api/models/load",
                Some(r#"{"model_id":"x","backend":"mock"}"#),
            ),
            ("POST", "/api/bench/inference", Some("{}")),
            ("POST", "/api/bench/model-load", Some("{}")),
            ("GET", "/api/traffic", None),
            ("POST", "/api/traffic/clear", None),
        ] {
            let (st, _) = send_http(addr, method, path, body).await;
            assert_eq!(st, 401, "{method} {path} should require auth");
        }
    }

    #[tokio::test]
    async fn hub_pull_enforces_manifest_gguf_only_dir_symlinks_noclobber_and_limits() {
        use axum::response::IntoResponse;

        let gguf_bytes = build_synthetic_gguf_for_hub();
        let file_len = gguf_bytes.len();
        let data = Arc::new(gguf_bytes.clone());
        let gate = Arc::new(tokio::sync::Notify::new());
        let slow_started = Arc::new(tokio::sync::Notify::new());

        let data_for_dl = Arc::clone(&data);
        let gate_for_dl = Arc::clone(&gate);
        let slow_started_for_dl = Arc::clone(&slow_started);

        let mock_app = Router::new()
            .route(
                "/api/models/{org}/{repo}/tree/main",
                get(move || async move {
                    axum::Json(json!([
                        {"type": "file", "path": "mmproj-f16.gguf", "size": 500},
                        {"type": "file", "path": "weights.safetensors", "size": file_len},
                        {"type": "file", "path": "model-00001-of-00003.gguf", "size": file_len},
                        {"type": "file", "path": "model-no-size.gguf"},
                        {"type": "file", "path": "model-Q4_K_M.gguf", "size": file_len},
                        {"type": "file", "path": "model-slow.gguf", "size": file_len}
                    ]))
                }),
            )
            .route(
                "/{org}/{repo}/resolve/main/{*file}",
                get(
                    move |axum::extract::Path((_, _, file)): axum::extract::Path<(
                        String,
                        String,
                        String,
                    )>| {
                        let data = Arc::clone(&data_for_dl);
                        let gate = Arc::clone(&gate_for_dl);
                        let slow_started = Arc::clone(&slow_started_for_dl);
                        async move {
                            if file == "model-slow.gguf" {
                                slow_started.notify_one();
                                gate.notified().await;
                            }
                            (axum::http::StatusCode::OK, data.as_ref().clone()).into_response()
                        }
                    },
                ),
            );

        let hf_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let hf_addr = hf_listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(hf_listener, mock_app).await;
        });

        let base_tmp = std::env::temp_dir().join(format!(
            "velocers_hub_pull_hardening_{}_{}",
            std::process::id(),
            runtime::unix_now_secs()
        ));
        let models_dir = base_tmp.join("models");
        let outside_dir = base_tmp.join("outside");
        let _ = std::fs::remove_dir_all(&base_tmp);
        std::fs::create_dir_all(&models_dir).unwrap();
        std::fs::create_dir_all(&outside_dir).unwrap();

        let state = Arc::new(AppState::with_mock("Qwen/Qwen2.5-Coder-3B-Instruct"));
        state.set_hub_base_url(format!("http://{hf_addr}"));
        state.spawn_defaults.lock().unwrap().default_models_dir = models_dir.clone();
        state
            .hub_downloads
            .lock()
            .unwrap()
            .set_limits(hub_api::HubDownloadLimits {
                max_file_bytes: (file_len + 1024) as u64,
                max_concurrent: 1,
                disk_headroom_bytes: 0,
                simulated_available_disk_bytes: Some((file_len * 4) as u64),
            });

        let app = build_router(Arc::clone(&state));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let models_str = models_dir.to_string_lossy().to_string();

        // 1. Dizin dışına çıkma: .., /etc, sibling /tmp, $HOME
        for bad_dest in [
            "../escape".to_string(),
            "/etc/velocers_bad".to_string(),
            outside_dir.to_string_lossy().to_string(),
        ] {
            let req = json!({
                "repo_id": "org/qwen3-GGUF",
                "filename": "model-Q4_K_M.gguf",
                "dest_dir": bad_dest
            })
            .to_string();
            let (st, _) = send_http(addr, "POST", "/api/hub/pull", Some(&req)).await;
            assert_eq!(st, 400, "dest_dir={bad_dest} should be rejected");
        }
        if let Some(home) = std::env::var_os("HOME") {
            let home_bad = PathBuf::from(home).join("velocers_disallowed_hub_dl");
            let req = json!({
                "repo_id": "org/qwen3-GGUF",
                "filename": "model-Q4_K_M.gguf",
                "dest_dir": home_bad.to_string_lossy()
            })
            .to_string();
            let (st, _) = send_http(addr, "POST", "/api/hub/pull", Some(&req)).await;
            assert_eq!(st, 400, "arbitrary $HOME dest_dir should be rejected");
        }

        // 2. Depo manifestinde olmayan dosya -> 404
        let unlisted_req = json!({
            "repo_id": "org/qwen3-GGUF",
            "filename": "not-in-repo.gguf",
            "dest_dir": models_str
        })
        .to_string();
        let (st, _) = send_http(addr, "POST", "/api/hub/pull", Some(&unlisted_req)).await;
        assert_eq!(st, 404);

        // 3. Desteklenmeyen uzantı, mmproj ve split GGUF shard -> 400
        for bad_file in [
            "weights.safetensors",
            "mmproj-f16.gguf",
            "model-00001-of-00003.gguf",
            "model-no-size.gguf",
        ] {
            let req = json!({
                "repo_id": "org/qwen3-GGUF",
                "filename": bad_file,
                "dest_dir": models_str
            })
            .to_string();
            let (st, body) = send_http(addr, "POST", "/api/hub/pull", Some(&req)).await;
            assert_eq!(st, 400, "filename={bad_file} should be rejected: {body}");
        }

        // 4. Symlink .part (canlı ve askıda) -> 400 ve hedefe dokunulmaz
        #[cfg(unix)]
        {
            let victim = outside_dir.join("victim.dat");
            std::fs::write(&victim, b"PROTECTED").unwrap();
            let part_path = models_dir.join("model-Q4_K_M.gguf.part");
            std::os::unix::fs::symlink(&victim, &part_path).unwrap();
            let req = json!({
                "repo_id": "org/qwen3-GGUF",
                "filename": "model-Q4_K_M.gguf",
                "dest_dir": models_str
            })
            .to_string();
            let (st, _) = send_http(addr, "POST", "/api/hub/pull", Some(&req)).await;
            assert_eq!(st, 400);
            assert_eq!(std::fs::read(&victim).unwrap(), b"PROTECTED");
            std::fs::remove_file(&part_path).unwrap();

            let dangling = outside_dir.join("dangling.dat");
            std::os::unix::fs::symlink(&dangling, &part_path).unwrap();
            let (st, _) = send_http(addr, "POST", "/api/hub/pull", Some(&req)).await;
            assert_eq!(st, 400);
            assert!(!dangling.exists());
            std::fs::remove_file(&part_path).unwrap();

            // Symlink hedef overwrite=true ile bile reddedilmeli
            let dest_path = models_dir.join("model-Q4_K_M.gguf");
            std::os::unix::fs::symlink(&victim, &dest_path).unwrap();
            let ow_req = json!({
                "repo_id": "org/qwen3-GGUF",
                "filename": "model-Q4_K_M.gguf",
                "dest_dir": models_str,
                "overwrite": true
            })
            .to_string();
            let (st, _) = send_http(addr, "POST", "/api/hub/pull", Some(&ow_req)).await;
            assert_eq!(st, 400);
            assert_eq!(std::fs::read(&victim).unwrap(), b"PROTECTED");
            std::fs::remove_file(&dest_path).unwrap();
        }

        // 5. Mevcut hedef no-clobber koruması -> 409 Conflict; overwrite=true -> 202
        let dest_path = models_dir.join("model-Q4_K_M.gguf");
        std::fs::write(&dest_path, b"ORIGINAL_BYTES").unwrap();
        let req_noclobber = json!({
            "repo_id": "org/qwen3-GGUF",
            "filename": "model-Q4_K_M.gguf",
            "dest_dir": models_str
        })
        .to_string();
        let (st, _) = send_http(addr, "POST", "/api/hub/pull", Some(&req_noclobber)).await;
        assert_eq!(st, 409);
        assert_eq!(std::fs::read(&dest_path).unwrap(), b"ORIGINAL_BYTES");

        let req_overwrite = json!({
            "repo_id": "org/qwen3-GGUF",
            "filename": "model-Q4_K_M.gguf",
            "dest_dir": models_str,
            "overwrite": true
        })
        .to_string();
        let (st, body) = send_http(addr, "POST", "/api/hub/pull", Some(&req_overwrite)).await;
        assert_eq!(st, 202);
        let ow_job_id = serde_json::from_str::<Value>(&body).unwrap()["job"]["job_id"]
            .as_str()
            .unwrap()
            .to_string();
        let mut ow_done = false;
        for _ in 0..40 {
            let (_, dl_body) = send_http(addr, "GET", "/api/hub/downloads", None).await;
            let dl_json: Value = serde_json::from_str(&dl_body).unwrap();
            if dl_json["downloads"]
                .as_array()
                .unwrap()
                .iter()
                .any(|j| j["job_id"] == ow_job_id && j["status"] == "completed")
            {
                ow_done = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(ow_done);
        assert_eq!(std::fs::read(&dest_path).unwrap(), gguf_bytes);
        std::fs::remove_file(&dest_path).unwrap();

        // 6. Dosya boyutu sınırı -> 413 Payload Too Large
        state
            .hub_downloads
            .lock()
            .unwrap()
            .set_limits(hub_api::HubDownloadLimits {
                max_file_bytes: (file_len - 1) as u64,
                max_concurrent: 1,
                disk_headroom_bytes: 0,
                simulated_available_disk_bytes: Some((file_len * 4) as u64),
            });
        let (st, _) = send_http(addr, "POST", "/api/hub/pull", Some(&req_noclobber)).await;
        assert_eq!(st, 413);

        // 7. Yetersiz disk alanı -> 507 Insufficient Storage
        state
            .hub_downloads
            .lock()
            .unwrap()
            .set_limits(hub_api::HubDownloadLimits {
                max_file_bytes: (file_len + 1024) as u64,
                max_concurrent: 1,
                disk_headroom_bytes: 0,
                simulated_available_disk_bytes: Some((file_len - 1) as u64),
            });
        let (st, _) = send_http(addr, "POST", "/api/hub/pull", Some(&req_noclobber)).await;
        assert_eq!(st, 507);

        // 8. Eşzamanlı indirme sınırı -> 429 Too Many Requests
        state
            .hub_downloads
            .lock()
            .unwrap()
            .set_limits(hub_api::HubDownloadLimits {
                max_file_bytes: (file_len + 1024) as u64,
                max_concurrent: 1,
                disk_headroom_bytes: 0,
                simulated_available_disk_bytes: Some((file_len * 4) as u64),
            });
        let slow_req = json!({
            "repo_id": "org/qwen3-GGUF",
            "filename": "model-slow.gguf",
            "dest_dir": models_str
        })
        .to_string();
        let (st, body) = send_http(addr, "POST", "/api/hub/pull", Some(&slow_req)).await;
        assert_eq!(st, 202);
        let slow_job_id = serde_json::from_str::<Value>(&body).unwrap()["job"]["job_id"]
            .as_str()
            .unwrap()
            .to_string();
        slow_started.notified().await;

        let (st, _) = send_http(addr, "POST", "/api/hub/pull", Some(&req_noclobber)).await;
        assert_eq!(st, 429);

        gate.notify_waiters();
        let mut slow_done = false;
        for _ in 0..40 {
            let (_, dl_body) = send_http(addr, "GET", "/api/hub/downloads", None).await;
            let dl_json: Value = serde_json::from_str(&dl_body).unwrap();
            if dl_json["downloads"]
                .as_array()
                .unwrap()
                .iter()
                .any(|j| j["job_id"] == slow_job_id && j["status"] == "completed")
            {
                slow_done = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(slow_done);

        let _ = std::fs::remove_dir_all(&base_tmp);
    }

    struct DropCountingMockBackend {
        inner: MockBackend,
        drops: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl Drop for DropCountingMockBackend {
        fn drop(&mut self) {
            self.drops.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }

    impl InferenceBackend for DropCountingMockBackend {
        fn list_models(&self) -> Vec<String> {
            self.inner.list_models()
        }

        fn complete<'a>(
            &'a self,
            req: CanonicalRequest,
        ) -> Pin<Box<dyn Future<Output = Result<CanonicalResponse>> + Send + 'a>> {
            self.inner.complete(req)
        }
    }

    #[tokio::test]
    async fn model_load_swap_success_and_conflict_while_in_progress() {
        let state = Arc::new(AppState::with_mock("Qwen/Qwen2.5-Coder-3B-Instruct"));
        let started = Arc::new(tokio::sync::Notify::new());
        let gate = Arc::new(tokio::sync::Notify::new());

        let started_hook = Arc::clone(&started);
        let gate_hook = Arc::clone(&gate);
        state.set_swap_launcher_override(Arc::new(move |spec| {
            let started_hook = Arc::clone(&started_hook);
            let gate_hook = Arc::clone(&gate_hook);
            Box::pin(async move {
                started_hook.notify_one();
                gate_hook.notified().await;
                let model = match spec {
                    runtime::BackendRestartSpec::Mock { model_id, .. } => model_id,
                    _ => "unexpected-model".to_string(),
                };
                Ok(runtime::ActiveBackendSlot::new(
                    Arc::new(MockBackend::new(model.clone())),
                    model,
                    "mock",
                    None,
                    Some(5.0),
                ))
            })
        }));

        let app = build_router(Arc::clone(&state));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let load_req = json!({
            "model_id": "Qwen/Qwen2.5-Omni-3B",
            "backend": "mock"
        })
        .to_string();
        let (st, _) = send_http(addr, "POST", "/api/models/load", Some(&load_req)).await;
        assert_eq!(st, 202);

        started.notified().await;

        // Yükleme sürerken ikinci istek 409 swap_in_progress dönmeli.
        let (st, body) = send_http(addr, "POST", "/api/models/load", Some(&load_req)).await;
        assert_eq!(st, 409);
        let conflict: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(conflict["error"]["type"], "swap_in_progress");

        gate.notify_waiters();

        let mut ready = false;
        for _ in 0..50 {
            let (_, st_body) = send_http(addr, "GET", "/api/models/load/status", None).await;
            let st_json: Value = serde_json::from_str(&st_body).unwrap();
            if st_json["state"]["status"] == "ready"
                && st_json["active_model"] == "Qwen/Qwen2.5-Omni-3B"
            {
                ready = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(ready, "swap başarıyla ready durumuna geçmeli");

        let (st, tel_body) = send_http(addr, "GET", "/api/telemetry", None).await;
        assert_eq!(st, 200);
        let tel: Value = serde_json::from_str(&tel_body).unwrap();
        assert_eq!(tel["active_served_model"], "Qwen/Qwen2.5-Omni-3B");
        assert_eq!(tel["backend"], "mock");
        assert_eq!(tel["model_load_status"]["status"], "ready");

        let (st, models_body) = send_http(addr, "GET", "/v1/models", None).await;
        assert_eq!(st, 200);
        let models: Value = serde_json::from_str(&models_body).unwrap();
        assert_eq!(models["data"][0]["id"], "Qwen/Qwen2.5-Omni-3B");

        let chat_req = json!({
            "model": "Qwen/Qwen2.5-Omni-3B",
            "messages": [{"role": "user", "content": "ping"}]
        })
        .to_string();
        let (st, _) = send_http(addr, "POST", "/v1/chat/completions", Some(&chat_req)).await;
        assert_eq!(st, 200);
    }

    #[tokio::test]
    async fn model_load_candle_spawn_error_rolls_back_to_previous_mock_and_stays_consistent() {
        let state = Arc::new(AppState::with_mock("Qwen/Qwen2.5-Coder-3B-Instruct"));
        let bad_gguf = std::env::temp_dir().join(format!(
            "velocers_corrupt_swap_{}_{}.gguf",
            std::process::id(),
            runtime::unix_now_secs()
        ));
        std::fs::write(&bad_gguf, b"NOT_A_VALID_GGUF_FILE").unwrap();
        state.spawn_defaults.lock().unwrap().default_models_dir =
            std::env::temp_dir().to_path_buf();

        let app = build_router(Arc::clone(&state));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let load_req = json!({
            "model_id": "broken-candle-model",
            "weights_path": bad_gguf.to_string_lossy(),
            "backend": "candle"
        })
        .to_string();
        let (st, _) = send_http(addr, "POST", "/api/models/load", Some(&load_req)).await;
        assert_eq!(st, 202);

        let mut failed_json: Option<Value> = None;
        for _ in 0..80 {
            let (_, st_body) = send_http(addr, "GET", "/api/models/load/status", None).await;
            let st_json: Value = serde_json::from_str(&st_body).unwrap();
            if st_json["state"]["status"] == "failed" {
                failed_json = Some(st_json);
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        let _ = std::fs::remove_file(&bad_gguf);

        let st_json = failed_json.expect("bozuk gguf yüklemesi failed durumuna düşmeli");
        assert_eq!(st_json["state"]["rollback_succeeded"], true);
        assert_eq!(st_json["active_model"], "Qwen/Qwen2.5-Coder-3B-Instruct");
        assert_eq!(st_json["active_backend"], "mock");

        let (st, tel_body) = send_http(addr, "GET", "/api/telemetry", None).await;
        assert_eq!(st, 200);
        let tel: Value = serde_json::from_str(&tel_body).unwrap();
        assert_eq!(tel["active_served_model"], "Qwen/Qwen2.5-Coder-3B-Instruct");
        assert_eq!(tel["backend"], "mock");
        assert_eq!(tel["model_load_status"]["status"], "failed");

        let (st, models_body) = send_http(addr, "GET", "/v1/models", None).await;
        assert_eq!(st, 200);
        let models: Value = serde_json::from_str(&models_body).unwrap();
        assert_eq!(models["data"][0]["id"], "Qwen/Qwen2.5-Coder-3B-Instruct");

        // Rollback sonrası çıkarım tekrar 200 OK ile çalışmalı.
        let chat_req = json!({
            "model": "Qwen/Qwen2.5-Coder-3B-Instruct",
            "messages": [{"role": "user", "content": "still alive?"}]
        })
        .to_string();
        let (st, _) = send_http(addr, "POST", "/v1/chat/completions", Some(&chat_req)).await;
        assert_eq!(st, 200);
    }

    #[tokio::test]
    async fn model_load_readiness_timeout_restarts_dropped_exclusive_backend_and_recovers_inference()
     {
        let drop_count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let restart_count = Arc::new(std::sync::atomic::AtomicUsize::new(0));

        let old_cfg = crate::engine::llamacpp::LlamaCppConfig {
            model_id: "old-llama-model".to_string(),
            model_path: None,
            hf_repo: Some("org/old-llama-GGUF".to_string()),
            nvme_quota_bytes: 50 * 1_000_000_000,
            chunk_size_override: None,
            internal_port: 8081,
            llama_server_bin: "llama-server".to_string(),
            external_url: None,
            ctx_size: 8192,
            threads: None,
            gpu_layers: None,
            available_vram_bytes: None,
            available_ram_bytes: None,
            moe_cpu_offload: None,
            moe_cache_mib: None,
            moe_cache_host_mib: None,
            moe_cache_cpu_share: None,
            capabilities_override: None,
            capability_probe_error_override: None,
            flash_attn: true,
            kv_cache_type: "q8_0".to_string(),
            parallel_slots: 1,
            startup_timeout_secs: 5,
            max_oom_retries: 2,
            plan: None,
        };
        let old_restart_spec = runtime::BackendRestartSpec::LlamaCpp(Box::new(old_cfg));
        let old_backend = Arc::new(DropCountingMockBackend {
            inner: MockBackend::new("old-llama-model"),
            drops: Arc::clone(&drop_count),
        });
        let state = Arc::new(AppState::with_mock("old-llama-model"));
        state.swap_active_backend(
            runtime::ActiveBackendSlot::new(
                old_backend,
                "old-llama-model",
                "llamacpp-moe",
                None,
                Some(10.0),
            )
            .with_restart_spec(old_restart_spec),
        );

        let restart_hook = Arc::clone(&restart_count);
        let drops_hook = Arc::clone(&drop_count);
        state.set_swap_launcher_override(Arc::new(move |spec| {
            let restart_hook = Arc::clone(&restart_hook);
            let drops_hook = Arc::clone(&drops_hook);
            Box::pin(async move {
                match spec {
                    runtime::BackendRestartSpec::LlamaCpp(cfg)
                        if cfg.model_id == "broken-timeout-model" =>
                    {
                        // Eski özel arka uç yenisi başlatılmadan önce bırakılmış olmalı.
                        assert_eq!(drops_hook.load(std::sync::atomic::Ordering::SeqCst), 1);
                        Err(anyhow::anyhow!("readiness probe timed out after 5s"))
                    }
                    runtime::BackendRestartSpec::LlamaCpp(cfg)
                        if cfg.model_id == "old-llama-model" =>
                    {
                        restart_hook.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        Ok(runtime::ActiveBackendSlot::new(
                            Arc::new(MockBackend::new("old-llama-model")),
                            "old-llama-model",
                            "llamacpp-moe",
                            None,
                            Some(12.0),
                        )
                        .with_restart_spec(runtime::BackendRestartSpec::LlamaCpp(cfg)))
                    }
                    other => Err(anyhow::anyhow!("unexpected spec in test: {other:?}")),
                }
            })
        }));

        let app = build_router(Arc::clone(&state));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let load_req = json!({
            "model_id": "broken-timeout-model",
            "backend": "llamacpp"
        })
        .to_string();
        let (st, _) = send_http(addr, "POST", "/api/models/load", Some(&load_req)).await;
        assert_eq!(st, 202);

        let mut failed_json: Option<Value> = None;
        for _ in 0..80 {
            let (_, st_body) = send_http(addr, "GET", "/api/models/load/status", None).await;
            let st_json: Value = serde_json::from_str(&st_body).unwrap();
            if st_json["state"]["status"] == "failed" {
                failed_json = Some(st_json);
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        let st_json = failed_json.expect("readiness timeout sonrası failed durumu bekleniyordu");
        assert_eq!(drop_count.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(restart_count.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(st_json["state"]["rollback_succeeded"], true);
        assert_eq!(st_json["active_model"], "old-llama-model");
        assert_eq!(st_json["active_backend"], "llamacpp-moe");

        let (st, tel_body) = send_http(addr, "GET", "/api/telemetry", None).await;
        assert_eq!(st, 200);
        let tel: Value = serde_json::from_str(&tel_body).unwrap();
        assert_eq!(tel["active_served_model"], "old-llama-model");
        assert_eq!(tel["backend"], "llamacpp-moe");
        assert_eq!(tel["model_load_status"]["status"], "failed");

        let (st, models_body) = send_http(addr, "GET", "/v1/models", None).await;
        assert_eq!(st, 200);
        let models: Value = serde_json::from_str(&models_body).unwrap();
        assert_eq!(models["data"][0]["id"], "old-llama-model");

        let chat_req = json!({
            "model": "old-llama-model",
            "messages": [{"role": "user", "content": "recovered?"}]
        })
        .to_string();
        let (st, _) = send_http(addr, "POST", "/v1/chat/completions", Some(&chat_req)).await;
        assert_eq!(st, 200);
    }

    #[tokio::test]
    async fn initial_serve_slot_with_custom_llama_spec_rolls_back_with_exact_same_config_and_enforces_409()
     {
        let drop_count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let rollback_cfg_seen = Arc::new(std::sync::Mutex::new(None));
        let target_started = Arc::new(tokio::sync::Notify::new());
        let target_gate = Arc::new(tokio::sync::Notify::new());

        let custom_cfg = crate::engine::llamacpp::LlamaCppConfig {
            model_id: "custom-llama-model".to_string(),
            model_path: Some(PathBuf::from("/models/custom.gguf")),
            hf_repo: None,
            nvme_quota_bytes: 30 * 1_000_000_000,
            chunk_size_override: Some(256 * 1024),
            internal_port: 18091,
            llama_server_bin: "/opt/bin/llama-server".to_string(),
            external_url: None,
            ctx_size: 16384,
            threads: Some(6),
            gpu_layers: Some(20),
            available_vram_bytes: Some(4 * 1024 * 1024 * 1024),
            available_ram_bytes: Some(20 * 1024 * 1024 * 1024),
            moe_cpu_offload: Some(true),
            moe_cache_mib: Some(1536),
            moe_cache_host_mib: Some(4096),
            moe_cache_cpu_share: Some(0.35),
            capabilities_override: None,
            capability_probe_error_override: None,
            flash_attn: true,
            kv_cache_type: "f16".to_string(),
            parallel_slots: 2,
            startup_timeout_secs: 15,
            max_oom_retries: 3,
            plan: None,
        };

        let initial_backend = Arc::new(DropCountingMockBackend {
            inner: MockBackend::new("custom-llama-model"),
            drops: Arc::clone(&drop_count),
        });
        let initial_slot = build_initial_active_slot(
            initial_backend,
            "custom-llama-model",
            "llamacpp-moe",
            Some(PathBuf::from("/models/custom.gguf")),
            Some(15.0),
            Some(runtime::BackendRestartSpec::LlamaCpp(Box::new(
                custom_cfg.clone(),
            ))),
        );
        let state = Arc::new(AppState::with_mock("custom-llama-model"));
        state.swap_active_backend(initial_slot);

        let rollback_seen_hook = Arc::clone(&rollback_cfg_seen);
        let target_started_hook = Arc::clone(&target_started);
        let target_gate_hook = Arc::clone(&target_gate);
        let drops_hook = Arc::clone(&drop_count);
        state.set_swap_launcher_override(Arc::new(move |spec| {
            let rollback_seen_hook = Arc::clone(&rollback_seen_hook);
            let target_started_hook = Arc::clone(&target_started_hook);
            let target_gate_hook = Arc::clone(&target_gate_hook);
            let drops_hook = Arc::clone(&drops_hook);
            Box::pin(async move {
                match spec {
                    runtime::BackendRestartSpec::LlamaCpp(cfg)
                        if cfg.model_id == "failing-target" =>
                    {
                        assert_eq!(drops_hook.load(std::sync::atomic::Ordering::SeqCst), 1);
                        target_started_hook.notify_one();
                        target_gate_hook.notified().await;
                        Err(anyhow::anyhow!("target spawn failed"))
                    }
                    runtime::BackendRestartSpec::LlamaCpp(cfg)
                        if cfg.model_id == "custom-llama-model" =>
                    {
                        *rollback_seen_hook.lock().unwrap() = Some((*cfg).clone());
                        Ok(build_initial_active_slot(
                            Arc::new(MockBackend::new("custom-llama-model")),
                            "custom-llama-model",
                            "llamacpp-moe",
                            cfg.model_path.clone(),
                            Some(11.0),
                            Some(runtime::BackendRestartSpec::LlamaCpp(cfg)),
                        ))
                    }
                    other => panic!("unexpected restart spec: {other:?}"),
                }
            })
        }));

        let app = build_router(Arc::clone(&state));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let load_req = json!({
            "model_id": "failing-target",
            "backend": "llamacpp"
        })
        .to_string();
        let (st, _) = send_http(addr, "POST", "/api/models/load", Some(&load_req)).await;
        assert_eq!(st, 202);

        target_started.notified().await;

        // Swap sürerken ikinci istek 409 swap_in_progress dönmeli.
        let (st, conflict_body) =
            send_http(addr, "POST", "/api/models/load", Some(&load_req)).await;
        assert_eq!(st, 409);
        let conflict: Value = serde_json::from_str(&conflict_body).unwrap();
        assert_eq!(conflict["error"]["type"], "swap_in_progress");

        target_gate.notify_waiters();

        let mut failed_json: Option<Value> = None;
        for _ in 0..80 {
            let (_, st_body) = send_http(addr, "GET", "/api/models/load/status", None).await;
            let st_json: Value = serde_json::from_str(&st_body).unwrap();
            if st_json["state"]["status"] == "failed" {
                failed_json = Some(st_json);
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        let st_json = failed_json.expect("başarısız swap failed durumuna geçmeli");
        assert_eq!(st_json["state"]["rollback_succeeded"], true);
        assert_eq!(st_json["active_model"], "custom-llama-model");
        assert_eq!(st_json["active_backend"], "llamacpp-moe");

        // Rollback'in ReconstructFromDefaults yerine BİREBİR aynı LlamaCppConfig ile çağrıldığını doğrula.
        let restored = rollback_cfg_seen
            .lock()
            .unwrap()
            .clone()
            .expect("rollback gerçek LlamaCppConfig ile çağrılmalı");
        assert_eq!(restored.model_id, custom_cfg.model_id);
        assert_eq!(restored.model_path, custom_cfg.model_path);
        assert_eq!(restored.internal_port, custom_cfg.internal_port);
        assert_eq!(restored.llama_server_bin, custom_cfg.llama_server_bin);
        assert_eq!(restored.ctx_size, custom_cfg.ctx_size);
        assert_eq!(restored.threads, custom_cfg.threads);
        assert_eq!(restored.gpu_layers, custom_cfg.gpu_layers);
        assert_eq!(restored.moe_cpu_offload, custom_cfg.moe_cpu_offload);
        assert_eq!(restored.moe_cache_mib, custom_cfg.moe_cache_mib);
        assert_eq!(restored.moe_cache_host_mib, custom_cfg.moe_cache_host_mib);
        assert_eq!(restored.moe_cache_cpu_share, custom_cfg.moe_cache_cpu_share);
        assert_eq!(restored.kv_cache_type, custom_cfg.kv_cache_type);
        assert_eq!(restored.parallel_slots, custom_cfg.parallel_slots);

        let (st, tel_body) = send_http(addr, "GET", "/api/telemetry", None).await;
        assert_eq!(st, 200);
        let tel: Value = serde_json::from_str(&tel_body).unwrap();
        assert_eq!(tel["active_served_model"], "custom-llama-model");
        assert_eq!(tel["backend"], "llamacpp-moe");

        let (st, models_body) = send_http(addr, "GET", "/v1/models", None).await;
        assert_eq!(st, 200);
        let models: Value = serde_json::from_str(&models_body).unwrap();
        assert_eq!(models["data"][0]["id"], "custom-llama-model");

        let chat_req = json!({
            "model": "custom-llama-model",
            "messages": [{"role": "user", "content": "recovered with custom opts?"}]
        })
        .to_string();
        let (st, _) = send_http(addr, "POST", "/v1/chat/completions", Some(&chat_req)).await;
        assert_eq!(st, 200);
    }

    #[tokio::test]
    async fn initial_serve_slot_with_external_url_non_restartable_reports_rollback_failure_without_spawning()
     {
        let launcher_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let initial_slot = build_initial_active_slot(
            Arc::new(MockBackend::new("external-llama-model")),
            "external-llama-model",
            "llamacpp-moe",
            None,
            Some(5.0),
            Some(runtime::BackendRestartSpec::NonRestartable {
                reason: "Harici llama.cpp sunucusu (http://127.0.0.1:9999) VeloceRS tarafından yönetilmiyor; otomatik geri yüklenemez.".to_string(),
            }),
        );
        let state = Arc::new(AppState::with_mock("external-llama-model"));
        state.swap_active_backend(initial_slot);

        let calls_hook = Arc::clone(&launcher_calls);
        state.set_swap_launcher_override(Arc::new(move |spec| {
            let calls_hook = Arc::clone(&calls_hook);
            Box::pin(async move {
                calls_hook.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                match spec {
                    runtime::BackendRestartSpec::LlamaCpp(cfg)
                        if cfg.model_id == "failing-target" =>
                    {
                        Err(anyhow::anyhow!("target spawn failed"))
                    }
                    other => panic!("NonRestartable geri yükleme launcher'a ulaşmamalı: {other:?}"),
                }
            })
        }));

        let app = build_router(Arc::clone(&state));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let load_req = json!({
            "model_id": "failing-target",
            "backend": "llamacpp"
        })
        .to_string();
        let (st, _) = send_http(addr, "POST", "/api/models/load", Some(&load_req)).await;
        assert_eq!(st, 202);

        let mut failed_json: Option<Value> = None;
        for _ in 0..80 {
            let (_, st_body) = send_http(addr, "GET", "/api/models/load/status", None).await;
            let st_json: Value = serde_json::from_str(&st_body).unwrap();
            if st_json["state"]["status"] == "failed" {
                failed_json = Some(st_json);
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        let st_json = failed_json.expect("başarısız swap failed durumuna geçmeli");
        assert_eq!(launcher_calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(st_json["state"]["rollback_succeeded"], false);
        let rb_err = st_json["state"]["rollback_error"]
            .as_str()
            .expect("rollback_error dolu olmalı");
        assert!(rb_err.contains("otomatik geri yüklenemez"), "got: {rb_err}");
        assert!(rb_err.contains("http://127.0.0.1:9999"), "got: {rb_err}");
        assert_eq!(st_json["active_backend"], "unavailable");
    }

    #[tokio::test]
    async fn serve_endpoints_report_weights_derived_model_consistently() {
        let model_label = "gpt-oss-20b-MXFP4";
        let state = Arc::new(AppState::with_mock(model_label));
        // Önizleme modeli farklı olsa bile /health, /v1/models, telemetry ve load/status
        // gerçek yüklenen --weights model etiketini tutarlı olarak göstermeli.
        state.dashboard.lock().unwrap().preview_model_id =
            "unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M".to_string();
        state.swap_active_backend(build_initial_active_slot(
            Arc::new(MockBackend::new(model_label)),
            model_label,
            "llamacpp-moe",
            Some(PathBuf::from("/models/gpt-oss-20b-MXFP4.gguf")),
            Some(12.0),
            Some(runtime::BackendRestartSpec::KeepInMemory),
        ));

        let app = build_router(Arc::clone(&state));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let (st, health_body) = send_http(addr, "GET", "/health", None).await;
        assert_eq!(st, 200);
        let health: Value = serde_json::from_str(&health_body).unwrap();
        assert_eq!(health["model"], model_label);
        assert_eq!(health["backend"], "llamacpp-moe");

        let (st, models_body) = send_http(addr, "GET", "/v1/models", None).await;
        assert_eq!(st, 200);
        let models: Value = serde_json::from_str(&models_body).unwrap();
        assert_eq!(models["data"][0]["id"], model_label);

        let (st, tel_body) = send_http(addr, "GET", "/api/telemetry", None).await;
        assert_eq!(st, 200);
        let tel: Value = serde_json::from_str(&tel_body).unwrap();
        assert_eq!(tel["active_served_model"], model_label);
        assert_eq!(tel["backend"], "llamacpp-moe");

        let (st, status_body) = send_http(addr, "GET", "/api/models/load/status", None).await;
        assert_eq!(st, 200);
        let status: Value = serde_json::from_str(&status_body).unwrap();
        assert_eq!(status["active_model"], model_label);
        assert_eq!(status["active_backend"], "llamacpp-moe");
    }
}
