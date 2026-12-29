pub mod anthropic;
pub mod config_gen;
pub mod dashboard;
pub mod openai;
pub mod security;

use std::convert::Infallible;
use std::future::Future;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicU64, Ordering};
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
pub(crate) async fn emit_canonical_events(resp: &CanonicalResponse, tx: &mpsc::Sender<StreamEvent>) {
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

/// Axum HTTP köprüsünün paylaşılan durumu.
#[derive(Clone)]
pub struct AppState {
    pub backend: Arc<dyn InferenceBackend>,
    pub default_model: String,
    pub backend_label: &'static str,
    pub dashboard: Arc<Mutex<dashboard::DashboardState>>,
    pub security: security::SecurityConfig,
}

impl AppState {
    #[cfg(test)]
    pub fn with_mock(default_model: impl Into<String>) -> Self {
        let model = default_model.into();
        let backend = Arc::new(MockBackend::new(model.clone()));
        Self::with_backend_and_security(
            model,
            backend,
            "mock",
            "http://127.0.0.1:8080".to_string(),
            None,
            security::SecurityConfig::permissive_local(),
        )
    }

    pub fn with_backend(
        default_model: impl Into<String>,
        backend: Arc<dyn InferenceBackend>,
        backend_label: &'static str,
    ) -> Self {
        Self::with_backend_and_security(
            default_model,
            backend,
            backend_label,
            "http://127.0.0.1:8080".to_string(),
            None,
            security::SecurityConfig::permissive_local(),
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
        Self {
            backend,
            default_model: model,
            backend_label,
            dashboard,
            security,
        }
    }

    pub fn record_completion(&self, output_tokens: u32, elapsed: Duration) {
        if let Ok(mut dash) = self.dashboard.lock() {
            dash.record_completion(output_tokens, elapsed);
        }
    }
}

async fn health(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "status": "ok",
        "service": "velocers-bridge",
        "auth_required": state.security.api_key.is_some(),
        "model": state.default_model,
        "backend": state.backend_label,
        "endpoints": {
            "control_center": "/",
            "telemetry": "/api/telemetry",
            "memory_architecture": "/api/memory/architecture",
            "models_catalog": "/api/models",
            "agents_config": "/api/agents/config",
            "benchmark": "/api/bench",
            "openai_models": "/v1/models",
            "openai_chat": "/v1/chat/completions",
            "anthropic_messages": "/v1/messages"
        }
    }))
}

/// OpenAI, Anthropic ve VeloceRS Control Center WebUI yönlendiricisini 4 katmanlı yerel
/// güvenlik korumasıyla (`Host`, `Sec-Fetch-Site`, sıkı `Origin`/CORS, API Key + WebUI çerezi)
/// oluşturur.
pub fn build_router(state: Arc<AppState>) -> Router {
    let cors = security::build_strict_cors(state.security.bind_host.clone());

    Router::new()
        .route("/", get(dashboard::serve_index))
        .route("/assets/{*path}", get(dashboard::serve_asset))
        .route("/api/telemetry", get(dashboard::get_telemetry))
        .route(
            "/api/memory/architecture",
            get(dashboard::get_memory_architecture),
        )
        .route("/api/models", get(dashboard::get_models))
        .route("/api/models/select", post(dashboard::select_model))
        .route("/api/agents/config", get(dashboard::get_agent_configs))
        .route("/api/bench", post(dashboard::post_run_benchmark))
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
    let addr: SocketAddr = format!("{host}:{port}")
        .parse()
        .with_context(|| format!("Geçersiz dinleme adresi: {host}:{port}"))?;

    let security_cfg = security::SecurityConfig::for_server(host, api_key, no_auth)?;
    let display_key = security_cfg.display_api_key().to_string();
    let auth_summary = match (&security_cfg.api_key, &security_cfg.api_key_path) {
        (Some(_), Some(path)) => format!(
            "Sıkı Origin/Host kilidi + API Key ({}) + WebUI HttpOnly çerezi",
            path.display()
        ),
        (Some(_), None) => {
            "Sıkı Origin/Host kilidi + Özel API Key + WebUI HttpOnly çerezi".to_string()
        }
        (None, _) => {
            "Sıkı Origin/Host kilidi (--no-auth: API anahtarı kapalı)".to_string()
        }
    };

    let base_url = format!("http://{host}:{port}");
    let state = Arc::new(AppState::with_backend_and_security(
        model_id,
        backend,
        backend_label,
        base_url.clone(),
        ui_dir,
        security_cfg,
    ));
    let app = build_router(state);

    println!("VeloceRS Control Center & Çift Protokollü Ajan API Köprüsü başlatıldı");
    println!("──────────────────────────────────────────────────────────────────────");
    println!("  Control Center : {base_url}");
    println!("  Güvenlik       : {auth_summary}");
    println!("  Aktif Model    : {model_id} (arka uç: {backend_label})");
    println!("  OpenAI         : GET  {base_url}/v1/models");
    println!("                   POST {base_url}/v1/chat/completions");
    println!("  Anthropic      : POST {base_url}/v1/messages");
    println!("  Telemetri API  : GET  {base_url}/api/telemetry");
    println!("  Sağlık         : GET  {base_url}/health");

    config_gen::print_agent_config_with_key(
        agent.unwrap_or(AgentTarget::None),
        &base_url,
        model_id,
        &display_key,
    );
    println!("Durdurmak için Ctrl+C tuşlayın.");

    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .with_context(|| format!("Port dinlenemedi: {addr}"))?;

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .context("API köprü sunucusu çalışırken hata oluştu")?;

    Ok(())
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
    println!("\nVeloceRS API köprüsü kapatılıyor...");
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
            None => format!(
                "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"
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
        let args: Value = serde_json::from_str(tc["function"]["arguments"].as_str().unwrap()).unwrap();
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
        let addr = spawn_test_server("Qwen/Qwen3-30B-A3B").await;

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
        assert!(mem["plan"]["summary"]["ram_budget_gib"].as_f64().is_some());
        assert!(!mem["layer_strip"].as_array().unwrap().is_empty());

        // 4. Model Kataloğu + Seçim
        let (status, body) = send_http(addr, "GET", "/api/models", None).await;
        assert_eq!(status, 200);
        let models: Value = serde_json::from_str(&body).unwrap();
        assert!(models["models"].as_array().unwrap().len() >= 4);

        let select_req = json!({
            "model_id": "gemma-4-26b-a4b",
            "nvme_quota_gb": 150
        })
        .to_string();
        let (status, body) = send_http(addr, "POST", "/api/models/select", Some(&select_req)).await;
        assert_eq!(status, 200);
        let selected: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(selected["plan"]["model"]["id"], "gemma-4-26b-a4b");

        // 5. Ajan yapılandırmaları
        let (status, body) = send_http(addr, "GET", "/api/agents/config", None).await;
        assert_eq!(status, 200);
        let agents: Value = serde_json::from_str(&body).unwrap();
        assert!(agents["agents"]["claude_code"].as_str().unwrap().contains("ANTHROPIC_BASE_URL"));
        assert!(agents["agents"]["jcode"].as_str().unwrap().contains("OPENAI_COMPAT_BASE_URL"));

        // 6. Sohbet tamamlaması canlı token sayaçlarını artırmalı
        let chat_req = json!({
            "model": "Qwen/Qwen3-30B-A3B",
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

    #[tokio::test]
    async fn security_layers_block_external_sites_dns_rebinding_and_unauth_while_allowing_webui_and_agents() {
        let api_key = "vrs_test_secret_key_123456";
        let backend = Arc::new(MockBackend::new("gpt-oss-20b"));
        let state = Arc::new(AppState::with_backend_and_security(
            "gpt-oss-20b",
            backend,
            "mock",
            "http://127.0.0.1:8080".to_string(),
            None,
            security::SecurityConfig::enforced_for_test(api_key),
        ));
        let app = build_router(state);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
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
        assert!(!headers.to_ascii_lowercase().contains("access-control-allow-origin"));

        // 2. Modern tarayıcı Sec-Fetch-Site: cross-site -> 403 Forbidden
        let (status, _, _) = send_http_custom(
            addr,
            "GET",
            "/api/telemetry",
            &[("Sec-Fetch-Site", "cross-site")],
            None,
        )
        .await;
        assert_eq!(status, 403);

        // 3. DNS Rebinding (Host: evil.com:8080) -> 403 Forbidden
        let (status, _, _) = send_http_custom(
            addr,
            "GET",
            "/api/telemetry",
            &[
                ("Host", "evil.com:8080"),
                ("Authorization", &format!("Bearer {api_key}")),
            ],
            None,
        )
        .await;
        assert_eq!(status, 403);

        // 4. Kimliksiz yerel API isteği -> 401 Unauthorized
        let (status, _, _) = send_http_custom(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(&chat_payload),
        )
        .await;
        assert_eq!(status, 401);

        // 5. OpenAI / JCode ajan isteği (Bearer API key) -> 200 OK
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
        assert!(headers.to_ascii_lowercase().contains("x-frame-options: deny"));

        // 6. Claude Code ajan isteği (x-api-key) -> 200 OK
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

        // 7. WebUI akışı: GET / HttpOnly + SameSite=Strict oturum çerezi verir,
        //    ardından WebUI aynı çerezle şifresiz /api/telemetry ve /v1/chat/completions çağırabilir!
        let (status, headers, _) = send_http_custom(addr, "GET", "/", &[], None).await;
        assert_eq!(status, 200);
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

        let (status, _, tel_body) = send_http_custom(
            addr,
            "GET",
            "/api/telemetry",
            &[
                ("Origin", &format!("http://{addr}")),
                ("Sec-Fetch-Site", "same-origin"),
                ("Cookie", &cookie_pair),
            ],
            None,
        )
        .await;
        assert_eq!(status, 200);
        assert!(tel_body.contains("\"service\":\"velocers\""));

        // 8. /api/bench sistem dizini (/etc) güvenlik reddi -> 400 Bad Request
        let bad_bench = json!({ "path": "/etc", "size_mb": 4 }).to_string();
        let (status, _, _) = send_http_custom(
            addr,
            "POST",
            "/api/bench",
            &[("Cookie", &cookie_pair)],
            Some(&bad_bench),
        )
        .await;
        assert_eq!(status, 400);
    }
}
