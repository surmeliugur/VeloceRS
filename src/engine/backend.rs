use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use ureq::Agent;

use crate::bridge::{
    CanonicalContentBlock, CanonicalMessage, CanonicalRequest, CanonicalResponse, CanonicalRole,
    CanonicalToolCall, InferenceBackend, StopReason, Usage,
};
use crate::planner::allocator::AllocationPlan;

use super::nvme_pool::{NvmeVirtualRamPool, PoolTelemetry};

/// Yerel çıkarım motoru yapılandırması.
#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub model_id: String,
    pub weights_path: Option<PathBuf>,
    pub nvme_quota_bytes: u64,
    pub internal_port: u16,
    pub mistralrs_bin: String,
    pub external_url: Option<String>,
    pub quantization: String,
    pub from_uqff: Option<String>,
    pub max_seqs: usize,
    pub plan: Option<AllocationPlan>,
}

impl EngineConfig {
    #[cfg(test)]
    pub fn with_defaults(model_id: impl Into<String>) -> Self {
        Self {
            model_id: model_id.into(),
            weights_path: None,
            nvme_quota_bytes: 20 * 1024 * 1024 * 1024,
            internal_port: 8081,
            mistralrs_bin: "mistralrs".to_string(),
            external_url: None,
            quantization: "q4k".to_string(),
            from_uqff: None,
            max_seqs: 2,
            plan: None,
        }
    }
}

/// `mistralrs serve` komut satırı argümanlarını oluşturur.
///
/// `--from-uqff` verilirse veya model kimliği `-UQFF` ile bitiyorsa
/// `--from-uqff <dosya>` eklenir ve `--isq` bayrağı atlanır.
/// Düşük VRAM'de eşzamanlı KV-Cache çoğalmasını önlemek için her zaman `--max-seqs` geçirilir.
pub(crate) fn build_mistralrs_args(config: &EngineConfig) -> Vec<String> {
    let mut args = vec![
        "serve".to_string(),
        "--port".to_string(),
        config.internal_port.to_string(),
        "-m".to_string(),
        config.model_id.clone(),
        "--max-seqs".to_string(),
        config.max_seqs.to_string(),
    ];

    let effective_uqff = config
        .from_uqff
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            if config.model_id.len() >= 5
                && config.model_id[config.model_id.len() - 5..].eq_ignore_ascii_case("-UQFF")
            {
                Some("q4k-0.uqff")
            } else {
                None
            }
        });

    if let Some(uqff_file) = effective_uqff {
        args.push("--from-uqff".to_string());
        args.push(uqff_file.to_string());
    } else {
        args.push("--isq".to_string());
        args.push(config.quantization.clone());
    }

    args
}

/// Sistemde kurulu `mistralrs` ikili dosyasını alt süreç olarak yöneten veya
/// halihazırda çalışan bir OpenAI uyumlu yerel uç noktaya bağlanan köprü.
pub struct MistralRsManagedBackend {
    base_url: String,
    model_id: String,
    child: Mutex<Option<Child>>,
    http: Agent,
}

impl MistralRsManagedBackend {
    /// Yapılandırmaya göre `mistralrs serve` alt sürecini başlatır ya da
    /// `external_url` verilmişse doğrudan o adrese bağlanır.
    pub fn spawn_from_config(config: &EngineConfig) -> Result<Self> {
        let is_local = config
            .external_url
            .as_deref()
            .is_none_or(|u| u.contains("://127.0.0.1") || u.contains("://localhost"));
        let mut builder = Agent::config_builder().timeout_global(Some(Duration::from_secs(300)));
        if is_local {
            builder = builder.proxy(None);
        }
        let http: Agent = builder.build().into();

        if let Some(url) = &config.external_url {
            return Ok(Self {
                base_url: url.trim_end_matches('/').to_string(),
                model_id: config.model_id.clone(),
                child: Mutex::new(None),
                http,
            });
        }

        let mut cmd = Command::new(&config.mistralrs_bin);
        cmd.args(build_mistralrs_args(config))
            .stdin(Stdio::null())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit());

        let child = cmd.spawn().map_err(|err| {
            if err.kind() == std::io::ErrorKind::NotFound {
                anyhow::anyhow!(
                    "'{}' ikili dosyası bulunamadı. Gerçek çıkarım için mistralrs kurun, --mistralrs-url ile çalışan bir uç nokta verin veya test amaçlı --mock bayrağını kullanın.",
                    config.mistralrs_bin
                )
            } else {
                anyhow::anyhow!(
                    "'{}' başlatılamadı: {err}",
                    config.mistralrs_bin
                )
            }
        })?;

        Ok(Self {
            base_url: format!("http://127.0.0.1:{}", config.internal_port),
            model_id: config.model_id.clone(),
            child: Mutex::new(Some(child)),
            http,
        })
    }

    /// Alt sürecin `/v1/models` uç noktasının yanıt vermesini bekler.
    pub async fn wait_until_ready(&self, timeout: Duration) -> Result<()> {
        let deadline = Instant::now() + timeout;
        let url = format!("{}/v1/models", self.base_url);

        loop {
            if let Ok(mut guard) = self.child.lock()
                && let Some(child) = guard.as_mut()
                && let Some(status) = child.try_wait()?
            {
                bail!("mistralrs alt süreci erken sonlandı (çıkış kodu: {status}).");
            }

            let agent = self.http.clone();
            let probe_url = url.clone();
            let ok = tokio::task::spawn_blocking(move || {
                agent
                    .get(&probe_url)
                    .call()
                    .map(|r| r.status().is_success())
                    .unwrap_or(false)
            })
            .await
            .unwrap_or(false);

            if ok {
                return Ok(());
            }

            if Instant::now() >= deadline {
                bail!(
                    "mistralrs sunucusu {} içinde hazır olmadı ({url}).",
                    timeout.as_secs()
                );
            }

            tokio::time::sleep(Duration::from_millis(250)).await;
        }
    }

    /// İç standart `CanonicalRequest` isteğini `mistralrs` OpenAI uç noktasına iletir.
    pub async fn forward_completion(&self, req: &CanonicalRequest) -> Result<CanonicalResponse> {
        let payload = canonical_to_openai_json(req, &self.model_id);
        let body_str = serde_json::to_string(&payload)?;
        let url = format!("{}/v1/chat/completions", self.base_url);
        let agent = self.http.clone();

        let resp_text = tokio::task::spawn_blocking(move || -> Result<String> {
            let mut resp = agent
                .post(&url)
                .header("Content-Type", "application/json")
                .send(body_str.as_bytes())
                .with_context(|| format!("mistralrs isteği başarısız: {url}"))?;
            resp.body_mut()
                .read_to_string()
                .context("mistralrs yanıt gövdesi okunamadı")
        })
        .await
        .context("İstek görevi beklenmedik biçimde kesildi")??;

        let resp_json: Value =
            serde_json::from_str(&resp_text).context("mistralrs yanıtı geçerli JSON değil")?;
        openai_json_to_canonical(&resp_json, &self.model_id)
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }
}

impl Drop for MistralRsManagedBackend {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.child.lock()
            && let Some(mut child) = guard.take()
        {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// `MistralRsManagedBackend` ile `NvmeVirtualRamPool` katman ön-getirmesini birleştiren
/// gerçek VeloceRS çıkarım arka ucu.
pub struct VeloceEngineBackend {
    model_id: String,
    managed: Arc<MistralRsManagedBackend>,
    nvme_pool: Option<Arc<Mutex<NvmeVirtualRamPool>>>,
}

impl VeloceEngineBackend {
    pub fn new(config: EngineConfig) -> Result<Self> {
        let nvme_pool = if let Some(path) = &config.weights_path {
            let pool = if let Some(plan) = &config.plan {
                NvmeVirtualRamPool::from_allocation_plan(path, plan)?
            } else {
                NvmeVirtualRamPool::open(path, config.nvme_quota_bytes)?
            };
            Some(Arc::new(Mutex::new(pool)))
        } else {
            None
        };

        let managed = Arc::new(MistralRsManagedBackend::spawn_from_config(&config)?);

        Ok(Self {
            model_id: config.model_id,
            managed,
            nvme_pool,
        })
    }

    pub async fn wait_until_ready(&self, timeout: Duration) -> Result<()> {
        self.managed.wait_until_ready(timeout).await
    }

    #[cfg(test)]
    pub fn pool_telemetry(&self) -> Option<PoolTelemetry> {
        self.nvme_pool
            .as_ref()
            .and_then(|pool| pool.lock().ok().map(|p| p.telemetry()))
    }

    pub fn managed_base_url(&self) -> &str {
        self.managed.base_url()
    }
}

impl InferenceBackend for VeloceEngineBackend {
    fn list_models(&self) -> Vec<String> {
        vec![self.model_id.clone()]
    }

    fn complete<'a>(
        &'a self,
        req: CanonicalRequest,
    ) -> Pin<Box<dyn Future<Output = Result<CanonicalResponse>> + Send + 'a>> {
        Box::pin(async move {
            // İstek öncesinde NVMe havuzundaki sıcak katmanları MADV_WILLNEED ile ısıt.
            let tel_snapshot = if let Some(pool_arc) = self.nvme_pool.clone() {
                let tel = tokio::task::spawn_blocking(move || -> Result<PoolTelemetry> {
                    let mut pool = pool_arc
                        .lock()
                        .map_err(|_| anyhow::anyhow!("NVMe havuzu kilidi zehirlendi"))?;
                    let _ = pool.prefetch_hot_prefix(4)?;
                    Ok(pool.telemetry())
                })
                .await
                .context("NVMe ön-getirme görevi kesildi")??;
                Some(tel)
            } else {
                None
            };

            let resp = self.managed.forward_completion(&req).await?;

            if let Some(tel) = tel_snapshot {
                eprintln!(
                    "[VeloceRS NVMe] hits={} misses={} evictions={} streamed={} B speed={:.1} MB/s | usage={}/{}",
                    tel.cache_hits,
                    tel.cache_misses,
                    tel.evictions,
                    tel.bytes_streamed_from_nvme,
                    tel.last_stream_mb_s,
                    resp.usage.input_tokens,
                    resp.usage.output_tokens,
                );
            }

            Ok(resp)
        })
    }
}

fn canonical_to_openai_json(req: &CanonicalRequest, default_model: &str) -> Value {
    let model = if req.model.trim().is_empty() {
        default_model
    } else {
        req.model.as_str()
    };

    let mut messages = Vec::new();
    for msg in &req.messages {
        let role = match msg.role {
            CanonicalRole::System => "system",
            CanonicalRole::User => "user",
            CanonicalRole::Assistant => "assistant",
            CanonicalRole::Tool => "tool",
        };

        // ToolResult bloklarını OpenAI'nin beklediği ayrı role="tool" mesajlarına aç.
        let mut text_parts = Vec::new();
        let mut tool_calls = Vec::new();
        let mut tool_results = Vec::new();

        for block in &msg.content {
            match block {
                CanonicalContentBlock::Text(t) => text_parts.push(t.as_str()),
                CanonicalContentBlock::ToolUse(tc) => {
                    tool_calls.push(json!({
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".into()),
                        }
                    }));
                }
                CanonicalContentBlock::ToolResult {
                    tool_use_id,
                    content,
                    ..
                } => {
                    tool_results.push(json!({
                        "role": "tool",
                        "tool_call_id": tool_use_id,
                        "content": content,
                    }));
                }
            }
        }

        if !text_parts.is_empty() || !tool_calls.is_empty() {
            let mut obj = serde_json::Map::new();
            obj.insert("role".into(), json!(role));
            if !text_parts.is_empty() {
                obj.insert("content".into(), json!(text_parts.join("\n")));
            }
            if !tool_calls.is_empty() {
                obj.insert("tool_calls".into(), Value::Array(tool_calls));
            }
            messages.push(Value::Object(obj));
        }

        messages.extend(tool_results);
    }

    let mut root = serde_json::Map::new();
    root.insert("model".into(), json!(model));
    root.insert("messages".into(), Value::Array(messages));
    root.insert("stream".into(), json!(false));

    if let Some(max_tokens) = req.max_tokens {
        root.insert("max_tokens".into(), json!(max_tokens));
    }
    if let Some(temp) = req.temperature {
        root.insert("temperature".into(), json!(temp));
    }
    if !req.tools.is_empty() {
        let tools: Vec<Value> = req
            .tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.input_schema,
                    }
                })
            })
            .collect();
        root.insert("tools".into(), Value::Array(tools));
    }

    Value::Object(root)
}

fn openai_json_to_canonical(resp: &Value, default_model: &str) -> Result<CanonicalResponse> {
    let id = resp
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("msg_velocers")
        .to_string();
    let model = resp
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(default_model)
        .to_string();

    let choice = resp
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|c| c.first())
        .context("mistralrs yanıtında 'choices[0]' bulunamadı")?;

    let message = choice
        .get("message")
        .context("mistralrs yanıtında 'message' alanı bulunamadı")?;

    let mut content = Vec::new();
    if let Some(text) = message.get("content").and_then(Value::as_str)
        && !text.is_empty()
    {
        content.push(CanonicalContentBlock::Text(text.to_string()));
    }

    if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
        for call in calls {
            let call_id = call
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("call_0")
                .to_string();
            let func = call.get("function");
            let name = func
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let args_raw = func
                .and_then(|f| f.get("arguments"))
                .and_then(Value::as_str)
                .unwrap_or("{}");
            let arguments: Value =
                serde_json::from_str(args_raw).unwrap_or_else(|_| Value::String(args_raw.into()));

            content.push(CanonicalContentBlock::ToolUse(CanonicalToolCall {
                id: call_id,
                name,
                arguments,
            }));
        }
    }

    let stop_reason = match choice.get("finish_reason").and_then(Value::as_str) {
        Some("tool_calls") => StopReason::ToolUse,
        Some("length") => StopReason::MaxTokens,
        _ => StopReason::EndTurn,
    };

    let usage_obj = resp.get("usage");
    let input_tokens = usage_obj
        .and_then(|u| u.get("prompt_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0) as u32;
    let output_tokens = usage_obj
        .and_then(|u| u.get("completion_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0) as u32;

    Ok(CanonicalResponse {
        id,
        model,
        content,
        stop_reason,
        usage: Usage {
            input_tokens,
            output_tokens,
        },
    })
}

/// Terminal sohbeti (`velocers run`) için konuşma geçmişiyle tek tur yanıt üretir.
pub async fn chat_once(
    backend: &dyn InferenceBackend,
    model_id: &str,
    history: &[CanonicalMessage],
) -> Result<CanonicalResponse> {
    let req = CanonicalRequest {
        model: model_id.to_string(),
        messages: history.to_vec(),
        tools: Vec::new(),
        max_tokens: Some(1024),
        temperature: Some(0.7),
        stream: false,
    };
    backend.complete(req).await
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::time::{SystemTime, UNIX_EPOCH};

    use safetensors::tensor::{Dtype, TensorView};
    use tokio::net::TcpListener;

    use super::*;
    use crate::bridge::{AppState, build_router};

    struct TempPath(PathBuf);

    impl Drop for TempPath {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn write_tiny_safetensors() -> TempPath {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "velocers_engine_{}_{}.safetensors",
            std::process::id(),
            nanos
        ));
        let data = vec![42u8; 4096];
        let mut tensors = BTreeMap::new();
        tensors.insert(
            "embed_tokens".to_string(),
            TensorView::new(Dtype::U8, vec![4096], &data).unwrap(),
        );
        let bytes = safetensors::tensor::serialize(&tensors, None).unwrap();
        std::fs::write(&path, bytes).unwrap();
        TempPath(path)
    }

    #[tokio::test]
    async fn engine_backend_forwards_to_upstream_and_prefetches_nvme_pool() {
        // Sahte bir "mistralrs" yerel OpenAI sunucusu başlat.
        let upstream_state = Arc::new(AppState::with_mock("qwen3-30b-a3b"));
        let upstream_app = build_router(upstream_state);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let upstream_addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, upstream_app).await;
        });

        let weights = write_tiny_safetensors();
        let config = EngineConfig {
            model_id: "qwen3-30b-a3b".into(),
            weights_path: Some(weights.0.clone()),
            nvme_quota_bytes: 16_384,
            internal_port: upstream_addr.port(),
            mistralrs_bin: "mistralrs".into(),
            external_url: Some(format!("http://{upstream_addr}")),
            quantization: "q4k".into(),
            from_uqff: None,
            max_seqs: 2,
            plan: None,
        };

        let engine = VeloceEngineBackend::new(config).expect("Motor başlatılmalı");
        engine
            .wait_until_ready(Duration::from_secs(3))
            .await
            .expect("Üst sunucu hazır olmalı");

        let req = CanonicalRequest {
            model: "qwen3-30b-a3b".into(),
            messages: vec![CanonicalMessage {
                role: CanonicalRole::User,
                content: vec![CanonicalContentBlock::Text("Merhaba motor".into())],
            }],
            tools: Vec::new(),
            max_tokens: Some(128),
            temperature: Some(0.2),
            stream: false,
        };

        let resp = engine.complete(req).await.expect("İstek başarılı olmalı");
        assert_eq!(resp.stop_reason, StopReason::EndTurn);
        match &resp.content[0] {
            CanonicalContentBlock::Text(text) => assert!(text.contains("Merhaba motor")),
            other => panic!("Beklenen Text bloğu, gelen: {other:?}"),
        }

        let tel = engine.pool_telemetry().expect("NVMe telemetrisi olmalı");
        assert_eq!(tel.bytes_streamed_from_nvme, 4096);
        assert_eq!(tel.cache_misses, 1);
    }

    #[test]
    fn missing_mistralrs_binary_returns_clear_error() {
        let mut cfg = EngineConfig::with_defaults("qwen3-30b-a3b");
        cfg.mistralrs_bin = "velocers_nonexistent_mistralrs_bin".into();
        let err = MistralRsManagedBackend::spawn_from_config(&cfg)
            .err()
            .expect("Hata dönmeli");
        assert!(err.to_string().contains("--mock"));
    }

    #[test]
    fn build_mistralrs_args_handles_uqff_and_isq_correctly() {
        // Standart model -> --max-seqs 2 ve --isq q4k
        let regular = EngineConfig::with_defaults("Qwen/Qwen3-30B-A3B");
        assert_eq!(
            build_mistralrs_args(&regular),
            vec![
                "serve",
                "--port",
                "8081",
                "-m",
                "Qwen/Qwen3-30B-A3B",
                "--max-seqs",
                "2",
                "--isq",
                "q4k"
            ]
        );

        // -UQFF sonekli model -> otomatik --from-uqff q4k-0.uqff, --isq yok
        let uqff_auto = EngineConfig::with_defaults("mistralrs-community/gemma-4-12B-it-UQFF");
        assert_eq!(
            build_mistralrs_args(&uqff_auto),
            vec![
                "serve",
                "--port",
                "8081",
                "-m",
                "mistralrs-community/gemma-4-12B-it-UQFF",
                "--max-seqs",
                "2",
                "--from-uqff",
                "q4k-0.uqff"
            ]
        );

        // Açık --from-uqff ve özel --max-seqs verildiğinde
        let mut uqff_explicit = EngineConfig::with_defaults("org/custom-model");
        uqff_explicit.from_uqff = Some("q8_0-0.uqff".into());
        uqff_explicit.max_seqs = 4;
        assert_eq!(
            build_mistralrs_args(&uqff_explicit),
            vec![
                "serve",
                "--port",
                "8081",
                "-m",
                "org/custom-model",
                "--max-seqs",
                "4",
                "--from-uqff",
                "q8_0-0.uqff"
            ]
        );
    }
}
