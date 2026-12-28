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
use crate::profiler::system::{detect_cpu_and_memory, detect_gpus};

use super::nvme_pool::{NvmeVirtualRamPool, PoolTelemetry, SpilloverSummary};

/// Büyük modellerin ilk indirme/yükleme süresi için varsayılan başlangıç zaman aşımı (saniye).
pub const DEFAULT_STARTUP_TIMEOUT_SECS: u64 = 600;

/// Otomatik güvenli GPU katman sınırının devreye girdiği VRAM eşiği (6 GiB).
const LOW_VRAM_THRESHOLD_BYTES: u64 = 6 * 1024 * 1024 * 1024;
/// Düşük VRAM'li (`<= 6 GiB`) GPU'larda KV-Cache için >= 1.5 GiB boş bırakacak güvenli katman sınırı.
const LOW_VRAM_SAFE_GPU_LAYERS: usize = 3;
/// OOM kurtarma döngüsünde varsayılan maksimum yeniden başlatma denemesi.
pub const DEFAULT_MAX_OOM_RETRIES: usize = 3;

/// Yerel çıkarım motoru yapılandırması.
#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub model_id: String,
    pub weights_path: Option<PathBuf>,
    pub nvme_quota_bytes: u64,
    pub chunk_size_override: Option<usize>,
    pub internal_port: u16,
    pub mistralrs_bin: String,
    pub external_url: Option<String>,
    pub quantization: String,
    pub from_uqff: Option<String>,
    pub max_seqs: usize,
    pub gpu_layers: Option<usize>,
    pub available_vram_bytes: Option<u64>,
    pub startup_timeout_secs: u64,
    pub max_oom_retries: usize,
    pub plan: Option<AllocationPlan>,
}

impl EngineConfig {
    #[cfg(test)]
    pub fn with_defaults(model_id: impl Into<String>) -> Self {
        Self {
            model_id: model_id.into(),
            weights_path: None,
            nvme_quota_bytes: 20 * 1024 * 1024 * 1024,
            chunk_size_override: None,
            internal_port: 8081,
            mistralrs_bin: "mistralrs".to_string(),
            external_url: None,
            quantization: "q4k".to_string(),
            from_uqff: None,
            max_seqs: 2,
            gpu_layers: None,
            available_vram_bytes: None,
            startup_timeout_secs: DEFAULT_STARTUP_TIMEOUT_SECS,
            max_oom_retries: DEFAULT_MAX_OOM_RETRIES,
            plan: None,
        }
    }
}

/// Yapılandırma ve sistem VRAM kapasitesine göre efektif `-n <N>` GPU katman sınırını belirler.
///
/// - Kullanıcı `--gpu-layers <N>` verdiyse doğrudan `Some(N)` döner.
/// - `--gpu-layers` verilmediyse ve VRAM `<= 6 GiB` ise KV-Cache (ajan bağlamı) için
///   GPU'da en az `1.5 GiB` boşluk kalacak şekilde otomatik `Some(3)` (`-n 3`) uygular.
/// - VRAM `> 6 GiB` veya GPU yoksa `None` döner.
pub(crate) fn resolve_gpu_layers(config: &EngineConfig) -> Option<usize> {
    if let Some(explicit) = config.gpu_layers {
        return Some(explicit);
    }

    let vram_bytes = match config.available_vram_bytes {
        Some(bytes) => bytes,
        None => {
            let (gpus, _) = detect_gpus();
            gpus.iter().map(|g| g.total_vram_bytes).sum()
        }
    };

    if vram_bytes > 0 && vram_bytes <= LOW_VRAM_THRESHOLD_BYTES {
        Some(LOW_VRAM_SAFE_GPU_LAYERS)
    } else {
        None
    }
}

/// Yanıt gövdesinde veya hata metninde CUDA bellek taşması (OOM) olup olmadığını kontrol eder.
pub(crate) fn is_cuda_oom_error(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    lower.contains("cuda_error_out_of_memory")
        || lower.contains("cuda error: out of memory")
        || lower.contains("cublas_status_alloc_failed")
        || lower.contains("out of memory")
}

/// OOM kurtarma adımında GPU katman sayısını yarıya düşürür (`None -> Some(3) -> Some(1) -> Some(0) -> None`).
pub(crate) fn next_reduced_gpu_layers(current: Option<usize>) -> Option<usize> {
    match current {
        Some(0) => None,
        Some(n) => Some(n / 2),
        None => Some(LOW_VRAM_SAFE_GPU_LAYERS),
    }
}

/// `mistralrs serve` komut satırı argümanlarını oluşturur.
///
/// `--from-uqff` verilirse veya model kimliği `-UQFF` ile bitiyorsa
/// `--from-uqff <dosya>` eklenir ve `--isq` bayrağı atlanır.
/// Düşük VRAM'de eşzamanlı KV-Cache çoğalmasını önlemek için her zaman `--max-seqs`
/// ve `resolve_gpu_layers(config)` sonucuna göre `-n <N>` geçirilir.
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

    if let Some(layers) = resolve_gpu_layers(config) {
        args.push("-n".to_string());
        args.push(layers.to_string());
    }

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
    config: EngineConfig,
    base_url: String,
    model_id: String,
    current_gpu_layers: Mutex<Option<usize>>,
    child: Mutex<Option<Child>>,
    restart_lock: tokio::sync::Mutex<()>,
    http: Agent,
    #[cfg(test)]
    test_oom_respawn_log: Option<Arc<Mutex<Vec<usize>>>>,
}

impl MistralRsManagedBackend {
    fn spawn_child_process(config: &EngineConfig, gpu_layers: Option<usize>) -> Result<Child> {
        let mut launch_cfg = config.clone();
        launch_cfg.gpu_layers = gpu_layers;

        let mut cmd = Command::new(&launch_cfg.mistralrs_bin);
        cmd.args(build_mistralrs_args(&launch_cfg))
            .stdin(Stdio::null())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit());

        cmd.spawn().map_err(|err| {
            if err.kind() == std::io::ErrorKind::NotFound {
                anyhow::anyhow!(
                    "'{}' ikili dosyası bulunamadı. Gerçek çıkarım için mistralrs kurun, --mistralrs-url ile çalışan bir uç nokta verin veya test amaçlı --mock bayrağını kullanın.",
                    launch_cfg.mistralrs_bin
                )
            } else {
                anyhow::anyhow!("'{}' başlatılamadı: {err}", launch_cfg.mistralrs_bin)
            }
        })
    }

    /// Yapılandırmaya göre `mistralrs serve` alt sürecini başlatır ya da
    /// `external_url` verilmişse doğrudan o adrese bağlanır.
    pub fn spawn_from_config(config: &EngineConfig) -> Result<Self> {
        let is_local = config
            .external_url
            .as_deref()
            .is_none_or(|u| u.contains("://127.0.0.1") || u.contains("://localhost"));
        // 500 yanıt gövdesindeki CUDA_ERROR_OUT_OF_MEMORY metnini okuyabilmek için
        // HTTP hata kodlarını ureq istisnasına çevirmeden gövdeyle birlikte alırız.
        let mut builder = Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(300)))
            .http_status_as_error(false);
        if is_local {
            builder = builder.proxy(None);
        }
        let http: Agent = builder.build().into();

        let effective_gpu_layers = resolve_gpu_layers(config);

        if let Some(url) = &config.external_url {
            return Ok(Self {
                config: config.clone(),
                base_url: url.trim_end_matches('/').to_string(),
                model_id: config.model_id.clone(),
                current_gpu_layers: Mutex::new(effective_gpu_layers),
                child: Mutex::new(None),
                restart_lock: tokio::sync::Mutex::new(()),
                http,
                #[cfg(test)]
                test_oom_respawn_log: None,
            });
        }

        if config.gpu_layers.is_none()
            && let Some(auto_n) = effective_gpu_layers
        {
            eprintln!(
                "[VeloceRS VRAM Koruma] Düşük VRAM (<= 6 GiB) tespit edildi; KV-Cache için >= 1.5 GiB boş bırakılacak şekilde otomatik -n {auto_n} uygulanıyor."
            );
        }

        let child = Self::spawn_child_process(config, effective_gpu_layers)?;

        Ok(Self {
            config: config.clone(),
            base_url: format!("http://127.0.0.1:{}", config.internal_port),
            model_id: config.model_id.clone(),
            current_gpu_layers: Mutex::new(effective_gpu_layers),
            child: Mutex::new(Some(child)),
            restart_lock: tokio::sync::Mutex::new(()),
            http,
            #[cfg(test)]
            test_oom_respawn_log: None,
        })
    }

    pub fn current_gpu_layers(&self) -> Option<usize> {
        self.current_gpu_layers.lock().ok().and_then(|g| *g)
    }

    /// OOM kurtarma: mevcut alt süreci durdurup GPU katman sayısını düşürerek yeniden başlatır.
    async fn restart_with_reduced_layers(&self) -> Result<Option<usize>> {
        let _guard = self.restart_lock.lock().await;

        let current = self.current_gpu_layers();
        let Some(next_layers) = next_reduced_gpu_layers(current) else {
            return Ok(None);
        };

        eprintln!(
            "[VeloceRS Self-Healing] CUDA OOM algılandı, GPU katmanları azaltılarak RAM/NVMe'ye kaydırıldı ({current:?} -> {next_layers})"
        );

        #[cfg(test)]
        if let Some(log) = &self.test_oom_respawn_log {
            if let Ok(mut guard) = self.current_gpu_layers.lock() {
                *guard = Some(next_layers);
            }
            if let Ok(mut vec) = log.lock() {
                vec.push(next_layers);
            }
            return Ok(Some(next_layers));
        }

        // Harici yönetilen sunucuysa alt süreç yeniden başlatılamaz.
        if self.config.external_url.is_some() {
            return Ok(None);
        }

        if let Ok(mut child_guard) = self.child.lock() {
            if let Some(mut old_child) = child_guard.take() {
                let _ = old_child.kill();
                let _ = old_child.wait();
            }
            let new_child = Self::spawn_child_process(&self.config, Some(next_layers))?;
            *child_guard = Some(new_child);
        }

        if let Ok(mut layers_guard) = self.current_gpu_layers.lock() {
            *layers_guard = Some(next_layers);
        }

        let timeout = Duration::from_secs(self.config.startup_timeout_secs.max(1));
        self.wait_until_ready(timeout).await?;

        Ok(Some(next_layers))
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
    ///
    /// `CUDA_ERROR_OUT_OF_MEMORY` veya `"out of memory"` alındığında arka plandaki `mistralrs`
    /// sürecini daha düşük `-n <gpu_layers>` değeriyle otomatik olarak yeniden başlatıp
    /// isteği tekrar dener.
    pub async fn chat(&self, req: &CanonicalRequest) -> Result<CanonicalResponse> {
        let payload = canonical_to_openai_json(req, &self.model_id);
        let body_str = serde_json::to_string(&payload)?;
        let url = format!("{}/v1/chat/completions", self.base_url);

        let max_attempts = self.config.max_oom_retries.saturating_add(1);
        for attempt in 0..max_attempts {
            let agent = self.http.clone();
            let req_url = url.clone();
            let req_body = body_str.clone();

            let (status_code, resp_text) = tokio::task::spawn_blocking(move || -> Result<(u16, String)> {
                let mut resp = agent
                    .post(&req_url)
                    .header("Content-Type", "application/json")
                    .send(req_body.as_bytes())
                    .with_context(|| format!("mistralrs isteği başarısız: {req_url}"))?;
                let code = resp.status().as_u16();
                let body = resp
                    .body_mut()
                    .read_to_string()
                    .context("mistralrs yanıt gövdesi okunamadı")?;
                Ok((code, body))
            })
            .await
            .context("İstek görevi beklenmedik biçimde kesildi")??;

            let is_success = (200..300).contains(&status_code);
            if !is_success {
                if is_cuda_oom_error(&resp_text) && attempt + 1 < max_attempts
                    && self.restart_with_reduced_layers().await?.is_some()
                {
                    continue;
                }
                bail!("mistralrs HTTP {status_code} hatası döndürdü: {resp_text}");
            }

            let resp_json: Value =
                serde_json::from_str(&resp_text).context("mistralrs yanıtı geçerli JSON değil")?;

            // Bazı sunucular HTTP 200 içinde error JSON'ı döndürebilir; OOM varsa yine kurtar.
            if let Some(err_obj) = resp_json.get("error") {
                let err_str = err_obj.to_string();
                if is_cuda_oom_error(&err_str) && attempt + 1 < max_attempts
                    && self.restart_with_reduced_layers().await?.is_some()
                {
                    continue;
                }
                bail!("mistralrs hata döndürdü: {err_str}");
            }

            return openai_json_to_canonical(&resp_json, &self.model_id);
        }

        bail!("mistralrs OOM kurtarma denemeleri tükendi; GPU katmanları daha fazla düşürülemiyor.")
    }

    /// `chat()` metodunun uyumluluk takma adı.
    pub async fn forward_completion(&self, req: &CanonicalRequest) -> Result<CanonicalResponse> {
        self.chat(req).await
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
    spillover: Option<SpilloverSummary>,
    startup_timeout_secs: u64,
}

impl VeloceEngineBackend {
    pub fn new(config: EngineConfig) -> Result<Self> {
        let (nvme_pool, spillover) = if let Some(path) = &config.weights_path {
            let pool = if let Some(plan) = &config.plan {
                NvmeVirtualRamPool::from_allocation_plan(path, plan, config.chunk_size_override)?
            } else {
                NvmeVirtualRamPool::open_with_chunk_size(
                    path,
                    config.nvme_quota_bytes,
                    config.chunk_size_override,
                )?
            };
            let physical_bytes = detect_physical_vram_plus_ram_bytes(config.plan.as_ref());
            let spill = pool.compute_spillover(physical_bytes);
            (Some(Arc::new(Mutex::new(pool))), Some(spill))
        } else {
            (None, None)
        };

        let managed = Arc::new(MistralRsManagedBackend::spawn_from_config(&config)?);

        Ok(Self {
            model_id: config.model_id,
            managed,
            nvme_pool,
            spillover,
            startup_timeout_secs: config.startup_timeout_secs,
        })
    }

    pub async fn wait_until_ready(&self, timeout: Duration) -> Result<()> {
        self.managed.wait_until_ready(timeout).await
    }

    pub fn startup_timeout(&self) -> Duration {
        Duration::from_secs(self.startup_timeout_secs.max(1))
    }

    pub fn spillover_summary(&self) -> Option<&SpilloverSummary> {
        self.spillover.as_ref()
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

    pub fn effective_gpu_layers(&self) -> Option<usize> {
        self.managed.current_gpu_layers()
    }
}

fn detect_physical_vram_plus_ram_bytes(plan: Option<&AllocationPlan>) -> u64 {
    if let Some(p) = plan {
        let gib = p.summary.vram_budget_gib + p.summary.ram_budget_gib;
        return (gib * 1024.0 * 1024.0 * 1024.0) as u64;
    }

    let ram_bytes = detect_cpu_and_memory()
        .map(|(_, mem)| mem.available_bytes)
        .unwrap_or(0);
    let (gpus, _) = detect_gpus();
    let vram_bytes: u64 = gpus.iter().map(|g| g.free_vram_bytes).sum();
    ram_bytes.saturating_add(vram_bytes)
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
            chunk_size_override: None,
            internal_port: upstream_addr.port(),
            mistralrs_bin: "mistralrs".into(),
            external_url: Some(format!("http://{upstream_addr}")),
            quantization: "q4k".into(),
            from_uqff: None,
            max_seqs: 2,
            gpu_layers: None,
            available_vram_bytes: None,
            startup_timeout_secs: 30,
            max_oom_retries: 3,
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
        // Yüksek VRAM (12 GiB) -> -n eklenmez, --max-seqs 2 ve --isq q4k
        let mut regular = EngineConfig::with_defaults("Qwen/Qwen3-30B-A3B");
        regular.available_vram_bytes = Some(12 * 1024 * 1024 * 1024);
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

        // -UQFF sonekli model + 4 GiB VRAM -> otomatik -n 3 ve --from-uqff q4k-0.uqff, --isq yok
        let mut uqff_auto = EngineConfig::with_defaults("mistralrs-community/gemma-4-12B-it-UQFF");
        uqff_auto.available_vram_bytes = Some(4 * 1024 * 1024 * 1024);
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
                "-n",
                "3",
                "--from-uqff",
                "q4k-0.uqff"
            ]
        );

        // Açık --from-uqff, özel --max-seqs ve --gpu-layers verildiğinde
        let mut uqff_explicit = EngineConfig::with_defaults("org/custom-model");
        uqff_explicit.from_uqff = Some("q8_0-0.uqff".into());
        uqff_explicit.max_seqs = 4;
        uqff_explicit.gpu_layers = Some(5);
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
                "-n",
                "5",
                "--from-uqff",
                "q8_0-0.uqff"
            ]
        );
    }

    #[test]
    fn resolve_gpu_layers_protects_low_vram_and_respects_override() {
        // 4 GiB VRAM -> otomatik -n 3
        let mut low_vram = EngineConfig::with_defaults("mistralrs-community/gemma-4-12B-it-UQFF");
        low_vram.available_vram_bytes = Some(4 * 1024 * 1024 * 1024);
        assert_eq!(resolve_gpu_layers(&low_vram), Some(3));

        // 6 GiB sınırında -> otomatik -n 3
        low_vram.available_vram_bytes = Some(6 * 1024 * 1024 * 1024);
        assert_eq!(resolve_gpu_layers(&low_vram), Some(3));

        // Kullanıcı açık --gpu-layers verdiğinde her zaman o değer geçerlidir
        low_vram.gpu_layers = Some(2);
        assert_eq!(resolve_gpu_layers(&low_vram), Some(2));

        // > 6 GiB VRAM (12 GiB) -> sınırlama yok (None)
        let mut high_vram = EngineConfig::with_defaults("Qwen/Qwen3-30B-A3B");
        high_vram.available_vram_bytes = Some(12 * 1024 * 1024 * 1024);
        assert_eq!(resolve_gpu_layers(&high_vram), None);

        // GPU yok (0 B) -> None
        high_vram.available_vram_bytes = Some(0);
        assert_eq!(resolve_gpu_layers(&high_vram), None);
    }

    #[test]
    fn oom_layer_reduction_halves_down_to_zero() {
        assert_eq!(next_reduced_gpu_layers(None), Some(3));
        assert_eq!(next_reduced_gpu_layers(Some(3)), Some(1));
        assert_eq!(next_reduced_gpu_layers(Some(1)), Some(0));
        assert_eq!(next_reduced_gpu_layers(Some(0)), None);
        assert!(is_cuda_oom_error("DriverError(CUDA_ERROR_OUT_OF_MEMORY)"));
        assert!(is_cuda_oom_error("out of memory while allocating KV cache"));
        assert!(!is_cuda_oom_error("connection refused"));
    }

    #[tokio::test]
    async fn self_healing_oom_retry() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use axum::http::StatusCode;
        use axum::routing::post;
        use axum::{Json, Router};

        let attempts = Arc::new(AtomicUsize::new(0));
        let attempts_clone = attempts.clone();

        let app = Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let n = attempts_clone.fetch_add(1, Ordering::SeqCst);
                async move {
                    if n < 2 {
                        (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            Json(json!({
                                "error": "CUDA_ERROR_OUT_OF_MEMORY: failed to allocate KV cache"
                            })),
                        )
                    } else {
                        (
                            StatusCode::OK,
                            Json(json!({
                                "id": "chatcmpl_recovered",
                                "object": "chat.completion",
                                "model": "gemma-4-12B-it-UQFF",
                                "choices": [{
                                    "index": 0,
                                    "message": {
                                        "role": "assistant",
                                        "content": "OOM kurtarma başarılı!"
                                    },
                                    "finish_reason": "stop"
                                }],
                                "usage": {
                                    "prompt_tokens": 100,
                                    "completion_tokens": 10,
                                    "total_tokens": 110
                                }
                            })),
                        )
                    }
                }
            }),
        );

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let mut cfg = EngineConfig::with_defaults("mistralrs-community/gemma-4-12B-it-UQFF");
        cfg.external_url = Some(format!("http://{addr}"));
        // Başlangıçta sınırsız (None) -> 1. OOM: Some(3) -> 2. OOM: Some(1) -> 3. deneme: OK
        cfg.available_vram_bytes = Some(12 * 1024 * 1024 * 1024);

        let respawn_log = Arc::new(Mutex::new(Vec::new()));
        let mut backend = MistralRsManagedBackend::spawn_from_config(&cfg).unwrap();
        backend.test_oom_respawn_log = Some(respawn_log.clone());

        let req = CanonicalRequest {
            model: cfg.model_id.clone(),
            messages: vec![CanonicalMessage {
                role: CanonicalRole::User,
                content: vec![CanonicalContentBlock::Text("34KB ajan promptu".into())],
            }],
            tools: Vec::new(),
            max_tokens: Some(64),
            temperature: Some(0.1),
            stream: false,
        };

        let resp = backend
            .chat(&req)
            .await
            .expect("OOM sonrası yeniden deneme başarılı olmalı");
        assert_eq!(attempts.load(Ordering::SeqCst), 3);
        assert_eq!(backend.current_gpu_layers(), Some(1));
        assert_eq!(*respawn_log.lock().unwrap(), vec![3, 1]);
        match &resp.content[0] {
            CanonicalContentBlock::Text(t) => assert_eq!(t, "OOM kurtarma başarılı!"),
            other => panic!("Beklenen metin yanıtı, gelen: {other:?}"),
        }
    }
}
