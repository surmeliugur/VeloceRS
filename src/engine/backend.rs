use std::future::Future;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::pin::Pin;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use ureq::Agent;

use crate::bridge::{
    CanonicalContentBlock, CanonicalMessage, CanonicalRequest, CanonicalResponse, CanonicalRole,
    CanonicalToolCall, InferenceBackend, StopReason, StreamEvent, Usage,
};
use crate::planner::allocator::AllocationPlan;
use crate::profiler::system::{detect_cpu_and_memory, detect_gpus};

use super::nvme_pool::{
    NvmeVirtualRamPool, PoolTelemetry, SpilloverSummary, ensure_model_fits_without_nvme_budget,
};

/// Büyük modellerin ilk indirme/yükleme süresi için varsayılan başlangıç zaman aşımı (saniye).
pub const DEFAULT_STARTUP_TIMEOUT_SECS: u64 = 600;

/// Otomatik güvenli GPU katman sınırının devreye girdiği VRAM eşiği (6 GiB).
const LOW_VRAM_THRESHOLD_BYTES: u64 = 6 * 1024 * 1024 * 1024;
/// Düşük VRAM'li (`<= 6 GiB`) GPU'larda KV-Cache için >= 1.5 GiB boş bırakacak güvenli katman sınırı.
const LOW_VRAM_SAFE_GPU_LAYERS: usize = 3;
/// OOM kurtarma döngüsünde varsayılan maksimum yeniden başlatma denemesi.
pub const DEFAULT_MAX_OOM_RETRIES: usize = 3;
/// Düşük VRAM'de isteğe bağlı maksimum bağlam uzunluğu referansı.
#[allow(dead_code)]
pub const DEFAULT_MAX_MODEL_LEN: usize = 16_384;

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
    pub max_model_len: Option<usize>,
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
            max_model_len: None,
            gpu_layers: None,
            available_vram_bytes: None,
            startup_timeout_secs: DEFAULT_STARTUP_TIMEOUT_SECS,
            max_oom_retries: DEFAULT_MAX_OOM_RETRIES,
            plan: None,
        }
    }
}

fn detected_vram_bytes(config: &EngineConfig) -> u64 {
    match config.available_vram_bytes {
        Some(bytes) => bytes,
        None => {
            let (gpus, _) = detect_gpus();
            gpus.iter().map(|g| g.total_vram_bytes).sum()
        }
    }
}

fn is_low_vram_config(config: &EngineConfig) -> bool {
    let vram_bytes = detected_vram_bytes(config);
    vram_bytes > 0 && vram_bytes <= LOW_VRAM_THRESHOLD_BYTES
}

/// Yapılandırma ve sistem VRAM kapasitesine göre efektif GPU katman sınırını belirler.
///
/// - Kullanıcı `--gpu-layers <N>` verdiyse doğrudan `Some(N)` döner (`0` -> `--cpu`, `N>0` -> `-n 0:<N>`).
/// - `--gpu-layers` verilmediyse ve VRAM `<= 6 GiB` ise KV-Cache (ajan bağlamı) için
///   GPU'da en az `1.5 GiB` boşluk kalacak şekilde otomatik `Some(3)` (`-n 0:3`) uygular.
/// - VRAM `> 6 GiB` veya GPU yoksa `None` döner.
pub(crate) fn resolve_gpu_layers(config: &EngineConfig) -> Option<usize> {
    if let Some(explicit) = config.gpu_layers {
        return Some(explicit);
    }

    if is_low_vram_config(config) {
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

/// Verilen katman yerleşiminin hibrit GPU+CPU (`-n 0:<N>`, `N > 0`) olup olmadığını döndürür.
pub(crate) fn is_hybrid_gpu_cpu_layers(effective_layers: Option<usize>) -> bool {
    matches!(effective_layers, Some(n) if n > 0)
}

/// `mistralrs serve` alt süreci için gerekli ek ortam değişkenlerini döndürür.
///
/// Hibrit GPU+CPU (`-n 0:<N>`) modunda `mistralrs` CPU tarafında varsayılan `f16` KV-Cache
/// açtığında `--dtype f32` ile `slice-set` tip uyuşmazlığı verir; bunu önlemek için
/// `MISTRALRS_CPU_KV_F32=1` otomatik ayarlanır.
pub(crate) fn build_mistralrs_env(config: &EngineConfig) -> Vec<(&'static str, &'static str)> {
    if is_hybrid_gpu_cpu_layers(resolve_gpu_layers(config)) {
        vec![("MISTRALRS_CPU_KV_F32", "1")]
    } else {
        Vec::new()
    }
}

/// `mistralrs serve --help` şemasına tam uyumlu komut satırı argümanlarını oluşturur.
///
/// - `--host 127.0.0.1 --port <port> --no-ui` ile dahili sunucuyu güvenle loopback'e bağlar.
/// - `--max-seqs` ve `--max-model-len` ile eşzamanlı KV-Cache taşmasını sınırlar.
/// - `resolve_gpu_layers(config)`:
///   - `Some(0)` -> `--cpu` (tam CPU/RAM modu),
///   - `Some(n)` -> `-n 0:<n> --dtype f32` (`mistralrs` hibrit GPU+CPU'da BF16/F32 matmul
///     uyuşmazlığını önlemek için `f32` seçilir; `build_mistralrs_env` ile `MISTRALRS_CPU_KV_F32=1` eşlenir).
/// - Düşük VRAM (`<= 6 GiB`) + GPU modunda `--prefix-cache-n 2` (tam-GPU modunda ek olarak `--gpu-memory-utilization 0.80`) ekler.
/// - `--from-uqff` verilirse veya model kimliği `-UQFF` ile bitiyorsa `--from-uqff <dosya>`
///   eklenir ve `--isq` bayrağı atlanır.
pub(crate) fn build_mistralrs_args(config: &EngineConfig) -> Vec<String> {
    let mut args = vec![
        "serve".to_string(),
        "--host".to_string(),
        "127.0.0.1".to_string(),
        "--port".to_string(),
        config.internal_port.to_string(),
        "--no-ui".to_string(),
        "-m".to_string(),
        config.model_id.clone(),
        "--max-seqs".to_string(),
        config.max_seqs.to_string(),
    ];

    if let Some(max_len) = config.max_model_len {
        args.push("--max-model-len".to_string());
        args.push(max_len.to_string());
    }

    let effective_layers = resolve_gpu_layers(config);
    match effective_layers {
        Some(0) => {
            args.push("--cpu".to_string());
        }
        Some(layers) => {
            args.push("-n".to_string());
            args.push(format!("0:{layers}"));
            // Hibrit GPU+CPU modunda CPU Q4K/MoE ağırlıkları F32 ile yürütüldüğünden
            // varsayılan BF16 aktivasyonlarıyla oluşan `lhs: BF16, rhs: F32` hatasını önler.
            args.push("--dtype".to_string());
            args.push("f32".to_string());
        }
        None => {}
    }

    if is_low_vram_config(config) && effective_layers != Some(0) {
        args.push("--prefix-cache-n".to_string());
        args.push("2".to_string());
        // Hibrit GPU+CPU (-n 0:<N>) yerleşiminde mistralrs PagedAttention'ı kapattığı için
        // PagedAttention gerektiren --gpu-memory-utilization yalnızca tam-GPU modunda geçilir.
        if effective_layers.is_none() {
            args.push("--gpu-memory-utilization".to_string());
            args.push("0.80".to_string());
        }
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
        for (key, value) in build_mistralrs_env(&launch_cfg) {
            cmd.env(key, value);
        }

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
        // Uzun SSE akışlarının kesilmemesi için global zaman aşımı yerine bağlantı/okuma
        // bazlı zaman aşımları kullanılır.
        let mut builder = Agent::config_builder()
            .timeout_connect(Some(Duration::from_secs(30)))
            .timeout_recv_response(Some(Duration::from_secs(600)))
            .timeout_per_read(Some(Duration::from_secs(120)))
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
                "[VeloceRS VRAM Koruma] Düşük VRAM (<= 6 GiB) tespit edildi; KV-Cache için >= 1.5 GiB boş bırakılacak şekilde otomatik -n 0:{auto_n} ve --prefix-cache-n 2 uygulanıyor."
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
    ///
    /// Eşzamanlı yarış (race condition) koruması: başka bir istek kilit beklerken katman sayısını
    /// zaten düşürüp alt süreci yenilediyse ikinci kez düşürmeden `Ok(true)` döndürür.
    async fn restart_with_reduced_layers(&self, failed_at_layers: Option<usize>) -> Result<bool> {
        let _guard = self.restart_lock.lock().await;

        let current = self.current_gpu_layers();
        if current != failed_at_layers {
            return Ok(true);
        }

        let Some(next_layers) = next_reduced_gpu_layers(current) else {
            return Ok(false);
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
            return Ok(true);
        }

        // Harici yönetilen sunucuysa alt süreç yeniden başlatılamaz.
        if self.config.external_url.is_some() {
            return Ok(false);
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

        Ok(true)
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
        let payload = canonical_to_openai_json(req, &self.model_id, false);
        let body_str = serde_json::to_string(&payload)?;
        let url = format!("{}/v1/chat/completions", self.base_url);

        let max_attempts = self.config.max_oom_retries.saturating_add(1);
        for attempt in 0..max_attempts {
            let layers_snapshot = self.current_gpu_layers();
            let agent = self.http.clone();
            let req_url = url.clone();
            let req_body = body_str.clone();

            let (status_code, resp_text) =
                tokio::task::spawn_blocking(move || -> Result<(u16, String)> {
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
                if is_cuda_oom_error(&resp_text)
                    && attempt + 1 < max_attempts
                    && self.restart_with_reduced_layers(layers_snapshot).await?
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
                if is_cuda_oom_error(&err_str)
                    && attempt + 1 < max_attempts
                    && self.restart_with_reduced_layers(layers_snapshot).await?
                {
                    continue;
                }
                bail!("mistralrs hata döndürdü: {err_str}");
            }

            return openai_json_to_canonical(&resp_json, &self.model_id);
        }

        bail!("mistralrs OOM kurtarma denemeleri tükendi; GPU katmanları daha fazla düşürülemiyor.")
    }

    /// Üst `mistralrs` sunucusuna `"stream": true` ile bağlanıp gelen SSE parçalarını
    /// beklemeden token bazlı `StreamEvent` kanalına aktarır.
    pub async fn chat_stream(&self, req: &CanonicalRequest) -> Result<mpsc::Receiver<StreamEvent>> {
        let payload = canonical_to_openai_json(req, &self.model_id, true);
        let body_str = serde_json::to_string(&payload)?;
        let url = format!("{}/v1/chat/completions", self.base_url);
        let default_model = self.model_id.clone();

        let max_attempts = self.config.max_oom_retries.saturating_add(1);
        for attempt in 0..max_attempts {
            let layers_snapshot = self.current_gpu_layers();
            let agent = self.http.clone();
            let req_url = url.clone();
            let req_body = body_str.clone();

            let open_res =
                tokio::task::spawn_blocking(move || -> Result<ureq::http::Response<ureq::Body>> {
                    agent
                        .post(&req_url)
                        .header("Content-Type", "application/json")
                        .header("Accept", "text/event-stream")
                        .send(req_body.as_bytes())
                        .with_context(|| format!("mistralrs akış isteği başarısız: {req_url}"))
                })
                .await
                .context("Akış başlatma görevi beklenmedik biçimde kesildi")??;

            let status_code = open_res.status().as_u16();
            if !(200..300).contains(&status_code) {
                let resp_text = tokio::task::spawn_blocking(move || {
                    open_res.into_body().read_to_string().unwrap_or_default()
                })
                .await
                .unwrap_or_default();

                if is_cuda_oom_error(&resp_text)
                    && attempt + 1 < max_attempts
                    && self.restart_with_reduced_layers(layers_snapshot).await?
                {
                    continue;
                }
                bail!("mistralrs HTTP {status_code} hatası döndürdü: {resp_text}");
            }

            let is_sse = open_res
                .headers()
                .get("content-type")
                .and_then(|v| v.to_str().ok())
                .is_some_and(|ct| ct.to_ascii_lowercase().contains("text/event-stream"));

            let (tx, rx) = mpsc::channel::<StreamEvent>(64);
            let fallback_model = default_model.clone();

            tokio::task::spawn_blocking(move || {
                if !is_sse {
                    // Üst sunucu SSE yerine tekil JSON döndürdüyse zarifçe olay akışına çevir.
                    match open_res.into_body().read_to_string() {
                        Ok(body) => match serde_json::from_str::<Value>(&body)
                            .context("JSON ayrıştırma hatası")
                            .and_then(|v| openai_json_to_canonical(&v, &fallback_model))
                        {
                            Ok(resp) => {
                                let _ = tx.blocking_send(StreamEvent::Start {
                                    id: resp.id.clone(),
                                    model: resp.model.clone(),
                                });
                                let mut tool_idx = 0usize;
                                for block in resp.content {
                                    match block {
                                        CanonicalContentBlock::Text(t) => {
                                            let _ = tx.blocking_send(StreamEvent::TextDelta(t));
                                        }
                                        CanonicalContentBlock::ToolUse(tc) => {
                                            let _ = tx.blocking_send(StreamEvent::ToolCallStart {
                                                index: tool_idx,
                                                id: tc.id,
                                                name: tc.name,
                                            });
                                            let args = serde_json::to_string(&tc.arguments)
                                                .unwrap_or_else(|_| "{}".into());
                                            let _ =
                                                tx.blocking_send(StreamEvent::ToolCallArgsDelta {
                                                    index: tool_idx,
                                                    arguments_delta: args,
                                                });
                                            tool_idx += 1;
                                        }
                                        CanonicalContentBlock::ToolResult { .. } => {}
                                    }
                                }
                                let _ = tx.blocking_send(StreamEvent::Finish {
                                    stop_reason: resp.stop_reason,
                                    usage: resp.usage,
                                });
                            }
                            Err(err) => {
                                let _ = tx.blocking_send(StreamEvent::Error(err.to_string()));
                            }
                        },
                        Err(err) => {
                            let _ = tx.blocking_send(StreamEvent::Error(err.to_string()));
                        }
                    }
                    return;
                }

                let reader = BufReader::new(open_res.into_body().into_reader());
                let mut started = false;
                let mut finished = false;
                let mut last_stop_reason = StopReason::EndTurn;
                let mut last_usage = Usage::default();

                for line_res in reader.lines() {
                    let Ok(line) = line_res else {
                        break;
                    };
                    let trimmed = line.trim();
                    let Some(data) = trimmed.strip_prefix("data:") else {
                        continue;
                    };
                    let payload = data.trim();
                    if payload.is_empty() {
                        continue;
                    }
                    if payload == "[DONE]" {
                        break;
                    }

                    let Ok(chunk) = serde_json::from_str::<Value>(payload) else {
                        continue;
                    };

                    if let Some(err_obj) = chunk.get("error") {
                        let _ = tx.blocking_send(StreamEvent::Error(err_obj.to_string()));
                        return;
                    }

                    if !started {
                        started = true;
                        let id = chunk
                            .get("id")
                            .and_then(Value::as_str)
                            .unwrap_or("chatcmpl_velocers")
                            .to_string();
                        let model = chunk
                            .get("model")
                            .and_then(Value::as_str)
                            .unwrap_or(&fallback_model)
                            .to_string();
                        if tx.blocking_send(StreamEvent::Start { id, model }).is_err() {
                            return;
                        }
                    }

                    if let Some(usage_obj) = chunk.get("usage").and_then(Value::as_object) {
                        last_usage.input_tokens = usage_obj
                            .get("prompt_tokens")
                            .and_then(Value::as_u64)
                            .unwrap_or(last_usage.input_tokens as u64)
                            as u32;
                        last_usage.output_tokens = usage_obj
                            .get("completion_tokens")
                            .and_then(Value::as_u64)
                            .unwrap_or(last_usage.output_tokens as u64)
                            as u32;
                    }

                    if let Some(choice) = chunk
                        .get("choices")
                        .and_then(Value::as_array)
                        .and_then(|c| c.first())
                    {
                        if let Some(delta) = choice.get("delta") {
                            if let Some(text) = delta.get("content").and_then(Value::as_str)
                                && !text.is_empty()
                                && tx
                                    .blocking_send(StreamEvent::TextDelta(text.to_string()))
                                    .is_err()
                            {
                                return;
                            }

                            if let Some(calls) = delta.get("tool_calls").and_then(Value::as_array) {
                                for tc in calls {
                                    let idx = tc.get("index").and_then(Value::as_u64).unwrap_or(0)
                                        as usize;
                                    let func = tc.get("function");
                                    if let Some(name) =
                                        func.and_then(|f| f.get("name")).and_then(Value::as_str)
                                        && !name.is_empty()
                                    {
                                        let call_id = tc
                                            .get("id")
                                            .and_then(Value::as_str)
                                            .unwrap_or("call_0")
                                            .to_string();
                                        if tx
                                            .blocking_send(StreamEvent::ToolCallStart {
                                                index: idx,
                                                id: call_id,
                                                name: name.to_string(),
                                            })
                                            .is_err()
                                        {
                                            return;
                                        }
                                    }
                                    if let Some(args_delta) = func
                                        .and_then(|f| f.get("arguments"))
                                        .and_then(Value::as_str)
                                        && !args_delta.is_empty()
                                        && tx
                                            .blocking_send(StreamEvent::ToolCallArgsDelta {
                                                index: idx,
                                                arguments_delta: args_delta.to_string(),
                                            })
                                            .is_err()
                                    {
                                        return;
                                    }
                                }
                            }
                        }

                        if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
                            last_stop_reason = match reason {
                                "tool_calls" => StopReason::ToolUse,
                                "length" => StopReason::MaxTokens,
                                _ => StopReason::EndTurn,
                            };
                            finished = true;
                        }
                    }
                }

                if started || finished {
                    let _ = tx.blocking_send(StreamEvent::Finish {
                        stop_reason: last_stop_reason,
                        usage: last_usage,
                    });
                }
            });

            return Ok(rx);
        }

        bail!("mistralrs akış OOM kurtarma denemeleri tükendi.")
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
        let effective_quota_bytes = if let Some(plan) = &config.plan {
            let quota_gib = if plan.summary.nvme_budget_gib > 0.0 {
                plan.summary.nvme_budget_gib
            } else {
                (plan.preferences.nvme_quota_gb as f64) * 1_000_000_000.0
                    / (1024.0 * 1024.0 * 1024.0)
            };
            (quota_gib * 1024.0 * 1024.0 * 1024.0) as u64
        } else {
            config.nvme_quota_bytes
        };

        let (nvme_pool, spillover) = if let Some(path) = &config.weights_path {
            let physical_bytes = detect_physical_vram_plus_ram_bytes(config.plan.as_ref());
            if effective_quota_bytes == 0 {
                let total_model_bytes =
                    ensure_model_fits_without_nvme_budget(path, physical_bytes)?;
                (
                    None,
                    Some(SpilloverSummary {
                        total_model_bytes,
                        physical_vram_plus_ram_bytes: physical_bytes,
                        nvme_spillover_bytes: 0,
                        spillover_layer_count: 0,
                        total_layer_count: 0,
                        slab_bytes: 0,
                    }),
                )
            } else {
                let pool = if let Some(plan) = &config.plan {
                    NvmeVirtualRamPool::from_allocation_plan(
                        path,
                        plan,
                        config.chunk_size_override,
                    )?
                } else {
                    NvmeVirtualRamPool::open_with_chunk_size(
                        path,
                        effective_quota_bytes,
                        config.chunk_size_override,
                    )?
                };
                let spill = pool.compute_spillover(physical_bytes);
                (Some(Arc::new(Mutex::new(pool))), Some(spill))
            }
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
                let cache_pct = tel
                    .page_cache_hit_ratio
                    .map(|r| format!("{:.0}%", r * 100.0))
                    .unwrap_or_else(|| "N/A".to_string());
                eprintln!(
                    "[VeloceRS NVMe-Prewarm] hits={} misses={} evictions={} logical={} B physical_io={} B (page_cache={}) | usage={}/{}",
                    tel.cache_hits,
                    tel.cache_misses,
                    tel.evictions,
                    tel.logical_bytes_accessed,
                    tel.physical_nvme_read_bytes,
                    cache_pct,
                    resp.usage.input_tokens,
                    resp.usage.output_tokens,
                );
            }

            Ok(resp)
        })
    }

    fn stream_complete<'a>(
        &'a self,
        req: CanonicalRequest,
    ) -> Pin<Box<dyn Future<Output = Result<mpsc::Receiver<StreamEvent>>> + Send + 'a>> {
        Box::pin(async move {
            if let Some(pool_arc) = self.nvme_pool.clone() {
                let _ = tokio::task::spawn_blocking(move || -> Result<PoolTelemetry> {
                    let mut pool = pool_arc
                        .lock()
                        .map_err(|_| anyhow::anyhow!("NVMe havuzu kilidi zehirlendi"))?;
                    let _ = pool.prefetch_hot_prefix(4)?;
                    Ok(pool.telemetry())
                })
                .await
                .context("NVMe ön-getirme görevi kesildi")??;
            }

            self.managed.chat_stream(&req).await
        })
    }

    fn pool_telemetry(&self) -> Option<PoolTelemetry> {
        VeloceEngineBackend::pool_telemetry(self)
    }

    fn spillover_summary(&self) -> Option<SpilloverSummary> {
        self.spillover.clone()
    }
}

fn canonical_to_openai_json(req: &CanonicalRequest, default_model: &str, stream: bool) -> Value {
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
    root.insert("stream".into(), json!(stream));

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
            max_model_len: None,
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
        assert_eq!(tel.logical_bytes_accessed, 4096);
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
        // Yüksek VRAM (12 GiB) -> -n eklenmez, --host/--no-ui/--max-seqs/--isq q4k
        let mut regular = EngineConfig::with_defaults("Qwen/Qwen3-30B-A3B");
        regular.available_vram_bytes = Some(12 * 1024 * 1024 * 1024);
        assert_eq!(
            build_mistralrs_args(&regular),
            vec![
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                "8081",
                "--no-ui",
                "-m",
                "Qwen/Qwen3-30B-A3B",
                "--max-seqs",
                "2",
                "--isq",
                "q4k"
            ]
        );

        // -UQFF sonekli model + 4 GiB VRAM -> -n 0:3 + --dtype f32 + düşük VRAM korumaları + --from-uqff q4k-0.uqff
        let mut uqff_auto = EngineConfig::with_defaults("mistralrs-community/gemma-4-12B-it-UQFF");
        uqff_auto.available_vram_bytes = Some(4 * 1024 * 1024 * 1024);
        assert_eq!(
            build_mistralrs_args(&uqff_auto),
            vec![
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                "8081",
                "--no-ui",
                "-m",
                "mistralrs-community/gemma-4-12B-it-UQFF",
                "--max-seqs",
                "2",
                "-n",
                "0:3",
                "--dtype",
                "f32",
                "--prefix-cache-n",
                "2",
                "--from-uqff",
                "q4k-0.uqff"
            ]
        );
        assert_eq!(
            build_mistralrs_env(&uqff_auto),
            vec![("MISTRALRS_CPU_KV_F32", "1")]
        );

        // Açık --from-uqff, özel --max-seqs, --max-model-len ve --gpu-layers verildiğinde (yüksek VRAM)
        let mut uqff_explicit = EngineConfig::with_defaults("org/custom-model");
        uqff_explicit.from_uqff = Some("q8_0-0.uqff".into());
        uqff_explicit.max_seqs = 4;
        uqff_explicit.max_model_len = Some(8192);
        uqff_explicit.gpu_layers = Some(5);
        uqff_explicit.available_vram_bytes = Some(12 * 1024 * 1024 * 1024);
        assert_eq!(
            build_mistralrs_args(&uqff_explicit),
            vec![
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                "8081",
                "--no-ui",
                "-m",
                "org/custom-model",
                "--max-seqs",
                "4",
                "--max-model-len",
                "8192",
                "-n",
                "0:5",
                "--dtype",
                "f32",
                "--from-uqff",
                "q8_0-0.uqff"
            ]
        );
        assert_eq!(
            build_mistralrs_env(&uqff_explicit),
            vec![("MISTRALRS_CPU_KV_F32", "1")]
        );

        // CPU fallback (--gpu-layers 0) -> --cpu eklenir, --dtype f32 ve MISTRALRS_CPU_KV_F32 eklenmez
        let mut cpu_only = EngineConfig::with_defaults("mistralrs-community/gemma-4-12B-it-UQFF");
        cpu_only.available_vram_bytes = Some(4 * 1024 * 1024 * 1024);
        cpu_only.gpu_layers = Some(0);
        assert_eq!(
            build_mistralrs_args(&cpu_only),
            vec![
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                "8081",
                "--no-ui",
                "-m",
                "mistralrs-community/gemma-4-12B-it-UQFF",
                "--max-seqs",
                "2",
                "--cpu",
                "--from-uqff",
                "q4k-0.uqff"
            ]
        );
        assert!(build_mistralrs_env(&cpu_only).is_empty());
        assert!(build_mistralrs_env(&regular).is_empty());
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
        use axum::http::StatusCode;
        use axum::routing::post;
        use axum::{Json, Router};
        use std::sync::atomic::{AtomicUsize, Ordering};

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

    #[tokio::test]
    async fn concurrent_oom_restarts_only_once() {
        use axum::http::StatusCode;
        use axum::routing::post;
        use axum::{Json, Router};
        use tokio::sync::Barrier;

        let respawn_log = Arc::new(Mutex::new(Vec::<usize>::new()));
        let log_for_srv = respawn_log.clone();
        // Her iki paralel isteğin ilk OOM yanıtını eşzamanlı almasını garantile.
        let oom_barrier = Arc::new(Barrier::new(2));
        let barrier_for_srv = oom_barrier.clone();

        let app = Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let log = log_for_srv.clone();
                let barrier = barrier_for_srv.clone();
                async move {
                    let recovered = !log.lock().unwrap().is_empty();
                    if !recovered {
                        barrier.wait().await;
                        (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            Json(json!({ "error": "CUDA_ERROR_OUT_OF_MEMORY" })),
                        )
                    } else {
                        (
                            StatusCode::OK,
                            Json(json!({
                                "id": "chatcmpl_ok",
                                "object": "chat.completion",
                                "model": "gemma-4-12B-it-UQFF",
                                "choices": [{
                                    "index": 0,
                                    "message": { "role": "assistant", "content": "ok" },
                                    "finish_reason": "stop"
                                }],
                                "usage": { "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2 }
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
        cfg.gpu_layers = Some(4);

        let mut backend = MistralRsManagedBackend::spawn_from_config(&cfg).unwrap();
        backend.test_oom_respawn_log = Some(respawn_log.clone());
        let backend = Arc::new(backend);

        let req = CanonicalRequest {
            model: cfg.model_id.clone(),
            messages: vec![CanonicalMessage {
                role: CanonicalRole::User,
                content: vec![CanonicalContentBlock::Text("paralel istek".into())],
            }],
            tools: Vec::new(),
            max_tokens: Some(32),
            temperature: Some(0.1),
            stream: false,
        };

        let (r1, r2) = tokio::join!(backend.chat(&req), backend.chat(&req));
        r1.expect("1. istek kurtarılmalı");
        r2.expect("2. istek kurtarılmalı");

        // İki paralel OOM isteği yalnızca TEK yeniden başlatma (4 -> 2) tetiklemeli.
        assert_eq!(*respawn_log.lock().unwrap(), vec![2]);
        assert_eq!(backend.current_gpu_layers(), Some(2));
    }

    #[tokio::test]
    async fn engine_backend_streams_tokens_live_from_upstream() {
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
            max_model_len: None,
            gpu_layers: None,
            available_vram_bytes: Some(12 * 1024 * 1024 * 1024),
            startup_timeout_secs: 30,
            max_oom_retries: 3,
            plan: None,
        };

        let engine = VeloceEngineBackend::new(config).expect("Motor başlatılmalı");
        let req = CanonicalRequest {
            model: "qwen3-30b-a3b".into(),
            messages: vec![CanonicalMessage {
                role: CanonicalRole::User,
                content: vec![CanonicalContentBlock::Text(
                    "Canlı token akışı testi".into(),
                )],
            }],
            tools: Vec::new(),
            max_tokens: Some(64),
            temperature: Some(0.1),
            stream: true,
        };

        let mut rx = engine
            .stream_complete(req)
            .await
            .expect("Canlı SSE akışı başlamalı");

        let mut collected = String::new();
        let mut saw_finish = false;
        while let Some(ev) = rx.recv().await {
            match ev {
                StreamEvent::TextDelta(t) => collected.push_str(&t),
                StreamEvent::Finish { stop_reason, .. } => {
                    assert_eq!(stop_reason, StopReason::EndTurn);
                    saw_finish = true;
                }
                StreamEvent::Error(e) => panic!("Beklenmeyen akış hatası: {e}"),
                _ => {}
            }
        }

        assert!(saw_finish);
        assert!(collected.contains("Canlı token akışı testi"));
        let tel = engine.pool_telemetry().expect("NVMe telemetrisi olmalı");
        assert_eq!(tel.logical_bytes_accessed, 4096);
    }

    #[test]
    fn mistralrs_zero_and_positive_nvme_quota_semantics_for_local_weights() {
        let weights = write_tiny_safetensors();

        // 1. nvme_quota_bytes = 0 ve fiziksel bütçe yetersiz -> açık hata
        let mut tiny_plan = crate::planner::allocator::AllocationPlan {
            model: crate::planner::default_catalog()
                .into_iter()
                .next()
                .unwrap(),
            preferences: crate::planner::UserPreferences {
                modality: crate::planner::Modality::TextAndCode,
                nvme_quota_gb: 0,
                agent: crate::planner::AgentTarget::None,
            },
            context_tokens: 4096,
            runtime_overhead: crate::planner::allocator::RuntimeMemoryModel {
                engine_runtime_overhead_gib: 0.0,
                activations_and_scratch_gib: 0.0,
                kv_cache_base_gib: 0.0,
                kv_cache_fragmentation_gib: 0.0,
                concurrent_seqs: 1,
            },
            fit_status: crate::planner::allocator::FitStatus::Tight,
            summary: crate::planner::allocator::TierSummary {
                vram_used_gib: 0.0,
                vram_budget_gib: 0.0,
                ram_used_gib: 0.0,
                ram_budget_gib: 0.0,
                nvme_used_gib: 0.0,
                nvme_budget_gib: 0.0,
                cloud_on_demand_gib: 0.0,
            },
            layers: Vec::new(),
            warnings: Vec::new(),
            score: 0.0,
        };
        let cfg_small = EngineConfig {
            model_id: "qwen3-30b-a3b".into(),
            weights_path: Some(weights.0.clone()),
            nvme_quota_bytes: 0,
            chunk_size_override: None,
            internal_port: 8081,
            mistralrs_bin: "mistralrs".into(),
            external_url: Some("http://127.0.0.1:1".into()),
            quantization: "q4k".into(),
            from_uqff: None,
            max_seqs: 1,
            max_model_len: None,
            gpu_layers: None,
            available_vram_bytes: None,
            startup_timeout_secs: 10,
            max_oom_retries: 1,
            plan: Some(tiny_plan.clone()),
        };
        let err = VeloceEngineBackend::new(cfg_small)
            .err()
            .expect("Yetersiz bütçede --nvme-gb 0 reddedilmeli");
        assert!(
            err.to_string().contains("NVMe bütçesi olmadan"),
            "Beklenmeyen hata mesajı: {err}"
        );

        // 2. nvme_quota_bytes = 0 ve fiziksel bütçe yeterli -> NVMe havuzu açılmadan başlamalı
        tiny_plan.summary.ram_budget_gib = 1.0;
        let cfg_zero_fit = EngineConfig {
            model_id: "qwen3-30b-a3b".into(),
            weights_path: Some(weights.0.clone()),
            nvme_quota_bytes: 0,
            chunk_size_override: None,
            internal_port: 8081,
            mistralrs_bin: "mistralrs".into(),
            external_url: Some("http://127.0.0.1:1".into()),
            quantization: "q4k".into(),
            from_uqff: None,
            max_seqs: 1,
            max_model_len: None,
            gpu_layers: None,
            available_vram_bytes: None,
            startup_timeout_secs: 10,
            max_oom_retries: 1,
            plan: Some(tiny_plan),
        };
        let engine_zero =
            VeloceEngineBackend::new(cfg_zero_fit).expect("Sığan model --nvme-gb 0 ile başlamalı");
        assert!(engine_zero.pool_telemetry().is_none());
        let spill = engine_zero.spillover_summary().expect("özet olmalı");
        assert_eq!(spill.nvme_spillover_bytes, 0);

        // 3. Pozitif kota -> NVMe havuzu açılmalı
        let cfg_pos = EngineConfig {
            model_id: "qwen3-30b-a3b".into(),
            weights_path: Some(weights.0.clone()),
            nvme_quota_bytes: 64 * 1024,
            chunk_size_override: None,
            internal_port: 8081,
            mistralrs_bin: "mistralrs".into(),
            external_url: Some("http://127.0.0.1:1".into()),
            quantization: "q4k".into(),
            from_uqff: None,
            max_seqs: 1,
            max_model_len: None,
            gpu_layers: None,
            available_vram_bytes: None,
            startup_timeout_secs: 10,
            max_oom_retries: 1,
            plan: None,
        };
        let engine_pos =
            VeloceEngineBackend::new(cfg_pos).expect("Pozitif kota ile NVMe havuzu açılmalı");
        let tel = engine_pos
            .pool_telemetry()
            .expect("NVMe telemetrisi olmalı");
        assert_eq!(tel.working_set_budget_bytes, 64 * 1024);
    }
}
