use std::future::Future;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use ureq::Agent;

use crate::bridge::{
    CanonicalContentBlock, CanonicalRequest, CanonicalResponse, CanonicalRole, CanonicalToolCall,
    InferenceBackend, StopReason, StreamEvent, Usage,
};
use crate::planner::allocator::AllocationPlan;
use crate::profiler::CpuInfo;
use crate::profiler::system::{detect_cpu_and_memory, detect_gpus};

use super::nvme_pool::{
    NvmeVirtualRamPool, PoolTelemetry, SpilloverSummary, compute_usable_physical_budget,
    detect_physical_vram_plus_ram_bytes, detect_safe_physical_budget,
    ensure_model_fits_without_nvme_budget,
};

/// `llama-server` için varsayılan JCode / ajan tek-slot bağlam uzunluğu (32K).
pub const DEFAULT_LLAMACPP_CTX_SIZE: usize = 32_768;
/// `llama-server` için varsayılan paralel slot sayısı (tek yerel kullanıcıda tam 32K bağlam).
pub const DEFAULT_LLAMACPP_PARALLEL_SLOTS: usize = 1;
/// Düşük VRAM (`<= 6 GiB`) sistemlerde KV-Cache'i %50 küçülten varsayılan niceleme.
pub const DEFAULT_LLAMACPP_KV_CACHE_TYPE: &str = "q8_0";
/// Tüm MoE uzman tensörlerini 8+ çekirdekli AVX-512 CPU RAM + NVMe `mmap` üzerine
/// yönlendirirken Attention + KV-Cache'i GPU VRAM'de tutan tensor-offload düzenli ifadesi.
pub const MOE_EXPERTS_CPU_REGEX: &str = r"\.ffn_.*_exps\.=CPU";

const LOW_VRAM_THRESHOLD_BYTES: u64 = 6 * 1024 * 1024 * 1024;
const LOW_VRAM_DENSE_SAFE_NGL: usize = 8;
const LOW_VRAM_CACHE_THRESHOLD_MIB: usize = 6656;
const MIN_AUTO_MOE_CACHE_MIB: usize = 256;
const MIN_AUTO_HOST_CACHE_MIB: usize = 1024;
const MAX_SAFE_VRAM_CACHE_MIB: usize = 1_048_576; // 1 TiB üst sınır
const MAX_SAFE_HOST_CACHE_MIB: usize = 16_777_216; // 16 TiB üst sınır
const BYTES_PER_MIB: u64 = 1024 * 1024;

/// `llama-server --help` çıktısından algılanan yerleşik MoE uzman önbelleği bayrakları.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LlamaCppCapabilities {
    pub moe_cache_mib: bool,
    pub moe_cache_host_mib: bool,
    pub moe_cache_cpu_share: bool,
    pub moe_cache_fit: bool,
}

/// `llama-server --help` yetenek sorgusunun sonucu.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CapabilityProbeOutcome {
    Probed(LlamaCppCapabilities),
    ProbeFailed(String),
}

/// `llama-server --help` sorgusu için varsayılan zaman aşımı (süresiz beklemeyi önler).
pub(crate) const DEFAULT_CAPABILITY_PROBE_TIMEOUT: Duration = Duration::from_secs(5);

/// `llama-server --help` çıktısından yalnızca gerçek seçenek tanım sütunlarını ayrıştırarak
/// MoE cache bayraklarını tespit eder; açıklama metni, sarılmış devam satırları, düz yazı
/// veya önek-benzeri bayraklardan (`--moe-cache-mib-extra`) yanlış pozitif üretmez.
pub(crate) fn parse_llamacpp_capabilities(help_text: &str) -> LlamaCppCapabilities {
    let mut caps = LlamaCppCapabilities::default();

    for line in help_text.lines() {
        // Sarılmış açıklama devam satırlarını (`    ...` > 4 boşluk veya sekme ile başlayan) atla.
        if line.starts_with('\t') {
            continue;
        }
        let leading_spaces = line.len() - line.trim_start_matches(' ').len();
        if leading_spaces > 4 {
            continue;
        }
        let trimmed = &line[leading_spaces..];
        if !trimmed.starts_with('-') {
            continue;
        }

        // Seçenek tanım sütununu ilk `>= 2` boşluk veya sekme karakterinden ayır.
        let decl = split_option_declaration(trimmed);
        for segment in decl.split(',') {
            let seg = segment.trim();
            if !seg.starts_with('-') {
                break;
            }
            let mut parts = seg.split_whitespace();
            let Some(raw_token) = parts.next() else {
                break;
            };
            let flag = raw_token
                .split_once('=')
                .map(|(f, _)| f)
                .unwrap_or(raw_token);

            match flag {
                "--moe-cache-mib" => caps.moe_cache_mib = true,
                "--moe-cache-host-mib" => caps.moe_cache_host_mib = true,
                "--moe-cache-cpu-share" => caps.moe_cache_cpu_share = true,
                "--moe-cache-fit" => caps.moe_cache_fit = true,
                _ => {}
            }

            // Bayrak belirtecinden sonra tek boşlukla metin/değer geliyorsa (ör. `--other N (see --foo, --bar)`),
            // aynı satırdaki sonraki virgül parçalarını takma ad (alias) olarak okuma.
            if parts.next().is_some() {
                break;
            }
        }
    }

    caps
}

fn split_option_declaration(line: &str) -> &str {
    let tab_pos = line.find('\t');
    let double_space_pos = line.find("  ");
    match (tab_pos, double_space_pos) {
        (Some(t), Some(d)) => &line[..t.min(d)],
        (Some(t), None) => &line[..t],
        (None, Some(d)) => &line[..d],
        (None, None) => line,
    }
}

/// Kurulu `llama-server` ikilisini belirtilen zaman aşımıyla `--help` üzerinden sorgular.
/// - Boru (pipe) tıkanmasını önlemek için `stdout`/`stderr` ayrı iş parçacıklarında boşaltılır.
/// - Zaman aşımında alt süreç sonlandırılır (`kill` + `wait`) ve `ProbeFailed` döner.
/// - Sıfır olmayan her çıkış kodunda çıktı içeriğine bakılmaksızın `ProbeFailed` döner.
pub(crate) fn probe_llamacpp_capabilities_with_timeout(
    bin_path: &Path,
    timeout: Duration,
) -> CapabilityProbeOutcome {
    use std::io::Read;

    let mut cmd = Command::new(bin_path);
    cmd.arg("--help")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // Wrapper betikleri (ör. `~/.local/bin/llama-server`) alt süreç açabileceğinden
        // zaman aşımında tüm süreç grubunu temizce sonlandırabilmek için yeni grup oluştur.
        cmd.process_group(0);
    }

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(err) => {
            return CapabilityProbeOutcome::ProbeFailed(format!(
                "'{} --help' çalıştırılamadı: {err}",
                bin_path.display()
            ));
        }
    };

    let stdout_handle = child.stdout.take().map(|mut pipe| {
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = pipe.read_to_end(&mut buf);
            buf
        })
    });
    let stderr_handle = child.stderr.take().map(|mut pipe| {
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = pipe.read_to_end(&mut buf);
            buf
        })
    });

    let kill_child_tree = |child: &mut Child| {
        #[cfg(unix)]
        {
            let pid = child.id() as libc::pid_t;
            // SAFETY: pid yeni süreç grubu lideridir (`process_group(0)`), negatif pid tüm grubu hedefler.
            unsafe {
                libc::kill(-pid, libc::SIGKILL);
            }
        }
        let _ = child.kill();
        let _ = child.wait();
    };

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if Instant::now() >= deadline {
                    kill_child_tree(&mut child);
                    drop(stdout_handle);
                    drop(stderr_handle);
                    return CapabilityProbeOutcome::ProbeFailed(format!(
                        "'{} --help' {} ms zaman aşımını aştı",
                        bin_path.display(),
                        timeout.as_millis()
                    ));
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            Err(err) => {
                kill_child_tree(&mut child);
                drop(stdout_handle);
                drop(stderr_handle);
                return CapabilityProbeOutcome::ProbeFailed(format!(
                    "'{} --help' beklenirken hata oluştu: {err}",
                    bin_path.display()
                ));
            }
        }
    };

    let stdout_bytes = stdout_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    let stderr_bytes = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();

    if !status.success() {
        return CapabilityProbeOutcome::ProbeFailed(format!(
            "'{} --help' başarısız çıkış koduyla sonlandı ({status})",
            bin_path.display()
        ));
    }

    let mut combined = String::from_utf8_lossy(&stdout_bytes).into_owned();
    if !stderr_bytes.is_empty() {
        combined.push('\n');
        combined.push_str(&String::from_utf8_lossy(&stderr_bytes));
    }
    if combined.trim().is_empty() {
        return CapabilityProbeOutcome::ProbeFailed(format!(
            "'{} --help' boş çıktı döndürdü",
            bin_path.display()
        ));
    }
    CapabilityProbeOutcome::Probed(parse_llamacpp_capabilities(&combined))
}

/// Kurulu `llama-server` ikilisini varsayılan zaman aşımıyla (`5 sn`) `--help` ile sorgular.
pub(crate) fn probe_llamacpp_capabilities_result(bin_path: &Path) -> CapabilityProbeOutcome {
    probe_llamacpp_capabilities_with_timeout(bin_path, DEFAULT_CAPABILITY_PROBE_TIMEOUT)
}

/// Geriye dönük kolaylık yardımcısı: hata veya zaman aşımında güvenli geri dönüşü loglayıp
/// tüm yetenekleri `false` döndürür.
#[allow(dead_code)]
pub(crate) fn probe_llamacpp_capabilities(bin_path: &Path) -> LlamaCppCapabilities {
    match probe_llamacpp_capabilities_result(bin_path) {
        CapabilityProbeOutcome::Probed(caps) => caps,
        CapabilityProbeOutcome::ProbeFailed(reason) => {
            eprintln!(
                "[VeloceRS llama.cpp] Uyarı: {reason}; güvenli geri dönüş olarak tüm MoE önbellek yetenekleri devre dışı (false) kabul edildi."
            );
            LlamaCppCapabilities::default()
        }
    }
}

/// Harici `--llama-url` kullanıldığında yerel `llama-server` sürecine uygulanmayacak
/// açık kullanıcı bayraklarını listeler.
pub(crate) fn collect_ignored_external_url_options(config: &LlamaCppConfig) -> Vec<&'static str> {
    let mut ignored = Vec::new();
    if config.moe_cache_mib.is_some() {
        ignored.push("--moe-cache-mib");
    }
    if config.moe_cache_host_mib.is_some() {
        ignored.push("--moe-cache-host-mib");
    }
    if config.moe_cache_cpu_share.is_some() {
        ignored.push("--moe-cache-cpu-share");
    }
    if config.moe_cpu_offload.is_some() {
        ignored.push("--moe-cpu-offload");
    }
    if config.gpu_layers.is_some() {
        ignored.push("--gpu-layers");
    }
    if config.threads.is_some() {
        ignored.push("--threads");
    }
    ignored
}

/// Kalibre edilmiş `llama.cpp` 3 katmanlı MoE uzman önbelleği planı.
///
/// Bağımlılık ve `0` değeri sözleşmesi:
/// - `vram_cache_mib == 0`: GPU VRAM MoE uzman önbelleği kapalıdır (otomatik host/CPU share da kapalı).
/// - `host_cache_mib == 0`: Host RAM MoE önbellek katmanı kapalıdır (VRAM önbelleği açık kalabilir).
/// - `cpu_share == 0.0`: Önbellek ıskalarının CPU'da paralel hesaplanması kapalıdır.
/// - `host_cache_mib > 0` ve `cpu_share > 0.0` yalnızca etkin VRAM önbelleği (`vram_cache_mib > 0`)
///   varken geçerlidir; `--moe-cache-mib 0` ile birlikte açıkça istenirse hata döndürülür.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ResolvedMoeCachePlan {
    pub vram_cache_mib: usize,
    pub host_cache_mib: usize,
    pub cpu_share: f32,
}

/// `llama.cpp` (`llama-server`) tensor-offload MoE arka ucu yapılandırması.
#[derive(Debug, Clone)]
pub struct LlamaCppConfig {
    pub model_id: String,
    pub model_path: Option<PathBuf>,
    pub hf_repo: Option<String>,
    pub nvme_quota_bytes: u64,
    pub chunk_size_override: Option<usize>,
    pub internal_port: u16,
    pub llama_server_bin: String,
    pub external_url: Option<String>,
    pub ctx_size: usize,
    pub threads: Option<usize>,
    pub gpu_layers: Option<usize>,
    pub available_vram_bytes: Option<u64>,
    pub available_ram_bytes: Option<u64>,
    pub moe_cpu_offload: Option<bool>,
    pub moe_cache_mib: Option<usize>,
    pub moe_cache_host_mib: Option<usize>,
    pub moe_cache_cpu_share: Option<f32>,
    pub capabilities_override: Option<LlamaCppCapabilities>,
    pub capability_probe_error_override: Option<String>,
    pub flash_attn: bool,
    pub kv_cache_type: String,
    pub parallel_slots: usize,
    pub startup_timeout_secs: u64,
    pub max_oom_retries: usize,
    pub plan: Option<AllocationPlan>,
}

impl LlamaCppConfig {
    #[cfg(test)]
    pub fn with_defaults(model_id: impl Into<String>) -> Self {
        Self {
            model_id: model_id.into(),
            model_path: None,
            hf_repo: None,
            nvme_quota_bytes: 50 * 1_000_000_000,
            chunk_size_override: None,
            internal_port: 8081,
            llama_server_bin: "llama-server".to_string(),
            external_url: None,
            ctx_size: DEFAULT_LLAMACPP_CTX_SIZE,
            threads: Some(8),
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
            kv_cache_type: DEFAULT_LLAMACPP_KV_CACHE_TYPE.to_string(),
            parallel_slots: DEFAULT_LLAMACPP_PARALLEL_SLOTS,
            startup_timeout_secs: 600,
            max_oom_retries: 3,
            plan: None,
        }
    }
}

fn detected_vram_bytes(config: &LlamaCppConfig) -> u64 {
    match config.available_vram_bytes {
        Some(bytes) => bytes,
        None => {
            let (gpus, _) = detect_gpus();
            gpus.iter().map(|g| g.total_vram_bytes).sum()
        }
    }
}

fn is_low_vram(config: &LlamaCppConfig) -> bool {
    let vram = detected_vram_bytes(config);
    vram > 0 && vram <= LOW_VRAM_THRESHOLD_BYTES
}

/// Model kimliğinden veya dosya yolundan seyrek MoE mimarisi olup olmadığını tahmin eder.
pub(crate) fn looks_like_moe_model(config: &LlamaCppConfig) -> bool {
    let mut hay = config.model_id.to_ascii_lowercase();
    if let Some(ref p) = config.model_path {
        hay.push(' ');
        hay.push_str(&p.to_string_lossy().to_ascii_lowercase());
    }
    if let Some(ref r) = config.hf_repo {
        hay.push(' ');
        hay.push_str(&r.to_ascii_lowercase());
    }
    hay.contains("-a3b")
        || hay.contains("-a4b")
        || hay.contains("-a12b")
        || hay.contains("-a17b")
        || hay.contains("-a22b")
        || hay.contains("moe")
        || hay.contains("mixtral")
        || hay.contains("gpt-oss")
        || hay.contains("glm-4.5-air")
        || hay.contains("glm-4.7-flash")
}

/// Tensor-level MoE CPU offload (`-ot "\.ffn_.*_exps\.=CPU"`) etkinleştirilmeli mi?
///
/// - Kullanıcı `--moe-cpu-offload` ile açıkça seçtiyse onu uygular.
/// - Düşük VRAM (`<= 6 GiB`) + MoE modelde otomatik `true` döner:
///   böylece Attention + KV-Cache + Router GPU VRAM'e (`-ngl 99`), tüm büyük MoE uzmanları
///   ise 8+ çekirdekli AVX-512 CPU RAM + NVMe `mmap`'e yerleşir.
pub(crate) fn resolve_moe_cpu_offload(config: &LlamaCppConfig) -> bool {
    if let Some(explicit) = config.moe_cpu_offload {
        return explicit;
    }
    is_low_vram(config) && looks_like_moe_model(config)
}

/// Efektif `-ngl` (GPU katman sayısı) değerini belirler.
pub(crate) fn resolve_llamacpp_gpu_layers(config: &LlamaCppConfig, moe_offload: bool) -> usize {
    if let Some(explicit) = config.gpu_layers {
        return explicit;
    }
    let vram = detected_vram_bytes(config);
    if vram == 0 {
        return 0;
    }
    if is_low_vram(config) {
        if moe_offload {
            // MoE uzmanları CPU+NVMe'de olduğundan Attention+Router+KV tüm katmanlar için 4 GiB VRAM'e sığar!
            99
        } else {
            LOW_VRAM_DENSE_SAFE_NGL
        }
    } else {
        99
    }
}

fn resolve_cpu_threads(config: &LlamaCppConfig) -> usize {
    if let Some(t) = config.threads {
        return t.max(1);
    }
    detect_cpu_and_memory()
        .map(|(cpu, _)| cpu.physical_cores.max(1))
        .unwrap_or(4)
}

fn model_size_hint_bytes(config: &LlamaCppConfig) -> Option<u64> {
    if let Some(ref path) = config.model_path
        && let Ok(meta) = std::fs::metadata(path)
        && meta.is_file()
    {
        return Some(meta.len());
    }
    config.plan.as_ref().map(|p| {
        let total_gib = p.summary.vram_used_gib + p.summary.ram_used_gib + p.summary.nvme_used_gib;
        (total_gib * 1024.0 * 1024.0 * 1024.0) as u64
    })
}

fn is_gpt_oss_model(config: &LlamaCppConfig) -> bool {
    let mut hay = config.model_id.to_ascii_lowercase();
    if let Some(ref p) = config.model_path {
        hay.push(' ');
        hay.push_str(&p.to_string_lossy().to_ascii_lowercase());
    }
    if let Some(ref r) = config.hf_repo {
        hay.push(' ');
        hay.push_str(&r.to_ascii_lowercase());
    }
    hay.contains("gpt-oss")
}

/// Açıkça verilen `--moe-cache-*` sayısal aralıklarını ve donanım güvenlik sınırlarını doğrular.
/// Değerleri sessizce sıkıştırmak (clamp) yerine geçersiz veya güvensiz girişleri açıklayıcı hata ile reddeder.
pub(crate) fn validate_explicit_moe_cache_values(
    config: &LlamaCppConfig,
    detected_available_ram_bytes: Option<u64>,
) -> Result<()> {
    if let Some(share) = config.moe_cache_cpu_share
        && (!share.is_finite() || !(0.0..=1.0).contains(&share))
    {
        bail!(
            "Geçersiz --moe-cache-cpu-share değeri ({share}): 0.0 ile 1.0 arasında sonlu bir oran olmalıdır (0.0 devre dışı bırakır)."
        );
    }

    if let Some(vram_mib) = config.moe_cache_mib
        && vram_mib > 0
    {
        if vram_mib > MAX_SAFE_VRAM_CACHE_MIB {
            bail!(
                "Geçersiz --moe-cache-mib değeri ({vram_mib} MiB): izin verilen üst sınır {MAX_SAFE_VRAM_CACHE_MIB} MiB."
            );
        }
        let total_vram_mib = (detected_vram_bytes(config) / BYTES_PER_MIB) as usize;
        if total_vram_mib > 0 && vram_mib >= total_vram_mib {
            bail!(
                "Güvensiz --moe-cache-mib değeri ({vram_mib} MiB): tespit edilen toplam GPU VRAM ({total_vram_mib} MiB) sınırına eşit veya onu aşıyor; Attention/KV-Cache ve CUDA için boş VRAM kalmaz. Daha düşük bir değer verin veya 0 ile kapatın."
            );
        }
    }

    if let Some(host_mib) = config.moe_cache_host_mib
        && host_mib > 0
    {
        if host_mib > MAX_SAFE_HOST_CACHE_MIB {
            bail!(
                "Geçersiz --moe-cache-host-mib değeri ({host_mib} MiB): izin verilen üst sınır {MAX_SAFE_HOST_CACHE_MIB} MiB."
            );
        }
        if let Some(avail_bytes) = detected_available_ram_bytes.filter(|&b| b > 0) {
            let avail_mib = (avail_bytes / BYTES_PER_MIB) as usize;
            if avail_mib > 0 && host_mib >= avail_mib {
                bail!(
                    "Güvensiz --moe-cache-host-mib değeri ({host_mib} MiB): kullanılabilir sistem RAM ({avail_mib} MiB) sınırına eşit veya onu aşıyor; host bellek taşmasını önlemek için daha düşük bir değer verin veya 0 ile kapatın."
                );
            }
        }
    }

    let wants_host = config.moe_cache_host_mib.is_some_and(|v| v > 0);
    let wants_cpu_share = config.moe_cache_cpu_share.is_some_and(|v| v > 0.0);
    if config.moe_cache_mib == Some(0) && (wants_host || wants_cpu_share) {
        bail!(
            "--moe-cache-host-mib ve --moe-cache-cpu-share seçenekleri etkin bir VRAM MoE önbelleğine (--moe-cache-mib > 0) bağlıdır; --moe-cache-mib 0 ile birlikte kullanılamaz."
        );
    }

    Ok(())
}

/// Boş VRAM, kullanılabilir sistem RAM, CPU vektör yeteneği ve `llama-server` desteklediği
/// bayraklara göre `--moe-cache-mib`, `--moe-cache-host-mib` ve `--moe-cache-cpu-share`
/// değerlerini kalibre eder (yalnızca geçerli yapılandırma varsayan test yardımcısı).
#[cfg(test)]
pub(crate) fn resolve_moe_cache_plan(
    config: &LlamaCppConfig,
    gpu_layers: usize,
    moe_offload: bool,
    caps: LlamaCppCapabilities,
) -> ResolvedMoeCachePlan {
    let sys_probe = detect_cpu_and_memory().ok();
    let detected_cpu = sys_probe.as_ref().map(|(cpu, _)| cpu);
    let detected_available_ram = config
        .available_ram_bytes
        .or_else(|| sys_probe.as_ref().map(|(_, mem)| mem.available_bytes));
    resolve_moe_cache_plan_with_system(
        config,
        gpu_layers,
        moe_offload,
        caps,
        detected_cpu,
        detected_available_ram,
    )
}

/// Açık kullanıcı bayraklarını yetenek sorgusu, sayısal güvenlik sınırları ve VRAM bağımlılıklarıyla
/// birlikte doğrulayıp `ResolvedMoeCachePlan` üretir; hiçbir açık seçenek sessizce düşürülmez.
pub(crate) fn resolve_moe_cache_plan_checked(
    config: &LlamaCppConfig,
    gpu_layers: usize,
    moe_offload: bool,
    probe_outcome: &CapabilityProbeOutcome,
    detected_cpu: Option<&CpuInfo>,
    detected_available_ram_bytes: Option<u64>,
) -> Result<ResolvedMoeCachePlan> {
    validate_explicit_moe_cache_values(config, detected_available_ram_bytes)?;

    let wants_vram = config.moe_cache_mib.is_some_and(|v| v > 0);
    let wants_host = config.moe_cache_host_mib.is_some_and(|v| v > 0);
    let wants_cpu_share = config.moe_cache_cpu_share.is_some_and(|v| v > 0.0);
    let has_explicit_active = wants_vram || wants_host || wants_cpu_share;

    let caps = match probe_outcome {
        CapabilityProbeOutcome::Probed(c) => *c,
        CapabilityProbeOutcome::ProbeFailed(reason) => {
            if has_explicit_active {
                bail!(
                    "Açıkça verilen --moe-cache-* seçenekleri doğrulanamadı: {reason}. Yetenek sorgusu başarısız olduğu için seçenekler sessizce atılmadı; llama-server yolunu kontrol edin veya --moe-cache-* bayraklarını kaldırın."
                );
            }
            eprintln!(
                "[VeloceRS llama.cpp] Uyarı: {reason}; otomatik MoE önbelleği devre dışı bırakıldı."
            );
            return Ok(ResolvedMoeCachePlan::default());
        }
    };

    // Açıkça 0 verilip bayrağı zaten desteklemeyen eski sürümlerde kullanıcıyı sessiz bırakma.
    if config.moe_cache_mib == Some(0) && !caps.moe_cache_mib {
        eprintln!(
            "[VeloceRS llama.cpp] Bilgi: --moe-cache-mib 0 istendi; bulunan llama-server zaten --moe-cache-mib desteklemediğinden VRAM MoE önbelleği kapalı kalacak."
        );
    }
    if config.moe_cache_host_mib == Some(0) && !caps.moe_cache_host_mib {
        eprintln!(
            "[VeloceRS llama.cpp] Bilgi: --moe-cache-host-mib 0 istendi; bulunan llama-server zaten --moe-cache-host-mib desteklemediğinden host önbelleği kapalı kalacak."
        );
    }
    if config.moe_cache_cpu_share == Some(0.0) && !caps.moe_cache_cpu_share {
        eprintln!(
            "[VeloceRS llama.cpp] Bilgi: --moe-cache-cpu-share 0.0 istendi; bulunan llama-server zaten --moe-cache-cpu-share desteklemediğinden CPU payı kapalı kalacak."
        );
    }

    let mut unsupported: Vec<&'static str> = Vec::new();
    if wants_vram && !caps.moe_cache_mib {
        unsupported.push("--moe-cache-mib");
    }
    if wants_host && !caps.moe_cache_host_mib {
        unsupported.push("--moe-cache-host-mib");
    }
    if wants_host && !caps.moe_cache_mib && !unsupported.contains(&"--moe-cache-mib") {
        unsupported.push("--moe-cache-mib (host cache ön koşulu)");
    }
    if wants_cpu_share && !caps.moe_cache_cpu_share {
        unsupported.push("--moe-cache-cpu-share");
    }
    if wants_cpu_share
        && !caps.moe_cache_mib
        && !unsupported.contains(&"--moe-cache-mib")
        && !unsupported.contains(&"--moe-cache-mib (host cache ön koşulu)")
    {
        unsupported.push("--moe-cache-mib (CPU share ön koşulu)");
    }
    if !unsupported.is_empty() {
        bail!(
            "Bulunan llama-server ('{}') açıkça istenen şu MoE önbellek bayraklarını desteklemiyor: {}. Seçenekler sessizce yoksayılmadı; llama.cpp sürümünüzü güncelleyin (b13435+) veya desteklenmeyen bayrakları kaldırın.",
            config.llama_server_bin,
            unsupported.join(", ")
        );
    }

    if has_explicit_active && (!moe_offload || gpu_layers == 0) {
        bail!(
            "Açıkça verilen --moe-cache-* seçenekleri yalnızca GPU katmanları (--gpu-layers > 0) ve MoE CPU offload (--moe-cpu-offload true) etkinken uygulanabilir (mevcut durum: -ngl {gpu_layers}, moe_cpu_offload={moe_offload})."
        );
    }

    let plan = resolve_moe_cache_plan_with_system(
        config,
        gpu_layers,
        moe_offload,
        caps,
        detected_cpu,
        detected_available_ram_bytes,
    );

    if plan.vram_cache_mib == 0 && (wants_host || wants_cpu_share) {
        bail!(
            "--moe-cache-host-mib ve --moe-cache-cpu-share seçenekleri etkin bir VRAM MoE önbelleği (--moe-cache-mib > 0) gerektirir; ancak mevcut boş VRAM hesabıyla otomatik VRAM önbelleği 0 MiB belirlendi. Açık bir --moe-cache-mib <MiB> değeri verin veya bu seçenekleri kaldırın."
        );
    }

    Ok(plan)
}

/// Test edilebilir çekirdek kalibrasyon mantığı: otomatik host cache hesabında **yalnızca**
/// kullanılabilir RAM (`detected_available_ram_bytes`) kullanır; toplam RAM'e asla düşmez.
pub(crate) fn resolve_moe_cache_plan_with_system(
    config: &LlamaCppConfig,
    gpu_layers: usize,
    moe_offload: bool,
    caps: LlamaCppCapabilities,
    detected_cpu: Option<&CpuInfo>,
    detected_available_ram_bytes: Option<u64>,
) -> ResolvedMoeCachePlan {
    if !moe_offload || gpu_layers == 0 || !caps.moe_cache_mib {
        return ResolvedMoeCachePlan::default();
    }

    let vram_cache_mib = if let Some(explicit) = config.moe_cache_mib {
        explicit
    } else {
        let vram_mib = (detected_vram_bytes(config) / BYTES_PER_MIB) as usize;
        if vram_mib == 0 {
            0
        } else {
            let raw = if let Some(ref plan) = config.plan {
                let reserved_mib = ((plan.summary.vram_used_gib + 0.65) * 1024.0) as usize;
                vram_mib.saturating_sub(reserved_mib)
            } else if vram_mib <= LOW_VRAM_CACHE_THRESHOLD_MIB {
                if is_gpt_oss_model(config) {
                    vram_mib.saturating_sub(2816).min(1280)
                } else {
                    vram_mib.saturating_sub(3456)
                }
            } else {
                (vram_mib.saturating_sub(3584) * 3) / 4
            };
            let rounded = (raw / 64) * 64;
            if rounded < MIN_AUTO_MOE_CACHE_MIB {
                0
            } else {
                rounded
            }
        }
    };

    if vram_cache_mib == 0 {
        return ResolvedMoeCachePlan::default();
    }

    // `--moe-cache-cpu-share` ek bellek ayırmaz; yalnızca VRAM cache dolduğunda oluşan
    // önbellek ıskalarının ne kadarının GPU'ya yüklenmek yerine CPU'da hesaplanacağını belirler.
    let cpu_share = if !caps.moe_cache_cpu_share {
        0.0
    } else if let Some(explicit) = config.moe_cache_cpu_share {
        explicit
    } else if let Some(cpu) = detected_cpu {
        if cpu.has_avx512f && cpu.physical_cores >= 8 {
            0.50
        } else if cpu.has_avx2 && cpu.physical_cores >= 6 {
            0.35
        } else {
            0.20
        }
    } else {
        0.25
    };

    let host_cache_mib = if !caps.moe_cache_host_mib {
        0
    } else if let Some(explicit) = config.moe_cache_host_mib {
        explicit
    } else {
        let model_bytes = model_size_hint_bytes(config).unwrap_or(0);
        match detected_available_ram_bytes.filter(|&b| b > 0) {
            None => {
                // Kullanılabilir RAM belirlenemiyorsa toplam RAM'e düşüp host belleğini aşırı
                // taahhüt etmek yerine otomatik host önbelleğini güvenle devre dışı bırak.
                eprintln!(
                    "[VeloceRS llama.cpp MoE] Kullanılabilir RAM belirlenemedi; host belleğini aşırı taahhüt etmemek için otomatik `--moe-cache-host-mib` devre dışı bırakıldı (elle ayarlamak için `--moe-cache-host-mib <MiB>` kullanın)."
                );
                0
            }
            Some(avail_bytes) => {
                if model_bytes > (avail_bytes as f64 * 0.75) as u64 {
                    let avail_mib = (avail_bytes / BYTES_PER_MIB) as usize;
                    // İşletim sistemi + çalışma zamanı için en az 2 GiB veya kullanılabilir RAM'in %25'ini boş bırak.
                    let reserve_mib = ((avail_mib as f64 * 0.25) as usize).max(2048);
                    let usable_mib = avail_mib.saturating_sub(reserve_mib);
                    let rounded = (usable_mib / 256) * 256;
                    if rounded < MIN_AUTO_HOST_CACHE_MIB {
                        eprintln!(
                            "[VeloceRS llama.cpp MoE] Kullanılabilir RAM ({avail_mib} MiB) güvenli otomatik host önbelleği için yetersiz; aşırı taahhüdü önlemek için `--moe-cache-host-mib` 0 bırakıldı."
                        );
                        0
                    } else {
                        rounded.min(avail_mib.saturating_sub(1))
                    }
                } else {
                    0
                }
            }
        }
    };

    ResolvedMoeCachePlan {
        vram_cache_mib,
        host_cache_mib,
        cpu_share,
    }
}

/// Bellek hatasının ana kaynağını sınıflandırır.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OomKind {
    VramOrGeneric,
    HostRam,
}

fn is_host_ram_oom_error(lower: &str) -> bool {
    lower.contains("std::bad_alloc")
        || lower.contains("bad_alloc")
        || lower.contains("cannot allocate memory")
        || lower.contains("out of host memory")
        || lower.contains("failed to allocate host")
        || lower.contains("failed to allocate cpu")
        || lower.contains("enomem")
}

/// `llama-server` yanıtında veya hata metninde CUDA/VRAM ya da Host RAM OOM olup olmadığını sınıflandırır.
pub(crate) fn classify_llamacpp_oom(text: &str) -> Option<OomKind> {
    let lower = text.to_ascii_lowercase();
    if is_host_ram_oom_error(&lower) {
        return Some(OomKind::HostRam);
    }
    if lower.contains("out of memory")
        || lower.contains("cuda_error_out_of_memory")
        || lower.contains("cublas_status_alloc_failed")
        || lower.contains("failed to allocate")
        || lower.contains("ggml_backend_cuda_buffer_type_alloc_buffer")
    {
        return Some(OomKind::VramOrGeneric);
    }
    None
}

/// `llama-server` yanıtında veya hata metninde OOM olup olmadığını denetler.
#[allow(dead_code)]
pub(crate) fn is_llamacpp_oom_error(text: &str) -> bool {
    classify_llamacpp_oom(text).is_some()
}

fn shrink_vram_cache_mib(mib: usize) -> usize {
    if mib <= MIN_AUTO_MOE_CACHE_MIB {
        0
    } else {
        let halved = ((mib / 2) / 64) * 64;
        if halved < MIN_AUTO_MOE_CACHE_MIB || halved >= mib {
            0
        } else {
            halved
        }
    }
}

fn shrink_host_cache_mib(mib: usize) -> usize {
    if mib <= MIN_AUTO_HOST_CACHE_MIB {
        0
    } else {
        let halved = ((mib / 2) / 256) * 256;
        if halved < MIN_AUTO_HOST_CACHE_MIB || halved >= mib {
            0
        } else {
            halved
        }
    }
}

/// VRAM cache ve Host RAM cache boyutlarını ayrı eksenler olarak kademeli küçülten OOM kurtarma geçişi.
///
/// - **Host RAM OOM (`OomKind::HostRam`):** `moe_cache_host_mib > 0` iken yalnızca host cache
///   kademeli olarak yarılanır (`8192 -> 4096 -> 2048 -> 1024 -> 0`), VRAM cache korunur.
/// - **CUDA/Genel OOM (`OomKind::VramOrGeneric`):** `moe_cache_mib > 0` iken VRAM cache yarılanır
///   (`1280 -> 640 -> 320 -> 0` / `1024 -> 512 -> 256 -> 0`) ve host cache de aynı anda ayrı bir
///   boyut olarak kademeli azaltılır (VRAM cache 0'a inene kadar sabit tutulup bir anda düşürülmez).
///   VRAM cache 0'a ulaştığında `llama-server` kuralı gereği (`--moe-cache-host-mib` yalnızca
///   `--moe-cache-mib > 0` ile geçerlidir) host cache de 0'a indirilir.
/// - **`moe_cache_cpu_share` semantiği:** CPU share doğrudan VRAM/RAM tamponu ayırmaz; yalnızca
///   VRAM önbelleği aktifken (`moe_cache_mib > 0`) ıskaların CPU/GPU zamanlama payını belirler.
///   Bu nedenle VRAM cache > 0 kaldığı sürece korunur, VRAM cache 0'a indiğinde etkisiz (`0.0`) olur.
/// - **Ölçülebilir ilerleme garantisi:** Dönen her yeni durum bir önceki durumdan kesin olarak
///   daha düşük bellek ayak izine sahiptir (`next != current`).
pub(crate) fn next_llamacpp_recovery_state(
    current: LaunchState,
    kind: OomKind,
) -> Option<LaunchState> {
    let next = if kind == OomKind::HostRam && current.moe_cache_host_mib > 0 {
        let next_host = shrink_host_cache_mib(current.moe_cache_host_mib);
        LaunchState {
            moe_cache_host_mib: next_host,
            ..current
        }
    } else if current.moe_cache_mib > 0 {
        let next_vram = shrink_vram_cache_mib(current.moe_cache_mib);
        let next_host = if next_vram > 0 {
            shrink_host_cache_mib(current.moe_cache_host_mib)
        } else {
            0
        };
        let next_cpu_share = if next_vram > 0 {
            current.moe_cache_cpu_share
        } else {
            0.0
        };
        LaunchState {
            moe_cache_mib: next_vram,
            moe_cache_host_mib: next_host,
            moe_cache_cpu_share: next_cpu_share,
            ..current
        }
    } else if current.moe_cache_host_mib > 0 {
        LaunchState {
            moe_cache_host_mib: shrink_host_cache_mib(current.moe_cache_host_mib),
            ..current
        }
    } else if !current.moe_offload && current.gpu_layers > 0 {
        LaunchState {
            moe_offload: true,
            ..current
        }
    } else {
        let next_ngl = match current.gpu_layers {
            0 => return None,
            n if n > 32 => 16,
            n => n / 2,
        };
        LaunchState {
            gpu_layers: next_ngl,
            moe_offload: true,
            ..current
        }
    };

    if next == current { None } else { Some(next) }
}

/// Geriye dönük uyumlu önbellekli OOM adımı yardımcısı.
#[allow(dead_code)]
pub(crate) fn next_llamacpp_recovery_with_cache(
    ngl: usize,
    moe_offload: bool,
    moe_cache_mib: usize,
) -> Option<(usize, bool, usize)> {
    let cur = LaunchState {
        gpu_layers: ngl,
        moe_offload,
        moe_cache_mib,
        moe_cache_host_mib: 0,
        moe_cache_cpu_share: 0.0,
    };
    next_llamacpp_recovery_state(cur, OomKind::VramOrGeneric)
        .map(|s| (s.gpu_layers, s.moe_offload, s.moe_cache_mib))
}

/// OOM kurtarma adımı: önce MoE CPU offload kapalıysa açar, ardından `-ngl` değerini düşürür.
#[allow(dead_code)]
pub(crate) fn next_llamacpp_recovery(ngl: usize, moe_offload: bool) -> Option<(usize, bool)> {
    next_llamacpp_recovery_with_cache(ngl, moe_offload, 0).map(|(n, m, _)| (n, m))
}

/// `llama-server` komut satırı argümanlarını oluşturur.
pub(crate) fn build_llamacpp_args(
    config: &LlamaCppConfig,
    gpu_layers: usize,
    moe_offload: bool,
    cache_plan: ResolvedMoeCachePlan,
    caps: LlamaCppCapabilities,
) -> Vec<String> {
    let threads = resolve_cpu_threads(config);
    let mut args = vec![
        "--host".to_string(),
        "127.0.0.1".to_string(),
        "--port".to_string(),
        config.internal_port.to_string(),
        "--jinja".to_string(),
        "--alias".to_string(),
        config.model_id.clone(),
        "-c".to_string(),
        config.ctx_size.to_string(),
        "-t".to_string(),
        threads.to_string(),
        "-np".to_string(),
        config.parallel_slots.max(1).to_string(),
        "-ngl".to_string(),
        gpu_layers.to_string(),
    ];

    if moe_offload && gpu_layers > 0 {
        args.push("-ot".to_string());
        args.push(MOE_EXPERTS_CPU_REGEX.to_string());

        if cache_plan.vram_cache_mib > 0 && caps.moe_cache_mib {
            args.push("--moe-cache-mib".to_string());
            args.push(cache_plan.vram_cache_mib.to_string());

            if cache_plan.host_cache_mib > 0 && caps.moe_cache_host_mib {
                args.push("--moe-cache-host-mib".to_string());
                args.push(cache_plan.host_cache_mib.to_string());
            }
            if cache_plan.cpu_share > 0.0 && caps.moe_cache_cpu_share {
                args.push("--moe-cache-cpu-share".to_string());
                args.push(format!("{:.2}", cache_plan.cpu_share.clamp(0.0, 1.0)));
            }
        }
    }

    if config.flash_attn {
        args.push("-fa".to_string());
        args.push("on".to_string());
    }

    let kv = config.kv_cache_type.trim();
    if !kv.is_empty() && !kv.eq_ignore_ascii_case("f16") {
        args.push("-ctk".to_string());
        args.push(kv.to_string());
        args.push("-ctv".to_string());
        args.push(kv.to_string());
    }

    if let Some(ref path) = config.model_path {
        args.push("-m".to_string());
        args.push(path.to_string_lossy().to_string());
    } else {
        let hf_target = config
            .hf_repo
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&config.model_id);
        args.push("-hf".to_string());
        args.push(hf_target.to_string());
    }

    args
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LaunchState {
    pub(crate) gpu_layers: usize,
    pub(crate) moe_offload: bool,
    pub(crate) moe_cache_mib: usize,
    pub(crate) moe_cache_host_mib: usize,
    pub(crate) moe_cache_cpu_share: f32,
}

#[cfg(test)]
type OomRespawnLog = Arc<Mutex<Vec<LaunchState>>>;

/// `llama-server` (tensor-level MoE offload: `-ot "\.ffn_.*_exps\.=CPU"`, isteğe bağlı
/// `--moe-cache-mib` / `--moe-cache-host-mib` / `--moe-cache-cpu-share`, AVX-512 8+ çekirdek,
/// FlashAttention, Q8_0 KV-Cache ve NVMe `mmap`) yönetimli VeloceRS çıkarım arka ucu.
pub struct LlamaCppManagedBackend {
    config: LlamaCppConfig,
    capabilities: LlamaCppCapabilities,
    external_url_notice: Option<String>,
    base_url: String,
    model_id: String,
    launch_state: Mutex<LaunchState>,
    child: Mutex<Option<Child>>,
    restart_lock: tokio::sync::Mutex<()>,
    nvme_pool: Option<Arc<Mutex<NvmeVirtualRamPool>>>,
    spillover: Option<SpilloverSummary>,
    http: Agent,
    #[cfg(test)]
    test_oom_respawn_log: Option<OomRespawnLog>,
}

fn resolve_llama_server_bin(configured: &str) -> PathBuf {
    if configured == "llama-server"
        && let Some(home) = std::env::var_os("HOME")
    {
        let local_bin = PathBuf::from(home).join(".local/bin/llama-server");
        if local_bin.is_file() {
            return local_bin;
        }
    }
    PathBuf::from(configured)
}

impl LlamaCppManagedBackend {
    fn spawn_child(
        config: &LlamaCppConfig,
        state: LaunchState,
        caps: LlamaCppCapabilities,
    ) -> Result<Child> {
        let cache_plan = ResolvedMoeCachePlan {
            vram_cache_mib: state.moe_cache_mib,
            host_cache_mib: state.moe_cache_host_mib,
            cpu_share: state.moe_cache_cpu_share,
        };
        let args = build_llamacpp_args(
            config,
            state.gpu_layers,
            state.moe_offload,
            cache_plan,
            caps,
        );
        let bin_path = resolve_llama_server_bin(&config.llama_server_bin);
        let mut cmd = Command::new(&bin_path);
        cmd.args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit());

        cmd.spawn().map_err(|err| {
            if err.kind() == std::io::ErrorKind::NotFound {
                anyhow::anyhow!(
                    "'{}' ikili dosyası bulunamadı. Tensor-offload MoE için llama.cpp (`llama-server`) kurun, --llama-url ile çalışan uç nokta verin veya --backend candle / --backend mistralrs kullanın.",
                    bin_path.display()
                )
            } else {
                anyhow::anyhow!("'{}' başlatılamadı: {err}", bin_path.display())
            }
        })
    }

    pub fn spawn_from_config(config: LlamaCppConfig) -> Result<Self> {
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

        let (nvme_pool, spillover) = if let Some(path) = &config.model_path {
            let resolve_safe_budget = || -> Result<u64> {
                if config.plan.is_some() {
                    Ok(detect_safe_physical_budget(config.plan.as_ref())?.total_usable_bytes)
                } else if config.available_ram_bytes.is_some()
                    || config.available_vram_bytes.is_some()
                {
                    let mem = config
                        .available_ram_bytes
                        .map(|avail| crate::profiler::MemoryInfo {
                            total_bytes: avail,
                            available_bytes: avail,
                            used_bytes: 0,
                            total_swap_bytes: 0,
                            free_swap_bytes: 0,
                        });
                    let gpus = config
                        .available_vram_bytes
                        .filter(|&v| v > 0)
                        .map(|v| crate::profiler::GpuInfo {
                            index: 0,
                            name: "configured-gpu".into(),
                            total_vram_bytes: v,
                            free_vram_bytes: v,
                            used_vram_bytes: 0,
                            cuda_driver_version: Some("cuda".into()),
                            free_vram_measured: Some(true),
                        })
                        .into_iter()
                        .collect::<Vec<_>>();
                    Ok(compute_usable_physical_budget(mem.as_ref(), &gpus, None)?
                        .total_usable_bytes)
                } else {
                    Ok(detect_safe_physical_budget(None)?.total_usable_bytes)
                }
            };
            if effective_quota_bytes == 0 {
                let physical_bytes = resolve_safe_budget()?;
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
                let physical_bytes = resolve_safe_budget()
                    .unwrap_or_else(|_| detect_physical_vram_plus_ram_bytes(config.plan.as_ref()));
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

        let is_local = config
            .external_url
            .as_deref()
            .is_none_or(|u| u.contains("://127.0.0.1") || u.contains("://localhost"));
        let mut builder = Agent::config_builder()
            .timeout_connect(Some(Duration::from_secs(30)))
            .timeout_recv_response(Some(Duration::from_secs(600)))
            .timeout_per_read(Some(Duration::from_secs(120)))
            .http_status_as_error(false);
        if is_local {
            builder = builder.proxy(None);
        }
        let http: Agent = builder.build().into();

        let sys_probe = detect_cpu_and_memory().ok();
        let detected_cpu = sys_probe.as_ref().map(|(cpu, _)| cpu);
        let detected_available_ram = config
            .available_ram_bytes
            .or_else(|| sys_probe.as_ref().map(|(_, mem)| mem.available_bytes));

        // Geçersiz veya güvensiz açık değerleri harici URL kullanılsa bile derhal reddet.
        validate_explicit_moe_cache_values(&config, detected_available_ram)?;

        let moe_offload = resolve_moe_cpu_offload(&config);
        let gpu_layers = resolve_llamacpp_gpu_layers(&config, moe_offload);

        if let Some(base_url) = config
            .external_url
            .as_deref()
            .map(|u| u.trim_end_matches('/').to_string())
        {
            let ignored = collect_ignored_external_url_options(&config);
            let external_url_notice = if ignored.is_empty() {
                format!(
                    "Harici llama-server URL'si ({base_url}) kullanılıyor; yerel başlatma/önbellek bayrakları uygulanmaz."
                )
            } else {
                format!(
                    "Harici llama-server URL'si ({base_url}) kullanıldığı için yerel başlatma seçenekleri ({}) uygulanmadı; bu ayarlar harici sunucuda yapılandırılmalıdır.",
                    ignored.join(", ")
                )
            };
            eprintln!("[VeloceRS llama.cpp] Uyarı: {external_url_notice}");

            let capabilities = config.capabilities_override.unwrap_or_default();
            let cache_plan = if config.capabilities_override.is_some() {
                resolve_moe_cache_plan_checked(
                    &config,
                    gpu_layers,
                    moe_offload,
                    &CapabilityProbeOutcome::Probed(capabilities),
                    detected_cpu,
                    detected_available_ram,
                )?
            } else {
                ResolvedMoeCachePlan::default()
            };
            let state = LaunchState {
                gpu_layers,
                moe_offload,
                moe_cache_mib: cache_plan.vram_cache_mib,
                moe_cache_host_mib: cache_plan.host_cache_mib,
                moe_cache_cpu_share: cache_plan.cpu_share,
            };
            let model_id = config.model_id.clone();
            return Ok(Self {
                config,
                capabilities,
                external_url_notice: Some(external_url_notice),
                base_url,
                model_id,
                launch_state: Mutex::new(state),
                child: Mutex::new(None),
                restart_lock: tokio::sync::Mutex::new(()),
                nvme_pool,
                spillover,
                http,
                #[cfg(test)]
                test_oom_respawn_log: None,
            });
        }

        let probe_outcome = if let Some(ref err_msg) = config.capability_probe_error_override {
            CapabilityProbeOutcome::ProbeFailed(err_msg.clone())
        } else if let Some(override_caps) = config.capabilities_override {
            CapabilityProbeOutcome::Probed(override_caps)
        } else {
            let bin_path = resolve_llama_server_bin(&config.llama_server_bin);
            probe_llamacpp_capabilities_result(&bin_path)
        };

        let capabilities = match &probe_outcome {
            CapabilityProbeOutcome::Probed(c) => *c,
            CapabilityProbeOutcome::ProbeFailed(_) => LlamaCppCapabilities::default(),
        };

        let cache_plan = resolve_moe_cache_plan_checked(
            &config,
            gpu_layers,
            moe_offload,
            &probe_outcome,
            detected_cpu,
            detected_available_ram,
        )?;
        let state = LaunchState {
            gpu_layers,
            moe_offload,
            moe_cache_mib: cache_plan.vram_cache_mib,
            moe_cache_host_mib: cache_plan.host_cache_mib,
            moe_cache_cpu_share: cache_plan.cpu_share,
        };

        if moe_offload && gpu_layers > 0 {
            if cache_plan.vram_cache_mib > 0 {
                let host_note = if cache_plan.host_cache_mib > 0 {
                    format!(", host tier {} MiB", cache_plan.host_cache_mib)
                } else {
                    String::new()
                };
                let cpu_note = if cache_plan.cpu_share > 0.0 {
                    format!(", CPU share {:.2}", cache_plan.cpu_share)
                } else {
                    String::new()
                };
                eprintln!(
                    "[VeloceRS llama.cpp MoE] Tensor-level hibrit yerleşim: Attention+KV GPU'da (-ngl {gpu_layers}, -fa on, KV {}), MoE uzmanları CPU+NVMe mmap (-ot {MOE_EXPERTS_CPU_REGEX}) + VRAM uzman önbelleği: {} MiB{host_note}{cpu_note}.",
                    config.kv_cache_type, cache_plan.vram_cache_mib
                );
            } else {
                eprintln!(
                    "[VeloceRS llama.cpp MoE] Tensor-level hibrit yerleşim: Attention+KV GPU'da (-ngl {gpu_layers}, -fa on, KV {}), tüm MoE uzmanları CPU+NVMe mmap üzerinde (-ot {MOE_EXPERTS_CPU_REGEX}).",
                    config.kv_cache_type
                );
            }
        }

        let child = Self::spawn_child(&config, state, capabilities)?;
        let base_url = format!("http://127.0.0.1:{}", config.internal_port);
        let model_id = config.model_id.clone();

        Ok(Self {
            config,
            capabilities,
            external_url_notice: None,
            base_url,
            model_id,
            launch_state: Mutex::new(state),
            child: Mutex::new(Some(child)),
            restart_lock: tokio::sync::Mutex::new(()),
            nvme_pool,
            spillover,
            http,
            #[cfg(test)]
            test_oom_respawn_log: None,
        })
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn is_external_url(&self) -> bool {
        self.external_url_notice.is_some()
    }

    pub fn external_url_notice(&self) -> Option<&str> {
        self.external_url_notice.as_deref()
    }

    pub fn startup_timeout(&self) -> Duration {
        Duration::from_secs(self.config.startup_timeout_secs.max(1))
    }

    pub fn effective_gpu_layers(&self) -> usize {
        self.launch_state.lock().map(|s| s.gpu_layers).unwrap_or(0)
    }

    pub fn moe_cpu_offload_active(&self) -> bool {
        self.launch_state
            .lock()
            .map(|s| s.moe_offload)
            .unwrap_or(false)
    }

    pub fn moe_cache_mib(&self) -> usize {
        self.launch_state
            .lock()
            .map(|s| s.moe_cache_mib)
            .unwrap_or(0)
    }

    pub fn moe_cache_host_mib(&self) -> usize {
        self.launch_state
            .lock()
            .map(|s| s.moe_cache_host_mib)
            .unwrap_or(0)
    }

    pub fn moe_cache_cpu_share(&self) -> f32 {
        self.launch_state
            .lock()
            .map(|s| s.moe_cache_cpu_share)
            .unwrap_or(0.0)
    }

    pub fn spillover_summary(&self) -> Option<&SpilloverSummary> {
        self.spillover.as_ref()
    }

    pub fn pool_telemetry(&self) -> Option<PoolTelemetry> {
        self.nvme_pool
            .as_ref()
            .and_then(|pool| pool.lock().ok().map(|p| p.telemetry()))
    }

    pub async fn wait_until_ready(&self, timeout: Duration) -> Result<()> {
        let deadline = Instant::now() + timeout;
        let health_url = format!("{}/health", self.base_url);
        let models_url = format!("{}/v1/models", self.base_url);

        loop {
            if let Ok(mut guard) = self.child.lock()
                && let Some(child) = guard.as_mut()
                && let Some(status) = child.try_wait()?
            {
                bail!("llama-server alt süreci erken sonlandı (çıkış kodu: {status}).");
            }

            let agent = self.http.clone();
            let h_url = health_url.clone();
            let m_url = models_url.clone();
            let ok = tokio::task::spawn_blocking(move || {
                agent
                    .get(&h_url)
                    .call()
                    .map(|r| r.status().is_success())
                    .unwrap_or(false)
                    || agent
                        .get(&m_url)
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
                    "llama-server {} sn içinde hazır olmadı ({}).",
                    timeout.as_secs(),
                    self.base_url
                );
            }

            tokio::time::sleep(Duration::from_millis(250)).await;
        }
    }

    async fn restart_with_reduced_vram(
        &self,
        failed_state: LaunchState,
        oom_kind: OomKind,
    ) -> Result<bool> {
        let _guard = self.restart_lock.lock().await;

        let current = self.launch_state.lock().map(|s| *s).unwrap_or(failed_state);
        if current != failed_state {
            return Ok(true);
        }

        let Some(next_state) = next_llamacpp_recovery_state(current, oom_kind) else {
            return Ok(false);
        };

        let kind_label = match oom_kind {
            OomKind::HostRam => "Host RAM OOM",
            OomKind::VramOrGeneric => "CUDA/VRAM OOM",
        };
        let cpu_share_note = if next_state.moe_cache_mib > 0 {
            format!(
                "CPU share: {:.2} (ıskalarda CPU/GPU zamanlama oranı; bellek tamponu ayırmaz)",
                next_state.moe_cache_cpu_share
            )
        } else {
            "CPU share: 0.00 (devre dışı — VRAM cache 0 MiB)".to_string()
        };

        eprintln!(
            "[VeloceRS Self-Healing llama.cpp] {kind_label} algılandı; yeni yerleşim: -ngl {} (MoE CPU offload: {}, VRAM cache: {} -> {} MiB, Host cache: {} -> {} MiB, {cpu_share_note})",
            next_state.gpu_layers,
            next_state.moe_offload,
            current.moe_cache_mib,
            next_state.moe_cache_mib,
            current.moe_cache_host_mib,
            next_state.moe_cache_host_mib,
        );

        #[cfg(test)]
        if let Some(log) = &self.test_oom_respawn_log {
            if let Ok(mut g) = self.launch_state.lock() {
                *g = next_state;
            }
            if let Ok(mut vec) = log.lock() {
                vec.push(next_state);
            }
            return Ok(true);
        }

        if self.config.external_url.is_some() {
            return Ok(false);
        }

        if let Ok(mut child_guard) = self.child.lock() {
            if let Some(mut old_child) = child_guard.take() {
                let _ = old_child.kill();
                let _ = old_child.wait();
            }
            let new_child = Self::spawn_child(&self.config, next_state, self.capabilities)?;
            *child_guard = Some(new_child);
        }

        if let Ok(mut g) = self.launch_state.lock() {
            *g = next_state;
        }

        let timeout = self.startup_timeout();
        self.wait_until_ready(timeout).await?;
        Ok(true)
    }

    async fn prewarm_nvme_if_present(&self) -> Result<()> {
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
        Ok(())
    }

    async fn chat(&self, req: &CanonicalRequest) -> Result<CanonicalResponse> {
        self.prewarm_nvme_if_present().await?;
        let payload = canonical_to_openai_json(req, &self.model_id, false);
        let body_str = serde_json::to_string(&payload)?;
        let url = format!("{}/v1/chat/completions", self.base_url);

        let max_attempts = self.config.max_oom_retries.saturating_add(1);
        for attempt in 0..max_attempts {
            let snapshot = self.launch_state.lock().map(|s| *s).unwrap_or(LaunchState {
                gpu_layers: 0,
                moe_offload: true,
                moe_cache_mib: 0,
                moe_cache_host_mib: 0,
                moe_cache_cpu_share: 0.0,
            });
            let agent = self.http.clone();
            let req_url = url.clone();
            let req_body = body_str.clone();

            let (status_code, resp_text) =
                tokio::task::spawn_blocking(move || -> Result<(u16, String)> {
                    let mut resp = agent
                        .post(&req_url)
                        .header("Content-Type", "application/json")
                        .send(req_body.as_bytes())
                        .with_context(|| format!("llama-server isteği başarısız: {req_url}"))?;
                    let code = resp.status().as_u16();
                    let body = resp
                        .body_mut()
                        .read_to_string()
                        .context("llama-server yanıt gövdesi okunamadı")?;
                    Ok((code, body))
                })
                .await
                .context("İstek görevi kesildi")??;

            if !(200..300).contains(&status_code) {
                if let Some(oom_kind) = classify_llamacpp_oom(&resp_text)
                    && attempt + 1 < max_attempts
                    && self.restart_with_reduced_vram(snapshot, oom_kind).await?
                {
                    continue;
                }
                bail!("llama-server HTTP {status_code} hatası döndürdü: {resp_text}");
            }

            let resp_json: Value = serde_json::from_str(&resp_text)
                .context("llama-server yanıtı geçerli JSON değil")?;
            if let Some(err_obj) = resp_json.get("error") {
                let err_str = err_obj.to_string();
                if let Some(oom_kind) = classify_llamacpp_oom(&err_str)
                    && attempt + 1 < max_attempts
                    && self.restart_with_reduced_vram(snapshot, oom_kind).await?
                {
                    continue;
                }
                bail!("llama-server hata döndürdü: {err_str}");
            }

            return openai_json_to_canonical(&resp_json, &self.model_id);
        }

        bail!("llama-server OOM kurtarma denemeleri tükendi.")
    }

    async fn chat_stream(&self, req: &CanonicalRequest) -> Result<mpsc::Receiver<StreamEvent>> {
        self.prewarm_nvme_if_present().await?;
        let payload = canonical_to_openai_json(req, &self.model_id, true);
        let body_str = serde_json::to_string(&payload)?;
        let url = format!("{}/v1/chat/completions", self.base_url);
        let default_model = self.model_id.clone();

        let max_attempts = self.config.max_oom_retries.saturating_add(1);
        for attempt in 0..max_attempts {
            let snapshot = self.launch_state.lock().map(|s| *s).unwrap_or(LaunchState {
                gpu_layers: 0,
                moe_offload: true,
                moe_cache_mib: 0,
                moe_cache_host_mib: 0,
                moe_cache_cpu_share: 0.0,
            });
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
                        .with_context(|| format!("llama-server akış isteği başarısız: {req_url}"))
                })
                .await
                .context("Akış görevi kesildi")??;

            let status_code = open_res.status().as_u16();
            if !(200..300).contains(&status_code) {
                let resp_text = tokio::task::spawn_blocking(move || {
                    open_res.into_body().read_to_string().unwrap_or_default()
                })
                .await
                .unwrap_or_default();

                if let Some(oom_kind) = classify_llamacpp_oom(&resp_text)
                    && attempt + 1 < max_attempts
                    && self.restart_with_reduced_vram(snapshot, oom_kind).await?
                {
                    continue;
                }
                bail!("llama-server HTTP {status_code} hatası döndürdü: {resp_text}");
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
                    match open_res.into_body().read_to_string() {
                        Ok(body) => match serde_json::from_str::<Value>(&body)
                            .context("JSON ayrıştırma hatası")
                            .and_then(|v| openai_json_to_canonical(&v, &fallback_model))
                        {
                            Ok(resp) => {
                                let _ = tx.blocking_send(StreamEvent::Start {
                                    id: resp.id,
                                    model: resp.model,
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
                            .unwrap_or("chatcmpl_llamacpp")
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
                            if let Some(reasoning) = delta
                                .get("reasoning_content")
                                .or_else(|| delta.get("reasoning"))
                                .and_then(Value::as_str)
                                && !reasoning.is_empty()
                                && tx
                                    .blocking_send(StreamEvent::ReasoningDelta(
                                        reasoning.to_string(),
                                    ))
                                    .is_err()
                            {
                                return;
                            }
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

        bail!("llama-server akış OOM kurtarma denemeleri tükendi.")
    }
}

impl Drop for LlamaCppManagedBackend {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.child.lock()
            && let Some(mut child) = guard.take()
        {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl InferenceBackend for LlamaCppManagedBackend {
    fn list_models(&self) -> Vec<String> {
        vec![self.model_id.clone()]
    }

    fn complete<'a>(
        &'a self,
        req: CanonicalRequest,
    ) -> Pin<Box<dyn Future<Output = Result<CanonicalResponse>> + Send + 'a>> {
        Box::pin(async move { self.chat(&req).await })
    }

    fn stream_complete<'a>(
        &'a self,
        req: CanonicalRequest,
    ) -> Pin<Box<dyn Future<Output = Result<mpsc::Receiver<StreamEvent>>> + Send + 'a>> {
        Box::pin(async move { self.chat_stream(&req).await })
    }

    fn pool_telemetry(&self) -> Option<PoolTelemetry> {
        LlamaCppManagedBackend::pool_telemetry(self)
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

    let mut body = serde_json::Map::new();
    body.insert("model".into(), json!(model));
    body.insert("messages".into(), Value::Array(messages));
    body.insert("stream".into(), json!(stream));
    if stream {
        body.insert("stream_options".into(), json!({ "include_usage": true }));
    }
    if let Some(max_tokens) = req.max_tokens {
        body.insert("max_tokens".into(), json!(max_tokens));
    }
    if let Some(temp) = req.temperature {
        body.insert("temperature".into(), json!(temp));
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
        body.insert("tools".into(), Value::Array(tools));
    }
    Value::Object(body)
}

fn openai_json_to_canonical(resp: &Value, default_model: &str) -> Result<CanonicalResponse> {
    let id = resp
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("msg_llamacpp")
        .to_string();
    let model = resp
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(default_model)
        .to_string();

    let choice = resp
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .context("llama-server yanıtında choices[0] bulunamadı")?;

    let message = choice
        .get("message")
        .context("llama-server yanıtında message alanı eksik")?;

    let mut content = Vec::new();
    let main_text = message
        .get("content")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let reasoning_text = message
        .get("reasoning_content")
        .or_else(|| message.get("reasoning"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());

    if let Some(text) = main_text {
        content.push(CanonicalContentBlock::Text(text.to_string()));
    } else if let Some(reasoning) = reasoning_text {
        // gpt-oss-20B gibi reasoning modellerinde max_tokens düşünme aşamasında dolarsa
        // yanıt boş (null) dönmek yerine düşünme içeriğini korur.
        content.push(CanonicalContentBlock::Text(format!(
            "<think>\n{reasoning}\n</think>"
        )));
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
                .unwrap_or("unknown")
                .to_string();
            let raw_args = func
                .and_then(|f| f.get("arguments"))
                .and_then(Value::as_str)
                .unwrap_or("{}");
            let arguments: Value =
                serde_json::from_str(raw_args).unwrap_or_else(|_| Value::String(raw_args.into()));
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

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use axum::Json;
    use axum::Router;
    use axum::http::StatusCode;
    use axum::routing::post;
    use tokio::net::TcpListener;

    use super::*;
    use crate::bridge::{AppState, CanonicalMessage, build_router};

    #[test]
    fn build_llamacpp_args_applies_moe_tensor_offload_and_low_vram_kv_quant() {
        // 4 GiB VRAM + Qwen3-Coder-30B-A3B MoE -> -ngl 99 + -ot "\.ffn_.*_exps\.=CPU" + -fa on + -ctk q8_0 -ctv q8_0
        let mut moe_cfg =
            LlamaCppConfig::with_defaults("unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_M");
        moe_cfg.available_vram_bytes = Some(4 * 1024 * 1024 * 1024);
        let offload = resolve_moe_cpu_offload(&moe_cfg);
        let ngl = resolve_llamacpp_gpu_layers(&moe_cfg, offload);
        assert!(offload);
        assert_eq!(ngl, 99);

        let args = build_llamacpp_args(
            &moe_cfg,
            ngl,
            offload,
            ResolvedMoeCachePlan::default(),
            LlamaCppCapabilities::default(),
        );
        assert!(args.contains(&"--jinja".to_string()));
        assert!(args.contains(&"-ot".to_string()));
        assert!(args.contains(&MOE_EXPERTS_CPU_REGEX.to_string()));
        assert!(args.contains(&"-fa".to_string()));
        assert!(args.contains(&"-ctk".to_string()));
        assert!(args.contains(&"q8_0".to_string()));
        assert!(args.contains(&"-hf".to_string()));

        // 4 GiB VRAM + Dense model -> offload yok, güvenli -ngl 8
        let mut dense_cfg = LlamaCppConfig::with_defaults("Qwen/Qwen3-14B");
        dense_cfg.available_vram_bytes = Some(4 * 1024 * 1024 * 1024);
        dense_cfg.model_path = Some(PathBuf::from("/tmp/qwen3-14b-q4_k_m.gguf"));
        let dense_offload = resolve_moe_cpu_offload(&dense_cfg);
        let dense_ngl = resolve_llamacpp_gpu_layers(&dense_cfg, dense_offload);
        assert!(!dense_offload);
        assert_eq!(dense_ngl, LOW_VRAM_DENSE_SAFE_NGL);
        let dense_args = build_llamacpp_args(
            &dense_cfg,
            dense_ngl,
            dense_offload,
            ResolvedMoeCachePlan::default(),
            LlamaCppCapabilities::default(),
        );
        assert!(!dense_args.contains(&"-ot".to_string()));
        assert!(dense_args.contains(&"-m".to_string()));
    }

    #[test]
    fn parse_llamacpp_capabilities_detects_moe_cache_flags() {
        let modern_help = "\
--moe-cache-mib N          GPU cache size in MiB
--moe-cache-host-mib N     host RAM tier in MiB
--moe-cache-cpu-share F    share of misses on CPU
--moe-cache-fit            auto fit MoE cache
";
        let caps = parse_llamacpp_capabilities(modern_help);
        assert!(caps.moe_cache_mib);
        assert!(caps.moe_cache_host_mib);
        assert!(caps.moe_cache_cpu_share);
        assert!(caps.moe_cache_fit);

        let old_caps = parse_llamacpp_capabilities("-ngl N\n-ot pattern=type\n");
        assert!(!old_caps.moe_cache_mib);
        assert!(!old_caps.moe_cache_host_mib);
        assert!(!old_caps.moe_cache_cpu_share);
        assert!(!old_caps.moe_cache_fit);

        // Virgülle ayrılmış takma ad (alias) ve `=VALUE` biçimi de desteklenmeli.
        let alias_caps = parse_llamacpp_capabilities(
            "  -m, --moe-cache-mib=N\tGPU cache size\n  --moe-cache-fit\tauto\n",
        );
        assert!(alias_caps.moe_cache_mib);
        assert!(alias_caps.moe_cache_fit);
        assert!(!alias_caps.moe_cache_host_mib);
        assert!(!alias_caps.moe_cache_cpu_share);
    }

    #[test]
    fn parse_llamacpp_capabilities_ignores_flags_in_descriptions_and_prose() {
        let deceptive_help = "\
Note: --moe-cache-mib and --moe-cache-fit are optional in newer forks.
--other-flag N   use with --moe-cache-mib, --moe-cache-host-mib, --moe-cache-cpu-share and --moe-cache-fit
                 --moe-cache-host-mib, --moe-cache-fit (wrapped continuation)
\t--moe-cache-cpu-share F  tab-indented description
--single-space N (see --moe-cache-mib, --moe-cache-fit)
--moe-cache-mib-extra N   not the real flag
--moe-cache-fit-v2        not the real flag
";
        let caps = parse_llamacpp_capabilities(deceptive_help);
        assert!(!caps.moe_cache_mib);
        assert!(!caps.moe_cache_host_mib);
        assert!(!caps.moe_cache_cpu_share);
        assert!(!caps.moe_cache_fit);
    }

    #[cfg(unix)]
    fn write_temp_probe_script(tag: &str, body: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "velocers_llama_probe_{tag}_{}_{nanos}.sh",
            std::process::id()
        ));
        std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path
    }

    #[cfg(unix)]
    #[test]
    fn probe_llamacpp_capabilities_rejects_nonzero_exit_even_with_flag_output() {
        let script = write_temp_probe_script(
            "nonzero",
            "printf '%s\\n' '--host H  bind' '--moe-cache-mib N  cache'\nexit 1",
        );
        let outcome = probe_llamacpp_capabilities_with_timeout(&script, Duration::from_secs(2));
        let _ = std::fs::remove_file(&script);
        match outcome {
            CapabilityProbeOutcome::ProbeFailed(msg) => {
                assert!(
                    msg.contains("çıkış koduyla"),
                    "Hata mesajı çıkış kodunu belirtmeli: {msg}"
                );
            }
            other => panic!("Sıfır olmayan çıkışta ProbeFailed bekleniyordu, gelen: {other:?}"),
        }

        // Geriye dönük yardımcı da tüm yetenekleri false döndürmeli.
        let script2 = write_temp_probe_script(
            "nonzero_helper",
            "printf '%s\\n' '--moe-cache-mib N  cache'\nexit 2",
        );
        let fallback_caps = probe_llamacpp_capabilities(&script2);
        let _ = std::fs::remove_file(&script2);
        assert_eq!(fallback_caps, LlamaCppCapabilities::default());
    }

    #[cfg(unix)]
    #[test]
    fn probe_llamacpp_capabilities_enforces_timeout_and_returns_probe_failed() {
        let script = write_temp_probe_script("timeout", "sleep 10");
        let start = Instant::now();
        let outcome = probe_llamacpp_capabilities_with_timeout(&script, Duration::from_millis(150));
        let elapsed = start.elapsed();
        let _ = std::fs::remove_file(&script);

        assert!(
            elapsed < Duration::from_secs(3),
            "Zaman aşımı çalışmadı, geçen süre: {elapsed:?}"
        );
        match outcome {
            CapabilityProbeOutcome::ProbeFailed(msg) => {
                assert!(
                    msg.contains("zaman aşımı"),
                    "Hata mesajı zaman aşımını belirtmeli: {msg}"
                );
            }
            other => panic!("Zaman aşımında ProbeFailed bekleniyordu, gelen: {other:?}"),
        }
    }

    #[test]
    fn build_llamacpp_args_calibrates_moe_cache_vram_cpu_share_and_host_tier() {
        let caps = LlamaCppCapabilities {
            moe_cache_mib: true,
            moe_cache_host_mib: true,
            moe_cache_cpu_share: true,
            moe_cache_fit: true,
        };

        // 1. 4 GiB VRAM + gpt-oss-20b (32 GiB RAM'e sığar) -> VRAM cache + CPU share, host tier yok
        let mut cfg_20b = LlamaCppConfig::with_defaults("ggml-org/gpt-oss-20b-GGUF");
        cfg_20b.available_vram_bytes = Some(4 * 1024 * 1024 * 1024);
        cfg_20b.available_ram_bytes = Some(32 * 1024 * 1024 * 1024);
        let plan_20b = resolve_moe_cache_plan(&cfg_20b, 99, true, caps);
        assert_eq!(plan_20b.vram_cache_mib, 1280);
        assert_eq!(plan_20b.host_cache_mib, 0);
        assert!(plan_20b.cpu_share > 0.0);

        let args_20b = build_llamacpp_args(&cfg_20b, 99, true, plan_20b, caps);
        assert!(
            args_20b
                .windows(2)
                .any(|w| w == ["--moe-cache-mib", "1280"])
        );
        assert!(args_20b.iter().any(|a| a == "--moe-cache-cpu-share"));
        assert!(!args_20b.iter().any(|a| a == "--moe-cache-host-mib"));

        // 2. Eski llama-server (destek yok) -> hiçbir --moe-cache-* bayrağı eklenmez
        let old_plan = resolve_moe_cache_plan(&cfg_20b, 99, true, LlamaCppCapabilities::default());
        assert_eq!(old_plan.vram_cache_mib, 0);
        let old_args = build_llamacpp_args(
            &cfg_20b,
            99,
            true,
            old_plan,
            LlamaCppCapabilities::default(),
        );
        assert!(!old_args.iter().any(|a| a.starts_with("--moe-cache")));

        // 3. Explicit --moe-cache-mib 0 -> tamamen kapatılır
        let mut disabled_cfg = cfg_20b.clone();
        disabled_cfg.moe_cache_mib = Some(0);
        let disabled_plan = resolve_moe_cache_plan(&disabled_cfg, 99, true, caps);
        assert_eq!(disabled_plan.vram_cache_mib, 0);
        let disabled_args = build_llamacpp_args(&disabled_cfg, 99, true, disabled_plan, caps);
        assert!(!disabled_args.iter().any(|a| a.starts_with("--moe-cache")));

        // 4. RAM'i aşan 80B model (sentetik AllocationPlan ile) -> --moe-cache-host-mib devreye girer
        let mut cfg_80b = LlamaCppConfig::with_defaults("Qwen/Qwen3-Next-80B-A3B-Instruct-GGUF");
        cfg_80b.available_vram_bytes = Some(4 * 1024 * 1024 * 1024);
        cfg_80b.available_ram_bytes = Some(32 * 1024 * 1024 * 1024);
        let hw_profile = crate::profiler::HardwareProfile {
            timestamp_unix_secs: 0,
            cpu: crate::profiler::CpuInfo {
                brand: "Test".into(),
                arch: "x86_64".into(),
                physical_cores: 8,
                logical_cores: 16,
                base_frequency_mhz: 2600,
                has_avx2: true,
                has_avx512f: true,
                has_neon: false,
            },
            memory: crate::profiler::MemoryInfo {
                total_bytes: 32 * 1024 * 1024 * 1024,
                available_bytes: 24 * 1024 * 1024 * 1024,
                used_bytes: 8 * 1024 * 1024 * 1024,
                total_swap_bytes: 0,
                free_swap_bytes: 0,
            },
            gpus: Vec::new(),
            gpu_fallback_reason: None,
            disk: crate::profiler::DiskBenchmark {
                target_path: PathBuf::from("/tmp"),
                mount_point: None,
                file_system: None,
                disk_kind: None,
                total_space_bytes: Some(200 * 1_000_000_000),
                available_space_bytes: Some(100 * 1_000_000_000),
                test_file_size_bytes: 0,
                sequential_block_size_bytes: 256 * 1024,
                random_block_size_bytes: 4096,
                direct_io_used: true,
                fallback_note: None,
                sequential_write_mb_s: None,
                sequential_read_mb_s: 4500.0,
                random_read_mb_s: 300.0,
                tier: crate::profiler::DiskTier::Gen4PlusNvme,
            },
        };
        let prefs = crate::planner::UserPreferences {
            modality: crate::planner::Modality::TextAndCode,
            nvme_quota_gb: 60,
            agent: crate::planner::AgentTarget::JCode,
        };
        let mut plan = crate::planner::allocator::select_best_model(&hw_profile, &prefs).unwrap();
        plan.summary.vram_used_gib = 2.0;
        plan.summary.ram_used_gib = 22.0;
        plan.summary.nvme_used_gib = 24.0; // toplam 48 GiB > 32 GiB * 0.75
        cfg_80b.plan = Some(plan);

        let plan_80b = resolve_moe_cache_plan(&cfg_80b, 99, true, caps);
        assert!(plan_80b.vram_cache_mib >= MIN_AUTO_MOE_CACHE_MIB);
        assert!(plan_80b.host_cache_mib >= MIN_AUTO_HOST_CACHE_MIB);
        let args_80b = build_llamacpp_args(&cfg_80b, 99, true, plan_80b, caps);
        assert!(args_80b.iter().any(|a| a == "--moe-cache-host-mib"));
    }

    #[test]
    fn oom_recovery_shrinks_moe_cache_mib_before_reducing_ngl() {
        assert_eq!(
            next_llamacpp_recovery_with_cache(99, true, 1024),
            Some((99, true, 512))
        );
        assert_eq!(
            next_llamacpp_recovery_with_cache(99, true, 512),
            Some((99, true, 256))
        );
        assert_eq!(
            next_llamacpp_recovery_with_cache(99, true, 256),
            Some((99, true, 0))
        );
        assert_eq!(
            next_llamacpp_recovery_with_cache(99, false, 0),
            Some((99, true, 0))
        );
        assert_eq!(
            next_llamacpp_recovery_with_cache(99, true, 0),
            Some((16, true, 0))
        );
        assert_eq!(next_llamacpp_recovery_with_cache(0, true, 0), None);
    }

    fn make_48gib_plan_with_total_32gib_ram() -> crate::planner::allocator::AllocationPlan {
        let hw_profile = crate::profiler::HardwareProfile {
            timestamp_unix_secs: 0,
            cpu: crate::profiler::CpuInfo {
                brand: "Test".into(),
                arch: "x86_64".into(),
                physical_cores: 8,
                logical_cores: 16,
                base_frequency_mhz: 2600,
                has_avx2: true,
                has_avx512f: true,
                has_neon: false,
            },
            memory: crate::profiler::MemoryInfo {
                total_bytes: 32 * 1024 * 1024 * 1024,
                available_bytes: 6 * 1024 * 1024 * 1024,
                used_bytes: 26 * 1024 * 1024 * 1024,
                total_swap_bytes: 0,
                free_swap_bytes: 0,
            },
            gpus: Vec::new(),
            gpu_fallback_reason: None,
            disk: crate::profiler::DiskBenchmark {
                target_path: PathBuf::from("/tmp"),
                mount_point: None,
                file_system: None,
                disk_kind: None,
                total_space_bytes: Some(200 * 1_000_000_000),
                available_space_bytes: Some(100 * 1_000_000_000),
                test_file_size_bytes: 0,
                sequential_block_size_bytes: 256 * 1024,
                random_block_size_bytes: 4096,
                direct_io_used: true,
                fallback_note: None,
                sequential_write_mb_s: None,
                sequential_read_mb_s: 4500.0,
                random_read_mb_s: 300.0,
                tier: crate::profiler::DiskTier::Gen4PlusNvme,
            },
        };
        let prefs = crate::planner::UserPreferences {
            modality: crate::planner::Modality::TextAndCode,
            nvme_quota_gb: 60,
            agent: crate::planner::AgentTarget::JCode,
        };
        let mut plan = crate::planner::allocator::select_best_model(&hw_profile, &prefs).unwrap();
        plan.summary.vram_used_gib = 2.0;
        plan.summary.ram_used_gib = 22.0;
        plan.summary.nvme_used_gib = 24.0; // toplam 48 GiB
        plan
    }

    #[test]
    fn auto_host_cache_respects_available_ram_when_much_lower_than_total_ram() {
        let caps = LlamaCppCapabilities {
            moe_cache_mib: true,
            moe_cache_host_mib: true,
            moe_cache_cpu_share: true,
            moe_cache_fit: true,
        };
        let cpu = CpuInfo {
            brand: "Test".into(),
            arch: "x86_64".into(),
            physical_cores: 8,
            logical_cores: 16,
            base_frequency_mhz: 2600,
            has_avx2: true,
            has_avx512f: true,
            has_neon: false,
        };

        // 32 GiB toplam RAM'li sistemde yalnızca 6 GiB (6144 MiB) kullanılabilir RAM var.
        let mut cfg = LlamaCppConfig::with_defaults("Qwen/Qwen3-Next-80B-A3B-Instruct-GGUF");
        cfg.available_vram_bytes = Some(4 * 1024 * 1024 * 1024);
        cfg.available_ram_bytes = Some(6 * 1024 * 1024 * 1024);
        cfg.plan = Some(make_48gib_plan_with_total_32gib_ram());

        let plan_6gib = resolve_moe_cache_plan_with_system(
            &cfg,
            99,
            true,
            caps,
            Some(&cpu),
            cfg.available_ram_bytes,
        );
        assert!(plan_6gib.vram_cache_mib >= MIN_AUTO_MOE_CACHE_MIB);
        assert_eq!(plan_6gib.host_cache_mib, 4096);
        assert!(
            plan_6gib.host_cache_mib < 6 * 1024,
            "Host cache ({} MiB) kullanılabilir 6 GiB RAM'i aşmamalı",
            plan_6gib.host_cache_mib
        );

        // Kullanılabilir RAM yalnızca 2 GiB (2048 MiB) ise aşırı taahhüt önlenip 0 dönmeli.
        cfg.available_ram_bytes = Some(2 * 1024 * 1024 * 1024);
        let plan_2gib = resolve_moe_cache_plan_with_system(
            &cfg,
            99,
            true,
            caps,
            Some(&cpu),
            cfg.available_ram_bytes,
        );
        assert_eq!(plan_2gib.host_cache_mib, 0);
    }

    #[test]
    fn auto_host_cache_disables_safely_when_available_ram_is_unknown() {
        let caps = LlamaCppCapabilities {
            moe_cache_mib: true,
            moe_cache_host_mib: true,
            moe_cache_cpu_share: true,
            moe_cache_fit: true,
        };
        let mut cfg = LlamaCppConfig::with_defaults("Qwen/Qwen3-Next-80B-A3B-Instruct-GGUF");
        cfg.available_vram_bytes = Some(4 * 1024 * 1024 * 1024);
        cfg.available_ram_bytes = None;
        cfg.plan = Some(make_48gib_plan_with_total_32gib_ram());

        let unknown_plan = resolve_moe_cache_plan_with_system(&cfg, 99, true, caps, None, None);
        assert!(unknown_plan.vram_cache_mib >= MIN_AUTO_MOE_CACHE_MIB);
        assert_eq!(
            unknown_plan.host_cache_mib, 0,
            "Kullanılabilir RAM belirlenemiyorsa host cache 0 olmalı"
        );

        let zero_plan = resolve_moe_cache_plan_with_system(&cfg, 99, true, caps, None, Some(0));
        assert_eq!(zero_plan.host_cache_mib, 0);
    }

    #[test]
    fn oom_recovery_reduces_host_cache_independently_and_progresses_measurably() {
        let start = LaunchState {
            gpu_layers: 99,
            moe_offload: true,
            moe_cache_mib: 1280,
            moe_cache_host_mib: 8192,
            moe_cache_cpu_share: 0.50,
        };

        // 1. CUDA/Genel OOM: VRAM ve Host cache birlikte ama kademeli azalır (host 8192->0 sıçramaz).
        let s1 = next_llamacpp_recovery_state(start, OomKind::VramOrGeneric).unwrap();
        assert_eq!(s1.moe_cache_mib, 640);
        assert_eq!(s1.moe_cache_host_mib, 4096);
        assert!((s1.moe_cache_cpu_share - 0.50).abs() < f32::EPSILON);

        let s2 = next_llamacpp_recovery_state(s1, OomKind::VramOrGeneric).unwrap();
        assert_eq!(s2.moe_cache_mib, 320);
        assert_eq!(s2.moe_cache_host_mib, 2048);
        assert!((s2.moe_cache_cpu_share - 0.50).abs() < f32::EPSILON);

        let s3 = next_llamacpp_recovery_state(s2, OomKind::VramOrGeneric).unwrap();
        assert_eq!(s3.moe_cache_mib, 0);
        assert_eq!(s3.moe_cache_host_mib, 0);
        assert_eq!(s3.moe_cache_cpu_share, 0.0);

        let s4 = next_llamacpp_recovery_state(s3, OomKind::VramOrGeneric).unwrap();
        assert_eq!(s4.gpu_layers, 16);

        // 2. Host RAM OOM: yalnızca host cache kademeli düşer, VRAM cache ve CPU share korunur.
        let h1 = next_llamacpp_recovery_state(start, OomKind::HostRam).unwrap();
        assert_eq!(h1.moe_cache_mib, 1280);
        assert_eq!(h1.moe_cache_host_mib, 4096);
        assert!((h1.moe_cache_cpu_share - 0.50).abs() < f32::EPSILON);

        let h2 = next_llamacpp_recovery_state(h1, OomKind::HostRam).unwrap();
        assert_eq!(h2.moe_cache_mib, 1280);
        assert_eq!(h2.moe_cache_host_mib, 2048);

        let h3 = next_llamacpp_recovery_state(h2, OomKind::HostRam).unwrap();
        assert_eq!(h3.moe_cache_mib, 1280);
        assert_eq!(h3.moe_cache_host_mib, 1024);

        let h4 = next_llamacpp_recovery_state(h3, OomKind::HostRam).unwrap();
        assert_eq!(h4.moe_cache_mib, 1280);
        assert_eq!(h4.moe_cache_host_mib, 0);
    }

    #[tokio::test]
    async fn llamacpp_oom_retry_respects_max_retries_and_steps_down_host_and_vram_caches() {
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_clone = Arc::clone(&calls);

        let app = Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let c = Arc::clone(&calls_clone);
                async move {
                    c.fetch_add(1, Ordering::SeqCst);
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(json!({
                            "error": { "message": "ggml_backend_cuda_buffer_type_alloc_buffer: CUDA out of memory" }
                        })),
                    )
                }
            }),
        );

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let respawn_log = Arc::new(Mutex::new(Vec::new()));
        let mut cfg = LlamaCppConfig::with_defaults("Qwen/Qwen3-Next-80B-A3B-Instruct-GGUF");
        cfg.external_url = Some(format!("http://{addr}"));
        cfg.available_vram_bytes = Some(4 * 1024 * 1024 * 1024);
        cfg.available_ram_bytes = Some(16 * 1024 * 1024 * 1024);
        cfg.moe_cpu_offload = Some(true);
        cfg.gpu_layers = Some(99);
        cfg.moe_cache_mib = Some(1280);
        cfg.moe_cache_host_mib = Some(8192);
        cfg.moe_cache_cpu_share = Some(0.50);
        cfg.capabilities_override = Some(LlamaCppCapabilities {
            moe_cache_mib: true,
            moe_cache_host_mib: true,
            moe_cache_cpu_share: true,
            moe_cache_fit: true,
        });
        cfg.max_oom_retries = 2;

        let mut backend = LlamaCppManagedBackend::spawn_from_config(cfg).unwrap();
        backend.test_oom_respawn_log = Some(Arc::clone(&respawn_log));

        let req = CanonicalRequest {
            model: "Qwen/Qwen3-Next-80B-A3B-Instruct-GGUF".into(),
            messages: vec![CanonicalMessage {
                role: CanonicalRole::User,
                content: vec![CanonicalContentBlock::Text("Test".into())],
            }],
            tools: Vec::new(),
            max_tokens: Some(16),
            temperature: Some(0.0),
            stream: false,
        };

        // 1 ilk deneme + 2 retry = 3 toplam HTTP denemesi; ardından hata dönmeli.
        assert!(backend.complete(req).await.is_err());
        assert_eq!(calls.load(Ordering::SeqCst), 3);

        let log = respawn_log.lock().unwrap().clone();
        assert_eq!(log.len(), 2, "max_oom_retries=2 sınırına kesin uyulmalı");
        assert_eq!(log[0].moe_cache_mib, 640);
        assert_eq!(log[0].moe_cache_host_mib, 4096);
        assert_eq!(log[1].moe_cache_mib, 320);
        assert_eq!(log[1].moe_cache_host_mib, 2048);
    }

    #[test]
    fn moe_cache_capability_matrix_and_probe_failure_are_explicit() {
        let full_caps = CapabilityProbeOutcome::Probed(LlamaCppCapabilities {
            moe_cache_mib: true,
            moe_cache_host_mib: true,
            moe_cache_cpu_share: true,
            moe_cache_fit: true,
        });
        let old_caps = CapabilityProbeOutcome::Probed(LlamaCppCapabilities::default());
        let partial_caps = CapabilityProbeOutcome::Probed(LlamaCppCapabilities {
            moe_cache_mib: true,
            moe_cache_host_mib: false,
            moe_cache_cpu_share: true,
            moe_cache_fit: false,
        });
        let probe_err =
            CapabilityProbeOutcome::ProbeFailed("'llama-server --help' failed".to_string());

        let mut cfg = LlamaCppConfig::with_defaults("ggml-org/gpt-oss-20b-GGUF");
        cfg.available_vram_bytes = Some(4 * 1024 * 1024 * 1024);
        cfg.available_ram_bytes = Some(16 * 1024 * 1024 * 1024);
        cfg.moe_cache_mib = Some(1024);
        cfg.moe_cache_host_mib = Some(2048);
        cfg.moe_cache_cpu_share = Some(0.40);

        // 1. Desteklenen sunucu -> tüm açık seçenekler kabul edilir.
        let ok_plan = resolve_moe_cache_plan_checked(
            &cfg,
            99,
            true,
            &full_caps,
            None,
            cfg.available_ram_bytes,
        )
        .unwrap();
        assert_eq!(ok_plan.vram_cache_mib, 1024);
        assert_eq!(ok_plan.host_cache_mib, 2048);
        assert!((ok_plan.cpu_share - 0.40).abs() < f32::EPSILON);

        // 2. Eski sunucu -> açık bayraklar sessizce atılmaz, hata verir.
        let old_err = resolve_moe_cache_plan_checked(
            &cfg,
            99,
            true,
            &old_caps,
            None,
            cfg.available_ram_bytes,
        )
        .unwrap_err()
        .to_string();
        assert!(old_err.contains("--moe-cache-mib"));
        assert!(old_err.contains("--moe-cache-host-mib"));
        assert!(old_err.contains("--moe-cache-cpu-share"));

        // Açık bayrak yokken eski sunucuda sessiz çökme olmadan otomatik cache 0 olur.
        let auto_cfg = {
            let mut c = cfg.clone();
            c.moe_cache_mib = None;
            c.moe_cache_host_mib = None;
            c.moe_cache_cpu_share = None;
            c
        };
        let auto_old = resolve_moe_cache_plan_checked(
            &auto_cfg,
            99,
            true,
            &old_caps,
            None,
            auto_cfg.available_ram_bytes,
        )
        .unwrap();
        assert_eq!(auto_old, ResolvedMoeCachePlan::default());

        // 3. Kısmi özellik desteği -> host cache reddedilir, vram+cpu_share kabul edilir.
        let partial_err = resolve_moe_cache_plan_checked(
            &cfg,
            99,
            true,
            &partial_caps,
            None,
            cfg.available_ram_bytes,
        )
        .unwrap_err()
        .to_string();
        assert!(partial_err.contains("--moe-cache-host-mib"));

        let partial_ok_cfg = {
            let mut c = cfg.clone();
            c.moe_cache_host_mib = None;
            c
        };
        let partial_ok = resolve_moe_cache_plan_checked(
            &partial_ok_cfg,
            99,
            true,
            &partial_caps,
            None,
            partial_ok_cfg.available_ram_bytes,
        )
        .unwrap();
        assert_eq!(partial_ok.vram_cache_mib, 1024);
        assert_eq!(partial_ok.host_cache_mib, 0);
        assert!((partial_ok.cpu_share - 0.40).abs() < f32::EPSILON);

        // 4. Başarısız --help sorgusu -> açık bayrak varken hata, otomatikte 0 güvenli geri dönüş.
        assert!(
            resolve_moe_cache_plan_checked(
                &cfg,
                99,
                true,
                &probe_err,
                None,
                cfg.available_ram_bytes
            )
            .is_err()
        );
        let auto_probe_fail = resolve_moe_cache_plan_checked(
            &auto_cfg,
            99,
            true,
            &probe_err,
            None,
            auto_cfg.available_ram_bytes,
        )
        .unwrap();
        assert_eq!(auto_probe_fail, ResolvedMoeCachePlan::default());

        // Gerçek olmayan ikili yolu ProbeFailed döndürür.
        assert!(matches!(
            probe_llamacpp_capabilities_result(Path::new("/nonexistent/velocers-no-such-llama")),
            CapabilityProbeOutcome::ProbeFailed(_)
        ));
    }

    #[test]
    fn moe_cache_explicit_zero_dependencies_and_invalid_ranges_are_rejected() {
        let full_caps = CapabilityProbeOutcome::Probed(LlamaCppCapabilities {
            moe_cache_mib: true,
            moe_cache_host_mib: true,
            moe_cache_cpu_share: true,
            moe_cache_fit: true,
        });

        let mut base = LlamaCppConfig::with_defaults("ggml-org/gpt-oss-20b-GGUF");
        base.available_vram_bytes = Some(4 * 1024 * 1024 * 1024);
        base.available_ram_bytes = Some(16 * 1024 * 1024 * 1024);

        // 1. Açık 0 semantiği.
        let mut vram_zero = base.clone();
        vram_zero.moe_cache_mib = Some(0);
        assert_eq!(
            resolve_moe_cache_plan_checked(
                &vram_zero,
                99,
                true,
                &full_caps,
                None,
                base.available_ram_bytes
            )
            .unwrap(),
            ResolvedMoeCachePlan::default()
        );

        let mut host_zero = base.clone();
        host_zero.moe_cache_mib = Some(1024);
        host_zero.moe_cache_host_mib = Some(0);
        host_zero.moe_cache_cpu_share = Some(0.35);
        let hz = resolve_moe_cache_plan_checked(
            &host_zero,
            99,
            true,
            &full_caps,
            None,
            base.available_ram_bytes,
        )
        .unwrap();
        assert_eq!(hz.vram_cache_mib, 1024);
        assert_eq!(hz.host_cache_mib, 0);
        assert!((hz.cpu_share - 0.35).abs() < f32::EPSILON);

        let mut cpu_zero = base.clone();
        cpu_zero.moe_cache_mib = Some(1024);
        cpu_zero.moe_cache_cpu_share = Some(0.0);
        let cz = resolve_moe_cache_plan_checked(
            &cpu_zero,
            99,
            true,
            &full_caps,
            None,
            base.available_ram_bytes,
        )
        .unwrap();
        assert_eq!(cz.vram_cache_mib, 1024);
        assert_eq!(cz.cpu_share, 0.0);

        // 2. --moe-cache-mib 0 ile host cache / cpu share bağımlılığı reddedilir.
        let mut dep_host = base.clone();
        dep_host.moe_cache_mib = Some(0);
        dep_host.moe_cache_host_mib = Some(2048);
        assert!(
            resolve_moe_cache_plan_checked(
                &dep_host,
                99,
                true,
                &full_caps,
                None,
                base.available_ram_bytes
            )
            .is_err()
        );
        let mut dep_cpu = base.clone();
        dep_cpu.moe_cache_mib = Some(0);
        dep_cpu.moe_cache_cpu_share = Some(0.5);
        assert!(
            resolve_moe_cache_plan_checked(
                &dep_cpu,
                99,
                true,
                &full_caps,
                None,
                base.available_ram_bytes
            )
            .is_err()
        );

        // 3. Otomatik VRAM cache 0 çıktığında açık host/cpu share sessizce atılmaz, reddedilir.
        let mut tight_vram = base.clone();
        tight_vram.available_vram_bytes = Some(2048 * 1024 * 1024);
        tight_vram.moe_cache_host_mib = Some(2048);
        assert!(
            resolve_moe_cache_plan_checked(
                &tight_vram,
                99,
                true,
                &full_caps,
                None,
                base.available_ram_bytes
            )
            .is_err()
        );

        // 4. GPU katmanı 0 veya MoE offload false iken açık cache bayrağı reddedilir.
        let mut active_cache = base.clone();
        active_cache.moe_cache_mib = Some(1024);
        assert!(
            resolve_moe_cache_plan_checked(
                &active_cache,
                0,
                true,
                &full_caps,
                None,
                base.available_ram_bytes
            )
            .is_err()
        );
        assert!(
            resolve_moe_cache_plan_checked(
                &active_cache,
                99,
                false,
                &full_caps,
                None,
                base.available_ram_bytes
            )
            .is_err()
        );

        // 5. Geçersiz / güvensiz sayısal aralıklar sessizce clamp edilmeden reddedilir.
        for bad_share in [-0.1_f32, 1.2, f32::NAN, f32::INFINITY] {
            let mut c = base.clone();
            c.moe_cache_cpu_share = Some(bad_share);
            assert!(
                validate_explicit_moe_cache_values(&c, base.available_ram_bytes).is_err(),
                "bad cpu share {bad_share} should fail"
            );
        }
        let mut vram_over = base.clone();
        vram_over.moe_cache_mib = Some(4096); // == 4 GiB VRAM
        assert!(validate_explicit_moe_cache_values(&vram_over, base.available_ram_bytes).is_err());

        let mut host_over = base.clone();
        host_over.moe_cache_host_mib = Some(16 * 1024); // == 16 GiB RAM
        assert!(validate_explicit_moe_cache_values(&host_over, base.available_ram_bytes).is_err());
    }

    #[test]
    fn external_url_reports_ignored_local_options_and_still_rejects_invalid_ranges() {
        let mut cfg = LlamaCppConfig::with_defaults("ggml-org/gpt-oss-20b-GGUF");
        cfg.external_url = Some("http://127.0.0.1:9999".into());
        cfg.available_vram_bytes = Some(4 * 1024 * 1024 * 1024);
        cfg.available_ram_bytes = Some(16 * 1024 * 1024 * 1024);
        cfg.moe_cache_mib = Some(1024);
        cfg.moe_cache_host_mib = Some(2048);
        cfg.gpu_layers = Some(24);

        let backend = LlamaCppManagedBackend::spawn_from_config(cfg.clone()).unwrap();
        assert!(backend.is_external_url());
        let notice = backend.external_url_notice().unwrap();
        assert!(notice.contains("http://127.0.0.1:9999"));
        assert!(notice.contains("--moe-cache-mib"));
        assert!(notice.contains("--moe-cache-host-mib"));
        assert!(notice.contains("--gpu-layers"));

        // Harici URL kullanılsa bile geçersiz aralık yine reddedilir.
        cfg.moe_cache_cpu_share = Some(1.5);
        assert!(LlamaCppManagedBackend::spawn_from_config(cfg).is_err());
    }

    #[tokio::test]
    async fn llamacpp_self_healing_oom_enables_moe_offload_and_reduces_ngl() {
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_clone = Arc::clone(&calls);

        let app = Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let c = Arc::clone(&calls_clone);
                async move {
                    let n = c.fetch_add(1, Ordering::SeqCst);
                    if n < 2 {
                        (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            Json(json!({
                                "error": { "message": "ggml_backend_cuda_buffer_type_alloc_buffer: CUDA out of memory" }
                            })),
                        )
                    } else {
                        (
                            StatusCode::OK,
                            Json(json!({
                                "id": "chatcmpl_recovered",
                                "model": "gpt-oss-20b",
                                "choices": [{
                                    "index": 0,
                                    "message": { "role": "assistant", "content": "Kurtarıldı!" },
                                    "finish_reason": "stop"
                                }],
                                "usage": { "prompt_tokens": 10, "completion_tokens": 3 }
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

        let respawn_log = Arc::new(Mutex::new(Vec::new()));
        let mut cfg = LlamaCppConfig::with_defaults("gpt-oss-20b");
        cfg.external_url = Some(format!("http://{addr}"));
        cfg.available_vram_bytes = Some(4 * 1024 * 1024 * 1024);
        cfg.moe_cpu_offload = Some(false);
        cfg.gpu_layers = Some(99);

        let mut backend = LlamaCppManagedBackend::spawn_from_config(cfg).unwrap();
        backend.test_oom_respawn_log = Some(Arc::clone(&respawn_log));

        let req = CanonicalRequest {
            model: "gpt-oss-20b".into(),
            messages: vec![CanonicalMessage {
                role: CanonicalRole::User,
                content: vec![CanonicalContentBlock::Text("Test".into())],
            }],
            tools: Vec::new(),
            max_tokens: Some(32),
            temperature: Some(0.0),
            stream: false,
        };

        let resp = backend
            .complete(req)
            .await
            .expect("OOM kurtarma başarılı olmalı");
        match &resp.content[0] {
            CanonicalContentBlock::Text(t) => assert_eq!(t, "Kurtarıldı!"),
            other => panic!("Beklenen metin, gelen: {other:?}"),
        }

        // 1. kurtarma: moe_offload=true (ngl=99), 2. kurtarma: ngl=16 (moe_offload=true)
        let log: Vec<(usize, bool)> = respawn_log
            .lock()
            .unwrap()
            .iter()
            .map(|s| (s.gpu_layers, s.moe_offload))
            .collect();
        assert_eq!(log, vec![(99, true), (16, true)]);
    }

    #[tokio::test]
    async fn llamacpp_backend_streams_sse_tokens_live() {
        let upstream_state = Arc::new(AppState::with_mock("gpt-oss-20b"));
        let upstream_app = build_router(upstream_state);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, upstream_app).await;
        });

        let mut cfg = LlamaCppConfig::with_defaults("gpt-oss-20b");
        cfg.external_url = Some(format!("http://{addr}"));
        let backend = LlamaCppManagedBackend::spawn_from_config(cfg).unwrap();

        let req = CanonicalRequest {
            model: "gpt-oss-20b".into(),
            messages: vec![CanonicalMessage {
                role: CanonicalRole::User,
                content: vec![CanonicalContentBlock::Text(
                    "Canlı llama.cpp akış testi".into(),
                )],
            }],
            tools: Vec::new(),
            max_tokens: Some(32),
            temperature: Some(0.0),
            stream: true,
        };

        let mut rx = backend.stream_complete(req).await.unwrap();
        let mut combined = String::new();
        let mut got_finish = false;
        while let Some(ev) = rx.recv().await {
            match ev {
                StreamEvent::TextDelta(t) => combined.push_str(&t),
                StreamEvent::Finish { .. } => got_finish = true,
                _ => {}
            }
        }
        assert!(combined.contains("Canlı llama.cpp akış testi"));
        assert!(got_finish);
    }

    #[tokio::test]
    async fn llamacpp_preserves_reasoning_content_in_non_streaming_and_sse() {
        use axum::body::Body;
        use axum::http::header;
        use axum::response::Response;

        let app = Router::new().route(
            "/v1/chat/completions",
            post(|Json(body): Json<Value>| async move {
                if body.get("stream").and_then(Value::as_bool) == Some(true) {
                    let sse = concat!(
                        "data: {\"id\":\"cmpl_r1\",\"model\":\"gpt-oss-20b\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"Adım 1 analiz\"},\"finish_reason\":null}]}\n\n",
                        "data: {\"id\":\"cmpl_r1\",\"model\":\"gpt-oss-20b\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Sonuç: 42\"},\"finish_reason\":null}]}\n\n",
                        "data: {\"id\":\"cmpl_r1\",\"model\":\"gpt-oss-20b\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":8}}\n\n",
                        "data: [DONE]\n\n"
                    );
                    Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
                        .body(Body::from(sse))
                        .unwrap()
                } else {
                    Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(
                            json!({
                                "id": "cmpl_r2",
                                "model": "gpt-oss-20b",
                                "choices": [{
                                    "index": 0,
                                    "message": {
                                        "role": "assistant",
                                        "content": null,
                                        "reasoning_content": "Düşünme zinciri kesildi"
                                    },
                                    "finish_reason": "length"
                                }],
                                "usage": { "prompt_tokens": 12, "completion_tokens": 16 }
                            })
                            .to_string(),
                        ))
                        .unwrap()
                }
            }),
        );

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let mut cfg = LlamaCppConfig::with_defaults("gpt-oss-20b");
        cfg.external_url = Some(format!("http://{addr}"));
        let backend = LlamaCppManagedBackend::spawn_from_config(cfg).unwrap();

        // 1. Non-streaming: content null iken reasoning_content <think> olarak korunmalı
        let req_non_stream = CanonicalRequest {
            model: "gpt-oss-20b".into(),
            messages: vec![CanonicalMessage {
                role: CanonicalRole::User,
                content: vec![CanonicalContentBlock::Text("Test".into())],
            }],
            tools: Vec::new(),
            max_tokens: Some(16),
            temperature: Some(0.0),
            stream: false,
        };
        let resp = backend.complete(req_non_stream).await.unwrap();
        match &resp.content[0] {
            CanonicalContentBlock::Text(t) => assert!(t.contains("Düşünme zinciri kesildi")),
            other => panic!("Beklenen metin, gelen: {other:?}"),
        }

        // 2. Streaming: hem ReasoningDelta hem TextDelta ayrı ayrı akmalı
        let req_stream = CanonicalRequest {
            model: "gpt-oss-20b".into(),
            messages: vec![CanonicalMessage {
                role: CanonicalRole::User,
                content: vec![CanonicalContentBlock::Text("Test".into())],
            }],
            tools: Vec::new(),
            max_tokens: Some(64),
            temperature: Some(0.0),
            stream: true,
        };
        let mut rx = backend.stream_complete(req_stream).await.unwrap();
        let mut reasoning = String::new();
        let mut text = String::new();
        while let Some(ev) = rx.recv().await {
            match ev {
                StreamEvent::ReasoningDelta(r) => reasoning.push_str(&r),
                StreamEvent::TextDelta(t) => text.push_str(&t),
                _ => {}
            }
        }
        assert_eq!(reasoning, "Adım 1 analiz");
        assert_eq!(text, "Sonuç: 42");
    }

    #[test]
    fn llamacpp_zero_and_positive_nvme_quota_semantics_for_local_weights() {
        let model_file = std::env::temp_dir().join(format!(
            "velocers_llama_zero_quota_{}_{}.gguf",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&vec![0u8; 4096]);
        std::fs::write(&model_file, bytes).unwrap();

        // 1. nvme_quota_bytes = 0 ve fiziksel bütçe yetersiz -> açık hata
        let mut cfg_small = LlamaCppConfig::with_defaults("local-test");
        cfg_small.model_path = Some(model_file.clone());
        cfg_small.external_url = Some("http://127.0.0.1:1".into());
        cfg_small.nvme_quota_bytes = 0;
        cfg_small.available_ram_bytes = Some(1);
        cfg_small.available_vram_bytes = Some(0);
        let err = LlamaCppManagedBackend::spawn_from_config(cfg_small)
            .err()
            .expect("Yetersiz RAM/VRAM ile --nvme-gb 0 reddedilmeli");
        assert!(
            err.to_string().contains("NVMe bütçesi olmadan"),
            "Beklenmeyen hata mesajı: {err}"
        );

        // 2. nvme_quota_bytes = 0 ve fiziksel bütçe yeterli -> NVMe havuzu açılmadan başlamalı
        let mut cfg_zero_fit = LlamaCppConfig::with_defaults("local-test");
        cfg_zero_fit.model_path = Some(model_file.clone());
        cfg_zero_fit.external_url = Some("http://127.0.0.1:1".into());
        cfg_zero_fit.nvme_quota_bytes = 0;
        cfg_zero_fit.available_ram_bytes = Some(4 * 1024 * 1024 * 1024);
        cfg_zero_fit.available_vram_bytes = Some(0);
        let backend_zero = LlamaCppManagedBackend::spawn_from_config(cfg_zero_fit)
            .expect("Sığan yerel model --nvme-gb 0 ile başlamalı");
        assert!(backend_zero.pool_telemetry().is_none());
        let spill = backend_zero.spillover_summary().expect("özet olmalı");
        assert_eq!(spill.nvme_spillover_bytes, 0);

        // 3. Pozitif kota -> NVMe havuzu açılmalı
        let mut cfg_pos = LlamaCppConfig::with_defaults("local-test");
        cfg_pos.model_path = Some(model_file.clone());
        cfg_pos.external_url = Some("http://127.0.0.1:1".into());
        cfg_pos.nvme_quota_bytes = 64 * 1024;
        cfg_pos.available_ram_bytes = Some(64 * 1024 * 1024);
        cfg_pos.available_vram_bytes = Some(0);
        let backend_pos = LlamaCppManagedBackend::spawn_from_config(cfg_pos)
            .expect("Pozitif kota ile NVMe havuzu açılmalı");
        let tel = backend_pos
            .pool_telemetry()
            .expect("NVMe telemetrisi olmalı");
        assert_eq!(tel.working_set_budget_bytes, 64 * 1024);

        let _ = std::fs::remove_file(&model_file);
    }
}
