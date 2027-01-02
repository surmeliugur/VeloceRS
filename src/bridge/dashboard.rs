use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::body::Body;
use axum::extract::{Path as AxumPath, Query, State};
use axum::http::{StatusCode, header};
use axum::response::{Html, IntoResponse, Response};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::engine::backend::{DEFAULT_MAX_OOM_RETRIES, EngineConfig, VeloceEngineBackend};
use crate::engine::bench::{
    BenchConfig, BenchMode, BenchReport, parse_chunk_sizes, run_benchmark, save_report_to_cache,
};
use crate::engine::candle_engine::{
    CandleEmbeddedBackend, CandleEmbeddedConfig, is_candle_model_path,
};
use crate::engine::llamacpp::{
    DEFAULT_LLAMACPP_PARALLEL_SLOTS, LlamaCppConfig, LlamaCppManagedBackend,
};
use crate::engine::nvme_pool::{PoolTelemetry, SpilloverSummary};
use crate::planner::allocator::{AllocationPlan, FitStatus, MemoryTier, rank_candidates};
use crate::planner::{
    ActivePlan, AgentTarget, Architecture, Modality, PreferredBackend, UserPreferences,
    default_catalog,
};
use crate::profiler::cache::ProfileCache;
use crate::profiler::proc_io::ProcIoStats;
use crate::profiler::system::{detect_cpu_and_memory, detect_gpus, find_disk_metadata};
use crate::profiler::{DiskBenchmark, DiskTier, HardwareProfile};

use super::agent_launcher::{detect_llama_server, find_binary};
use super::config_gen::{generate_agent_config_with_key, sync_agent_config_file};
use super::runtime::{
    ActiveBackendSlot, BackendRestartSpec, ModelLoadState, RuntimeSpawnDefaults,
    TransitioningBackend, UnavailableBackend, unix_now_secs,
};
use super::security::{validate_bench_path, validate_model_path};
use super::{
    AppState, CanonicalContentBlock, CanonicalMessage, CanonicalRequest, CanonicalRole,
    MockBackend, StreamEvent,
};

const BYTES_PER_GB_U64: u64 = 1_000_000_000;
const BYTES_PER_GIB: f64 = 1024.0 * 1024.0 * 1024.0;
const MAX_HISTORY_POINTS: usize = 45;

/// Performans grafiği (Performance Monitor) için tek bir zaman noktası.
#[derive(Debug, Clone, Serialize)]
pub struct TelemetryPoint {
    pub time_label: String,
    pub gpu_pct: f64,
    pub ram_pct: f64,
    pub nvme_pct: f64,
    pub tokens_per_sec: f64,
}

/// Kontrol merkezi çalışma zamanı durumu (`AppState` içinde `Mutex` ile korunur).
#[derive(Debug)]
pub struct DashboardState {
    pub base_url: String,
    pub ui_dir: Option<PathBuf>,
    pub preview_model_id: String,
    /// Plan önizleme için seçili NVMe bütçesi (GB). Çalışan backend'in
    /// `working_set_budget_bytes` değerini DEĞİŞTİRMEZ.
    pub preview_nvme_quota_gb: u64,
    /// Dashboard başlangıcındaki plan önizleme kotası (canlı pool telemetrisi yoksa
    /// kota farkı bu başlangıç değerine göre tespit edilir).
    pub initial_preview_nvme_quota_gb: u64,
    pub total_requests: u64,
    pub total_tokens: u64,
    pub last_tokens_per_sec: f64,
    pub last_latency_ms: f64,
    pub last_bench_report: Option<BenchReport>,
    pub last_inference_bench: Option<InferenceBenchReport>,
    pub last_model_load_bench: Option<ModelLoadBenchReport>,
    pub history: VecDeque<TelemetryPoint>,
    #[cfg(test)]
    pub hardware_profile_override: Option<HardwareProfile>,
}

impl DashboardState {
    pub fn new(default_model: &str, base_url: String, ui_dir: Option<PathBuf>) -> Self {
        let saved = ActivePlan::load_default();
        let initial_preview_nvme_quota_gb =
            saved.as_ref().map(|(_, p)| p.nvme_quota_gb).unwrap_or(200);
        Self {
            base_url,
            ui_dir,
            preview_model_id: default_model.to_string(),
            preview_nvme_quota_gb: initial_preview_nvme_quota_gb,
            initial_preview_nvme_quota_gb,
            total_requests: 0,
            total_tokens: 0,
            last_tokens_per_sec: 0.0,
            last_latency_ms: 0.0,
            last_bench_report: None,
            last_inference_bench: None,
            last_model_load_bench: None,
            history: VecDeque::with_capacity(MAX_HISTORY_POINTS),
            #[cfg(test)]
            hardware_profile_override: None,
        }
    }

    /// Testleri konak makinenin canlı donanım, `active_plan.json` ve `hardware_profile.json`
    /// durumundan tamamen yalıtan deterministik fixture uygular.
    #[cfg(test)]
    pub fn apply_test_fixture(&mut self) {
        self.hardware_profile_override = Some(test_hardware_profile());
        self.preview_nvme_quota_gb = 200;
        self.initial_preview_nvme_quota_gb = 200;
    }

    pub fn record_completion(&mut self, output_tokens: u32, elapsed: Duration) {
        self.total_requests += 1;
        self.total_tokens = self.total_tokens.saturating_add(output_tokens as u64);
        let secs = elapsed.as_secs_f64();
        self.last_latency_ms = secs * 1000.0;
        if output_tokens > 0 && secs > 0.0 {
            self.last_tokens_per_sec = output_tokens as f64 / secs;
        }
    }

    fn push_history(&mut self, gpu_pct: f64, ram_pct: f64, nvme_pct: f64) {
        let secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let mins = (secs / 60) % 60;
        let rem_secs = secs % 60;
        let hours = (secs / 3600) % 24;
        let time_label = format!("{hours:02}:{mins:02}:{rem_secs:02}");

        if self.history.len() >= MAX_HISTORY_POINTS {
            self.history.pop_front();
        }
        self.history.push_back(TelemetryPoint {
            time_label,
            gpu_pct,
            ram_pct,
            nvme_pct,
            tokens_per_sec: self.last_tokens_per_sec,
        });
    }
}

/// Test sunucularını konak makinenin canlı RAM/GPU/ProfileCache değişimlerinden yalıtan
/// deterministik 16 GiB RAM / CPU-only / SATA profili.
#[cfg(test)]
pub fn test_hardware_profile() -> HardwareProfile {
    use crate::profiler::{CpuInfo, MemoryInfo};
    HardwareProfile {
        timestamp_unix_secs: 0,
        cpu: CpuInfo {
            brand: "CI Runner CPU".into(),
            arch: std::env::consts::ARCH.into(),
            physical_cores: 2,
            logical_cores: 4,
            base_frequency_mhz: 2400,
            has_avx2: true,
            has_avx512f: false,
            has_neon: false,
        },
        memory: MemoryInfo {
            total_bytes: 16 * 1024 * 1024 * 1024,
            available_bytes: 12 * 1024 * 1024 * 1024,
            used_bytes: 4 * 1024 * 1024 * 1024,
            total_swap_bytes: 0,
            free_swap_bytes: 0,
        },
        gpus: Vec::new(),
        gpu_fallback_reason: Some("GPU yok".into()),
        disk: DiskBenchmark {
            target_path: PathBuf::from("."),
            mount_point: Some("/".into()),
            file_system: Some("ext4".into()),
            disk_kind: Some("SSD".into()),
            total_space_bytes: Some(100 * 1024 * 1024 * 1024),
            available_space_bytes: Some(50 * 1024 * 1024 * 1024),
            test_file_size_bytes: 0,
            sequential_block_size_bytes: 4 * 1024 * 1024,
            random_block_size_bytes: 4096,
            direct_io_used: false,
            fallback_note: None,
            sequential_write_mb_s: None,
            sequential_read_mb_s: 0.0,
            random_read_mb_s: 0.0,
            tier: DiskTier::SataOrHdd,
        },
    }
}

pub(crate) async fn resolve_profile_for_state(state: &AppState) -> HardwareProfile {
    let last_bench = state
        .dashboard
        .lock()
        .ok()
        .and_then(|d| d.last_bench_report.clone());
    resolve_profile(state, last_bench).await
}

async fn resolve_profile(state: &AppState, last_bench: Option<BenchReport>) -> HardwareProfile {
    #[cfg(test)]
    if let Some(profile) = state
        .dashboard
        .lock()
        .ok()
        .and_then(|d| d.hardware_profile_override.clone())
    {
        return profile;
    }
    #[cfg(not(test))]
    let _ = state;

    tokio::task::spawn_blocking(move || build_live_profile(Path::new("."), last_bench.as_ref()))
        .await
        .unwrap_or_else(|_| build_live_profile(Path::new("."), None))
}

fn resolve_profile_cache(state: &AppState) -> ProfileCache {
    #[cfg(test)]
    if state
        .dashboard
        .lock()
        .ok()
        .is_some_and(|d| d.hardware_profile_override.is_some())
    {
        return ProfileCache::default();
    }
    #[cfg(not(test))]
    let _ = state;

    ProfileCache::load_default()
}

/// Disk hızını `ProfileCache` veya son benchmark raporundan alarak hızlı (non-blocking) bir
/// `HardwareProfile` anlık görüntüsü oluşturur (dashboard polling sırasında disk yazımı yapmaz!).
fn build_live_profile(target_dir: &Path, last_bench: Option<&BenchReport>) -> HardwareProfile {
    let (cpu, memory) = detect_cpu_and_memory().unwrap_or_else(|_| {
        (
            crate::profiler::CpuInfo {
                brand: "Bilinmeyen CPU".into(),
                arch: std::env::consts::ARCH.into(),
                physical_cores: 1,
                logical_cores: 1,
                base_frequency_mhz: 0,
                has_avx2: false,
                has_avx512f: false,
                has_neon: false,
            },
            crate::profiler::MemoryInfo {
                total_bytes: 0,
                available_bytes: 0,
                used_bytes: 0,
                total_swap_bytes: 0,
                free_swap_bytes: 0,
            },
        )
    });
    let (gpus, gpu_fallback_reason) = detect_gpus();
    let meta = find_disk_metadata(target_dir);
    let cache = ProfileCache::load_default();
    let cached_mount = cache.lookup_for_path(target_dir);

    let measured_seq_mb_s = last_bench
        .map(|r| r.optimal_throughput_mb_s)
        .or_else(|| cached_mount.and_then(|m| m.optimal_direct_mb_s.or(m.optimal_mmap_mb_s)));

    let measured_rand_mb_s = last_bench.and_then(|r| {
        r.rows
            .iter()
            .find(|row| row.chunk_size_bytes == 4096)
            .map(|row| row.physical_mb_s.unwrap_or(row.logical_mb_s))
    });

    let seq_mb_s = measured_seq_mb_s.unwrap_or(0.0);
    let rand_mb_s = measured_rand_mb_s.unwrap_or(0.0);

    let canonical = target_dir
        .canonicalize()
        .unwrap_or_else(|_| target_dir.to_path_buf());

    let disk = DiskBenchmark {
        target_path: canonical,
        mount_point: meta.mount_point,
        file_system: meta.file_system,
        disk_kind: meta.disk_kind,
        total_space_bytes: meta.total_space_bytes,
        available_space_bytes: meta.available_space_bytes,
        test_file_size_bytes: last_bench.map(|r| r.test_bytes).unwrap_or(0),
        sequential_block_size_bytes: cached_mount
            .and_then(|m| m.optimal_direct_chunk_bytes)
            .unwrap_or(4 * 1024 * 1024),
        random_block_size_bytes: 4096,
        direct_io_used: last_bench
            .map(|r| r.rows.iter().any(|row| row.direct_io_active))
            .unwrap_or(true),
        fallback_note: None,
        sequential_write_mb_s: None,
        sequential_read_mb_s: seq_mb_s,
        random_read_mb_s: rand_mb_s,
        tier: DiskTier::from_bandwidth_mb_s(seq_mb_s),
    };

    let timestamp_unix_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    HardwareProfile {
        timestamp_unix_secs,
        cpu,
        memory,
        gpus,
        gpu_fallback_reason,
        disk,
    }
}

/// Görsel katman haritası için tek bir dönüştürücü katman kutucuğu (`L0..LN`).
#[derive(Debug, Clone, Serialize)]
pub struct LayerStripCell {
    pub index: usize,
    pub label: String,
    pub tier: &'static str,
    pub role: &'static str,
}

fn build_layer_strip(plan: &AllocationPlan) -> Vec<LayerStripCell> {
    let total_blocks: usize = if plan.model.total_params_b >= 60.0 {
        40
    } else if plan.model.total_params_b >= 24.0 {
        32
    } else if plan.model.total_params_b >= 12.0 {
        28
    } else {
        20
    };

    let total_weight = plan.model.total_weight_gib().max(0.01);
    let vram_weight: f64 = plan
        .layers
        .iter()
        .filter(|l| {
            l.tier == MemoryTier::Vram
                && !l.layer_name.contains("Çalışma")
                && !l.layer_name.contains("Aktivasyon")
                && !l.layer_name.contains("KV-Cache")
        })
        .map(|l| l.size_gib)
        .sum();
    let nvme_weight = plan.summary.nvme_used_gib;

    let vram_blocks = ((vram_weight / total_weight) * total_blocks as f64)
        .round()
        .clamp(0.0, total_blocks as f64) as usize;
    let nvme_blocks = ((nvme_weight / total_weight) * total_blocks as f64)
        .round()
        .clamp(0.0, (total_blocks.saturating_sub(vram_blocks)) as f64)
        as usize;
    let ram_blocks = total_blocks.saturating_sub(vram_blocks + nvme_blocks);

    let mut cells = Vec::with_capacity(total_blocks);
    for idx in 0..total_blocks {
        let (tier, role) = if idx < vram_blocks {
            (
                "vram",
                if idx == 0 {
                    "Embedding & Router"
                } else {
                    "Pinned Attention (VRAM)"
                },
            )
        } else if idx < vram_blocks + ram_blocks {
            (
                "ram",
                if plan.model.architecture == Architecture::MoE {
                    "Active MoE Experts (RAM)"
                } else {
                    "Hot Decoder Layer (RAM)"
                },
            )
        } else {
            (
                "nvme",
                if plan.model.architecture == Architecture::MoE {
                    "Cold MoE Experts (NVMe mmap)"
                } else {
                    "Streamed Cold Layer (NVMe)"
                },
            )
        };
        cells.push(LayerStripCell {
            index: idx,
            label: format!("L{idx}"),
            tier,
            role,
        });
    }
    cells
}

fn find_plan_for_model(
    profile: &HardwareProfile,
    model_query: &str,
    nvme_quota_gb: u64,
) -> Option<AllocationPlan> {
    let query = model_query.trim();
    if query.is_empty() {
        return None;
    }

    let spec = default_catalog()
        .into_iter()
        .find(|m| catalog_model_matches(m, query))?;

    let prefs = UserPreferences {
        modality: spec.modality,
        nvme_quota_gb,
        agent: AgentTarget::None,
    };
    rank_candidates(profile, &prefs)
        .into_iter()
        .find(|p| p.model.id == spec.id)
}

fn active_served_model(state: &AppState) -> String {
    state
        .active_backend()
        .list_models()
        .into_iter()
        .find(|m| !m.trim().is_empty())
        .unwrap_or_else(|| state.active_model_id())
}

fn catalog_model_matches(spec: &crate::planner::ModelSpec, target: &str) -> bool {
    let target = target.trim();
    if target.is_empty() {
        return false;
    }
    spec.id.eq_ignore_ascii_case(target)
        || spec.repo_id.eq_ignore_ascii_case(target)
        || spec.name.eq_ignore_ascii_case(target)
        || spec
            .gguf_repo_id
            .is_some_and(|gguf| gguf.eq_ignore_ascii_case(target))
}

fn models_refer_to_same_entry(a: &str, b: &str) -> bool {
    let a = a.trim();
    let b = b.trim();
    if a.is_empty() || b.is_empty() {
        return false;
    }
    if a.eq_ignore_ascii_case(b) {
        return true;
    }
    default_catalog()
        .into_iter()
        .any(|spec| catalog_model_matches(&spec, a) && catalog_model_matches(&spec, b))
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PreviewDiffState {
    preview_nvme_quota_gb: u64,
    preview_nvme_budget_bytes: u64,
    active_pool_working_set_budget_bytes: Option<u64>,
    preview_model_differs_from_active: bool,
    preview_budget_differs_from_active: bool,
    preview_differs_from_active: bool,
}

fn active_pool_working_set_budget_bytes(pool_telemetry: Option<&PoolTelemetry>) -> Option<u64> {
    pool_telemetry.map(|pool| {
        if pool.working_set_budget_bytes > 0 {
            pool.working_set_budget_bytes
        } else {
            pool.quota_bytes
        }
    })
}

fn compute_preview_diff(
    preview_model: &str,
    served_model: &str,
    preview_nvme_quota_gb: u64,
    initial_preview_nvme_quota_gb: u64,
    pool_telemetry: Option<&PoolTelemetry>,
) -> PreviewDiffState {
    let preview_nvme_budget_bytes = preview_nvme_quota_gb.saturating_mul(BYTES_PER_GB_U64);
    let active_pool_budget = active_pool_working_set_budget_bytes(pool_telemetry);
    let preview_model_differs_from_active =
        !models_refer_to_same_entry(preview_model, served_model);
    let preview_budget_differs_from_active = match active_pool_budget {
        Some(active_bytes) => preview_nvme_budget_bytes != active_bytes,
        None => preview_nvme_quota_gb != initial_preview_nvme_quota_gb,
    };
    let preview_differs_from_active =
        preview_model_differs_from_active || preview_budget_differs_from_active;

    PreviewDiffState {
        preview_nvme_quota_gb,
        preview_nvme_budget_bytes,
        active_pool_working_set_budget_bytes: active_pool_budget,
        preview_model_differs_from_active,
        preview_budget_differs_from_active,
        preview_differs_from_active,
    }
}

/// `GET /api/telemetry` — Gerçek zamanlı GPU, RAM, NVMe ve çıkarım telemetrisi.
pub async fn get_telemetry(State(state): State<Arc<AppState>>) -> Json<Value> {
    let last_bench = state
        .dashboard
        .lock()
        .ok()
        .and_then(|d| d.last_bench_report.clone());

    let profile = resolve_profile(&state, last_bench).await;

    let gpu_total_gib: f64 = profile
        .gpus
        .iter()
        .map(|g| g.total_vram_bytes as f64 / BYTES_PER_GIB)
        .sum();
    let gpu_used_gib: f64 = profile
        .gpus
        .iter()
        .map(|g| g.used_vram_bytes as f64 / BYTES_PER_GIB)
        .sum();
    let gpu_pct = if gpu_total_gib > 0.0 {
        (gpu_used_gib / gpu_total_gib * 100.0).clamp(0.0, 100.0)
    } else {
        0.0
    };
    let gpu_name = profile
        .gpus
        .first()
        .map(|g| g.name.clone())
        .unwrap_or_else(|| "CPU-Only Modu".to_string());

    let ram_total_gib = profile.memory.total_bytes as f64 / BYTES_PER_GIB;
    let ram_used_gib = profile.memory.used_bytes as f64 / BYTES_PER_GIB;
    let ram_avail_gib = profile.memory.available_bytes as f64 / BYTES_PER_GIB;
    let ram_pct = if ram_total_gib > 0.0 {
        (ram_used_gib / ram_total_gib * 100.0).clamp(0.0, 100.0)
    } else {
        0.0
    };

    let disk_total_gib = profile.disk.total_space_bytes.unwrap_or(0) as f64 / BYTES_PER_GIB;
    let disk_avail_gib = profile.disk.available_space_bytes.unwrap_or(0) as f64 / BYTES_PER_GIB;
    let disk_used_gib = (disk_total_gib - disk_avail_gib).max(0.0);
    let nvme_pct = if disk_total_gib > 0.0 {
        (disk_used_gib / disk_total_gib * 100.0).clamp(0.0, 100.0)
    } else {
        0.0
    };

    let backend = state.active_backend();
    let backend_label = state.active_backend_label();
    let active_weights_path = state
        .active_weights_path()
        .map(|p| p.to_string_lossy().into_owned());
    let last_model_load_ms = state.active_load_duration_ms();
    let model_load_status = state.model_load_status();
    let pool_telemetry: Option<PoolTelemetry> = backend.pool_telemetry();
    let spillover: Option<SpilloverSummary> = backend.spillover_summary();
    let bridge_caps = backend.capabilities();

    let served_model = active_served_model(&state);
    let (
        tokens_per_sec,
        last_latency_ms,
        total_tokens,
        total_requests,
        preview_model,
        preview_nvme_quota_gb,
        initial_preview_nvme_quota_gb,
        history,
    ) = if let Ok(mut dash) = state.dashboard.lock() {
        dash.push_history(gpu_pct, ram_pct, nvme_pct);
        (
            dash.last_tokens_per_sec,
            dash.last_latency_ms,
            dash.total_tokens,
            dash.total_requests,
            dash.preview_model_id.clone(),
            dash.preview_nvme_quota_gb,
            dash.initial_preview_nvme_quota_gb,
            dash.history.iter().cloned().collect::<Vec<_>>(),
        )
    } else {
        (0.0, 0.0, 0, 0, served_model.clone(), 200, 200, Vec::new())
    };
    let preview_diff = compute_preview_diff(
        &preview_model,
        &served_model,
        preview_nvme_quota_gb,
        initial_preview_nvme_quota_gb,
        pool_telemetry.as_ref(),
    );

    let cache = resolve_profile_cache(&state);
    let cached_mount = cache.lookup_for_path(Path::new(".")).cloned();
    let seq_measured = profile.disk.sequential_read_mb_s > 0.0;
    let rand_measured = profile.disk.random_read_mb_s > 0.0;

    Json(json!({
        "service": "velocers",
        "version": env!("CARGO_PKG_VERSION"),
        "backend": backend_label,
        "active_model": served_model,
        "active_served_model": served_model,
        "active_weights_path": active_weights_path,
        "last_model_load_ms": last_model_load_ms,
        "model_load_status": model_load_status,
        "preview_model": preview_model,
        "selected_model": preview_model,
        "nvme_quota_gb": preview_diff.preview_nvme_quota_gb,
        "preview_nvme_quota_gb": preview_diff.preview_nvme_quota_gb,
        "preview_nvme_budget_bytes": preview_diff.preview_nvme_budget_bytes,
        "active_pool_working_set_budget_bytes": preview_diff.active_pool_working_set_budget_bytes,
        "preview_model_differs_from_active": preview_diff.preview_model_differs_from_active,
        "preview_budget_differs_from_active": preview_diff.preview_budget_differs_from_active,
        "preview_differs_from_active": preview_diff.preview_differs_from_active,
        "cpu": {
            "brand": profile.cpu.brand,
            "arch": profile.cpu.arch,
            "physical_cores": profile.cpu.physical_cores,
            "logical_cores": profile.cpu.logical_cores,
            "simd": profile.cpu.vector_features_label(),
        },
        "gpu": {
            "available": !profile.gpus.is_empty(),
            "name": gpu_name,
            "used_gib": gpu_used_gib,
            "total_gib": gpu_total_gib,
            "free_gib": (gpu_total_gib - gpu_used_gib).max(0.0),
            "usage_pct": gpu_pct,
            "cuda_driver": profile.gpus.first().and_then(|g| g.cuda_driver_version.clone()),
            "fallback_reason": profile.gpu_fallback_reason,
        },
        "ram": {
            "used_gib": ram_used_gib,
            "available_gib": ram_avail_gib,
            "total_gib": ram_total_gib,
            "usage_pct": ram_pct,
        },
        "nvme": {
            "mount_point": profile.disk.mount_point,
            "file_system": profile.disk.file_system,
            "disk_kind": profile.disk.disk_kind,
            "used_gib": disk_used_gib,
            "available_gib": disk_avail_gib,
            "total_gib": disk_total_gib,
            "usage_pct": nvme_pct,
            "seq_read_mb_s": if seq_measured { Some(profile.disk.sequential_read_mb_s) } else { None },
            "rand_read_mb_s": if rand_measured { Some(profile.disk.random_read_mb_s) } else { None },
            "seq_measured": seq_measured,
            "rand_measured": rand_measured,
            "direct_io": profile.disk.direct_io_used,
            "tier": profile.disk.tier.label(),
            "recommendation": profile.disk.tier.recommendation(),
            "cached_profile": cached_mount,
        },
        "inference": {
            "tokens_per_sec": tokens_per_sec,
            "last_latency_ms": last_latency_ms,
            "total_tokens": total_tokens,
            "total_requests": total_requests,
        },
        "pool_telemetry": pool_telemetry,
        "spillover": spillover,
        "bridge_capabilities": bridge_caps,
        "history": history,
    }))
}

#[allow(clippy::too_many_arguments)]
fn build_memory_architecture_response(
    profile: &HardwareProfile,
    served_model: &str,
    preview_model: &str,
    preview_nvme_quota_gb: u64,
    initial_preview_nvme_quota_gb: u64,
    backend_label: &'static str,
    bridge_capabilities: crate::bridge::BridgeCapabilities,
    pool_telemetry: Option<PoolTelemetry>,
    spillover: Option<SpilloverSummary>,
) -> Result<Value, (StatusCode, Value)> {
    let preview_diff = compute_preview_diff(
        preview_model,
        served_model,
        preview_nvme_quota_gb,
        initial_preview_nvme_quota_gb,
        pool_telemetry.as_ref(),
    );

    let Some(plan) = find_plan_for_model(profile, preview_model, preview_nvme_quota_gb) else {
        return Err((
            StatusCode::UNPROCESSABLE_ENTITY,
            json!({
                "error": {
                    "type": "plan_unavailable",
                    "message": format!(
                        "Seçilen model ('{preview_model}') mevcut donanım veya NVMe önizleme bütçesiyle bellek planına sığdırılamadı."
                    ),
                },
                "preview_model": preview_model,
                "selected_model": preview_model,
                "active_served_model": served_model,
                "nvme_quota_gb": preview_diff.preview_nvme_quota_gb,
                "preview_nvme_quota_gb": preview_diff.preview_nvme_quota_gb,
                "preview_nvme_budget_bytes": preview_diff.preview_nvme_budget_bytes,
                "active_pool_working_set_budget_bytes": preview_diff.active_pool_working_set_budget_bytes,
                "preview_model_differs_from_active": preview_diff.preview_model_differs_from_active,
                "preview_budget_differs_from_active": preview_diff.preview_budget_differs_from_active,
                "preview_differs_from_active": preview_diff.preview_differs_from_active,
                "selection_mode": "preview_only",
                "active_backend": backend_label,
                "bridge_capabilities": bridge_capabilities,
                "pool_telemetry": pool_telemetry,
                "spillover": spillover,
            }),
        ));
    };

    let summary_valid = plan.summary.ram_budget_gib.is_finite()
        && plan.summary.ram_budget_gib >= 0.0
        && plan.summary.vram_budget_gib.is_finite()
        && plan.summary.vram_budget_gib >= 0.0
        && plan.summary.nvme_budget_gib.is_finite()
        && plan.summary.nvme_budget_gib >= 0.0;
    if !summary_valid {
        return Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            json!({
                "error": {
                    "type": "invalid_plan_summary",
                    "message": format!(
                        "'{preview_model}' için hesaplanan bellek planı geçersiz sayısal özet değerleri içeriyor."
                    ),
                },
                "preview_model": preview_model,
                "selected_model": preview_model,
                "active_served_model": served_model,
                "nvme_quota_gb": preview_diff.preview_nvme_quota_gb,
                "preview_nvme_quota_gb": preview_diff.preview_nvme_quota_gb,
                "preview_nvme_budget_bytes": preview_diff.preview_nvme_budget_bytes,
                "active_pool_working_set_budget_bytes": preview_diff.active_pool_working_set_budget_bytes,
                "preview_model_differs_from_active": preview_diff.preview_model_differs_from_active,
                "preview_budget_differs_from_active": preview_diff.preview_budget_differs_from_active,
                "preview_differs_from_active": preview_diff.preview_differs_from_active,
                "selection_mode": "preview_only",
                "active_backend": backend_label,
                "bridge_capabilities": bridge_capabilities,
                "pool_telemetry": pool_telemetry,
                "spillover": spillover,
            }),
        ));
    }

    let layer_strip = build_layer_strip(&plan);
    Ok(json!({
        "preview_model": preview_model,
        "selected_model": preview_model,
        "active_served_model": served_model,
        "nvme_quota_gb": preview_diff.preview_nvme_quota_gb,
        "preview_nvme_quota_gb": preview_diff.preview_nvme_quota_gb,
        "preview_nvme_budget_bytes": preview_diff.preview_nvme_budget_bytes,
        "active_pool_working_set_budget_bytes": preview_diff.active_pool_working_set_budget_bytes,
        "preview_model_differs_from_active": preview_diff.preview_model_differs_from_active,
        "preview_budget_differs_from_active": preview_diff.preview_budget_differs_from_active,
        "preview_differs_from_active": preview_diff.preview_differs_from_active,
        "selection_mode": "preview_only",
        "active_backend": backend_label,
        "bridge_capabilities": bridge_capabilities,
        "plan": plan,
        "layer_strip": layer_strip,
        "pool_telemetry": pool_telemetry,
        "spillover": spillover,
    }))
}

/// `GET /api/memory/architecture` — İmza özellik: 3 katmanlı bellek & canlı katman haritası.
/// Plan üretilemiyorsa boş/tutarsız payload (`plan: null`) yerine açık `422` hatası döndürür.
pub async fn get_memory_architecture(
    State(state): State<Arc<AppState>>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let served_model = active_served_model(&state);
    let (preview_model, preview_nvme_quota_gb, initial_preview_nvme_quota_gb, last_bench) = state
        .dashboard
        .lock()
        .ok()
        .map(|d| {
            (
                d.preview_model_id.clone(),
                d.preview_nvme_quota_gb,
                d.initial_preview_nvme_quota_gb,
                d.last_bench_report.clone(),
            )
        })
        .unwrap_or_else(|| (served_model.clone(), 200, 200, None));

    let profile = resolve_profile(&state, last_bench).await;

    let backend = state.active_backend();
    let backend_label = state.active_backend_label();
    build_memory_architecture_response(
        &profile,
        &served_model,
        &preview_model,
        preview_nvme_quota_gb,
        initial_preview_nvme_quota_gb,
        backend_label,
        backend.capabilities(),
        backend.pool_telemetry(),
        backend.spillover_summary(),
    )
    .map(Json)
    .map_err(|(status, body)| (status, Json(body)))
}

/// `GET /api/models` — Katalogdaki tüm modeller, bellek gereksinimleri ve canlı sığma durumları.
pub async fn get_models(State(state): State<Arc<AppState>>) -> Json<Value> {
    let served_model = active_served_model(&state);
    let (preview_model, preview_nvme_quota_gb, initial_preview_nvme_quota_gb, last_bench) = state
        .dashboard
        .lock()
        .ok()
        .map(|d| {
            (
                d.preview_model_id.clone(),
                d.preview_nvme_quota_gb,
                d.initial_preview_nvme_quota_gb,
                d.last_bench_report.clone(),
            )
        })
        .unwrap_or_else(|| (served_model.clone(), 200, 200, None));

    let profile = resolve_profile(&state, last_bench).await;

    let backend = state.active_backend();
    let backend_label = state.active_backend_label();
    let bridge_caps = backend.capabilities();
    let bridge_supported_modalities = bridge_caps.supported_input_modalities();

    let models: Vec<Value> = default_catalog()
        .into_iter()
        .map(|spec| {
            let plan = find_plan_for_model(&profile, spec.id, preview_nvme_quota_gb);
            let is_active_served = catalog_model_matches(&spec, &served_model);
            let is_preview = catalog_model_matches(&spec, &preview_model);

            let (requirements, status, fit_status) = match &plan {
                Some(p) if p.summary.nvme_used_gib > 0.0 => (
                    "VRAM + RAM + NVMe",
                    if is_active_served {
                        "Serving"
                    } else if is_preview {
                        "Preview"
                    } else {
                        "Ready"
                    },
                    p.fit_status.label(),
                ),
                Some(p) if p.fit_status == FitStatus::CpuOnlyFallback => (
                    "RAM Only (CPU)",
                    if is_active_served {
                        "Serving"
                    } else if is_preview {
                        "Preview"
                    } else {
                        "Ready"
                    },
                    p.fit_status.label(),
                ),
                Some(p) => (
                    "VRAM + RAM",
                    if is_active_served {
                        "Serving"
                    } else if is_preview {
                        "Preview"
                    } else {
                        "Ready"
                    },
                    p.fit_status.label(),
                ),
                None => (
                    "RAM + NVMe",
                    if is_active_served {
                        "Serving"
                    } else if is_preview {
                        "Preview"
                    } else {
                        "Tight / Exceeds Quota"
                    },
                    "Sığmıyor",
                ),
            };

            let native_multimodal = spec.modality == Modality::Multimodal;
            let bridge_multimodal_supported = bridge_caps.supports_multimodal();
            let effective_modality = if native_multimodal && !bridge_multimodal_supported {
                "Metin & Kod (Köprü: görsel/ses kapalı)"
            } else {
                spec.modality.label()
            };
            let multimodal_gap_note = if native_multimodal && !bridge_multimodal_supported {
                Some("Model yerel olarak görsel/ses destekler; ancak aktif VeloceRS köprüsü/arka ucu şu an yalnızca metin ve araç çağrısı kabul eder.")
            } else {
                None
            };

            json!({
                "id": spec.id,
                "name": spec.name,
                "repo_id": spec.repo_id,
                "uqff_file": spec.uqff_file,
                "modality": spec.modality.label(),
                "native_modality": spec.modality.label(),
                "native_multimodal": native_multimodal,
                "bridge_supported_modalities": &bridge_supported_modalities,
                "bridge_multimodal_supported": bridge_multimodal_supported,
                "effective_modality": effective_modality,
                "multimodal_gap_note": multimodal_gap_note,
                "architecture": spec.architecture.label(),
                "total_params_b": spec.total_params_b,
                "active_params_b": spec.active_params_b,
                "quantization": spec.quantization,
                "total_weight_gib": spec.total_weight_gib(),
                "supports_tool_calling": spec.supports_tool_calling,
                "requirements": requirements,
                "status": status,
                "fit_status": fit_status,
                "is_active_served": is_active_served,
                "is_preview": is_preview,
                "is_selected": is_preview,
                "description": spec.description,
            })
        })
        .collect();

    let pool_telemetry = backend.pool_telemetry();
    let preview_diff = compute_preview_diff(
        &preview_model,
        &served_model,
        preview_nvme_quota_gb,
        initial_preview_nvme_quota_gb,
        pool_telemetry.as_ref(),
    );

    Json(json!({
        "preview_model": preview_model,
        "selected_model": preview_model,
        "active_served_model": served_model,
        "preview_model_differs_from_active": preview_diff.preview_model_differs_from_active,
        "preview_budget_differs_from_active": preview_diff.preview_budget_differs_from_active,
        "preview_differs_from_active": preview_diff.preview_differs_from_active,
        "selection_mode": "preview_only",
        "active_backend": backend_label,
        "bridge_capabilities": bridge_caps,
        "nvme_quota_gb": preview_diff.preview_nvme_quota_gb,
        "preview_nvme_quota_gb": preview_diff.preview_nvme_quota_gb,
        "preview_nvme_budget_bytes": preview_diff.preview_nvme_budget_bytes,
        "active_pool_working_set_budget_bytes": preview_diff.active_pool_working_set_budget_bytes,
        "models": models,
    }))
}

#[derive(Debug, Deserialize)]
pub struct SelectModelRequest {
    pub model_id: String,
    /// Plan önizleme NVMe bütçesi (GB); çalışan backend'in `working_set_budget_bytes`
    /// değerini değiştirmez.
    #[serde(alias = "preview_nvme_quota_gb")]
    pub nvme_quota_gb: Option<u64>,
}

/// `POST /api/models/select` — Yalnızca bellek içi **Memory Architecture önizleme modelini**
/// (ve isteğe bağlı plan önizleme NVMe bütçesini) günceller; çalışan çıkarım backend modelini
/// veya `working_set_budget_bytes` değerini değiştirmez ve `active_plan.json` dosyasını yazmaz.
/// Plan üretilemiyorsa mevcut önizleme durumu korunur ve açık `422` hatası döndürülür.
pub async fn select_model(
    State(state): State<Arc<AppState>>,
    Json(req): Json<SelectModelRequest>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let raw_model_id = req.model_id.trim();
    if raw_model_id.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": {
                    "type": "invalid_request",
                    "message": "model_id boş olamaz."
                }
            })),
        ));
    }

    let target_model = default_catalog()
        .into_iter()
        .find(|m| catalog_model_matches(m, raw_model_id))
        .map(|m| m.repo_id.to_string())
        .unwrap_or_else(|| raw_model_id.to_string());

    let served_model = active_served_model(&state);
    let (current_quota, initial_preview_nvme_quota_gb, last_bench) = state
        .dashboard
        .lock()
        .ok()
        .map(|d| {
            (
                d.preview_nvme_quota_gb,
                d.initial_preview_nvme_quota_gb,
                d.last_bench_report.clone(),
            )
        })
        .unwrap_or_else(|| (200, 200, None));
    let next_quota = req.nvme_quota_gb.unwrap_or(current_quota);

    let profile = resolve_profile(&state, last_bench).await;

    let backend = state.active_backend();
    let backend_label = state.active_backend_label();
    let body = build_memory_architecture_response(
        &profile,
        &served_model,
        &target_model,
        next_quota,
        initial_preview_nvme_quota_gb,
        backend_label,
        backend.capabilities(),
        backend.pool_telemetry(),
        backend.spillover_summary(),
    )
    .map_err(|(status, err_body)| (status, Json(err_body)))?;

    if let Ok(mut dash) = state.dashboard.lock() {
        dash.preview_model_id = target_model;
        if let Some(quota) = req.nvme_quota_gb {
            dash.preview_nvme_quota_gb = quota;
        }
    }

    Ok(Json(body))
}

/// `GET /api/agents/config` — Tüm yerel kodlama ajanları için hazır bağlantı yapılandırmaları.
/// Yapılandırmalar her zaman çalışan arka ucun gerçek `active_served_model` değerini kullanır;
/// dashboard'daki bellek planı önizleme modeli ajan yapılandırmalarına yazılmaz.
pub async fn get_agent_configs(State(state): State<Arc<AppState>>) -> Json<Value> {
    let served_model = active_served_model(&state);
    let (base_url, preview_model) = state
        .dashboard
        .lock()
        .ok()
        .map(|d| (d.base_url.clone(), d.preview_model_id.clone()))
        .unwrap_or_else(|| ("http://127.0.0.1:8080".into(), served_model.clone()));
    let api_key = state.security.display_api_key();

    Json(json!({
        "base_url": base_url,
        "model_id": served_model,
        "active_served_model": served_model,
        "preview_model": preview_model,
        "auth_required": state.security.api_key.is_some(),
        "agents": {
            "claude_code": generate_agent_config_with_key(AgentTarget::ClaudeCode, &base_url, &served_model, api_key),
            "jcode": generate_agent_config_with_key(AgentTarget::JCode, &base_url, &served_model, api_key),
            "opencode": generate_agent_config_with_key(AgentTarget::OpenCode, &base_url, &served_model, api_key),
            "hermes": generate_agent_config_with_key(AgentTarget::Hermes, &base_url, &served_model, api_key),
        }
    }))
}

#[derive(Debug, Deserialize)]
pub struct RunBenchRequest {
    pub path: Option<String>,
    pub size_mb: Option<u64>,
    pub chunk_sizes: Option<String>,
    pub mode: Option<String>,
}

/// `POST /api/bench` — Gerçek `O_DIRECT` + `mmap+fadvise` (`/proc/self/io`) disk kıyaslaması çalıştırır.
pub async fn post_run_benchmark(
    State(state): State<Arc<AppState>>,
    Json(req): Json<RunBenchRequest>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let raw_path = req.path.unwrap_or_else(|| ".".into());
    let path = validate_bench_path(&raw_path).map_err(|err| {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": err.to_string() })),
        )
    })?;
    let size_mb = req.size_mb.unwrap_or(32).clamp(4, 1024);
    let chunks_csv = req
        .chunk_sizes
        .unwrap_or_else(|| "4K,64K,256K,1M,4M".into());
    let chunk_sizes = parse_chunk_sizes(&chunks_csv).map_err(|err| {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": err.to_string() })),
        )
    })?;

    let mode = match req.mode.as_deref() {
        Some("direct") => BenchMode::DirectIo,
        Some("mmap") => BenchMode::Mmap,
        _ => BenchMode::Both,
    };

    let cfg = BenchConfig {
        path,
        size_mb,
        chunk_sizes,
        mode,
    };

    let report = tokio::task::spawn_blocking(move || run_benchmark(&cfg))
        .await
        .map_err(|err| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": err.to_string() })),
            )
        })?
        .map_err(|err| {
            (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": err.to_string() })),
            )
        })?;

    let cache_saved_path = save_report_to_cache(&report).ok();

    if let Ok(mut dash) = state.dashboard.lock() {
        dash.last_bench_report = Some(report.clone());
    }

    Ok(Json(json!({
        "report": report,
        "cache_path": cache_saved_path,
    })))
}

/// `GET /api/bench/latest` — Önbellekteki son kıyaslama raporları ve `ProfileCache` kayıtları.
pub async fn get_latest_bench(State(state): State<Arc<AppState>>) -> Json<Value> {
    let (report, inference_report, model_load_report) = state
        .dashboard
        .lock()
        .ok()
        .map(|d| {
            (
                d.last_bench_report.clone(),
                d.last_inference_bench.clone(),
                d.last_model_load_bench.clone(),
            )
        })
        .unwrap_or((None, None, None));
    let cache = resolve_profile_cache(&state);

    Json(json!({
        "report": report,
        "inference_report": inference_report,
        "model_load_report": model_load_report,
        "profile_cache": cache,
    }))
}

// ─────────────────────────────────────────────────────────────────────────────
// Canlı Model Yükleme / Hot-Swap (`/api/models/load`, `/api/models/load/status`)
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
pub struct LoadModelRequest {
    pub model_id: Option<String>,
    pub weights_path: Option<String>,
    /// `"auto"` | `"llamacpp"` | `"candle"` | `"mistralrs"` | `"mock"`
    pub backend: Option<String>,
    pub nvme_quota_gb: Option<u64>,
    pub ctx_size: Option<usize>,
    pub gpu_layers: Option<usize>,
    #[serde(default)]
    pub save_active_plan: bool,
    #[serde(default)]
    pub sync_agent_config: bool,
}

fn available_backends_json() -> Value {
    json!({
        "llamacpp": detect_llama_server().is_some(),
        "mistralrs": find_binary("mistralrs").is_some(),
        "candle": true,
        "mock": true,
    })
}

/// `GET /api/models/load/status` — Canlı model yükleme durumu ve kurulu arka uçlar.
pub async fn get_model_load_status(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "state": state.model_load_status(),
        "active_model": active_served_model(&state),
        "active_backend": state.active_backend_label(),
        "active_weights_path": state.active_weights_path().map(|p| p.to_string_lossy().into_owned()),
        "load_duration_ms": state.active_load_duration_ms(),
        "available_backends": available_backends_json(),
    }))
}

fn resolve_target_backend_name(
    requested: &str,
    model_id: &str,
    weights_path: Option<&Path>,
    llama_available: bool,
    mistralrs_available: bool,
) -> Result<&'static str, String> {
    match requested.trim().to_ascii_lowercase().as_str() {
        "mock" => Ok("mock"),
        "candle" => {
            let valid_path = weights_path.is_some_and(is_candle_model_path)
                || is_candle_model_path(Path::new(model_id));
            if !valid_path {
                return Err(
                    "Candle motoru için yerel `.gguf` dosyası veya `config.json` + `tokenizer.json` + `.safetensors` dizini gereklidir."
                        .to_string(),
                );
            }
            Ok("candle")
        }
        "llamacpp" => {
            if !llama_available {
                return Err(
                    "`llama-server` ikilisi PATH / ~/.local/bin üzerinde bulunamadı. Önce CUDA/AVX destekli `llama-server` kurun veya Candle/Mock seçin."
                        .to_string(),
                );
            }
            Ok("llamacpp")
        }
        "mistralrs" => {
            if !mistralrs_available {
                return Err(
                    "`mistralrs` ikilisi PATH üzerinde bulunamadı. `mistralrs` kurun veya başka bir arka uç seçin."
                        .to_string(),
                );
            }
            Ok("mistralrs")
        }
        "" | "auto" => {
            let has_local_gguf = weights_path
                .and_then(|p| p.extension())
                .and_then(|e| e.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"));
            let has_local_candle = weights_path.is_some_and(is_candle_model_path);

            let catalog_spec = default_catalog()
                .into_iter()
                .find(|m| catalog_model_matches(m, model_id));

            if has_local_gguf {
                if llama_available {
                    Ok("llamacpp")
                } else {
                    Ok("candle")
                }
            } else if has_local_candle {
                Ok("candle")
            } else if let Some(spec) = catalog_spec {
                match spec.recommended_backend() {
                    PreferredBackend::Llamacpp if llama_available => Ok("llamacpp"),
                    PreferredBackend::Mistralrs if mistralrs_available => Ok("mistralrs"),
                    _ if llama_available && spec.gguf_repo_id.is_some() => Ok("llamacpp"),
                    _ if mistralrs_available => Ok("mistralrs"),
                    _ => Err(
                        "Bu uzak model için uygun bir çıkarım ikilisi (`llama-server` veya `mistralrs`) bulunamadı."
                            .to_string(),
                    ),
                }
            } else if llama_available {
                Ok("llamacpp")
            } else if mistralrs_available {
                Ok("mistralrs")
            } else {
                Err(
                    "Otomatik arka uç seçilemedi: `llama-server` / `mistralrs` kurulu değil ve yerel Candle ağırlık yolu verilmedi."
                        .to_string(),
                )
            }
        }
        other => Err(format!(
            "Geçersiz backend: '{other}'. Geçerli değerler: auto, llamacpp, candle, mistralrs, mock."
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_target_restart_spec(
    target_backend: &str,
    model_id: &str,
    weights_path: Option<PathBuf>,
    nvme_quota_gb: u64,
    ctx_size: usize,
    gpu_layers: Option<usize>,
    from_uqff: Option<String>,
    defaults: &RuntimeSpawnDefaults,
) -> anyhow::Result<BackendRestartSpec> {
    match target_backend {
        "mock" => Ok(BackendRestartSpec::Mock {
            model_id: model_id.to_string(),
            weights_path,
        }),
        "llamacpp" => {
            let available_ram_bytes = detect_cpu_and_memory()
                .ok()
                .map(|(_, mem)| mem.available_bytes)
                .filter(|&b| b > 0);
            Ok(BackendRestartSpec::LlamaCpp(Box::new(LlamaCppConfig {
                model_id: model_id.to_string(),
                model_path: weights_path.clone(),
                hf_repo: if weights_path.is_none() {
                    Some(model_id.to_string())
                } else {
                    None
                },
                nvme_quota_bytes: nvme_quota_gb.saturating_mul(BYTES_PER_GB_U64),
                chunk_size_override: None,
                internal_port: defaults.internal_port,
                llama_server_bin: defaults.llama_server_bin.clone(),
                external_url: None,
                ctx_size,
                threads: defaults.threads,
                gpu_layers,
                available_vram_bytes: None,
                available_ram_bytes,
                moe_cpu_offload: None,
                moe_cache_mib: None,
                moe_cache_host_mib: None,
                moe_cache_cpu_share: None,
                capabilities_override: None,
                capability_probe_error_override: None,
                flash_attn: true,
                kv_cache_type: defaults.kv_cache_type.clone(),
                parallel_slots: DEFAULT_LLAMACPP_PARALLEL_SLOTS,
                startup_timeout_secs: defaults.startup_timeout_secs,
                max_oom_retries: DEFAULT_MAX_OOM_RETRIES,
                plan: None,
            })))
        }
        "candle" => {
            let model_path = weights_path.unwrap_or_else(|| PathBuf::from(model_id));
            Ok(BackendRestartSpec::Candle(CandleEmbeddedConfig {
                model_path,
                model_id: model_id.to_string(),
                nvme_quota_bytes: nvme_quota_gb.saturating_mul(BYTES_PER_GB_U64),
                chunk_size_override: None,
                prefer_cuda: true,
                evict_cold_layers: false,
                split_moe_to_cpu: true,
            }))
        }
        "mistralrs" => Ok(BackendRestartSpec::MistralRs(Box::new(EngineConfig {
            model_id: model_id.to_string(),
            weights_path,
            nvme_quota_bytes: nvme_quota_gb.saturating_mul(BYTES_PER_GB_U64),
            chunk_size_override: None,
            internal_port: defaults.internal_port,
            mistralrs_bin: defaults.mistralrs_bin.clone(),
            external_url: None,
            quantization: "q4k".to_string(),
            from_uqff,
            max_seqs: 2,
            max_model_len: None,
            gpu_layers,
            available_vram_bytes: None,
            startup_timeout_secs: defaults.startup_timeout_secs,
            max_oom_retries: DEFAULT_MAX_OOM_RETRIES,
            plan: None,
        }))),
        other => Err(anyhow::anyhow!("Desteklenmeyen backend: {other}")),
    }
}

async fn launch_backend_from_spec(
    state: &AppState,
    spec: &BackendRestartSpec,
    defaults: &RuntimeSpawnDefaults,
    started: Instant,
) -> anyhow::Result<ActiveBackendSlot> {
    if let BackendRestartSpec::NonRestartable { reason } = spec {
        return Err(anyhow::anyhow!(
            "Eski arka uç otomatik geri yüklenemez: {reason}"
        ));
    }

    #[cfg(test)]
    if let Some(hook) = state
        .swap_launcher_override
        .lock()
        .ok()
        .and_then(|g| g.clone())
    {
        return hook(spec.clone()).await;
    }

    let _ = state;
    match spec {
        BackendRestartSpec::KeepInMemory => Err(anyhow::anyhow!(
            "Bellekte korunması gereken arka uç yeniden başlatılamaz."
        )),
        BackendRestartSpec::NonRestartable { reason } => Err(anyhow::anyhow!(
            "Eski arka uç otomatik geri yüklenemez: {reason}"
        )),
        BackendRestartSpec::Mock {
            model_id,
            weights_path,
        } => {
            let backend: Arc<dyn crate::bridge::InferenceBackend> =
                Arc::new(MockBackend::new(model_id.clone()));
            Ok(ActiveBackendSlot::new(
                backend,
                model_id.clone(),
                "mock",
                weights_path.clone(),
                Some(started.elapsed().as_secs_f64() * 1000.0),
            )
            .with_restart_spec(spec.clone()))
        }
        BackendRestartSpec::LlamaCpp(cfg) => {
            let model_id = cfg.model_id.clone();
            let weights_path = cfg.model_path.clone();
            let backend = LlamaCppManagedBackend::spawn_from_config((**cfg).clone())?;
            let timeout = backend.startup_timeout();
            backend.wait_until_ready(timeout).await?;
            Ok(ActiveBackendSlot::new(
                Arc::new(backend),
                model_id,
                "llamacpp-moe",
                weights_path,
                Some(started.elapsed().as_secs_f64() * 1000.0),
            )
            .with_restart_spec(spec.clone()))
        }
        BackendRestartSpec::Candle(cfg) => {
            let model_id = cfg.model_id.clone();
            let model_path = cfg.model_path.clone();
            let cfg_clone = cfg.clone();
            let backend =
                tokio::task::spawn_blocking(move || CandleEmbeddedBackend::load(cfg_clone))
                    .await
                    .map_err(|e| anyhow::anyhow!(e.to_string()))??;
            Ok(ActiveBackendSlot::new(
                Arc::new(backend),
                model_id,
                "candle-embedded",
                Some(model_path),
                Some(started.elapsed().as_secs_f64() * 1000.0),
            )
            .with_restart_spec(spec.clone()))
        }
        BackendRestartSpec::MistralRs(cfg) => {
            let model_id = cfg.model_id.clone();
            let weights_path = cfg.weights_path.clone();
            let backend = VeloceEngineBackend::new((**cfg).clone())?;
            let timeout = backend.startup_timeout();
            backend.wait_until_ready(timeout).await?;
            Ok(ActiveBackendSlot::new(
                Arc::new(backend),
                model_id,
                "velocers-engine",
                weights_path,
                Some(started.elapsed().as_secs_f64() * 1000.0),
            )
            .with_restart_spec(spec.clone()))
        }
        BackendRestartSpec::ReconstructFromDefaults {
            backend_kind,
            model_id,
            weights_path,
            nvme_quota_gb,
            ctx_size,
            gpu_layers,
        } => {
            let from_uqff = default_catalog()
                .into_iter()
                .find(|m| catalog_model_matches(m, model_id))
                .and_then(|s| s.uqff_file.map(str::to_string));
            let expanded = build_target_restart_spec(
                backend_kind,
                model_id,
                weights_path.clone(),
                *nvme_quota_gb,
                *ctx_size,
                *gpu_layers,
                from_uqff,
                defaults,
            )?;
            Box::pin(launch_backend_from_spec(
                state, &expanded, defaults, started,
            ))
            .await
        }
    }
}

/// `POST /api/models/load` — Çalışan VeloceRS arka ucunda modeli canlı olarak değiştirir (hot-swap).
/// `POST /api/models/select` yalnızca önizleme (preview_only) olarak kalır.
pub async fn post_load_model(
    State(state): State<Arc<AppState>>,
    Json(req): Json<LoadModelRequest>,
) -> Result<(StatusCode, Json<Value>), (StatusCode, Json<Value>)> {
    let raw_model = req
        .model_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let raw_weights = req
        .weights_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    if raw_model.is_none() && raw_weights.is_none() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": {
                    "type": "invalid_request",
                    "message": "model_id veya weights_path alanlarından en az biri sağlanmalıdır."
                }
            })),
        ));
    }

    let validated_weights = match raw_weights {
        Some(ref wp) => {
            let clean = validate_model_path(wp, &state.allowed_model_roots()).map_err(|e| {
                (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "error": { "type": "invalid_path", "message": e.to_string() } })),
                )
            })?;
            if !clean.exists() {
                return Err((
                    StatusCode::BAD_REQUEST,
                    Json(json!({
                        "error": {
                            "type": "file_not_found",
                            "message": format!("Ağırlık dosyası/dizini bulunamadı: {}", clean.display())
                        }
                    })),
                ));
            }
            Some(clean)
        }
        None => None,
    };

    let effective_model_id = raw_model.unwrap_or_else(|| {
        validated_weights
            .as_ref()
            .and_then(|p| p.file_stem())
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "local-model".to_string())
    });

    let defaults = state
        .spawn_defaults
        .lock()
        .ok()
        .map(|d| d.clone())
        .unwrap_or_default();

    let requested_backend = req.backend.as_deref().unwrap_or("auto");
    #[cfg(test)]
    let has_test_override = state.has_swap_launcher_override();
    #[cfg(not(test))]
    let has_test_override = false;

    let llama_available = has_test_override
        || detect_llama_server().is_some()
        || find_binary(&defaults.llama_server_bin).is_some();
    let mistralrs_available = has_test_override
        || find_binary("mistralrs").is_some()
        || find_binary(&defaults.mistralrs_bin).is_some();
    let target_backend = resolve_target_backend_name(
        requested_backend,
        &effective_model_id,
        validated_weights.as_deref(),
        llama_available,
        mistralrs_available,
    )
    .map_err(|msg| {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": { "type": "backend_unavailable", "message": msg } })),
        )
    })?;

    let swap_guard = Arc::clone(&state.swap_lock).try_lock_owned().map_err(|_| {
        (
            StatusCode::CONFLICT,
            Json(json!({
                "error": {
                    "type": "swap_in_progress",
                    "message": "Başka bir model yükleme işlemi zaten sürüyor."
                }
            })),
        )
    })?;

    let nvme_quota_gb = req.nvme_quota_gb.unwrap_or(defaults.nvme_quota_gb);
    let ctx_size = req
        .ctx_size
        .unwrap_or(defaults.ctx_size)
        .clamp(1024, 131_072);
    let gpu_layers = req.gpu_layers.or(defaults.gpu_layers);
    let save_active_plan = req.save_active_plan && !state.is_test_fixture();
    let sync_agent = req.sync_agent_config && !state.is_test_fixture();

    // Katalogdan llamacpp / mistralrs için repo eşlemesi yap.
    let catalog_spec = default_catalog()
        .into_iter()
        .find(|m| catalog_model_matches(m, &effective_model_id));
    let resolved_model_id = if validated_weights.is_none()
        && let Some(ref spec) = catalog_spec
    {
        match target_backend {
            "llamacpp" => spec.gguf_repo_id.unwrap_or(spec.repo_id).to_string(),
            _ => spec.repo_id.to_string(),
        }
    } else {
        effective_model_id.clone()
    };

    let load_id = format!("load_{}", unix_now_secs());
    state.set_model_load_status(ModelLoadState::Loading {
        load_id: load_id.clone(),
        target_model: resolved_model_id.clone(),
        target_backend: target_backend.to_string(),
        phase: "starting".to_string(),
        started_at_unix_secs: unix_now_secs(),
    });

    let response_body = json!({
        "load_id": load_id,
        "status": "loading",
        "target_model": resolved_model_id,
        "target_backend": target_backend,
    });

    let task_state = Arc::clone(&state);
    let task_load_id = load_id.clone();
    let task_model = resolved_model_id.clone();
    let task_weights = validated_weights.clone();
    let task_backend = target_backend;
    let from_uqff = catalog_spec
        .as_ref()
        .and_then(|s| s.uqff_file.map(str::to_string));

    tokio::spawn(async move {
        let _guard = swap_guard;
        let started = Instant::now();

        let target_spec = match build_target_restart_spec(
            task_backend,
            &task_model,
            task_weights.clone(),
            nvme_quota_gb,
            ctx_size,
            gpu_layers,
            from_uqff,
            &defaults,
        ) {
            Ok(spec) => spec,
            Err(err) => {
                task_state.set_model_load_status(ModelLoadState::Failed {
                    load_id: task_load_id,
                    target_model: task_model,
                    target_backend: task_backend.to_string(),
                    error: err.to_string(),
                    failed_at_unix_secs: unix_now_secs(),
                    rollback_succeeded: Some(true),
                    rollback_error: None,
                });
                return;
            }
        };

        let mut preserved_slot: Option<ActiveBackendSlot> = None;
        let mut old_rollback_info: Option<(BackendRestartSpec, String, Option<PathBuf>)> = None;

        let need_transition_slot = task_backend != "mock"
            || task_state.active_slot_holds_exclusive_resources()
            || has_test_override;

        if need_transition_slot {
            let old_slot = task_state.swap_active_backend(ActiveBackendSlot::new(
                Arc::new(TransitioningBackend::new(task_model.clone())),
                task_model.clone(),
                "loading",
                None,
                None,
            ));
            let old_restart_spec = old_slot.derive_restart_spec(&defaults);
            let old_model_id = old_slot.model_id.clone();
            let old_weights = old_slot.weights_path.clone();

            if old_slot.holds_exclusive_resources() {
                // Eski motor VRAM/port kaynağını tutuyor: yeni motoru başlatmadan önce kapat,
                // ancak başarısızlıkta geri başlatabilmek için yeniden başlatma bilgisini sakla.
                old_rollback_info = Some((old_restart_spec, old_model_id, old_weights));
                drop(old_slot);
                tokio::time::sleep(Duration::from_millis(200)).await;
            } else {
                // Özel donanım/port tutmayan eski motoru bellekte koru (hızlı/sıfır-kayıplı rollback).
                old_rollback_info = Some((old_restart_spec, old_model_id, old_weights));
                preserved_slot = Some(old_slot);
            }

            task_state.set_model_load_status(ModelLoadState::Loading {
                load_id: task_load_id.clone(),
                target_model: task_model.clone(),
                target_backend: task_backend.to_string(),
                phase: format!("loading_{task_backend}"),
                started_at_unix_secs: unix_now_secs(),
            });
        }

        let result = launch_backend_from_spec(&task_state, &target_spec, &defaults, started).await;

        match result {
            Ok(slot) => {
                let model_id = slot.model_id.clone();
                let backend_label = slot.backend_label;
                let weights_str = slot
                    .weights_path
                    .as_ref()
                    .map(|p| p.to_string_lossy().into_owned());
                let load_ms = slot.load_duration_ms.unwrap_or(0.0);
                let _old = task_state.swap_active_backend(slot);
                drop(preserved_slot);

                if let Ok(mut dash) = task_state.dashboard.lock() {
                    dash.preview_model_id = model_id.clone();
                    dash.preview_nvme_quota_gb = nvme_quota_gb;
                    dash.initial_preview_nvme_quota_gb = nvme_quota_gb;
                }

                if save_active_plan {
                    let existing = ActivePlan::load_default().map(|(_, p)| p);
                    let pref = match task_backend {
                        "llamacpp" => PreferredBackend::Llamacpp,
                        "candle" => PreferredBackend::Candle,
                        "mistralrs" => PreferredBackend::Mistralrs,
                        _ => PreferredBackend::Auto,
                    };
                    let mut next_plan = existing.unwrap_or(ActivePlan {
                        version: 2,
                        model_id: model_id.clone(),
                        model_name: catalog_spec
                            .as_ref()
                            .map(|s| s.name.to_string())
                            .unwrap_or_else(|| model_id.clone()),
                        gguf_repo_id: None,
                        preferred_backend: pref,
                        from_uqff: None,
                        weights_path: task_weights.clone(),
                        nvme_quota_gb,
                        agent: defaults.agent,
                        port: task_state.security.bind_port.unwrap_or(8080),
                        context_tokens: ctx_size as u32,
                        saved_unix_secs: unix_now_secs(),
                    });
                    next_plan.model_id = model_id.clone();
                    next_plan.preferred_backend = pref;
                    next_plan.weights_path = task_weights.clone();
                    next_plan.nvme_quota_gb = nvme_quota_gb;
                    next_plan.saved_unix_secs = unix_now_secs();
                    let _ = next_plan.save_default();
                }

                if sync_agent && defaults.agent != AgentTarget::None {
                    let base_url = task_state.security.base_url();
                    let key = task_state.security.display_api_key();
                    let _ = sync_agent_config_file(defaults.agent, &base_url, &model_id, key);
                }

                task_state.set_model_load_status(ModelLoadState::Ready {
                    load_id: task_load_id,
                    model_id,
                    backend_label: backend_label.to_string(),
                    weights_path: weights_str,
                    load_duration_ms: load_ms,
                    completed_at_unix_secs: unix_now_secs(),
                });
            }
            Err(err) => {
                let (rollback_succeeded, rollback_error) = if let Some(old_slot) = preserved_slot {
                    let _ = task_state.swap_active_backend(old_slot);
                    (Some(true), None)
                } else if let Some((old_restart_spec, old_model_id, old_weights)) =
                    old_rollback_info
                {
                    task_state.set_model_load_status(ModelLoadState::Loading {
                        load_id: task_load_id.clone(),
                        target_model: task_model.clone(),
                        target_backend: task_backend.to_string(),
                        phase: "rolling_back".to_string(),
                        started_at_unix_secs: unix_now_secs(),
                    });
                    tokio::time::sleep(Duration::from_millis(150)).await;
                    match launch_backend_from_spec(
                        &task_state,
                        &old_restart_spec,
                        &defaults,
                        Instant::now(),
                    )
                    .await
                    {
                        Ok(restored_slot) => {
                            let _ = task_state.swap_active_backend(restored_slot);
                            (Some(true), None)
                        }
                        Err(rb_err) => {
                            let rb_msg = rb_err.to_string();
                            let _ = task_state.swap_active_backend(ActiveBackendSlot::new(
                                Arc::new(UnavailableBackend::new(format!(
                                    "Yeni model yüklemesi ({err}) ve eski model geri yüklemesi ({rb_msg}) başarısız oldu."
                                ))),
                                old_model_id,
                                "unavailable",
                                old_weights,
                                None,
                            ));
                            (Some(false), Some(rb_msg))
                        }
                    }
                } else {
                    (Some(true), None)
                };

                task_state.set_model_load_status(ModelLoadState::Failed {
                    load_id: task_load_id,
                    target_model: task_model,
                    target_backend: task_backend.to_string(),
                    error: err.to_string(),
                    failed_at_unix_secs: unix_now_secs(),
                    rollback_succeeded,
                    rollback_error,
                });
            }
        }
    });

    Ok((StatusCode::ACCEPTED, Json(response_body)))
}

// ─────────────────────────────────────────────────────────────────────────────
// Canlı Çıkarım ve Model Yükleme Kıyaslayıcıları
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferenceBenchRun {
    pub run_index: usize,
    pub ttft_ms: f64,
    pub total_ms: f64,
    pub decode_ms: f64,
    pub input_tokens: u32,
    pub output_tokens: u32,
    pub prefill_tps: f64,
    pub decode_tps: f64,
    pub overall_tps: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferenceBenchReport {
    pub model_id: String,
    pub backend_label: String,
    pub prompt: String,
    pub max_tokens: u32,
    pub runs: Vec<InferenceBenchRun>,
    pub avg_ttft_ms: f64,
    pub avg_prefill_tps: f64,
    pub avg_decode_tps: f64,
    pub avg_overall_tps: f64,
    pub avg_total_ms: f64,
    pub total_input_tokens: u32,
    pub total_output_tokens: u32,
    pub physical_read_delta_bytes: Option<u64>,
    pub logical_read_delta_bytes: Option<u64>,
    pub cache_hits_delta: Option<u64>,
    pub cache_misses_delta: Option<u64>,
    pub evictions_delta: Option<u64>,
    pub completed_at_unix_secs: u64,
}

#[derive(Debug, Deserialize)]
pub struct InferenceBenchRequest {
    pub prompt: Option<String>,
    pub max_tokens: Option<u32>,
    pub runs: Option<usize>,
}

/// `POST /api/bench/inference` — Aktif model üzerinde canlı streaming TTFT / prefill / decode
/// T/s kıyaslaması çalıştırır.
pub async fn post_run_inference_bench(
    State(state): State<Arc<AppState>>,
    Json(req): Json<InferenceBenchRequest>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let prompt = req
        .prompt
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("Write a concise Rust function that checks if a number is prime.")
        .to_string();
    let max_tokens = req.max_tokens.unwrap_or(64).clamp(8, 512);
    let num_runs = req.runs.unwrap_or(1).clamp(1, 5);

    let backend = state.active_backend();
    let model_id = state.active_model_id();
    let backend_label = state.active_backend_label();
    let pool_before = backend.pool_telemetry();

    let mut runs = Vec::with_capacity(num_runs);
    for idx in 0..num_runs {
        let canonical = CanonicalRequest {
            model: model_id.clone(),
            messages: vec![CanonicalMessage {
                role: CanonicalRole::User,
                content: vec![CanonicalContentBlock::Text(prompt.clone())],
            }],
            tools: Vec::new(),
            max_tokens: Some(max_tokens),
            temperature: Some(0.0),
            stream: true,
        };
        let started = Instant::now();
        let mut rx = backend.stream_complete(canonical).await.map_err(|e| {
            let status = if e
                .downcast_ref::<crate::bridge::BackendOverloadedError>()
                .is_some()
            {
                StatusCode::SERVICE_UNAVAILABLE
            } else {
                StatusCode::INTERNAL_SERVER_ERROR
            };
            (status, Json(json!({ "error": e.to_string() })))
        })?;

        let mut first_token_ms: Option<f64> = None;
        let mut streamed_chars = 0usize;
        let mut input_tokens = 0u32;
        let mut output_tokens = 0u32;

        while let Some(ev) = rx.recv().await {
            match ev {
                StreamEvent::TextDelta(t) | StreamEvent::ReasoningDelta(t) => {
                    if first_token_ms.is_none() {
                        first_token_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
                    }
                    streamed_chars = streamed_chars.saturating_add(t.chars().count());
                }
                StreamEvent::ToolCallStart { .. } => {
                    if first_token_ms.is_none() {
                        first_token_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
                    }
                }
                StreamEvent::ToolCallArgsDelta {
                    arguments_delta, ..
                } => {
                    streamed_chars = streamed_chars.saturating_add(arguments_delta.chars().count());
                }
                StreamEvent::Finish { usage, .. } => {
                    input_tokens = usage.input_tokens;
                    output_tokens = usage.output_tokens;
                }
                StreamEvent::Error(msg) => {
                    return Err((
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(json!({ "error": msg })),
                    ));
                }
                StreamEvent::Start { .. } => {}
            }
        }

        let total_ms = started.elapsed().as_secs_f64() * 1000.0;
        let ttft_ms = first_token_ms.unwrap_or(total_ms);
        let decode_ms = (total_ms - ttft_ms).max(0.0);
        if input_tokens == 0 {
            input_tokens = (prompt.chars().count() / 4).max(1) as u32;
        }
        if output_tokens == 0 && streamed_chars > 0 {
            output_tokens = (streamed_chars / 4).max(1) as u32;
        }
        let prefill_tps = if ttft_ms > 0.0 {
            input_tokens as f64 / (ttft_ms / 1000.0)
        } else {
            0.0
        };
        let decode_tps = if output_tokens > 1 && decode_ms > 0.5 {
            (output_tokens - 1) as f64 / (decode_ms / 1000.0)
        } else if output_tokens > 0 && total_ms > 0.0 {
            output_tokens as f64 / (total_ms / 1000.0)
        } else {
            0.0
        };
        let overall_tps = if total_ms > 0.0 {
            output_tokens as f64 / (total_ms / 1000.0)
        } else {
            0.0
        };

        state.record_completion(output_tokens, Duration::from_secs_f64(total_ms / 1000.0));
        runs.push(InferenceBenchRun {
            run_index: idx + 1,
            ttft_ms,
            total_ms,
            decode_ms,
            input_tokens,
            output_tokens,
            prefill_tps,
            decode_tps,
            overall_tps,
        });
    }

    let pool_after = backend.pool_telemetry();
    let (phys_delta, log_delta, hits_delta, miss_delta, evict_delta) =
        match (pool_before, pool_after) {
            (Some(b), Some(a)) => (
                Some(
                    a.physical_nvme_read_bytes
                        .saturating_sub(b.physical_nvme_read_bytes),
                ),
                Some(
                    a.logical_bytes_accessed
                        .saturating_sub(b.logical_bytes_accessed),
                ),
                Some(a.cache_hits.saturating_sub(b.cache_hits)),
                Some(a.cache_misses.saturating_sub(b.cache_misses)),
                Some(a.evictions.saturating_sub(b.evictions)),
            ),
            _ => (None, None, None, None, None),
        };

    let n = runs.len() as f64;
    let report = InferenceBenchReport {
        model_id,
        backend_label: backend_label.to_string(),
        prompt,
        max_tokens,
        avg_ttft_ms: runs.iter().map(|r| r.ttft_ms).sum::<f64>() / n,
        avg_prefill_tps: runs.iter().map(|r| r.prefill_tps).sum::<f64>() / n,
        avg_decode_tps: runs.iter().map(|r| r.decode_tps).sum::<f64>() / n,
        avg_overall_tps: runs.iter().map(|r| r.overall_tps).sum::<f64>() / n,
        avg_total_ms: runs.iter().map(|r| r.total_ms).sum::<f64>() / n,
        total_input_tokens: runs.iter().map(|r| r.input_tokens).sum(),
        total_output_tokens: runs.iter().map(|r| r.output_tokens).sum(),
        physical_read_delta_bytes: phys_delta,
        logical_read_delta_bytes: log_delta,
        cache_hits_delta: hits_delta,
        cache_misses_delta: miss_delta,
        evictions_delta: evict_delta,
        completed_at_unix_secs: unix_now_secs(),
        runs,
    };

    if let Ok(mut dash) = state.dashboard.lock() {
        dash.last_inference_bench = Some(report.clone());
    }

    Ok(Json(json!({ "report": report })))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelLoadBenchReport {
    pub active_model: String,
    pub active_backend: String,
    pub last_model_load_ms: Option<f64>,
    pub readiness_probe_ms: f64,
    pub probed_path: Option<String>,
    pub format: Option<String>,
    pub file_size_bytes: Option<u64>,
    pub sampled_bytes: Option<u64>,
    pub header_parse_ms: Option<f64>,
    pub cold_read_ms: Option<f64>,
    pub cold_mb_s: Option<f64>,
    pub cold_physical_read_bytes: Option<u64>,
    pub warm_read_ms: Option<f64>,
    pub warm_mb_s: Option<f64>,
    pub pool_telemetry: Option<PoolTelemetry>,
    pub spillover: Option<SpilloverSummary>,
    pub completed_at_unix_secs: u64,
}

#[derive(Debug, Deserialize)]
pub struct ModelLoadBenchRequest {
    pub path: Option<String>,
}

/// `POST /api/bench/model-load` — Aktif ağırlık dosyası (veya verilen yerel yol) üzerinde
/// başlık ayrıştırma + soğuk/sıcak `mmap` okuma hızı ve arka uç hazırlık süresini ölçer.
pub async fn post_run_model_load_bench(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ModelLoadBenchRequest>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let target_path = match req.path.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw) => {
            let valid = validate_model_path(raw, &state.allowed_model_roots()).map_err(|e| {
                (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "error": e.to_string() })),
                )
            })?;
            Some(valid)
        }
        None => state.active_weights_path(),
    };

    let probe_start = Instant::now();
    let backend = state.active_backend();
    let _models = backend.list_models();
    let readiness_probe_ms = probe_start.elapsed().as_secs_f64() * 1000.0;
    let active_model = state.active_model_id();
    let active_backend = state.active_backend_label().to_string();
    let last_model_load_ms = state.active_load_duration_ms();
    let pool_telemetry = backend.pool_telemetry();
    let spillover = backend.spillover_summary();

    let mut report = ModelLoadBenchReport {
        active_model,
        active_backend,
        last_model_load_ms,
        readiness_probe_ms,
        probed_path: target_path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned()),
        format: None,
        file_size_bytes: None,
        sampled_bytes: None,
        header_parse_ms: None,
        cold_read_ms: None,
        cold_mb_s: None,
        cold_physical_read_bytes: None,
        warm_read_ms: None,
        warm_mb_s: None,
        pool_telemetry,
        spillover,
        completed_at_unix_secs: unix_now_secs(),
    };

    if let Some(ref p) = target_path
        && p.is_file()
    {
        let p_clone = p.clone();
        let measured = tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
            use std::io::Read;
            let meta = std::fs::metadata(&p_clone)?;
            let file_size = meta.len();
            let ext = p_clone
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("bin")
                .to_ascii_lowercase();

            // 1. Başlık ayrıştırma süresi (GGUF ise ilk 4 MiB'a kadar başlık ayrıştır)
            let hdr_start = Instant::now();
            if ext == "gguf" {
                let mut f = std::fs::File::open(&p_clone)?;
                let cap = (file_size as usize).min(4 * 1024 * 1024);
                let mut buf = vec![0u8; cap];
                let n = f.read(&mut buf)?;
                buf.truncate(n);
                let _ = crate::hub::parse_gguf_header_prefix(&buf, Some(file_size));
            } else {
                let mut f = std::fs::File::open(&p_clone)?;
                let cap = (file_size as usize).min(64 * 1024);
                let mut buf = vec![0u8; cap];
                let _ = f.read(&mut buf)?;
            }
            let header_parse_ms = hdr_start.elapsed().as_secs_f64() * 1000.0;

            // 2. Soğuk & sıcak mmap okuma (en fazla 64 MiB örnek)
            let sample_len = (file_size as usize).min(64 * 1024 * 1024);
            let file = std::fs::File::open(&p_clone)?;
            #[cfg(target_os = "linux")]
            unsafe {
                use std::os::unix::io::AsRawFd;
                libc::posix_fadvise(
                    file.as_raw_fd(),
                    0,
                    sample_len as libc::off_t,
                    libc::POSIX_FADV_DONTNEED,
                );
            }
            let mmap = unsafe { memmap2::MmapOptions::new().map(&file)? };

            let io_before = ProcIoStats::read_current();
            let cold_start = Instant::now();
            let mut acc: u64 = 0;
            for chunk in mmap[..sample_len].chunks(4096) {
                acc = acc.wrapping_add(chunk[0] as u64);
            }
            std::hint::black_box(acc);
            let cold_ms = cold_start.elapsed().as_secs_f64() * 1000.0;
            let io_after = ProcIoStats::read_current();
            let cold_phys = match (io_before, io_after) {
                (Some(b), Some(a)) => Some(a.read_bytes.saturating_sub(b.read_bytes)),
                _ => None,
            };
            let cold_mb_s = if cold_ms > 0.0 {
                (sample_len as f64 / (1024.0 * 1024.0)) / (cold_ms / 1000.0)
            } else {
                0.0
            };

            let warm_start = Instant::now();
            let mut acc2: u64 = 0;
            for chunk in mmap[..sample_len].chunks(4096) {
                acc2 = acc2.wrapping_add(chunk[0] as u64);
            }
            std::hint::black_box(acc2);
            let warm_ms = warm_start.elapsed().as_secs_f64() * 1000.0;
            let warm_mb_s = if warm_ms > 0.0 {
                (sample_len as f64 / (1024.0 * 1024.0)) / (warm_ms / 1000.0)
            } else {
                0.0
            };

            Ok((
                ext,
                file_size,
                sample_len as u64,
                header_parse_ms,
                cold_ms,
                cold_mb_s,
                cold_phys,
                warm_ms,
                warm_mb_s,
            ))
        })
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": e.to_string() })),
            )
        })?
        .map_err(|e| {
            (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": e.to_string() })),
            )
        })?;

        report.format = Some(measured.0);
        report.file_size_bytes = Some(measured.1);
        report.sampled_bytes = Some(measured.2);
        report.header_parse_ms = Some(measured.3);
        report.cold_read_ms = Some(measured.4);
        report.cold_mb_s = Some(measured.5);
        report.cold_physical_read_bytes = measured.6;
        report.warm_read_ms = Some(measured.7);
        report.warm_mb_s = Some(measured.8);
    }

    if let Ok(mut dash) = state.dashboard.lock() {
        dash.last_model_load_bench = Some(report.clone());
    }

    Ok(Json(json!({ "report": report })))
}

// ─────────────────────────────────────────────────────────────────────────────
// Canlı Ajan Trafiği ve `tool_call` İzleyici (`/api/traffic`)
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
pub struct TrafficQuery {
    pub agent: Option<String>,
    pub limit: Option<usize>,
}

/// `GET /api/traffic` — Yerel köprüden geçen canlı ajan istekleri ve `tool_call` kayıtları.
pub async fn get_traffic(
    State(state): State<Arc<AppState>>,
    Query(query): Query<TrafficQuery>,
) -> Json<Value> {
    let limit = query.limit.unwrap_or(50);
    let (total, entries) = state.traffic.list(query.agent.as_deref(), limit);
    Json(json!({
        "total": total,
        "entries": entries,
    }))
}

/// `POST /api/traffic/clear` — Trafik tamponunu temizler.
pub async fn post_clear_traffic(State(state): State<Arc<AppState>>) -> Json<Value> {
    state.traffic.clear();
    Json(json!({ "cleared": true }))
}

fn resolve_ui_dir_from_candidates(candidates: &[PathBuf]) -> Option<PathBuf> {
    candidates
        .iter()
        .find(|dir| dir.join("index.html").is_file())
        .cloned()
}

fn resolve_ui_dir(state: &AppState) -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(dash) = state.dashboard.lock()
        && let Some(ref dir) = dash.ui_dir
    {
        candidates.push(dir.clone());
    }
    if let Some(env_dir) = std::env::var_os("VELOCERS_UI_DIR")
        && !env_dir.is_empty()
    {
        candidates.push(PathBuf::from(env_dir));
    }
    candidates.push(PathBuf::from("ui/dist"));
    if let Some(xdg_data) = std::env::var_os("XDG_DATA_HOME")
        && !xdg_data.is_empty()
    {
        candidates.push(PathBuf::from(xdg_data).join("velocers/ui/dist"));
    }
    if let Some(home) = std::env::var_os("HOME") {
        candidates.push(PathBuf::from(home).join(".local/share/velocers/ui/dist"));
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(exe_dir) = exe.parent()
    {
        candidates.push(exe_dir.join("ui/dist"));
        candidates.push(exe_dir.join("../share/velocers/ui/dist"));
    }
    candidates.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("ui/dist"));

    resolve_ui_dir_from_candidates(&candidates)
}

fn mime_for_path(path: &Path) -> &'static str {
    match path.extension().and_then(|e| e.to_str()) {
        Some("html") => "text/html; charset=utf-8",
        Some("js") | Some("mjs") => "application/javascript; charset=utf-8",
        Some("css") => "text/css; charset=utf-8",
        Some("svg") => "image/svg+xml",
        Some("png") => "image/png",
        Some("jpg") | Some("jpeg") => "image/jpeg",
        Some("ico") => "image/x-icon",
        Some("json") => "application/json; charset=utf-8",
        Some("woff2") => "font/woff2",
        _ => "application/octet-stream",
    }
}

/// `GET /` — Derlenmiş WebUI (`ui/dist/index.html`) veya kurulum bilgilendirme sayfası sunar.
/// Oturum çerezi yalnızca gerçek loopback istemci, güvenilir `Host` ve izinli `Sec-Fetch-Site`
/// / `Origin` bağlamında atanır (`HttpOnly; SameSite=Strict; Path=/`).
pub async fn serve_index(
    State(state): State<Arc<AppState>>,
    req: axum::http::Request<Body>,
) -> Response {
    let peer = req
        .extensions()
        .get::<axum::extract::ConnectInfo<std::net::SocketAddr>>()
        .map(|ci| ci.0);
    let issue_cookie =
        super::security::can_issue_webui_session_cookie(req.headers(), peer, &state.security);
    let cookie = state.security.session_cookie_header();

    if let Some(dir) = resolve_ui_dir(&state)
        && let Ok(bytes) = tokio::fs::read(dir.join("index.html")).await
    {
        let mut builder = Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "text/html; charset=utf-8")
            .header(header::CACHE_CONTROL, "no-store");
        if issue_cookie {
            builder = builder.header(header::SET_COOKIE, cookie);
        }
        return builder
            .body(Body::from(bytes))
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    }

    let mut resp = Html(
        "<!doctype html><html><body style='background:#070b14;color:#e2e8f0;font-family:sans-serif;padding:2rem'>\
         <h2>VeloceRS Control Center</h2>\
         <p>API uç noktaları aktif (<code>/api/telemetry</code>, <code>/v1/chat/completions</code>, <code>/v1/messages</code>).</p>\
         <p>WebUI derlemek için: <code>cd ui &amp;&amp; pnpm install &amp;&amp; pnpm build</code></p>\
         </body></html>",
    )
    .into_response();
    resp.headers_mut().insert(
        header::CACHE_CONTROL,
        axum::http::HeaderValue::from_static("no-store"),
    );
    if issue_cookie && let Ok(val) = axum::http::HeaderValue::from_str(&cookie) {
        resp.headers_mut().insert(header::SET_COOKIE, val);
    }
    resp
}

/// `GET /assets/{*path}` — Derlenmiş statik JS/CSS varlıklarını yol geçişine (path traversal)
/// karşı güvenli biçimde sunar.
pub async fn serve_asset(
    State(state): State<Arc<AppState>>,
    AxumPath(rel_path): AxumPath<String>,
) -> Response {
    if rel_path.contains("..") || rel_path.starts_with('/') || rel_path.contains('\\') {
        return StatusCode::BAD_REQUEST.into_response();
    }

    let Some(dir) = resolve_ui_dir(&state) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let file_path = dir.join("assets").join(&rel_path);
    match tokio::fs::read(&file_path).await {
        Ok(bytes) => Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, mime_for_path(&file_path))
            .header(header::CACHE_CONTROL, "public, max-age=31536000, immutable")
            .body(Body::from(bytes))
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response()),
        Err(_) => StatusCode::NOT_FOUND.into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn find_plan_for_model_does_not_substitute_another_model_when_catalog_model_exceeds_hw() {
        let profile = test_hardware_profile();

        let fits = find_plan_for_model(&profile, "qwen2.5-omni-3b", 150)
            .expect("3B model 12 GiB CPU RAM ortamına sığmalı");
        assert_eq!(fits.model.id, "qwen2.5-omni-3b");

        let fits_trimmed = find_plan_for_model(&profile, "  Qwen/Qwen2.5-Omni-3B  ", 150)
            .expect("Katalog repo_id (boşluklu) aynı kayda bağlanmalı");
        assert_eq!(fits_trimmed.model.id, "qwen2.5-omni-3b");

        assert!(find_plan_for_model(&profile, "   ", 150).is_none());
        assert!(
            find_plan_for_model(&profile, "gemma-4-26b-a4b", 150).is_none(),
            "Sığmayan katalog modeli başka bir modele (ör. qwen3-8b) sessizce düşmemeli"
        );
        assert!(find_plan_for_model(&profile, "llama-3.3-70b-instruct", 150).is_none());
    }

    #[test]
    fn compute_preview_diff_tracks_budget_mismatch_separately_from_active_pool() {
        let pool_50gb = PoolTelemetry {
            quota_bytes: 50_000_000_000,
            working_set_budget_bytes: 50_000_000_000,
            ..Default::default()
        };

        // 1. Aktif pool varken aynı model + aynı bütçe -> fark yok
        let matching = compute_preview_diff(
            "Qwen/Qwen2.5-Coder-3B-Instruct",
            "Qwen/Qwen2.5-Coder-3B-Instruct",
            50,
            200,
            Some(&pool_50gb),
        );
        assert_eq!(matching.preview_nvme_quota_gb, 50);
        assert_eq!(matching.preview_nvme_budget_bytes, 50_000_000_000);
        assert_eq!(
            matching.active_pool_working_set_budget_bytes,
            Some(50_000_000_000)
        );
        assert!(!matching.preview_model_differs_from_active);
        assert!(!matching.preview_budget_differs_from_active);
        assert!(!matching.preview_differs_from_active);

        // 2. Aktif pool varken aynı model + farklı önizleme bütçesi -> uyarı KORUNMALI
        let budget_only = compute_preview_diff(
            "Qwen/Qwen2.5-Coder-3B-Instruct",
            "Qwen/Qwen2.5-Coder-3B-Instruct",
            200,
            200,
            Some(&pool_50gb),
        );
        assert_eq!(budget_only.preview_nvme_budget_bytes, 200_000_000_000);
        assert_eq!(
            budget_only.active_pool_working_set_budget_bytes,
            Some(50_000_000_000)
        );
        assert!(!budget_only.preview_model_differs_from_active);
        assert!(budget_only.preview_budget_differs_from_active);
        assert!(budget_only.preview_differs_from_active);

        // 3. Aktif pool varken farklı model + aynı bütçe -> model farkı işaretlenmeli
        let model_only = compute_preview_diff(
            "Qwen/Qwen2.5-Omni-3B",
            "Qwen/Qwen2.5-Coder-3B-Instruct",
            50,
            50,
            Some(&pool_50gb),
        );
        assert!(model_only.preview_model_differs_from_active);
        assert!(!model_only.preview_budget_differs_from_active);
        assert!(model_only.preview_differs_from_active);

        // 4. Aktif pool yokken (None) aktif bütçe uydurulmamalı; başlangıç kotasına göre kıyaslanmalı
        let no_pool_same = compute_preview_diff(
            "Qwen/Qwen2.5-Coder-3B-Instruct",
            "Qwen/Qwen2.5-Coder-3B-Instruct",
            200,
            200,
            None,
        );
        assert_eq!(no_pool_same.active_pool_working_set_budget_bytes, None);
        assert!(!no_pool_same.preview_budget_differs_from_active);
        assert!(!no_pool_same.preview_differs_from_active);

        let no_pool_changed = compute_preview_diff(
            "Qwen/Qwen2.5-Coder-3B-Instruct",
            "Qwen/Qwen2.5-Coder-3B-Instruct",
            100,
            200,
            None,
        );
        assert_eq!(no_pool_changed.active_pool_working_set_budget_bytes, None);
        assert!(!no_pool_changed.preview_model_differs_from_active);
        assert!(no_pool_changed.preview_budget_differs_from_active);
        assert!(no_pool_changed.preview_differs_from_active);
    }

    #[test]
    fn memory_architecture_returns_422_error_when_plan_cannot_be_generated_and_validates_numeric_summary()
     {
        let profile = test_hardware_profile();
        let caps = crate::bridge::BridgeCapabilities::text_and_tools_only();

        // 1. Sığan katalog modeli -> geçerli sayısal plan.summary.ram_budget_gib ve tutarlı alanlar
        let ok_body = build_memory_architecture_response(
            &profile,
            "Qwen/Qwen2.5-Coder-3B-Instruct",
            "Qwen/Qwen2.5-Coder-3B-Instruct",
            150,
            150,
            "mock",
            caps,
            None,
            None,
        )
        .expect("3B model geçerli plan döndürmeli");
        assert_eq!(ok_body["preview_model"], "Qwen/Qwen2.5-Coder-3B-Instruct");
        assert_eq!(
            ok_body["active_served_model"],
            "Qwen/Qwen2.5-Coder-3B-Instruct"
        );
        assert_eq!(
            ok_body["plan"]["model"]["repo_id"],
            "Qwen/Qwen2.5-Coder-3B-Instruct"
        );
        let ram_budget = ok_body["plan"]["summary"]["ram_budget_gib"]
            .as_f64()
            .expect("ram_budget_gib sayısal olmalı");
        assert!(ram_budget.is_finite() && ram_budget > 0.0);
        assert!(!ok_body["layer_strip"].as_array().unwrap().is_empty());

        // 2. Sığmayan katalog modeli -> 422 Unprocessable Entity (plan alanı yok)
        let (status, err_body) = build_memory_architecture_response(
            &profile,
            "Qwen/Qwen2.5-Coder-3B-Instruct",
            "meta-llama/Llama-3.3-70B-Instruct",
            150,
            150,
            "mock",
            caps,
            None,
            None,
        )
        .expect_err("70B model 16 GiB RAM üzerinde 422 döndürmeli");
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(err_body["error"]["type"], "plan_unavailable");
        assert!(err_body.get("plan").is_none());
        assert_eq!(
            err_body["preview_model"],
            "meta-llama/Llama-3.3-70B-Instruct"
        );
        assert_eq!(
            err_body["active_served_model"],
            "Qwen/Qwen2.5-Coder-3B-Instruct"
        );

        // 3. Katalog dışı bilinmeyen model -> sessiz fallback yok, 422 Unprocessable Entity
        let (status, err_body) = build_memory_architecture_response(
            &profile,
            "custom/not-in-catalog",
            "custom/not-in-catalog",
            150,
            150,
            "mock",
            caps,
            None,
            None,
        )
        .expect_err("katalog dışı model 422 döndürmeli");
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(err_body["error"]["type"], "plan_unavailable");
        assert!(err_body.get("plan").is_none());
        assert_eq!(err_body["preview_model"], "custom/not-in-catalog");
        assert_eq!(err_body["active_served_model"], "custom/not-in-catalog");
    }

    #[test]
    fn resolve_ui_dir_prefers_first_existing_index_html() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "velocers_ui_dir_test_{}_{}",
            std::process::id(),
            nanos
        ));
        let empty = root.join("empty");
        let first_valid = root.join("first_valid");
        let second_valid = root.join("second_valid");
        std::fs::create_dir_all(&empty).unwrap();
        std::fs::create_dir_all(&first_valid).unwrap();
        std::fs::create_dir_all(&second_valid).unwrap();
        std::fs::write(first_valid.join("index.html"), "<html>first</html>").unwrap();
        std::fs::write(second_valid.join("index.html"), "<html>second</html>").unwrap();

        let candidates = vec![empty.clone(), first_valid.clone(), second_valid];
        assert_eq!(
            resolve_ui_dir_from_candidates(&candidates),
            Some(first_valid)
        );
        assert_eq!(resolve_ui_dir_from_candidates(&[empty]), None);

        let _ = std::fs::remove_dir_all(&root);
    }
}
