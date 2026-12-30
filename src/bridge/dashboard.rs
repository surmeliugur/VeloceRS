use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::body::Body;
use axum::extract::{Path as AxumPath, State};
use axum::http::{StatusCode, header};
use axum::response::{Html, IntoResponse, Response};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::engine::bench::{
    BenchConfig, BenchMode, BenchReport, parse_chunk_sizes, run_benchmark, save_report_to_cache,
};
use crate::engine::nvme_pool::{PoolTelemetry, SpilloverSummary};
use crate::planner::allocator::{AllocationPlan, FitStatus, MemoryTier, rank_candidates};
use crate::planner::{
    ActivePlan, AgentTarget, Architecture, Modality, UserPreferences, default_catalog,
};
use crate::profiler::cache::ProfileCache;
use crate::profiler::system::{detect_cpu_and_memory, detect_gpus, find_disk_metadata};
use crate::profiler::{DiskBenchmark, DiskTier, HardwareProfile};

use super::AppState;
use super::config_gen::generate_agent_config_with_key;
use super::security::validate_bench_path;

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
        .backend
        .list_models()
        .into_iter()
        .find(|m| !m.trim().is_empty())
        .unwrap_or_else(|| state.default_model.clone())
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

    let pool_telemetry: Option<PoolTelemetry> = state.backend.pool_telemetry();
    let spillover: Option<SpilloverSummary> = state.backend.spillover_summary();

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
        "backend": state.backend_label,
        "active_model": served_model,
        "active_served_model": served_model,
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
        "bridge_capabilities": state.backend.capabilities(),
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

    build_memory_architecture_response(
        &profile,
        &served_model,
        &preview_model,
        preview_nvme_quota_gb,
        initial_preview_nvme_quota_gb,
        state.backend_label,
        state.backend.capabilities(),
        state.backend.pool_telemetry(),
        state.backend.spillover_summary(),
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

    let bridge_caps = state.backend.capabilities();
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

    let pool_telemetry = state.backend.pool_telemetry();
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
        "active_backend": state.backend_label,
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

    let body = build_memory_architecture_response(
        &profile,
        &served_model,
        &target_model,
        next_quota,
        initial_preview_nvme_quota_gb,
        state.backend_label,
        state.backend.capabilities(),
        state.backend.pool_telemetry(),
        state.backend.spillover_summary(),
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

/// `GET /api/bench/latest` — Önbellekteki son kıyaslama raporu ve `ProfileCache` kayıtları.
pub async fn get_latest_bench(State(state): State<Arc<AppState>>) -> Json<Value> {
    let report = state
        .dashboard
        .lock()
        .ok()
        .and_then(|d| d.last_bench_report.clone());
    let cache = resolve_profile_cache(&state);

    Json(json!({
        "report": report,
        "profile_cache": cache,
    }))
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
