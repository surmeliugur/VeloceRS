use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Instant, UNIX_EPOCH};

use axum::Json;
use axum::extract::{Path as AxumPath, Query, State};
use axum::http::StatusCode;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::hub::{
    DownloadCancelledError, DownloadOptions, GgufHeaderSummary, GgufTierBytes, HfRepoFile,
    analyze_fit_for_hardware, sanitize_relative_repo_path, select_best_gguf_file,
    validate_supported_single_gguf_filename,
};
use crate::planner::ActivePlan;

use super::AppState;
use super::dashboard::resolve_profile_for_state;
use super::runtime::unix_now_secs;
use super::security::validate_download_dir;

pub const MAX_CONCURRENT_HUB_DOWNLOADS: usize = 2;
pub const DEFAULT_MAX_HUB_DOWNLOAD_BYTES: u64 = 128 * 1024 * 1024 * 1024; // 128 GiB
pub const DISK_SPACE_HEADROOM_BYTES: u64 = 256 * 1024 * 1024; // 256 MiB

/// Hub indirmeleri için yapılandırılabilir kaynak sınırları.
#[derive(Debug, Clone)]
pub struct HubDownloadLimits {
    pub max_file_bytes: u64,
    pub max_concurrent: usize,
    pub disk_headroom_bytes: u64,
    pub simulated_available_disk_bytes: Option<u64>,
}

impl Default for HubDownloadLimits {
    fn default() -> Self {
        Self {
            max_file_bytes: DEFAULT_MAX_HUB_DOWNLOAD_BYTES,
            max_concurrent: MAX_CONCURRENT_HUB_DOWNLOADS,
            disk_headroom_bytes: DISK_SPACE_HEADROOM_BYTES,
            simulated_available_disk_bytes: None,
        }
    }
}

/// Verilen hedef dizinin (veya en yakın mevcut üst dizininin) bulunduğu dosya sistemindeki
/// kullanılabilir boş alanı bayt cinsinden döndürür.
pub fn available_disk_space_bytes(path: &Path) -> anyhow::Result<u64> {
    let mut cur = path;
    while !cur.exists() {
        let Some(parent) = cur.parent() else {
            anyhow::bail!(
                "Disk alanı sorgulanacak mevcut üst dizin bulunamadı: {}",
                path.display()
            );
        };
        cur = parent;
    }

    #[cfg(unix)]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        let c_path = CString::new(cur.as_os_str().as_bytes())
            .map_err(|_| anyhow::anyhow!("Geçersiz dizin yolu (NUL bayt): {}", cur.display()))?;
        let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
        let rc = unsafe { libc::statvfs(c_path.as_ptr(), &mut stat) };
        if rc != 0 {
            let err = std::io::Error::last_os_error();
            anyhow::bail!("statvfs başarısız ({}): {err}", cur.display());
        }
        let block_size = if stat.f_frsize > 0 {
            stat.f_frsize as u64
        } else {
            stat.f_bsize as u64
        };
        Ok((stat.f_bavail as u64).saturating_mul(block_size))
    }

    #[cfg(not(unix))]
    {
        let canonical = cur.canonicalize().unwrap_or_else(|_| cur.to_path_buf());
        let disks = sysinfo::Disks::new_with_refreshed_list();
        let best = disks
            .list()
            .iter()
            .filter(|d| canonical.starts_with(d.mount_point()))
            .max_by_key(|d| d.mount_point().as_os_str().len());
        match best {
            Some(disk) => Ok(disk.available_space()),
            None => anyhow::bail!(
                "Hedef dizin için disk bölümü bulunamadı: {}",
                canonical.display()
            ),
        }
    }
}

/// Tek bir HuggingFace indirme işinin WebUI/API anlık görüntüsü.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HubDownloadJobSnapshot {
    pub job_id: String,
    pub repo_id: String,
    pub filename: String,
    pub dest_dir: String,
    pub dest_path: Option<String>,
    /// `"queued"` | `"downloading"` | `"completed"` | `"cancelled"` | `"failed"`
    pub status: String,
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
    pub resumed_from_bytes: u64,
    pub progress_pct: f64,
    pub speed_mb_s: f64,
    pub started_at_unix_secs: u64,
    pub finished_at_unix_secs: Option<u64>,
    pub error: Option<String>,
}

struct ManagedDownloadJob {
    snapshot: HubDownloadJobSnapshot,
    cancel_flag: Arc<AtomicBool>,
    reserved_bytes: u64,
}

/// Arka plan HuggingFace `.part` indirme işlerini yöneten eşzamanlı kayıt defteri.
#[derive(Default)]
pub struct HubDownloadManager {
    next_id: u64,
    jobs: HashMap<String, ManagedDownloadJob>,
    order: Vec<String>,
    limits: HubDownloadLimits,
}

impl HubDownloadManager {
    pub fn new() -> Self {
        Self::default()
    }

    #[cfg(test)]
    pub fn set_limits(&mut self, limits: HubDownloadLimits) {
        self.limits = limits;
    }

    pub fn active_count(&self) -> usize {
        self.jobs
            .values()
            .filter(|j| j.snapshot.status == "queued" || j.snapshot.status == "downloading")
            .count()
    }

    pub fn active_reserved_bytes(&self) -> u64 {
        self.jobs
            .values()
            .filter(|j| j.snapshot.status == "queued" || j.snapshot.status == "downloading")
            .fold(0u64, |acc, j| acc.saturating_add(j.reserved_bytes))
    }

    fn find_active(&self, repo_id: &str, filename: &str) -> Option<HubDownloadJobSnapshot> {
        self.order.iter().rev().find_map(|id| {
            let job = self.jobs.get(id)?;
            if (job.snapshot.status == "queued" || job.snapshot.status == "downloading")
                && job.snapshot.repo_id.eq_ignore_ascii_case(repo_id)
                && job.snapshot.filename == filename
            {
                Some(job.snapshot.clone())
            } else {
                None
            }
        })
    }

    fn register(
        &mut self,
        repo_id: String,
        filename: String,
        dest_dir: PathBuf,
        total_bytes: Option<u64>,
        reserved_bytes: u64,
    ) -> (HubDownloadJobSnapshot, Arc<AtomicBool>) {
        self.next_id = self.next_id.saturating_add(1);
        let job_id = format!("dl_{}_{}", unix_now_secs(), self.next_id);
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let snapshot = HubDownloadJobSnapshot {
            job_id: job_id.clone(),
            repo_id,
            filename,
            dest_dir: dest_dir.to_string_lossy().into_owned(),
            dest_path: None,
            status: "downloading".to_string(),
            downloaded_bytes: 0,
            total_bytes,
            resumed_from_bytes: 0,
            progress_pct: 0.0,
            speed_mb_s: 0.0,
            started_at_unix_secs: unix_now_secs(),
            finished_at_unix_secs: None,
            error: None,
        };
        self.jobs.insert(
            job_id.clone(),
            ManagedDownloadJob {
                snapshot: snapshot.clone(),
                cancel_flag: Arc::clone(&cancel_flag),
                reserved_bytes,
            },
        );
        self.order.push(job_id);
        // En fazla 50 tamamlanmış işi bellekte tut.
        while self.order.len() > 50 {
            let oldest = self.order.first().cloned();
            if let Some(old_id) = oldest {
                let removable = self
                    .jobs
                    .get(&old_id)
                    .is_some_and(|j| j.snapshot.status != "downloading");
                if removable {
                    self.order.remove(0);
                    self.jobs.remove(&old_id);
                } else {
                    break;
                }
            }
        }
        (snapshot, cancel_flag)
    }

    fn update_progress(
        &mut self,
        job_id: &str,
        downloaded: u64,
        total: Option<u64>,
        resumed_from: u64,
        speed_mb_s: f64,
    ) {
        if let Some(job) = self.jobs.get_mut(job_id) {
            job.snapshot.downloaded_bytes = downloaded;
            if total.is_some() {
                job.snapshot.total_bytes = total;
            }
            if resumed_from > job.snapshot.resumed_from_bytes {
                job.snapshot.resumed_from_bytes = resumed_from;
            }
            if let Some(t) = job.snapshot.total_bytes
                && t > 0
            {
                job.snapshot.progress_pct =
                    ((downloaded as f64 / t as f64) * 100.0).clamp(0.0, 100.0);
            }
            job.snapshot.speed_mb_s = speed_mb_s;
        }
    }

    fn finish_completed(
        &mut self,
        job_id: &str,
        dest_path: PathBuf,
        total_bytes: u64,
        resumed: u64,
    ) {
        if let Some(job) = self.jobs.get_mut(job_id) {
            job.snapshot.status = "completed".to_string();
            job.snapshot.dest_path = Some(dest_path.to_string_lossy().into_owned());
            job.snapshot.downloaded_bytes = total_bytes;
            job.snapshot.total_bytes = Some(total_bytes);
            job.snapshot.resumed_from_bytes = resumed;
            job.snapshot.progress_pct = 100.0;
            job.snapshot.speed_mb_s = 0.0;
            job.snapshot.finished_at_unix_secs = Some(unix_now_secs());
        }
    }

    fn finish_cancelled(&mut self, job_id: &str) {
        if let Some(job) = self.jobs.get_mut(job_id) {
            job.snapshot.status = "cancelled".to_string();
            job.snapshot.speed_mb_s = 0.0;
            job.snapshot.finished_at_unix_secs = Some(unix_now_secs());
            job.snapshot.error = Some("Cancelled by user (.part kept for resume)".to_string());
        }
    }

    fn finish_failed(&mut self, job_id: &str, error: String) {
        if let Some(job) = self.jobs.get_mut(job_id) {
            job.snapshot.status = "failed".to_string();
            job.snapshot.speed_mb_s = 0.0;
            job.snapshot.finished_at_unix_secs = Some(unix_now_secs());
            job.snapshot.error = Some(error);
        }
    }

    fn request_cancel(&self, job_id: &str) -> bool {
        if let Some(job) = self.jobs.get(job_id) {
            job.cancel_flag.store(true, Ordering::Relaxed);
            true
        } else {
            false
        }
    }

    fn list_newest_first(&self) -> Vec<HubDownloadJobSnapshot> {
        self.order
            .iter()
            .rev()
            .filter_map(|id| self.jobs.get(id).map(|j| j.snapshot.clone()))
            .collect()
    }
}

/// WebUI yanıtında binlerce ham tensör kaydını göndermeyen özet GGUF başlık yapısı.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactGgufHeader {
    pub version: u32,
    pub alignment: u64,
    pub tensor_count: u64,
    pub metadata_kv_count: u64,
    pub header_bytes_consumed: usize,
    pub tensor_data_offset: u64,
    pub total_file_size_bytes: Option<u64>,
    pub architecture: String,
    pub model_name: Option<String>,
    pub context_length: Option<u64>,
    pub block_count: Option<u64>,
    pub embedding_length: Option<u64>,
    pub head_count: Option<u64>,
    pub head_count_kv: Option<u64>,
    pub expert_count: Option<u64>,
    pub expert_used_count: Option<u64>,
    pub is_moe: bool,
    pub supports_tool_calling: bool,
    pub supports_vision: bool,
    pub supports_audio: bool,
    pub dominant_quantization: String,
    pub tiers: GgufTierBytes,
    pub active_bytes_per_token: u64,
    pub kv_cache_per_1k_tokens_gib: f64,
}

impl From<&GgufHeaderSummary> for CompactGgufHeader {
    fn from(h: &GgufHeaderSummary) -> Self {
        Self {
            version: h.version,
            alignment: h.alignment,
            tensor_count: h.tensor_count,
            metadata_kv_count: h.metadata_kv_count,
            header_bytes_consumed: h.header_bytes_consumed,
            tensor_data_offset: h.tensor_data_offset,
            total_file_size_bytes: h.total_file_size_bytes,
            architecture: h.architecture.clone(),
            model_name: h.model_name.clone(),
            context_length: h.context_length,
            block_count: h.block_count,
            embedding_length: h.embedding_length,
            head_count: h.head_count,
            head_count_kv: h.head_count_kv,
            expert_count: h.expert_count,
            expert_used_count: h.expert_used_count,
            is_moe: h.is_moe,
            supports_tool_calling: h.supports_tool_calling,
            supports_vision: h.supports_vision,
            supports_audio: h.supports_audio,
            dominant_quantization: h.dominant_quantization.clone(),
            tiers: h.tiers.clone(),
            active_bytes_per_token: h.active_bytes_per_token,
            kv_cache_per_1k_tokens_gib: h.kv_cache_per_1k_tokens_gib,
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct HubSearchQuery {
    pub q: String,
    pub limit: Option<usize>,
    pub gguf_only: Option<bool>,
}

/// `GET /api/hub/search` — HuggingFace Hub üzerinde model (varsayılan GGUF) araması.
pub async fn hub_search(
    State(state): State<Arc<AppState>>,
    Query(query): Query<HubSearchQuery>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let q = query.q.trim().to_string();
    if q.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(
                json!({ "error": { "type": "invalid_request", "message": "Arama sorgusu (q) boş olamaz." } }),
            ),
        ));
    }
    let limit = query.limit.unwrap_or(12).clamp(1, 50);
    let gguf_only = query.gguf_only.unwrap_or(true);
    let client = state.hub_client();

    let results = tokio::task::spawn_blocking(move || client.search_models(&q, limit, gguf_only))
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": { "type": "internal_error", "message": e.to_string() } })),
            )
        })?
        .map_err(|e| {
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "error": { "type": "hub_error", "message": e.to_string() } })),
            )
        })?;

    Ok(Json(json!({
        "query": query.q.trim(),
        "gguf_only": gguf_only,
        "results": results,
    })))
}

#[derive(Debug, Deserialize)]
pub struct HubFilesQuery {
    pub repo_id: String,
}

fn sort_repo_files(mut files: Vec<HfRepoFile>) -> Vec<HfRepoFile> {
    files.sort_by(|a, b| {
        let rank = |f: &HfRepoFile| -> u8 {
            let lower = f.rfilename.to_ascii_lowercase();
            if lower.ends_with(".gguf") && !lower.contains("mmproj") {
                0
            } else if lower.ends_with(".gguf") {
                1
            } else if lower.ends_with(".uqff") {
                2
            } else {
                3
            }
        };
        rank(a)
            .cmp(&rank(b))
            .then_with(|| a.rfilename.cmp(&b.rfilename))
    });
    files
}

/// `GET /api/hub/files` — Depodaki dosya listesini ve önerilen GGUF dosyasını getirir.
pub async fn hub_files(
    State(state): State<Arc<AppState>>,
    Query(query): Query<HubFilesQuery>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let repo_id = query.repo_id.trim().to_string();
    if repo_id.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(
                json!({ "error": { "type": "invalid_request", "message": "repo_id boş olamaz." } }),
            ),
        ));
    }
    let client = state.hub_client();
    let files = tokio::task::spawn_blocking(move || client.list_repo_files(&repo_id))
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": { "type": "internal_error", "message": e.to_string() } })),
            )
        })?
        .map_err(|e| {
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "error": { "type": "hub_error", "message": e.to_string() } })),
            )
        })?;
    let sorted = sort_repo_files(files);
    let recommended_file = select_best_gguf_file(&sorted, None).map(|f| f.rfilename.clone());

    Ok(Json(json!({
        "repo_id": query.repo_id.trim(),
        "recommended_file": recommended_file,
        "files": sorted,
    })))
}

#[derive(Debug, Deserialize)]
pub struct HubInspectRequest {
    pub repo_id: String,
    pub filename: Option<String>,
    pub nvme_quota_gb: Option<u64>,
    pub ctx_size: Option<usize>,
}

/// `POST /api/hub/inspect` — Tam dosyayı indirmeden HTTP-Range ile uzak GGUF başlığını
/// çözümler ve mevcut donanıma göre VRAM/RAM/NVMe uyum raporu döndürür.
pub async fn hub_inspect(
    State(state): State<Arc<AppState>>,
    Json(req): Json<HubInspectRequest>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let repo_id = req.repo_id.trim().to_string();
    if repo_id.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(
                json!({ "error": { "type": "invalid_request", "message": "repo_id boş olamaz." } }),
            ),
        ));
    }

    let default_quota = state
        .dashboard
        .lock()
        .ok()
        .map(|d| d.preview_nvme_quota_gb)
        .unwrap_or(50);
    let nvme_quota_gb = req.nvme_quota_gb.unwrap_or(default_quota);
    let ctx_size = req.ctx_size.unwrap_or(16_384).clamp(1024, 131_072);

    let profile = resolve_profile_for_state(&state).await;
    let client = state.hub_client();
    let requested_file = req
        .filename
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let repo_id_for_task = repo_id.clone();
    let result = tokio::task::spawn_blocking(
        move || -> Result<_, (StatusCode, Json<Value>)> {
            let files = sort_repo_files(client.list_repo_files(&repo_id_for_task).map_err(|e| {
                (
                    StatusCode::BAD_GATEWAY,
                    Json(json!({ "error": { "type": "hub_error", "message": e.to_string() } })),
                )
            })?);
            let selected = match requested_file {
                Some(ref name) => files
                    .iter()
                    .find(|f| f.rfilename == *name)
                    .cloned()
                    .ok_or_else(|| {
                        (
                            StatusCode::NOT_FOUND,
                            Json(json!({
                                "error": {
                                    "type": "file_not_found",
                                    "message": format!(
                                        "İstenen dosya depo manifestinde bulunamadı ({repo_id_for_task}): {name}"
                                    )
                                }
                            })),
                        )
                    })?,
                None => select_best_gguf_file(&files, None)
                    .cloned()
                    .ok_or_else(|| {
                        (
                            StatusCode::NOT_FOUND,
                            Json(json!({
                                "error": {
                                    "type": "file_not_found",
                                    "message": format!(
                                        "Depoda uygun .gguf dosyası bulunamadı: {repo_id_for_task}"
                                    )
                                }
                            })),
                        )
                    })?,
            };
            let inspection = client
                .inspect_remote_gguf(&repo_id_for_task, &selected.rfilename, selected.size_bytes)
                .map_err(|e| {
                    (
                        StatusCode::BAD_GATEWAY,
                        Json(json!({ "error": { "type": "hub_error", "message": e.to_string() } })),
                    )
                })?;
            let assessment = analyze_fit_for_hardware(
                &inspection.header,
                inspection.total_file_size_bytes,
                &profile,
                nvme_quota_gb,
                ctx_size,
            );
            Ok((files, inspection, assessment))
        },
    )
    .await
    .map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": { "type": "internal_error", "message": e.to_string() } })),
        )
    })??;

    let (files, inspection, assessment) = result;
    let compact_header = CompactGgufHeader::from(&inspection.header);

    Ok(Json(json!({
        "repo_id": inspection.repo_id,
        "filename": inspection.filename,
        "total_file_size_bytes": inspection.total_file_size_bytes,
        "bytes_fetched_for_header": inspection.bytes_fetched_for_header,
        "header": compact_header,
        "assessment": assessment,
        "verdict_label": assessment.verdict.label(),
        "recommended_backend": assessment.recommended_backend,
        "files": files,
    })))
}

#[derive(Debug, Deserialize)]
pub struct HubPullRequest {
    pub repo_id: String,
    pub filename: Option<String>,
    pub dest_dir: Option<String>,
    #[serde(default)]
    pub overwrite: bool,
}

fn check_no_symlink_subdirs(
    dest_dir: &Path,
    safe_rel: &Path,
) -> Result<(), (StatusCode, Json<Value>)> {
    if let Some(parent_rel) = safe_rel.parent() {
        let mut cur = dest_dir.to_path_buf();
        for comp in parent_rel.components() {
            if let std::path::Component::Normal(seg) = comp {
                cur.push(seg);
                match std::fs::symlink_metadata(&cur) {
                    Ok(meta) => {
                        if meta.file_type().is_symlink() || !meta.is_dir() {
                            return Err((
                                StatusCode::BAD_REQUEST,
                                Json(json!({
                                    "error": {
                                        "type": "invalid_path",
                                        "message": format!("Ara indirme dizini sembolik bağlantı veya dosya olamaz: {}", cur.display())
                                    }
                                })),
                            ));
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => break,
                    Err(e) => {
                        return Err((
                            StatusCode::INTERNAL_SERVER_ERROR,
                            Json(json!({
                                "error": {
                                    "type": "io_error",
                                    "message": format!("Alt dizin denetlenemedi ({}): {e}", cur.display())
                                }
                            })),
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

/// `POST /api/hub/pull` — Seçilen uzak tek-dosya GGUF modelini doğrulayıp sınır kontrolleriyle
/// arka planda `.part` resume ve varsayılan no-clobber korumasıyla indirir.
pub async fn hub_pull(
    State(state): State<Arc<AppState>>,
    Json(req): Json<HubPullRequest>,
) -> Result<(StatusCode, Json<Value>), (StatusCode, Json<Value>)> {
    let repo_id = req.repo_id.trim().to_string();
    if repo_id.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(
                json!({ "error": { "type": "invalid_request", "message": "repo_id boş olamaz." } }),
            ),
        ));
    }

    let default_dir = state
        .spawn_defaults
        .lock()
        .ok()
        .map(|d| d.default_models_dir.clone())
        .unwrap_or_else(|| PathBuf::from("models"));
    let raw_dest = req
        .dest_dir
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| default_dir.to_string_lossy().into_owned());
    let dest_dir = validate_download_dir(&raw_dest, &state.allowed_model_roots()).map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": { "type": "invalid_path", "message": e.to_string() } })),
        )
    })?;

    let client = state.hub_client();
    let requested_file = req
        .filename
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    if let Some(ref name) = requested_file {
        validate_supported_single_gguf_filename(name).map_err(|e| {
            (
                StatusCode::BAD_REQUEST,
                Json(
                    json!({ "error": { "type": "unsupported_model_file", "message": e.to_string() } }),
                ),
            )
        })?;
    }

    let repo_for_lookup = repo_id.clone();
    let client_for_lookup = client.clone();
    let target_file = tokio::task::spawn_blocking(
        move || -> Result<HfRepoFile, (StatusCode, String, String)> {
            let files = client_for_lookup
                .list_repo_files(&repo_for_lookup)
                .map_err(|e| (StatusCode::BAD_GATEWAY, "hub_error".to_string(), e.to_string()))?;
            match requested_file {
                Some(ref name) => files.into_iter().find(|f| f.rfilename == *name).ok_or_else(
                    || {
                        (
                            StatusCode::NOT_FOUND,
                            "file_not_found".to_string(),
                            format!("İstenen dosya depoda bulunamadı ({repo_for_lookup}): {name}"),
                        )
                    },
                ),
                None => select_best_gguf_file(&files, None).cloned().ok_or_else(|| {
                    (
                        StatusCode::NOT_FOUND,
                        "file_not_found".to_string(),
                        format!(
                            "Depoda desteklenen tek dosyalık .gguf modeli bulunamadı: {repo_for_lookup}"
                        ),
                    )
                }),
            }
        },
    )
    .await
    .map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": { "type": "internal_error", "message": e.to_string() } })),
        )
    })?
    .map_err(|(status, err_type, msg)| {
        (
            status,
            Json(json!({ "error": { "type": err_type, "message": msg } })),
        )
    })?;

    validate_supported_single_gguf_filename(&target_file.rfilename).map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            Json(
                json!({ "error": { "type": "unsupported_model_file", "message": e.to_string() } }),
            ),
        )
    })?;

    let Some(file_size) = target_file.size_bytes.filter(|&sz| sz > 0) else {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": {
                    "type": "unknown_file_size",
                    "message": format!("Uzak dosya boyutu doğrulanamadı: {}", target_file.rfilename)
                }
            })),
        ));
    };

    let safe_rel = sanitize_relative_repo_path(&target_file.rfilename).map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": { "type": "invalid_path", "message": e.to_string() } })),
        )
    })?;
    check_no_symlink_subdirs(&dest_dir, &safe_rel)?;

    let dest_path = dest_dir.join(&safe_rel);
    let part_path = PathBuf::from(format!("{}.part", dest_path.display()));
    let mut dest_already_matches = false;

    match std::fs::symlink_metadata(&dest_path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                return Err((
                    StatusCode::BAD_REQUEST,
                    Json(json!({
                        "error": {
                            "type": "invalid_path",
                            "message": format!("Hedef dosya sembolik bağlantı veya normal olmayan dosya olamaz: {}", dest_path.display())
                        }
                    })),
                ));
            }
            if !req.overwrite {
                if meta.len() == file_size && target_file.sha256.is_some() {
                    dest_already_matches = true;
                } else {
                    return Err((
                        StatusCode::CONFLICT,
                        Json(json!({
                            "error": {
                                "type": "destination_exists",
                                "message": format!(
                                    "Hedef dosya zaten mevcut (no-clobber koruması): {}. Üzerine yazmak için overwrite=true gönderin.",
                                    dest_path.display()
                                )
                            }
                        })),
                    ));
                }
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => {
            return Err((
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({
                    "error": {
                        "type": "io_error",
                        "message": format!("Hedef dosya denetlenemedi: {e}")
                    }
                })),
            ));
        }
    }

    let existing_part_len = match std::fs::symlink_metadata(&part_path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                return Err((
                    StatusCode::BAD_REQUEST,
                    Json(json!({
                        "error": {
                            "type": "invalid_path",
                            "message": format!("Geçici .part dosyası sembolik bağlantı veya normal olmayan dosya olamaz: {}", part_path.display())
                        }
                    })),
                ));
            }
            meta.len()
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => 0,
        Err(e) => {
            return Err((
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({
                    "error": {
                        "type": "io_error",
                        "message": format!("Geçici .part dosyası denetlenemedi: {e}")
                    }
                })),
            ));
        }
    };

    let (snapshot, cancel_flag, max_file_bytes) = {
        let Ok(mut mgr) = state.hub_downloads.lock() else {
            return Err((
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(
                    json!({ "error": { "type": "internal_error", "message": "Download manager unavailable" } }),
                ),
            ));
        };
        if let Some(existing) = mgr.find_active(&repo_id, &target_file.rfilename) {
            return Ok((StatusCode::ACCEPTED, Json(json!({ "job": existing }))));
        }

        let max_file_bytes = mgr.limits.max_file_bytes;
        if file_size > max_file_bytes {
            return Err((
                StatusCode::PAYLOAD_TOO_LARGE,
                Json(json!({
                    "error": {
                        "type": "file_too_large",
                        "message": format!(
                            "Model boyutu ({file_size} bayt) izin verilen üst sınırı ({max_file_bytes} bayt) aşıyor."
                        )
                    }
                })),
            ));
        }

        if mgr.active_count() >= mgr.limits.max_concurrent {
            return Err((
                StatusCode::TOO_MANY_REQUESTS,
                Json(json!({
                    "error": {
                        "type": "too_many_downloads",
                        "message": format!(
                            "Eşzamanlı indirme sınırı ({}) doldu; aktif indirmelerin bitmesini veya iptal edilmesini bekleyin.",
                            mgr.limits.max_concurrent
                        )
                    }
                })),
            ));
        }

        let remaining_bytes = if dest_already_matches {
            0
        } else {
            file_size.saturating_sub(existing_part_len)
        };
        if remaining_bytes > 0 {
            let avail_disk = match mgr.limits.simulated_available_disk_bytes {
                Some(sim) => sim,
                None => available_disk_space_bytes(&dest_dir).map_err(|e| {
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(json!({
                            "error": {
                                "type": "disk_check_failed",
                                "message": format!("Kullanılabilir disk alanı denetlenemedi: {e}")
                            }
                        })),
                    )
                })?,
            };
            let required_bytes = remaining_bytes
                .saturating_add(mgr.active_reserved_bytes())
                .saturating_add(mgr.limits.disk_headroom_bytes);
            if avail_disk < required_bytes {
                return Err((
                    StatusCode::INSUFFICIENT_STORAGE,
                    Json(json!({
                        "error": {
                            "type": "insufficient_disk_space",
                            "message": format!(
                                "Yetersiz disk alanı: kullanılabilir {avail_disk} bayt, gerekli {required_bytes} bayt."
                            )
                        }
                    })),
                ));
            }
        }

        let (snapshot, cancel_flag) = mgr.register(
            repo_id.clone(),
            target_file.rfilename.clone(),
            dest_dir.clone(),
            Some(file_size),
            remaining_bytes,
        );
        (snapshot, cancel_flag, max_file_bytes)
    };

    let downloads_arc = Arc::clone(&state.hub_downloads);
    let job_id = snapshot.job_id.clone();
    let filename = target_file.rfilename.clone();
    let overwrite = req.overwrite;
    let dl_opts = DownloadOptions {
        expected_size: Some(file_size),
        overwrite,
        max_file_bytes: Some(max_file_bytes),
        expected_sha256: target_file.sha256.clone(),
    };

    tokio::task::spawn_blocking(move || {
        let started = Instant::now();
        let mut last_tick = Instant::now();
        let mut last_bytes = 0u64;
        let mut initial_resumed = 0u64;
        let mut first_cb = true;

        let res = client.download_file_with_options(
            &repo_id,
            &filename,
            &dest_dir,
            &dl_opts,
            Some(&cancel_flag),
            |downloaded, total| {
                if first_cb {
                    first_cb = false;
                    initial_resumed = downloaded;
                    last_bytes = downloaded;
                    if let Ok(mut mgr) = downloads_arc.lock() {
                        mgr.update_progress(&job_id, downloaded, total, initial_resumed, 0.0);
                    }
                    return;
                }
                let elapsed = last_tick.elapsed().as_secs_f64();
                let is_done = total.is_some_and(|t| downloaded >= t);
                if elapsed >= 0.15 || is_done {
                    let delta = downloaded.saturating_sub(last_bytes);
                    let denom = if elapsed > 0.0 {
                        elapsed
                    } else {
                        started.elapsed().as_secs_f64().max(0.001)
                    };
                    let speed_mb_s = (delta as f64 / (1024.0 * 1024.0)) / denom;
                    last_tick = Instant::now();
                    last_bytes = downloaded;
                    if let Ok(mut mgr) = downloads_arc.lock() {
                        mgr.update_progress(
                            &job_id,
                            downloaded,
                            total,
                            initial_resumed,
                            speed_mb_s,
                        );
                    }
                }
            },
        );

        if let Ok(mut mgr) = downloads_arc.lock() {
            match res {
                Ok(done) => {
                    mgr.finish_completed(
                        &job_id,
                        done.dest_path,
                        done.total_bytes,
                        done.resumed_from_bytes,
                    );
                }
                Err(err) if err.downcast_ref::<DownloadCancelledError>().is_some() => {
                    mgr.finish_cancelled(&job_id);
                }
                Err(err) => {
                    mgr.finish_failed(&job_id, err.to_string());
                }
            }
        }
    });

    Ok((StatusCode::ACCEPTED, Json(json!({ "job": snapshot }))))
}

/// `GET /api/hub/downloads` — Aktif ve geçmiş tüm indirme işlerinin durumunu listeler.
pub async fn hub_downloads(State(state): State<Arc<AppState>>) -> Json<Value> {
    let default_models_dir = state
        .spawn_defaults
        .lock()
        .ok()
        .map(|d| d.default_models_dir.to_string_lossy().into_owned())
        .unwrap_or_else(|| "models".to_string());
    let downloads = state
        .hub_downloads
        .lock()
        .ok()
        .map(|m| m.list_newest_first())
        .unwrap_or_default();

    Json(json!({
        "default_models_dir": default_models_dir,
        "downloads": downloads,
    }))
}

/// `POST /api/hub/downloads/{job_id}/cancel` — Aktif indirme işini güvenli biçimde iptal eder
/// (kısmi `.part` dosyası devam etmek üzere korunur).
pub async fn hub_cancel_download(
    State(state): State<Arc<AppState>>,
    AxumPath(job_id): AxumPath<String>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let found = state
        .hub_downloads
        .lock()
        .ok()
        .is_some_and(|m| m.request_cancel(&job_id));
    if !found {
        return Err((
            StatusCode::NOT_FOUND,
            Json(
                json!({ "error": { "type": "not_found", "message": format!("İndirme işi bulunamadı: {job_id}") } }),
            ),
        ));
    }
    Ok(Json(json!({
        "job_id": job_id,
        "cancelling": true,
    })))
}

/// Yerel diskte bulunan yüklenebilir model dosyası/dizini.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalModelFile {
    pub name: String,
    pub path: String,
    pub format: String,
    pub size_bytes: u64,
    pub modified_unix_secs: u64,
    pub is_active: bool,
}

fn dir_modified_secs(meta: &std::fs::Metadata) -> u64 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn scan_local_models_in_dir(
    dir: &Path,
    depth: usize,
    active_weights: Option<&Path>,
    seen: &mut HashSet<PathBuf>,
    out: &mut Vec<LocalModelFile>,
) {
    if depth > 2 || !dir.is_dir() {
        return;
    }

    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };

    // Safetensors model dizini mi? (`config.json` + `.safetensors`)
    let mut has_config = false;
    let mut safetensors_bytes = 0u64;
    let mut has_safetensors = false;
    let mut subdirs = Vec::new();

    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        let fname = entry.file_name().to_string_lossy().into_owned();
        let lower = fname.to_ascii_lowercase();

        if meta.is_dir() {
            if !lower.starts_with('.') && depth < 2 {
                subdirs.push(path);
            }
            continue;
        }
        if !meta.is_file() {
            continue;
        }

        if lower == "config.json" {
            has_config = true;
        }
        if lower.ends_with(".safetensors") {
            has_safetensors = true;
            safetensors_bytes = safetensors_bytes.saturating_add(meta.len());
        }
        if (lower.ends_with(".gguf") || lower.ends_with(".uqff")) && !lower.contains("mmproj") {
            let canon = path.canonicalize().unwrap_or_else(|_| path.clone());
            if seen.insert(canon.clone()) {
                let format = if lower.ends_with(".gguf") {
                    "gguf"
                } else {
                    "uqff"
                };
                let is_active = active_weights.is_some_and(|aw| aw == canon);
                out.push(LocalModelFile {
                    name: fname,
                    path: canon.to_string_lossy().into_owned(),
                    format: format.to_string(),
                    size_bytes: meta.len(),
                    modified_unix_secs: dir_modified_secs(&meta),
                    is_active,
                });
            }
        }
    }

    if has_config && has_safetensors {
        let canon = dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf());
        if seen.insert(canon.clone()) {
            let name = canon
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| canon.to_string_lossy().into_owned());
            let modified_unix_secs = std::fs::metadata(&canon)
                .ok()
                .map(|m| dir_modified_secs(&m))
                .unwrap_or(0);
            let is_active = active_weights.is_some_and(|aw| aw == canon);
            out.push(LocalModelFile {
                name,
                path: canon.to_string_lossy().into_owned(),
                format: "safetensors".to_string(),
                size_bytes: safetensors_bytes,
                modified_unix_secs,
                is_active,
            });
        }
    }

    for sub in subdirs {
        scan_local_models_in_dir(&sub, depth + 1, active_weights, seen, out);
    }
}

/// `GET /api/models/local` — Yapılandırılmış yerel model dizinlerindeki `.gguf`, `.uqff` ve
/// `safetensors` modellerini tarar.
pub async fn get_local_models(State(state): State<Arc<AppState>>) -> Json<Value> {
    let default_models_dir = state
        .spawn_defaults
        .lock()
        .ok()
        .map(|d| d.default_models_dir.clone())
        .unwrap_or_else(|| PathBuf::from("models"));
    let active_weights = state
        .active_weights_path()
        .map(|p| p.canonicalize().unwrap_or(p));
    let is_fixture = state.is_test_fixture();

    let mut candidate_dirs = vec![default_models_dir.clone()];
    if !is_fixture {
        if let Some((_, plan)) = ActivePlan::load_default()
            && let Some(ref wp) = plan.weights_path
            && let Some(parent) = wp.parent()
            && !parent.as_os_str().is_empty()
        {
            candidate_dirs.push(parent.to_path_buf());
        }
        candidate_dirs.push(PathBuf::from("models"));
        if let Some(home) = std::env::var_os("HOME")
            && !home.is_empty()
        {
            candidate_dirs.push(PathBuf::from(home).join(".local/share/velocers/models"));
        }
    }

    let mut dedup_dirs = Vec::new();
    let mut seen_dirs = HashSet::new();
    for dir in candidate_dirs {
        let key = dir.canonicalize().unwrap_or_else(|_| dir.clone());
        if seen_dirs.insert(key.clone()) {
            dedup_dirs.push(key);
        }
    }

    let scanned_dir_labels: Vec<String> = dedup_dirs
        .iter()
        .map(|d| d.to_string_lossy().into_owned())
        .collect();

    let files = tokio::task::spawn_blocking(move || {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for dir in &dedup_dirs {
            scan_local_models_in_dir(dir, 0, active_weights.as_deref(), &mut seen, &mut out);
        }
        out.sort_by(|a, b| {
            b.is_active
                .cmp(&a.is_active)
                .then_with(|| b.modified_unix_secs.cmp(&a.modified_unix_secs))
                .then_with(|| a.name.cmp(&b.name))
        });
        out
    })
    .await
    .unwrap_or_default();

    Json(json!({
        "default_models_dir": default_models_dir.to_string_lossy(),
        "scanned_dirs": scanned_dir_labels,
        "files": files,
    }))
}
