use std::fs::{self, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use ureq::Agent;

use crate::hub::gguf_header::{
    GgufHeaderSummary, HeaderParseOutcome, RemoteTensorSlice, parse_gguf_header_prefix,
};

pub const DEFAULT_HF_BASE_URL: &str = "https://huggingface.co";
const INSPECT_WINDOWS: &[usize] = &[256 * 1024, 1024 * 1024, 4 * 1024 * 1024, 16 * 1024 * 1024];
const DOWNLOAD_CHUNK_BYTES: usize = 256 * 1024;
const USER_AGENT: &str = "VeloceRS/0.1 (https://github.com/surmeliugur/VeloceRS)";

fn ensure_rustls_ring_provider() {
    static INIT: OnceLock<()> = OnceLock::new();
    INIT.get_or_init(|| {
        // `aws-lc-rs` derlemesi `cmake` gerektirdiği için sıfır-cmake saf Rust/C `ring` sağlayıcısı seçildi.
        #[allow(deprecated)]
        let _ = rustls::crypto::ring::default_provider().install_default();
    });
}

/// HuggingFace Hub arama sonucundaki tek bir depo özeti.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfModelEntry {
    pub id: String,
    #[serde(default)]
    pub downloads: u64,
    #[serde(default)]
    pub likes: u64,
    #[serde(default)]
    pub pipeline_tag: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub library_name: Option<String>,
    #[serde(default)]
    pub private: bool,
    #[serde(default)]
    pub gated: serde_json::Value,
}

impl HfModelEntry {
    pub fn is_gguf(&self) -> bool {
        self.id.to_ascii_lowercase().contains("gguf")
            || self.library_name.as_deref() == Some("gguf")
            || self.tags.iter().any(|t| t.eq_ignore_ascii_case("gguf"))
    }
}

/// Bir HuggingFace deposu içindeki dosya girdisi (`siblings` veya `tree` API).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfRepoFile {
    pub rfilename: String,
    pub size_bytes: Option<u64>,
}

/// Uzak GGUF dosyasının HTTP-Range ile incelenmiş çıktısı.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemoteGgufInspection {
    pub repo_id: String,
    pub filename: String,
    pub total_file_size_bytes: u64,
    pub bytes_fetched_for_header: usize,
    pub header: GgufHeaderSummary,
}

/// Sürdürülebilir indirme kullanıcı tarafından iptal edildiğinde dönülen tipli hata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DownloadCancelledError;

impl std::fmt::Display for DownloadCancelledError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("İndirme iptal edildi (kısmi .part dosyası devam ettirmek için korundu).")
    }
}

impl std::error::Error for DownloadCancelledError {}

/// Hedef model dosyası zaten mevcut olduğunda ve üzerine yazma (`overwrite`) kapalıyken dönülen tipli hata.
#[derive(Debug, Clone)]
pub struct DownloadDestinationExistsError {
    pub path: PathBuf,
}

impl std::fmt::Display for DownloadDestinationExistsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Hedef dosya zaten mevcut (no-clobber koruması): {}. Üzerine yazmak için overwrite=true belirtin.",
            self.path.display()
        )
    }
}

impl std::error::Error for DownloadDestinationExistsError {}

/// Güvenli indirme seçenekleri (boyut sınırı, üzerine yazma davranışı).
#[derive(Debug, Clone, Default)]
pub struct DownloadOptions {
    pub expected_size: Option<u64>,
    pub overwrite: bool,
    pub max_file_bytes: Option<u64>,
}

/// Sürdürülebilir indirme sonucu.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadResult {
    pub dest_path: PathBuf,
    pub total_bytes: u64,
    pub resumed_from_bytes: u64,
    pub skipped_existing: bool,
}

/// HuggingFace Hub REST ve Tier 0 HTTP-Range istemcisi (saf Rust `rustls` + `ring`).
#[derive(Clone)]
pub struct HfHubClient {
    base_url: String,
    token: Option<String>,
    agent: Agent,
}

impl HfHubClient {
    /// Varsayılan `https://huggingface.co` istemcisi; varsa `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` okur.
    pub fn new() -> Self {
        let token = std::env::var("HF_TOKEN")
            .or_else(|_| std::env::var("HUGGING_FACE_HUB_TOKEN"))
            .ok()
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty());
        Self::with_base_url(DEFAULT_HF_BASE_URL, token)
    }

    /// Testler ve özel yansılar (mirror) için taban URL ve isteğe bağlı token ile oluşturur.
    pub fn with_base_url(base_url: impl Into<String>, token: Option<String>) -> Self {
        ensure_rustls_ring_provider();
        let normalized = base_url.into().trim_end_matches('/').to_string();
        let is_loopback = normalized.starts_with("http://127.0.0.1")
            || normalized.starts_with("http://localhost")
            || normalized.starts_with("http://[::1]");
        let mut builder = Agent::config_builder()
            .timeout_connect(Some(Duration::from_secs(15)))
            .timeout_recv_response(Some(Duration::from_secs(60)))
            .timeout_recv_body(Some(Duration::from_secs(300)))
            .http_status_as_error(false)
            .max_redirects(10);
        if is_loopback {
            builder = builder.proxy(None);
        }
        let agent = Agent::new_with_config(builder.build());
        Self {
            base_url: normalized,
            token,
            agent,
        }
    }

    fn apply_common_headers(
        &self,
        req: ureq::RequestBuilder<ureq::typestate::WithoutBody>,
    ) -> ureq::RequestBuilder<ureq::typestate::WithoutBody> {
        let req = req.header("User-Agent", USER_AGENT);
        if let Some(ref tok) = self.token {
            req.header("Authorization", format!("Bearer {tok}"))
        } else {
            req
        }
    }

    /// HuggingFace Hub üzerinde model arar (varsayılan olarak GGUF öncelikli sıralama).
    pub fn search_models(
        &self,
        query: &str,
        limit: usize,
        gguf_only: bool,
    ) -> Result<Vec<HfModelEntry>> {
        let encoded_query = url_encode_component(query.trim());
        let clamped_limit = limit.clamp(1, 100);
        let mut url = format!(
            "{}/api/models?search={encoded_query}&sort=downloads&direction=-1&limit={clamped_limit}",
            self.base_url
        );
        if gguf_only {
            url.push_str("&filter=gguf");
        }

        let mut resp = self
            .apply_common_headers(self.agent.get(&url))
            .call()
            .with_context(|| format!("HuggingFace arama isteği başarısız: {url}"))?;

        let status = resp.status().as_u16();
        if status >= 400 {
            let body = resp.body_mut().read_to_string().unwrap_or_default();
            bail!("HuggingFace arama HTTP {status}: {body}");
        }

        let body = resp
            .body_mut()
            .read_to_string()
            .context("HuggingFace arama yanıtı okunamadı")?;
        let mut entries: Vec<HfModelEntry> =
            serde_json::from_str(&body).context("HuggingFace arama JSON çözümlenemedi")?;
        if gguf_only {
            entries.retain(|e| e.is_gguf());
        }
        Ok(entries)
    }

    /// Bir HuggingFace deposundaki dosya listesini (boyutlarıyla birlikte) getirir.
    pub fn list_repo_files(&self, repo_id: &str) -> Result<Vec<HfRepoFile>> {
        validate_repo_id(repo_id)?;
        let tree_url = format!("{}/api/models/{repo_id}/tree/main", self.base_url);
        let mut resp = self
            .apply_common_headers(self.agent.get(&tree_url))
            .call()
            .with_context(|| format!("Depo dosya ağacı alınamadı: {tree_url}"))?;

        let status = resp.status().as_u16();
        if status == 200 {
            let body = resp
                .body_mut()
                .read_to_string()
                .context("Depo ağacı yanıtı okunamadı")?;
            #[derive(Deserialize)]
            struct TreeItem {
                #[serde(rename = "type")]
                kind: String,
                path: String,
                size: Option<u64>,
                lfs: Option<LfsInfo>,
            }
            #[derive(Deserialize)]
            struct LfsInfo {
                size: Option<u64>,
            }
            let items: Vec<TreeItem> =
                serde_json::from_str(&body).context("Depo ağacı JSON çözümlenemedi")?;
            let files = items
                .into_iter()
                .filter(|it| it.kind == "file")
                .map(|it| HfRepoFile {
                    rfilename: it.path,
                    size_bytes: it.lfs.and_then(|l| l.size).or(it.size),
                })
                .collect();
            return Ok(files);
        }

        // Geri dönüş: `/api/models/{repo_id}` `siblings` listesi (bazı mirror'lar /tree desteklemez).
        let meta_url = format!("{}/api/models/{repo_id}", self.base_url);
        let mut meta_resp = self
            .apply_common_headers(self.agent.get(&meta_url))
            .call()
            .with_context(|| format!("Depo üst verisi alınamadı: {meta_url}"))?;
        let meta_status = meta_resp.status().as_u16();
        if meta_status >= 400 {
            let body = meta_resp.body_mut().read_to_string().unwrap_or_default();
            bail!("Depo dosyaları HTTP {meta_status}: {body}");
        }
        let body = meta_resp
            .body_mut()
            .read_to_string()
            .context("Depo üst veri yanıtı okunamadı")?;
        #[derive(Deserialize)]
        struct ModelMeta {
            #[serde(default)]
            siblings: Vec<Sibling>,
        }
        #[derive(Deserialize)]
        struct Sibling {
            rfilename: String,
            size: Option<u64>,
        }
        let meta: ModelMeta =
            serde_json::from_str(&body).context("Depo üst veri JSON çözümlenemedi")?;
        Ok(meta
            .siblings
            .into_iter()
            .map(|s| HfRepoFile {
                rfilename: s.rfilename,
                size_bytes: s.size,
            })
            .collect())
    }

    /// Resolve URL üzerinden belirtilen bayt aralığını (`[start, end_inclusive]`) çeker.
    /// `(veri, toplam_dosya_boyutu)` döndürür.
    pub fn fetch_range(
        &self,
        repo_id: &str,
        filename: &str,
        start: u64,
        end_inclusive: u64,
    ) -> Result<(Vec<u8>, Option<u64>)> {
        validate_repo_id(repo_id)?;
        let _ = sanitize_relative_repo_path(filename)?;
        if end_inclusive < start {
            bail!("Geçersiz HTTP-Range aralığı: {start}-{end_inclusive}");
        }

        let url = format!("{}/{repo_id}/resolve/main/{filename}", self.base_url);
        let range_header = format!("bytes={start}-{end_inclusive}");
        let mut resp = self
            .apply_common_headers(self.agent.get(&url).header("Range", &range_header))
            .call()
            .with_context(|| format!("HTTP-Range isteği başarısız ({range_header}): {url}"))?;

        let status = resp.status().as_u16();
        if status != 200 && status != 206 {
            let body = resp.body_mut().read_to_string().unwrap_or_default();
            bail!("HTTP-Range {status} hatası ({filename}): {body}");
        }

        let total_size = resp
            .headers()
            .get("content-range")
            .and_then(|v| v.to_str().ok())
            .and_then(parse_content_range_total)
            .or_else(|| {
                if status == 200 {
                    resp.headers()
                        .get("content-length")
                        .and_then(|v| v.to_str().ok())
                        .and_then(|s| s.parse::<u64>().ok())
                } else {
                    None
                }
            });

        let expected_len = end_inclusive.saturating_sub(start).saturating_add(1);
        let mut reader = resp.body_mut().as_reader().take(expected_len);
        let mut data = Vec::with_capacity(expected_len.min(16 * 1024 * 1024) as usize);
        reader
            .read_to_end(&mut data)
            .context("HTTP-Range gövdesi okunamadı")?;

        Ok((data, total_size))
    }

    /// Tier 0 HTTP-Range akışı: uzak GGUF dosyasındaki tek bir tensörün ham ağırlık baytlarını çeker.
    pub fn fetch_tensor_slice(
        &self,
        repo_id: &str,
        filename: &str,
        slice: &RemoteTensorSlice,
    ) -> Result<Vec<u8>> {
        if slice.byte_len == 0 {
            return Ok(Vec::new());
        }
        let end = slice
            .absolute_offset
            .saturating_add(slice.byte_len)
            .saturating_sub(1);
        let (bytes, _) = self.fetch_range(repo_id, filename, slice.absolute_offset, end)?;
        if bytes.len() as u64 != slice.byte_len {
            bail!(
                "Eksik tensör dilimi ({}): beklenen {} bayt, alınan {} bayt",
                slice.name,
                slice.byte_len,
                bytes.len()
            );
        }
        Ok(bytes)
    }

    /// Tam modeli indirmeden aşamalı HTTP-Range pencereleriyle (256 KiB → 1 MiB → 4 MiB → 16 MiB)
    /// uzak GGUF başlığını çözümler.
    pub fn inspect_remote_gguf(
        &self,
        repo_id: &str,
        filename: &str,
        known_file_size: Option<u64>,
    ) -> Result<RemoteGgufInspection> {
        let mut buffer: Vec<u8> = Vec::new();
        let mut total_size = known_file_size;

        for &target_len in INSPECT_WINDOWS {
            let fetch_start = buffer.len() as u64;
            let mut fetch_end = (target_len as u64).saturating_sub(1);
            if let Some(total) = total_size
                && total > 0
            {
                fetch_end = fetch_end.min(total - 1);
            }
            if fetch_start > fetch_end && !buffer.is_empty() {
                break;
            }

            let (chunk, remote_total) =
                self.fetch_range(repo_id, filename, fetch_start, fetch_end)?;
            if let Some(t) = remote_total {
                total_size = Some(t);
            }
            if chunk.is_empty() {
                break;
            }
            buffer.extend_from_slice(&chunk);

            match parse_gguf_header_prefix(&buffer, total_size)? {
                HeaderParseOutcome::Parsed(summary) => {
                    let final_size = total_size.unwrap_or(summary.tiers.total_tensor_bytes);
                    return Ok(RemoteGgufInspection {
                        repo_id: repo_id.to_string(),
                        filename: filename.to_string(),
                        total_file_size_bytes: final_size,
                        bytes_fetched_for_header: buffer.len(),
                        header: *summary,
                    });
                }
                HeaderParseOutcome::NeedMoreBytes { .. } => {
                    if let Some(t) = total_size
                        && buffer.len() as u64 >= t
                    {
                        break;
                    }
                }
            }
        }

        bail!(
            "Uzak GGUF başlığı {} bayt içinde tamamlanamadı ({repo_id}/{filename}). Dosya çok büyük başlık içeriyor veya geçersiz olabilir.",
            buffer.len()
        )
    }

    /// Uzak dosyayı `.part` ara dosyası ve HTTP `Range` devam etme (resume) desteğiyle
    /// güvenli biçimde `dest_dir` altına indirip atomik olarak yeniden adlandırır.
    pub fn download_file_resumable<F>(
        &self,
        repo_id: &str,
        filename: &str,
        dest_dir: &Path,
        expected_size: Option<u64>,
        on_progress: F,
    ) -> Result<DownloadResult>
    where
        F: FnMut(u64, Option<u64>),
    {
        self.download_file_resumable_cancellable(
            repo_id,
            filename,
            dest_dir,
            expected_size,
            None,
            on_progress,
        )
    }

    /// Uzak dosyayı `.part` ara dosyası, HTTP `Range` devam etme ve işbirlikçi iptal desteğiyle
    /// güvenli biçimde `dest_dir` altına indirir. İptal edildiğinde `.part` dosyası korunur ve
    /// `DownloadCancelledError` döndürülür.
    pub fn download_file_resumable_cancellable<F>(
        &self,
        repo_id: &str,
        filename: &str,
        dest_dir: &Path,
        expected_size: Option<u64>,
        cancel: Option<&AtomicBool>,
        on_progress: F,
    ) -> Result<DownloadResult>
    where
        F: FnMut(u64, Option<u64>),
    {
        let opts = DownloadOptions {
            expected_size,
            overwrite: false,
            max_file_bytes: None,
        };
        self.download_file_with_options(repo_id, filename, dest_dir, &opts, cancel, on_progress)
    }

    /// Uzak dosyayı symlink-güvenli `.part` açma, atomik no-clobber yayınlama ve boyut sınırı
    /// denetimleriyle `dest_dir` altına indirir.
    pub fn download_file_with_options<F>(
        &self,
        repo_id: &str,
        filename: &str,
        dest_dir: &Path,
        opts: &DownloadOptions,
        cancel: Option<&AtomicBool>,
        mut on_progress: F,
    ) -> Result<DownloadResult>
    where
        F: FnMut(u64, Option<u64>),
    {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(DownloadCancelledError.into());
        }
        validate_repo_id(repo_id)?;
        let safe_rel = sanitize_relative_repo_path(filename)?;

        if let (Some(max), Some(exp)) = (opts.max_file_bytes, opts.expected_size)
            && exp > max
        {
            bail!("Dosya boyutu ({exp} bayt) izin verilen üst sınırı ({max} bayt) aşıyor.");
        }

        ensure_safe_download_subdirs(dest_dir, &safe_rel)?;
        let dest_path = dest_dir.join(&safe_rel);
        let part_path = PathBuf::from(format!("{}.part", dest_path.display()));

        match fs::symlink_metadata(&dest_path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                    bail!(
                        "Güvenlik politikası: hedef dosya sembolik bağlantı veya normal olmayan dosya olamaz ({}).",
                        dest_path.display()
                    );
                }
                if !opts.overwrite {
                    if let Some(exp) = opts.expected_size
                        && exp > 0
                        && meta.len() == exp
                    {
                        on_progress(meta.len(), Some(exp));
                        return Ok(DownloadResult {
                            dest_path,
                            total_bytes: meta.len(),
                            resumed_from_bytes: meta.len(),
                            skipped_existing: true,
                        });
                    }
                    return Err(DownloadDestinationExistsError { path: dest_path }.into());
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(e).with_context(|| {
                    format!("Hedef dosya denetlenemedi: {}", dest_path.display())
                });
            }
        }

        let existing_len = match fs::symlink_metadata(&part_path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                    bail!(
                        "Güvenlik politikası: geçici .part dosyası sembolik bağlantı veya normal olmayan dosya olamaz ({}).",
                        part_path.display()
                    );
                }
                meta.len()
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => 0,
            Err(e) => {
                return Err(e).with_context(|| {
                    format!(
                        "Geçici .part dosyası denetlenemedi: {}",
                        part_path.display()
                    )
                });
            }
        };

        if let Some(max) = opts.max_file_bytes
            && existing_len > max
        {
            bail!(
                "Mevcut .part dosyası ({existing_len} bayt) izin verilen üst sınırı ({max} bayt) aşıyor."
            );
        }

        if let Some(exp) = opts.expected_size
            && existing_len == exp
            && exp > 0
        {
            publish_part_file(&part_path, &dest_path, opts.overwrite)?;
            on_progress(exp, Some(exp));
            return Ok(DownloadResult {
                dest_path,
                total_bytes: exp,
                resumed_from_bytes: exp,
                skipped_existing: false,
            });
        }

        let url = format!("{}/{repo_id}/resolve/main/{filename}", self.base_url);
        let req = if existing_len > 0 {
            self.apply_common_headers(
                self.agent
                    .get(&url)
                    .header("Range", format!("bytes={existing_len}-")),
            )
        } else {
            self.apply_common_headers(self.agent.get(&url))
        };

        let mut resp = req
            .call()
            .with_context(|| format!("İndirme isteği başarısız: {url}"))?;
        let status = resp.status().as_u16();

        if status == 416 && existing_len > 0 && opts.expected_size.is_none_or(|e| e == existing_len)
        {
            publish_part_file(&part_path, &dest_path, opts.overwrite)?;
            on_progress(existing_len, Some(existing_len));
            return Ok(DownloadResult {
                dest_path,
                total_bytes: existing_len,
                resumed_from_bytes: existing_len,
                skipped_existing: false,
            });
        }

        if status != 200 && status != 206 {
            let body = resp.body_mut().read_to_string().unwrap_or_default();
            bail!("İndirme HTTP {status} hatası ({repo_id}/{filename}): {body}");
        }

        let (append_mode, mut downloaded, total_bytes) = if status == 206 && existing_len > 0 {
            let total = resp
                .headers()
                .get("content-range")
                .and_then(|v| v.to_str().ok())
                .and_then(parse_content_range_total)
                .or(opts.expected_size);
            (true, existing_len, total)
        } else {
            let total = resp
                .headers()
                .get("content-length")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.parse::<u64>().ok())
                .or(opts.expected_size);
            (false, 0u64, total)
        };

        if let (Some(max), Some(total)) = (opts.max_file_bytes, total_bytes)
            && total > max
        {
            bail!("Uzak dosya boyutu ({total} bayt) izin verilen üst sınırı ({max} bayt) aşıyor.");
        }

        let stream_limit = match (opts.max_file_bytes, opts.expected_size) {
            (Some(max), Some(exp)) => Some(max.min(exp)),
            (Some(max), None) => Some(max),
            (None, Some(exp)) => Some(exp),
            (None, None) => None,
        };

        let resumed_from = if append_mode { existing_len } else { 0 };
        let mut file = open_part_file_nofollow(&part_path, append_mode)?;

        let mut reader = resp.body_mut().as_reader();
        let mut buf = vec![0u8; DOWNLOAD_CHUNK_BYTES];
        on_progress(downloaded, total_bytes);
        loop {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                let _ = file.flush();
                let _ = file.sync_data();
                return Err(DownloadCancelledError.into());
            }
            let n = match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e).context("İndirme akışı kesildi"),
            };
            let next_total = downloaded.saturating_add(n as u64);
            if let Some(limit) = stream_limit
                && next_total > limit
            {
                let _ = file.flush();
                bail!(
                    "İndirme akışı beklenen/izin verilen boyut sınırını aştı ({next_total} > {limit} bayt)."
                );
            }
            file.write_all(&buf[..n])
                .with_context(|| format!("Dosyaya yazılamadı: {}", part_path.display()))?;
            downloaded = next_total;
            on_progress(downloaded, total_bytes);
        }
        file.flush()?;
        file.sync_data()?;
        drop(file);

        if let Some(exp) = opts.expected_size.or(total_bytes)
            && downloaded != exp
        {
            bail!(
                "İndirme eksik tamamlandı ({filename}): {downloaded}/{exp} bayt (devam etmek için komutu tekrar çalıştırın)."
            );
        }

        publish_part_file(&part_path, &dest_path, opts.overwrite)?;

        Ok(DownloadResult {
            dest_path,
            total_bytes: downloaded,
            resumed_from_bytes: resumed_from,
            skipped_existing: false,
        })
    }
}

impl Default for HfHubClient {
    fn default() -> Self {
        Self::new()
    }
}

/// Dosya adının bölünmüş (split) GGUF parçası olup olmadığını kontrol eder (`-00001-of-00004.gguf` vb.).
pub fn is_split_gguf_filename(filename: &str) -> bool {
    let lower = filename.to_ascii_lowercase();
    let Some(stem) = lower.strip_suffix(".gguf") else {
        return false;
    };
    let Some((prefix, total_part)) = stem.rsplit_once("-of-") else {
        return false;
    };
    let Some((_, shard_part)) = prefix.rsplit_once('-') else {
        return false;
    };
    shard_part.len() >= 2
        && total_part.len() >= 2
        && shard_part.bytes().all(|b| b.is_ascii_digit())
        && total_part.bytes().all(|b| b.is_ascii_digit())
}

/// Hub indirmeleri için yalnızca tek dosyalık desteklenen `.gguf` modellerine izin verir.
/// `mmproj` yardımcı dosyalarını ve bölünmüş (split) GGUF parçalarını açık hatayla reddeder.
pub fn validate_supported_single_gguf_filename(filename: &str) -> Result<()> {
    sanitize_relative_repo_path(filename)?;
    let lower = filename.to_ascii_lowercase();
    if !lower.ends_with(".gguf") {
        bail!(
            "Desteklenmeyen model dosya uzantısı ({filename}): yalnızca .gguf dosyaları indirilebilir."
        );
    }
    if lower.contains("mmproj") {
        bail!("Yardımcı mmproj dosyaları ({filename}) bu uç noktadan doğrudan indirilemez.");
    }
    if is_split_gguf_filename(filename) {
        bail!(
            "Bölünmüş (split) GGUF dosyaları ({filename}) henüz tam shard grubu olarak desteklenmiyor; kısmi shard indirilmesi güvenlik nedeniyle reddedildi."
        );
    }
    Ok(())
}

fn ensure_safe_download_subdirs(dest_dir: &Path, safe_rel: &Path) -> Result<()> {
    match fs::symlink_metadata(dest_dir) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.is_dir() {
                bail!(
                    "Güvenlik politikası: indirme dizini sembolik bağlantı olamaz ve bir dizin olmalıdır ({}).",
                    dest_dir.display()
                );
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            fs::create_dir_all(dest_dir)
                .with_context(|| format!("Hedef dizin oluşturulamadı: {}", dest_dir.display()))?;
        }
        Err(e) => {
            return Err(e)
                .with_context(|| format!("Hedef dizin denetlenemedi: {}", dest_dir.display()));
        }
    }

    if let Some(parent_rel) = safe_rel.parent() {
        let mut cur = dest_dir.to_path_buf();
        for comp in parent_rel.components() {
            if let Component::Normal(seg) = comp {
                cur.push(seg);
                match fs::symlink_metadata(&cur) {
                    Ok(meta) => {
                        if meta.file_type().is_symlink() || !meta.is_dir() {
                            bail!(
                                "Güvenlik politikası: ara dizin sembolik bağlantı olamaz ve bir dizin olmalıdır ({}).",
                                cur.display()
                            );
                        }
                    }
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {
                        fs::create_dir(&cur).with_context(|| {
                            format!("Alt indirme dizini oluşturulamadı: {}", cur.display())
                        })?;
                    }
                    Err(e) => {
                        return Err(e).with_context(|| {
                            format!("Alt indirme dizini denetlenemedi: {}", cur.display())
                        });
                    }
                }
            }
        }
    }
    Ok(())
}

fn open_part_file_nofollow(part_path: &Path, append_mode: bool) -> Result<fs::File> {
    match fs::symlink_metadata(part_path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                bail!(
                    "Güvenlik politikası: geçici .part dosyası sembolik bağlantı veya normal olmayan dosya olamaz ({}).",
                    part_path.display()
                );
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => {
            return Err(e).with_context(|| {
                format!(
                    "Geçici .part dosyası denetlenemedi: {}",
                    part_path.display()
                )
            });
        }
    }

    let mut opts = OpenOptions::new();
    opts.create(true)
        .write(true)
        .append(append_mode)
        .truncate(!append_mode);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW).mode(0o600);
    }

    let file = opts
        .open(part_path)
        .with_context(|| format!("Geçici dosya açılamadı: {}", part_path.display()))?;
    if !file
        .metadata()
        .context("Geçici dosya metadata bilgisi okunamadı")?
        .file_type()
        .is_file()
    {
        bail!(
            "Güvenlik politikası: geçici .part dosyası normal bir dosya olmalıdır ({}).",
            part_path.display()
        );
    }
    Ok(file)
}

fn publish_part_file(part_path: &Path, dest_path: &Path, overwrite: bool) -> Result<()> {
    let part_meta = fs::symlink_metadata(part_path)
        .with_context(|| format!("Geçici .part dosyası okunamadı: {}", part_path.display()))?;
    if part_meta.file_type().is_symlink() || !part_meta.file_type().is_file() {
        bail!(
            "Güvenlik politikası: geçici .part dosyası sembolik bağlantı veya normal olmayan dosya olamaz ({}).",
            part_path.display()
        );
    }

    match fs::symlink_metadata(dest_path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                bail!(
                    "Güvenlik politikası: hedef dosya sembolik bağlantı veya normal olmayan dosya olamaz ({}).",
                    dest_path.display()
                );
            }
            if !overwrite {
                return Err(DownloadDestinationExistsError {
                    path: dest_path.to_path_buf(),
                }
                .into());
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => {
            return Err(e)
                .with_context(|| format!("Hedef dosya denetlenemedi: {}", dest_path.display()));
        }
    }

    if !overwrite {
        match fs::hard_link(part_path, dest_path) {
            Ok(()) => {
                let _ = fs::remove_file(part_path);
                Ok(())
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                Err(DownloadDestinationExistsError {
                    path: dest_path.to_path_buf(),
                }
                .into())
            }
            Err(e) if e.kind() == io::ErrorKind::Unsupported => {
                if let Ok(meta) = fs::symlink_metadata(dest_path) {
                    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                        bail!(
                            "Güvenlik politikası: hedef dosya sembolik bağlantı veya normal olmayan dosya olamaz ({}).",
                            dest_path.display()
                        );
                    }
                    return Err(DownloadDestinationExistsError {
                        path: dest_path.to_path_buf(),
                    }
                    .into());
                }
                fs::rename(part_path, dest_path).with_context(|| {
                    format!(
                        "Atomik yeniden adlandırma başarısız: {} -> {}",
                        part_path.display(),
                        dest_path.display()
                    )
                })
            }
            Err(e) => Err(e).with_context(|| {
                format!(
                    "İndirilen dosya no-clobber olarak yayınlanamadı: {} -> {}",
                    part_path.display(),
                    dest_path.display()
                )
            }),
        }
    } else {
        fs::rename(part_path, dest_path).with_context(|| {
            format!(
                "Atomik yeniden adlandırma başarısız: {} -> {}",
                part_path.display(),
                dest_path.display()
            )
        })
    }
}

/// Bir depo dosya listesinden VeloceRS için en uygun tek-dosya `.gguf` nicelemesini seçer.
/// `mmproj` ve bölünmüş (split) shard dosyalarını dışlar ve `Q4_K_M`, `MXFP4`, `Q4_K_S`, `IQ4_XS`
/// gibi verimli biçimleri tercih eder.
pub fn select_best_gguf_file(files: &[HfRepoFile], max_bytes: Option<u64>) -> Option<&HfRepoFile> {
    let candidates: Vec<&HfRepoFile> = files
        .iter()
        .filter(|f| {
            let lower = f.rfilename.to_ascii_lowercase();
            lower.ends_with(".gguf")
                && !lower.contains("mmproj")
                && !is_split_gguf_filename(&f.rfilename)
        })
        .collect();
    if candidates.is_empty() {
        return None;
    }

    let score = |f: &HfRepoFile| -> (bool, bool, u32, u64) {
        let lower = f.rfilename.to_ascii_lowercase();
        let fits = match (max_bytes, f.size_bytes) {
            (Some(limit), Some(sz)) => sz <= limit,
            _ => true,
        };
        let is_split = lower.contains("-00001-of-") || lower.contains("-00002-of-");
        let quant_rank = if lower.contains("q4_k_m") {
            100
        } else if lower.contains("mxfp4") {
            95
        } else if lower.contains("q4_k_s") {
            90
        } else if lower.contains("iq4_xs") {
            85
        } else if lower.contains("q4_0") {
            80
        } else if lower.contains("q5_k_m") {
            70
        } else if lower.contains("q6_k") {
            60
        } else if lower.contains("q8_0") {
            50
        } else if lower.contains("f16") || lower.contains("bf16") {
            20
        } else {
            40
        };
        (
            fits,
            !is_split,
            quant_rank,
            u64::MAX - f.size_bytes.unwrap_or(0),
        )
    };

    candidates.into_iter().max_by_key(|f| score(f))
}

/// Dizin dışına çıkışı (`..`, mutlak yol, `\`, null bayt) engelleyen göreli yol doğrulayıcısı.
pub fn sanitize_relative_repo_path(filename: &str) -> Result<PathBuf> {
    if filename.is_empty() || filename.contains('\0') || filename.contains('\\') {
        bail!("Güvenli olmayan uzak dosya adı: {filename:?}");
    }
    let path = Path::new(filename);
    if path.is_absolute() {
        bail!("Mutlak dosya yolu reddedildi: {filename}");
    }
    let mut clean = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Normal(seg) => clean.push(seg),
            _ => bail!("Geçersiz/güvensiz yol bileşeni reddedildi: {filename}"),
        }
    }
    if clean.as_os_str().is_empty() {
        bail!("Boş dosya yolu reddedildi");
    }
    Ok(clean)
}

fn validate_repo_id(repo_id: &str) -> Result<()> {
    let trimmed = repo_id.trim();
    if trimmed.is_empty()
        || trimmed.contains("..")
        || trimmed.contains('\\')
        || trimmed.contains('?')
        || trimmed.contains('#')
        || trimmed.starts_with('/')
    {
        bail!("Geçersiz HuggingFace depo kimliği: {repo_id:?}");
    }
    Ok(())
}

fn parse_content_range_total(header_val: &str) -> Option<u64> {
    let (_, total_part) = header_val.split_once('/')?;
    let trimmed = total_part.trim();
    if trimmed == "*" {
        return None;
    }
    trimmed.parse::<u64>().ok()
}

fn url_encode_component(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for byte in input.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(byte as char);
            }
            b' ' => out.push_str("%20"),
            other => out.push_str(&format!("%{other:02X}")),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::Router;
    use axum::extract::Query;
    use axum::http::{HeaderMap, StatusCode, header};
    use axum::response::IntoResponse;
    use axum::routing::get;
    use std::collections::HashMap;
    use std::sync::Arc;
    use tokio::net::TcpListener;

    fn build_fake_gguf_file() -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version
        buf.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
        buf.extend_from_slice(&2u64.to_le_bytes()); // 2 kv

        let push_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        push_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut buf, "qwen3moe");
        push_str(&mut buf, "qwen3moe.expert_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&128u32.to_le_bytes());

        // 1 tensor: blk.0.ffn_gate_exps.weight MXFP4 [64, 1] -> 64/32 * 17 = 34 bytes
        push_str(&mut buf, "blk.0.ffn_gate_exps.weight");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&64u64.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&39u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());

        // 32-bayt hizalama + deterministik tensör yükü
        let aligned = buf.len().div_ceil(32) * 32;
        buf.resize(aligned, 0);
        for i in 0..34u8 {
            buf.push(i.wrapping_add(10));
        }
        buf
    }

    async fn spawn_mock_hf_server(payload: Vec<u8>) -> String {
        let data = Arc::new(payload);
        let data_for_route = Arc::clone(&data);
        let file_len = data.len();

        let app = Router::new()
            .route(
                "/api/models",
                get(|Query(q): Query<HashMap<String, String>>| async move {
                    let search = q.get("search").cloned().unwrap_or_default();
                    let json = serde_json::json!([
                        {
                            "id": format!("org/{search}-GGUF"),
                            "downloads": 50000,
                            "likes": 1200,
                            "pipeline_tag": "text-generation",
                            "tags": ["gguf", "text-generation"],
                            "library_name": "gguf"
                        },
                        {
                            "id": "org/safetensors-only",
                            "downloads": 99999,
                            "likes": 500,
                            "tags": ["safetensors"]
                        }
                    ]);
                    axum::Json(json)
                }),
            )
            .route(
                "/api/models/{org}/{repo}/tree/main",
                get(move || async move {
                    axum::Json(serde_json::json!([
                        {"type": "file", "path": "mmproj-f16.gguf", "size": 500},
                        {"type": "file", "path": "model-Q4_K_M.gguf", "size": file_len},
                        {"type": "file", "path": "model-Q8_0.gguf", "size": file_len * 2}
                    ]))
                }),
            )
            .route(
                "/{org}/{repo}/resolve/main/{*file}",
                get(move |headers: HeaderMap| {
                    let data = Arc::clone(&data_for_route);
                    async move {
                        let total = data.len();
                        if let Some(range) =
                            headers.get(header::RANGE).and_then(|v| v.to_str().ok())
                            && let Some(spec) = range.strip_prefix("bytes=")
                        {
                            let (start_s, end_s) = spec.split_once('-').unwrap_or(("0", ""));
                            let start: usize = start_s.parse().unwrap_or(0);
                            if start >= total {
                                return (StatusCode::RANGE_NOT_SATISFIABLE, Vec::new())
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
                                StatusCode::PARTIAL_CONTENT,
                                [(header::CONTENT_RANGE, cr)],
                                slice,
                            )
                                .into_response();
                        }
                        (StatusCode::OK, data.as_ref().clone()).into_response()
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
    async fn mock_hf_search_inspect_tensor_slice_and_resumable_download() {
        let fake_gguf = build_fake_gguf_file();
        let base_url = spawn_mock_hf_server(fake_gguf.clone()).await;

        let fake_clone = fake_gguf.clone();
        tokio::task::spawn_blocking(move || {
            let client = HfHubClient::with_base_url(&base_url, None);

            // Search filters to GGUF only.
            let results = client.search_models("qwen3", 10, true).unwrap();
            assert_eq!(results.len(), 1);
            assert_eq!(results[0].id, "org/qwen3-GGUF");

            // Tree listing + best GGUF file selection skips mmproj and picks Q4_K_M.
            let files = client.list_repo_files("org/qwen3-GGUF").unwrap();
            let best = select_best_gguf_file(&files, None).unwrap();
            assert_eq!(best.rfilename, "model-Q4_K_M.gguf");
            assert_eq!(best.size_bytes, Some(fake_clone.len() as u64));

            // Progressive HTTP-Range inspection parses header without downloading extra stuff.
            let inspection = client
                .inspect_remote_gguf("org/qwen3-GGUF", "model-Q4_K_M.gguf", best.size_bytes)
                .unwrap();
            assert_eq!(inspection.header.architecture, "qwen3moe");
            assert!(inspection.header.is_moe);
            assert_eq!(inspection.header.tensors[0].dtype_name, "MXFP4");

            // Tier 0 tensor slice fetch matches exact embedded payload bytes.
            let slice_bytes = client
                .fetch_tensor_slice(
                    "org/qwen3-GGUF",
                    "model-Q4_K_M.gguf",
                    &inspection.header.tensors[0],
                )
                .unwrap();
            assert_eq!(slice_bytes.len(), 34);
            assert_eq!(slice_bytes[0], 10);
            assert_eq!(slice_bytes[33], 43);

            // Resumable download: seed first 50 bytes in `.part`, verify Range resume completes file.
            let tmp_dir =
                std::env::temp_dir().join(format!("velocers-hub-test-{}", std::process::id()));
            let _ = fs::remove_dir_all(&tmp_dir);
            fs::create_dir_all(&tmp_dir).unwrap();
            let part_file = tmp_dir.join("model-Q4_K_M.gguf.part");
            fs::write(&part_file, &fake_clone[..50]).unwrap();

            let dl = client
                .download_file_resumable(
                    "org/qwen3-GGUF",
                    "model-Q4_K_M.gguf",
                    &tmp_dir,
                    Some(fake_clone.len() as u64),
                    |_, _| {},
                )
                .unwrap();
            assert_eq!(dl.resumed_from_bytes, 50);
            assert!(!dl.skipped_existing);
            assert_eq!(fs::read(&dl.dest_path).unwrap(), fake_clone);
            assert!(!part_file.exists());

            // Second call skips already complete file.
            let dl2 = client
                .download_file_resumable(
                    "org/qwen3-GGUF",
                    "model-Q4_K_M.gguf",
                    &tmp_dir,
                    Some(fake_clone.len() as u64),
                    |_, _| {},
                )
                .unwrap();
            assert!(dl2.skipped_existing);

            // Path traversal rejected.
            assert!(
                client
                    .download_file_resumable(
                        "org/qwen3-GGUF",
                        "../../etc/passwd",
                        &tmp_dir,
                        None,
                        |_, _| {}
                    )
                    .is_err()
            );

            let _ = fs::remove_dir_all(&tmp_dir);
        })
        .await
        .unwrap();
    }

    #[test]
    fn sanitize_relative_repo_path_rejects_traversal() {
        assert!(sanitize_relative_repo_path("model-Q4_K_M.gguf").is_ok());
        assert!(sanitize_relative_repo_path("Q4_K_M/model.gguf").is_ok());
        assert!(sanitize_relative_repo_path("../escape.gguf").is_err());
        assert!(sanitize_relative_repo_path("/abs/model.gguf").is_err());
        assert!(sanitize_relative_repo_path("a\\b.gguf").is_err());
        assert!(sanitize_relative_repo_path("").is_err());
    }

    #[test]
    fn validate_supported_single_gguf_filename_enforces_single_gguf() {
        assert!(validate_supported_single_gguf_filename("model-Q4_K_M.gguf").is_ok());
        assert!(validate_supported_single_gguf_filename("Q4_K_M/qwen3.GGUF").is_ok());

        // Desteklenmeyen uzantılar ve mmproj
        assert!(validate_supported_single_gguf_filename("weights.safetensors").is_err());
        assert!(validate_supported_single_gguf_filename("pytorch_model.bin").is_err());
        assert!(validate_supported_single_gguf_filename("run.sh").is_err());
        assert!(validate_supported_single_gguf_filename("mmproj-f16.gguf").is_err());

        // Bölünmüş (split) GGUF parçaları
        assert!(is_split_gguf_filename("model-00001-of-00004.gguf"));
        assert!(is_split_gguf_filename("sub/qwen-00002-of-00003.GGUF"));
        assert!(!is_split_gguf_filename("model-Q4_K_M.gguf"));
        let split_err = validate_supported_single_gguf_filename("model-00001-of-00004.gguf")
            .unwrap_err()
            .to_string();
        assert!(split_err.contains("split") || split_err.contains("shard"));
    }

    #[tokio::test]
    async fn download_file_with_options_protects_symlinks_existing_files_and_size_limit() {
        let fake_gguf = build_fake_gguf_file();
        let base_url = spawn_mock_hf_server(fake_gguf.clone()).await;

        tokio::task::spawn_blocking(move || {
            let client = HfHubClient::with_base_url(&base_url, None);
            let tmp_dir = std::env::temp_dir().join(format!(
                "velocers-hub-hardening-test-{}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&tmp_dir);
            fs::create_dir_all(&tmp_dir).unwrap();

            // 1. Boyut sınırı aşımı reddedilmeli.
            let too_small = DownloadOptions {
                expected_size: Some(fake_gguf.len() as u64),
                overwrite: false,
                max_file_bytes: Some((fake_gguf.len() - 1) as u64),
            };
            assert!(
                client
                    .download_file_with_options(
                        "org/qwen3-GGUF",
                        "model-Q4_K_M.gguf",
                        &tmp_dir,
                        &too_small,
                        None,
                        |_, _| {}
                    )
                    .is_err()
            );

            // 2. Canlı ve askıda (dangling) symlink .part reddedilmeli ve hedefe dokunulmamalı.
            #[cfg(unix)]
            {
                let live_target = tmp_dir.join("victim_live.txt");
                fs::write(&live_target, b"DO_NOT_TOUCH").unwrap();
                let part_path = tmp_dir.join("model-Q4_K_M.gguf.part");
                std::os::unix::fs::symlink(&live_target, &part_path).unwrap();

                let opts = DownloadOptions {
                    expected_size: Some(fake_gguf.len() as u64),
                    overwrite: false,
                    max_file_bytes: Some(fake_gguf.len() as u64 + 1024),
                };
                assert!(
                    client
                        .download_file_with_options(
                            "org/qwen3-GGUF",
                            "model-Q4_K_M.gguf",
                            &tmp_dir,
                            &opts,
                            None,
                            |_, _| {}
                        )
                        .is_err()
                );
                assert_eq!(fs::read(&live_target).unwrap(), b"DO_NOT_TOUCH");
                fs::remove_file(&part_path).unwrap();

                let dangling_target = tmp_dir.join("victim_dangling.txt");
                std::os::unix::fs::symlink(&dangling_target, &part_path).unwrap();
                assert!(
                    client
                        .download_file_with_options(
                            "org/qwen3-GGUF",
                            "model-Q4_K_M.gguf",
                            &tmp_dir,
                            &opts,
                            None,
                            |_, _| {}
                        )
                        .is_err()
                );
                assert!(!dangling_target.exists());
                fs::remove_file(&part_path).unwrap();

                // Symlink hedef overwrite=true ile bile reddedilmeli.
                let dest_path = tmp_dir.join("model-Q4_K_M.gguf");
                std::os::unix::fs::symlink(&live_target, &dest_path).unwrap();
                let ow_opts = DownloadOptions {
                    expected_size: Some(fake_gguf.len() as u64),
                    overwrite: true,
                    max_file_bytes: Some(fake_gguf.len() as u64 + 1024),
                };
                assert!(
                    client
                        .download_file_with_options(
                            "org/qwen3-GGUF",
                            "model-Q4_K_M.gguf",
                            &tmp_dir,
                            &ow_opts,
                            None,
                            |_, _| {}
                        )
                        .is_err()
                );
                assert_eq!(fs::read(&live_target).unwrap(), b"DO_NOT_TOUCH");
                fs::remove_file(&dest_path).unwrap();
            }

            // 3. Mevcut hedef no-clobber ile korunmalı; yalnızca overwrite=true ile değişmeli.
            let dest_path = tmp_dir.join("model-Q4_K_M.gguf");
            fs::write(&dest_path, b"EXISTING_MODEL_DATA").unwrap();
            let noclobber_opts = DownloadOptions {
                expected_size: Some(fake_gguf.len() as u64),
                overwrite: false,
                max_file_bytes: Some(fake_gguf.len() as u64 + 1024),
            };
            let err = client
                .download_file_with_options(
                    "org/qwen3-GGUF",
                    "model-Q4_K_M.gguf",
                    &tmp_dir,
                    &noclobber_opts,
                    None,
                    |_, _| {},
                )
                .unwrap_err();
            assert!(
                err.downcast_ref::<DownloadDestinationExistsError>()
                    .is_some()
            );
            assert_eq!(fs::read(&dest_path).unwrap(), b"EXISTING_MODEL_DATA");

            // overwrite=true ile üzerine yazma çalışmalı.
            let overwrite_opts = DownloadOptions {
                expected_size: Some(fake_gguf.len() as u64),
                overwrite: true,
                max_file_bytes: Some(fake_gguf.len() as u64 + 1024),
            };
            let res = client
                .download_file_with_options(
                    "org/qwen3-GGUF",
                    "model-Q4_K_M.gguf",
                    &tmp_dir,
                    &overwrite_opts,
                    None,
                    |_, _| {},
                )
                .unwrap();
            assert!(!res.skipped_existing);
            assert_eq!(fs::read(&dest_path).unwrap(), fake_gguf);

            // Aynı boyutta dosya varken no-clobber skip dönmeli.
            let skipped = client
                .download_file_with_options(
                    "org/qwen3-GGUF",
                    "model-Q4_K_M.gguf",
                    &tmp_dir,
                    &noclobber_opts,
                    None,
                    |_, _| {},
                )
                .unwrap();
            assert!(skipped.skipped_existing);

            // 4. .part dosyası Unix üzerinde 0600 izniyle oluşturulmalı.
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let part_check = tmp_dir.join("perm_check.part");
                let f = open_part_file_nofollow(&part_check, false).unwrap();
                let mode = f.metadata().unwrap().permissions().mode() & 0o777;
                assert_eq!(mode, 0o600);
            }

            let _ = fs::remove_dir_all(&tmp_dir);
        })
        .await
        .unwrap();
    }
}
