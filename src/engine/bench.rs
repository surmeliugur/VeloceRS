use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use memmap2::MmapOptions;
use serde::Serialize;

use crate::profiler::cache::ProfileCache;
use crate::profiler::proc_io::{ProcIoDelta, ProcIoStats};
use crate::profiler::system::find_disk_metadata;

const BYTES_PER_MB: f64 = 1_000_000.0;
const DIRECT_ALIGN: usize = 4096;
const WRITE_BUF_SIZE: usize = 1024 * 1024;

/// `velocers bench` çalışma modu.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum BenchMode {
    /// Yalnızca `O_DIRECT` ham blok okuma
    DirectIo,
    /// Yalnızca `POSIX_FADV_DONTNEED` + `mmap` (`madvise`) akış modu
    Mmap,
    /// Her iki modu aynı veri ve blok boyutlarıyla yan yana kıyasla
    Both,
}

/// Değişken blok boyutlu okuma kıyaslaması yapılandırması.
#[derive(Debug, Clone)]
pub struct BenchConfig {
    pub path: PathBuf,
    pub size_mb: u64,
    pub chunk_sizes: Vec<usize>,
    pub mode: BenchMode,
}

/// Tek bir `(mod, chunk_size)` ölçüm satırı.
#[derive(Debug, Clone, Serialize)]
pub struct ChunkBenchRow {
    pub mode: String,
    pub chunk_size_bytes: usize,
    pub chunk_label: String,
    pub bytes_read: u64,
    pub elapsed_ms: f64,
    pub logical_mb_s: f64,
    pub physical_read_bytes: Option<u64>,
    pub physical_mb_s: Option<f64>,
    pub page_cache_hit_ratio: Option<f64>,
    pub direct_io_active: bool,
}

/// Tüm blok boyutları ve modlar tamamlandıktan sonra üretilen özet rapor.
#[derive(Debug, Clone, Serialize)]
pub struct BenchReport {
    pub target_path: PathBuf,
    pub used_existing_file: bool,
    pub test_bytes: u64,
    pub proc_io_available: bool,
    pub rows: Vec<ChunkBenchRow>,
    pub optimal_chunk_bytes: usize,
    pub optimal_chunk_label: String,
    pub optimal_mode: String,
    pub optimal_throughput_mb_s: f64,
    pub notes: Vec<String>,
}

/// `4K`, `64K`, `256K`, `1M`, `4M`, `16M` gibi tek bir blok boyutu metnini bayta çevirir.
pub fn parse_chunk_size(token: &str) -> Result<usize> {
    let s = token.trim();
    if s.is_empty() {
        bail!("Boş blok boyutu belirtildi");
    }

    let upper = s.to_ascii_uppercase();
    let (num_part, multiplier): (&str, u64) = if let Some(n) = upper.strip_suffix("GIB") {
        (n, 1024 * 1024 * 1024)
    } else if let Some(n) = upper.strip_suffix("GB") {
        (n, 1024 * 1024 * 1024)
    } else if let Some(n) = upper.strip_suffix('G') {
        (n, 1024 * 1024 * 1024)
    } else if let Some(n) = upper.strip_suffix("MIB") {
        (n, 1024 * 1024)
    } else if let Some(n) = upper.strip_suffix("MB") {
        (n, 1024 * 1024)
    } else if let Some(n) = upper.strip_suffix('M') {
        (n, 1024 * 1024)
    } else if let Some(n) = upper.strip_suffix("KIB") {
        (n, 1024)
    } else if let Some(n) = upper.strip_suffix("KB") {
        (n, 1024)
    } else if let Some(n) = upper.strip_suffix('K') {
        (n, 1024)
    } else if let Some(n) = upper.strip_suffix('B') {
        (n, 1)
    } else {
        (upper.as_str(), 1)
    };

    let base: u64 = num_part
        .trim()
        .parse()
        .with_context(|| format!("Geçersiz blok boyutu: '{token}'"))?;
    let bytes = base
        .checked_mul(multiplier)
        .context("Blok boyutu taşmaya yol açtı")?;

    if bytes < DIRECT_ALIGN as u64 {
        bail!("Blok boyutu en az 4096 bayt (4K) olmalıdır: '{token}'");
    }
    if bytes % (DIRECT_ALIGN as u64) != 0 {
        bail!("Blok boyutu O_DIRECT uyumluluğu için 4 KiB katı olmalıdır: '{token}'");
    }

    usize::try_from(bytes).context("Blok boyutu platform sınırını aşıyor")
}

/// Virgülle ayrılmış blok boyutu listesini (ör. `4K,64K,256K,1M,4M,16M`) bayt vektörüne çevirir.
pub fn parse_chunk_sizes(csv: &str) -> Result<Vec<usize>> {
    let mut out = Vec::new();
    for part in csv.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        out.push(parse_chunk_size(trimmed)?);
    }
    if out.is_empty() {
        bail!("En az bir geçerli blok boyutu belirtilmelidir (ör. 4K,64K,256K,1M,4M,16M)");
    }
    Ok(out)
}

/// Bayt cinsinden blok boyutunu kısa etikete (`4 KiB`, `1 MiB` vb.) dönüştürür.
pub fn format_chunk_size(bytes: usize) -> String {
    const MIB: usize = 1024 * 1024;
    const KIB: usize = 1024;
    if bytes.is_multiple_of(MIB) {
        format!("{} MiB", bytes / MIB)
    } else if bytes.is_multiple_of(KIB) {
        format!("{} KiB", bytes / KIB)
    } else {
        format!("{bytes} B")
    }
}

struct TempBenchFile {
    path: PathBuf,
    owned: bool,
}

impl Drop for TempBenchFile {
    fn drop(&mut self) {
        if self.owned {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        })
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn fill(&mut self, buf: &mut [u8]) {
        let (chunks, rem) = buf.as_chunks_mut::<8>();
        for c in chunks {
            *c = self.next_u64().to_le_bytes();
        }
        if !rem.is_empty() {
            let tail = self.next_u64().to_le_bytes();
            rem.copy_from_slice(&tail[..rem.len()]);
        }
    }
}

/// Değişken blok boyutlarıyla (`chunk_sizes`) `O_DIRECT` ve/veya `mmap+fadvise` okuma
/// kıyaslamasını çalıştırır ve `/proc/self/io` ile fiziksel NVMe okumalarını doğrular.
pub fn run_benchmark(config: &BenchConfig) -> Result<BenchReport> {
    if !config.path.exists() {
        bail!("Hedef yol bulunamadı: {}", config.path.display());
    }
    if config.chunk_sizes.is_empty() {
        bail!("En az bir blok boyutu gereklidir");
    }
    if config.size_mb == 0 {
        bail!("Test boyutu (--size-mb) en az 1 MB olmalıdır");
    }

    let max_bytes = config
        .size_mb
        .checked_mul(1024 * 1024)
        .context("Test boyutu taşmaya yol açtı")?;

    let (file_guard, test_bytes, used_existing_file) = if config.path.is_file() {
        let meta = std::fs::metadata(&config.path)
            .with_context(|| format!("Dosya bilgisi okunamadı: {}", config.path.display()))?;
        let file_len = meta.len();
        if file_len < DIRECT_ALIGN as u64 {
            bail!(
                "Hedef dosya çok küçük ({} B); en az 4096 B olmalıdır.",
                file_len
            );
        }
        let usable = (file_len.min(max_bytes) / DIRECT_ALIGN as u64) * DIRECT_ALIGN as u64;
        (
            TempBenchFile {
                path: config.path.clone(),
                owned: false,
            },
            usable,
            true,
        )
    } else if config.path.is_dir() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let temp_path = config.path.join(format!(
            ".velocers_chunkbench_{}_{}.tmp",
            std::process::id(),
            nanos
        ));
        let guard = TempBenchFile {
            path: temp_path.clone(),
            owned: true,
        };
        create_benchmark_file(&temp_path, max_bytes)?;
        (guard, max_bytes, false)
    } else {
        bail!("Hedef yol ne dosya ne de dizin: {}", config.path.display());
    };

    let proc_io_available = ProcIoStats::read_current().is_some();
    let mut notes = Vec::new();
    if !proc_io_available {
        notes.push(
            "/proc/self/io okunamadı (Linux dışı sistem veya izin kısıtı); yalnızca mantıksal hız raporlanıyor."
                .to_string(),
        );
    }

    let mut rows = Vec::new();

    if matches!(config.mode, BenchMode::DirectIo | BenchMode::Both) {
        let mut fallback_warned = false;
        for &chunk in &config.chunk_sizes {
            if chunk as u64 > test_bytes {
                continue;
            }
            let row = bench_direct_io(&file_guard.path, test_bytes, chunk)?;
            if !row.direct_io_active && !fallback_warned {
                fallback_warned = true;
                notes.push(
                    "O_DIRECT bu dosya sisteminde desteklenmedi; POSIX_FADV_DONTNEED ile standart okuma kullanıldı."
                        .to_string(),
                );
            }
            rows.push(row);
        }
    }

    if matches!(config.mode, BenchMode::Mmap | BenchMode::Both) {
        for &chunk in &config.chunk_sizes {
            if chunk as u64 > test_bytes {
                continue;
            }
            let row = bench_mmap_mode(&file_guard.path, test_bytes, chunk)?;
            rows.push(row);
        }
    }

    if rows.is_empty() {
        bail!(
            "Test dosyası ({} B) verilen blok boyutlarından daha küçük; daha küçük --chunk-sizes veya daha büyük --size-mb seçin.",
            test_bytes
        );
    }

    // En yüksek gerçek fiziksel (varsa ve > 0 ise) veya mantıksal bant genişliğini veren satırı seç.
    let best = rows
        .iter()
        .max_by(|a, b| {
            let score_a = effective_score(a);
            let score_b = effective_score(b);
            score_a.total_cmp(&score_b)
        })
        .expect("rows boş değil");

    let canonical_target = config
        .path
        .canonicalize()
        .unwrap_or_else(|_| config.path.clone());

    if proc_io_available && rows.iter().all(|r| r.physical_read_bytes.unwrap_or(0) == 0) {
        let probe = if canonical_target.is_file() {
            canonical_target
                .parent()
                .unwrap_or(canonical_target.as_path())
        } else {
            canonical_target.as_path()
        };
        if let Some(fs) = find_disk_metadata(probe).file_system {
            let fs_lower = fs.to_ascii_lowercase();
            if fs_lower.contains("fuse") || fs_lower.contains("ntfs") {
                notes.push(format!(
                    "FUSE ({fs}): /proc/self/io read_bytes arka plan sürücüsüne yansır."
                ));
            }
        }
    }

    Ok(BenchReport {
        target_path: canonical_target,
        used_existing_file,
        test_bytes,
        proc_io_available,
        optimal_chunk_bytes: best.chunk_size_bytes,
        optimal_chunk_label: best.chunk_label.clone(),
        optimal_mode: best.mode.clone(),
        optimal_throughput_mb_s: effective_score(best),
        rows,
        notes,
    })
}

fn effective_score(row: &ChunkBenchRow) -> f64 {
    match (row.physical_read_bytes, row.physical_mb_s) {
        (Some(bytes), Some(mb_s)) if bytes > 0 => mb_s,
        _ => row.logical_mb_s,
    }
}

fn create_benchmark_file(path: &Path, total_bytes: u64) -> Result<()> {
    let mut file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(path)
        .with_context(|| format!("Geçici test dosyası oluşturulamadı: {}", path.display()))?;

    let mut buf = vec![0u8; WRITE_BUF_SIZE];
    let mut prng = XorShift64::new(0xC0FF_EE42_CAFE_BABE);
    prng.fill(&mut buf);

    let mut remaining = total_bytes;
    while remaining > 0 {
        let to_write = (remaining as usize).min(buf.len());
        file.write_all(&buf[..to_write])
            .context("Geçici test dosyasına yazma başarısız")?;
        remaining -= to_write as u64;
    }
    file.sync_all().context("fsync başarısız")?;

    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        // SAFETY: geçerli açık fd üzerinde sayfa önbelleğini temizleme ipucu.
        unsafe {
            libc::posix_fadvise(
                file.as_raw_fd(),
                0,
                total_bytes as libc::off_t,
                libc::POSIX_FADV_DONTNEED,
            );
        }
    }

    Ok(())
}

fn build_row(
    mode: &str,
    chunk_size: usize,
    bytes_read: u64,
    elapsed: Duration,
    before: Option<ProcIoStats>,
    after: Option<ProcIoStats>,
    direct_io_active: bool,
) -> ChunkBenchRow {
    let secs = elapsed.as_secs_f64();
    let logical_mb_s = if secs > 0.0 {
        (bytes_read as f64 / BYTES_PER_MB) / secs
    } else {
        0.0
    };

    let delta = match (before, after) {
        (Some(b), Some(a)) => Some(ProcIoDelta::compute(b, a, bytes_read, elapsed)),
        _ => None,
    };

    ChunkBenchRow {
        mode: mode.to_string(),
        chunk_size_bytes: chunk_size,
        chunk_label: format_chunk_size(chunk_size),
        bytes_read,
        elapsed_ms: elapsed.as_secs_f64() * 1000.0,
        logical_mb_s,
        physical_read_bytes: delta.map(|d| d.physical_read_bytes),
        physical_mb_s: delta.map(|d| d.physical_throughput_mb_s),
        page_cache_hit_ratio: delta.map(|d| d.page_cache_hit_ratio),
        direct_io_active,
    }
}

#[cfg(target_os = "linux")]
fn bench_direct_io(file_path: &Path, test_bytes: u64, chunk_size: usize) -> Result<ChunkBenchRow> {
    use std::alloc::{Layout, alloc, dealloc};
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    use std::ptr::NonNull;

    struct AlignedBuf {
        ptr: NonNull<u8>,
        layout: Layout,
    }
    impl AlignedBuf {
        fn new(size: usize) -> Result<Self> {
            let layout = Layout::from_size_align(size, DIRECT_ALIGN)
                .context("Hizalı tampon düzeni hatası")?;
            // SAFETY: size >= 4096 > 0.
            let raw = unsafe { alloc(layout) };
            let ptr = NonNull::new(raw).context("Hizalı tampon ayrılamadı")?;
            Ok(Self { ptr, layout })
        }
        fn as_mut_slice(&mut self) -> &mut [u8] {
            // SAFETY: ptr benzersiz erişimli ve layout.size() uzunluğundadır.
            unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.layout.size()) }
        }
    }
    impl Drop for AlignedBuf {
        fn drop(&mut self) {
            // SAFETY: ptr aynı layout ile alloc üzerinden ayrılmıştır.
            unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
        }
    }

    struct Fd(libc::c_int);
    impl Drop for Fd {
        fn drop(&mut self) {
            if self.0 >= 0 {
                // SAFETY: geçerli açık fd bir kez kapatılır.
                unsafe {
                    libc::close(self.0);
                }
            }
        }
    }

    let c_path =
        CString::new(file_path.as_os_str().as_bytes()).context("Dosya yolu NUL bayt içeriyor")?;

    let mut direct_active = true;
    // SAFETY: c_path geçerli NUL sonlandırılmış C string'dir.
    let raw_fd = unsafe { libc::open(c_path.as_ptr(), libc::O_RDONLY | libc::O_DIRECT) };
    let fd = if raw_fd >= 0 {
        Fd(raw_fd)
    } else {
        direct_active = false;
        let fallback_fd = unsafe { libc::open(c_path.as_ptr(), libc::O_RDONLY) };
        if fallback_fd < 0 {
            return Err(std::io::Error::last_os_error())
                .with_context(|| format!("Dosya açılamadı: {}", file_path.display()));
        }
        Fd(fallback_fd)
    };

    let aligned_total = (test_bytes / chunk_size as u64) * chunk_size as u64;
    let aligned_total = aligned_total.max(chunk_size as u64).min(test_bytes);

    // SAFETY: geçerli açık fd.
    unsafe {
        libc::posix_fadvise(
            fd.0,
            0,
            aligned_total as libc::off_t,
            libc::POSIX_FADV_DONTNEED,
        );
    }

    let mut buf = AlignedBuf::new(chunk_size)?;
    let slice = buf.as_mut_slice();

    let before = ProcIoStats::read_current();
    let start = Instant::now();

    let mut remaining = aligned_total;
    while remaining > 0 {
        let mut to_read = (remaining as usize).min(slice.len());
        let mut offset = 0usize;
        while to_read > 0 {
            // SAFETY: fd geçerli, slice dilimi geçerli yazılabilir bellektir.
            let n = unsafe {
                libc::read(
                    fd.0,
                    slice[offset..offset + to_read]
                        .as_mut_ptr()
                        .cast::<libc::c_void>(),
                    to_read,
                )
            };
            if n < 0 {
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::EINTR) {
                    continue;
                }
                return Err(err).context("O_DIRECT blok okuma başarısız");
            }
            if n == 0 {
                bail!("Okuma sırasında beklenmeyen EOF");
            }
            let got = n as usize;
            offset += got;
            to_read -= got;
        }
        remaining -= offset as u64;
    }

    let elapsed = start.elapsed();
    let after = ProcIoStats::read_current();

    let mode_label = if direct_active {
        "O_DIRECT"
    } else {
        "Buffered"
    };
    Ok(build_row(
        mode_label,
        chunk_size,
        aligned_total,
        elapsed,
        before,
        after,
        direct_active,
    ))
}

#[cfg(not(target_os = "linux"))]
fn bench_direct_io(file_path: &Path, test_bytes: u64, chunk_size: usize) -> Result<ChunkBenchRow> {
    use std::io::Read;

    let mut file = File::open(file_path)?;
    let mut buf = vec![0u8; chunk_size];
    let aligned_total = (test_bytes / chunk_size as u64) * chunk_size as u64;
    let aligned_total = aligned_total.max(chunk_size as u64).min(test_bytes);

    let before = ProcIoStats::read_current();
    let start = Instant::now();

    let mut remaining = aligned_total;
    while remaining > 0 {
        let to_read = (remaining as usize).min(buf.len());
        file.read_exact(&mut buf[..to_read])?;
        remaining -= to_read as u64;
    }

    let elapsed = start.elapsed();
    let after = ProcIoStats::read_current();

    Ok(build_row(
        "Buffered",
        chunk_size,
        aligned_total,
        elapsed,
        before,
        after,
        false,
    ))
}

fn bench_mmap_mode(file_path: &Path, test_bytes: u64, chunk_size: usize) -> Result<ChunkBenchRow> {
    let file = File::open(file_path)
        .with_context(|| format!("mmap için dosya açılamadı: {}", file_path.display()))?;

    let aligned_total = (test_bytes / chunk_size as u64) * chunk_size as u64;
    let aligned_total = aligned_total.max(chunk_size as u64).min(test_bytes);

    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        // SAFETY: geçerli açık fd; önbellekteki sayfaları soğutmak için ipucu verilir.
        unsafe {
            libc::posix_fadvise(
                file.as_raw_fd(),
                0,
                aligned_total as libc::off_t,
                libc::POSIX_FADV_DONTNEED,
            );
        }
    }

    // SAFETY: Test süresince dosya yalnızca okunur, değiştirilmez.
    let mmap = unsafe { MmapOptions::new().map(&file) }
        .with_context(|| format!("mmap eşlemesi başarısız: {}", file_path.display()))?;

    let total_usize = (aligned_total as usize).min(mmap.len());

    #[cfg(target_os = "linux")]
    unsafe {
        libc::madvise(
            mmap.as_ptr() as *mut libc::c_void,
            total_usize,
            libc::MADV_DONTNEED,
        );
    }

    let before = ProcIoStats::read_current();
    let start = Instant::now();

    let mut checksum = 0u64;
    let mut offset = 0usize;
    while offset < total_usize {
        let len = (total_usize - offset).min(chunk_size);
        let slice = &mmap[offset..offset + len];

        #[cfg(target_os = "linux")]
        unsafe {
            libc::madvise(
                slice.as_ptr() as *mut libc::c_void,
                len,
                libc::MADV_WILLNEED,
            );
        }

        // Her 4 KiB sayfaya dokunarak gerçek sayfa hatası (page fault) ve disk okumasını tetikle.
        let mut p = 0usize;
        while p < slice.len() {
            checksum = checksum.wrapping_add(slice[p] as u64);
            p += DIRECT_ALIGN;
        }
        std::hint::black_box(checksum);

        #[cfg(target_os = "linux")]
        unsafe {
            libc::madvise(
                slice.as_ptr() as *mut libc::c_void,
                len,
                libc::MADV_DONTNEED,
            );
        }

        offset += len;
    }

    let elapsed = start.elapsed();
    let after = ProcIoStats::read_current();

    Ok(build_row(
        "mmap+fadvise",
        chunk_size,
        total_usize as u64,
        elapsed,
        before,
        after,
        false,
    ))
}

/// `BenchReport` içindeki en hızlı `mmap+fadvise` ve `O_DIRECT` blok boyutlarını
/// `~/.cache/velocers/hardware_profile.json` önbelleğine kaydeder.
pub fn save_report_to_cache(report: &BenchReport) -> Result<PathBuf> {
    let probe_path = if report.target_path.is_file() {
        report
            .target_path
            .parent()
            .unwrap_or(report.target_path.as_path())
    } else {
        report.target_path.as_path()
    };

    let meta = find_disk_metadata(probe_path);
    let mount_point = meta.mount_point.unwrap_or_else(|| probe_path.to_path_buf());

    let best_mmap = report
        .rows
        .iter()
        .filter(|r| r.mode == "mmap+fadvise")
        .max_by(|a, b| effective_score(a).total_cmp(&effective_score(b)))
        .map(|r| (r.chunk_size_bytes, effective_score(r)));

    let best_direct = report
        .rows
        .iter()
        .filter(|r| r.mode == "O_DIRECT" || r.mode == "Buffered")
        .max_by(|a, b| effective_score(a).total_cmp(&effective_score(b)))
        .map(|r| (r.chunk_size_bytes, effective_score(r)));

    let mut cache = ProfileCache::load_default();
    cache.upsert_mount(&mount_point, meta.file_system, best_mmap, best_direct);
    cache.save_default()
}

/// Kıyaslama raporunu terminalde hizalı bir tablo ve Optimal Chunk Size önerisiyle yazdırır.
pub fn print_bench_report(report: &BenchReport) {
    let lang = crate::i18n::current_lang();
    let pick = |en: &'static str, tr: &'static str| crate::i18n::pick(lang, en, tr);
    const W: usize = 92;
    let bar = "═".repeat(W);
    let sep = "─".repeat(W);

    println!("╔{bar}╗");
    println!(
        "║ {:^width$} ║",
        pick(
            "VeloceRS Variable Chunk-Size NVMe / mmap Physical I/O Benchmark",
            "VeloceRS Değişken Blok Boyutlu NVMe / mmap Fiziksel I/O Kıyaslaması"
        ),
        width = W - 2
    );
    println!("╠{bar}╣");

    let source_kind = if report.used_existing_file {
        pick("Existing Weight File", "Mevcut Ağırlık Dosyası")
    } else {
        pick("Temporary Benchmark File", "Geçici Benchmark Dosyası")
    };
    println!(
        "║ {:<16} : {:<71} ║",
        pick("Target", "Hedef"),
        truncate(&report.target_path.display().to_string(), 71)
    );
    println!(
        "║ {:<16} : {:<71} ║",
        pick("Test Scope", "Test Kapsamı"),
        format!(
            "{source_kind} | {:.1} MiB | /proc/self/io: {}",
            report.test_bytes as f64 / (1024.0 * 1024.0),
            if report.proc_io_available {
                pick("Active", "Aktif")
            } else {
                pick("N/A", "Yok")
            }
        )
    );

    println!("╟{sep}╢");
    println!(
        "║ {:<12} │ {:>8} │ {:>10} │ {:>12} │ {:>13} │ {:>12} │ {:>7} ║",
        pick("Mode", "Mod"),
        pick("Chunk", "Blok"),
        pick("Time (ms)", "Süre (ms)"),
        pick("Logical", "Mantıksal"),
        pick("Phys. Read", "Fiz. Okunan"),
        pick("Phys. Speed", "Fiz. Hız"),
        "Cache"
    );
    println!("╟{sep}╢");

    for row in &report.rows {
        let phys_bytes_str = match row.physical_read_bytes {
            Some(b) => format!("{:.1} MiB", b as f64 / (1024.0 * 1024.0)),
            None => "N/A".to_string(),
        };
        let phys_speed_str = match row.physical_mb_s {
            Some(s) => format!("{s:.1} MB/s"),
            None => "N/A".to_string(),
        };
        let cache_str = match row.page_cache_hit_ratio {
            Some(r) => format!("{:.0}%", r * 100.0),
            None => "N/A".to_string(),
        };

        println!(
            "║ {:<12} │ {:>8} │ {:>10.1} │ {:>9.1} MB │ {:>13} │ {:>12} │ {:>7} ║",
            truncate(&row.mode, 12),
            row.chunk_label,
            row.elapsed_ms,
            row.logical_mb_s,
            phys_bytes_str,
            phys_speed_str,
            cache_str
        );
    }

    println!("╟{sep}╢");
    println!(
        "║ {:<16} : {:<71} ║",
        "Optimal Chunk",
        format!(
            "{} ({}) — {:.1} MB/s",
            report.optimal_chunk_label, report.optimal_mode, report.optimal_throughput_mb_s
        )
    );

    for note in &report.notes {
        println!("║ {:<16} : {:<71} ║", "Not", truncate(note, 71));
    }

    println!("╚{bar}╝");
}

fn truncate(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else if max_chars > 1 {
        let mut out: String = s.chars().take(max_chars - 1).collect();
        out.push('…');
        out
    } else {
        s.chars().take(max_chars).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_variable_chunk_sizes() {
        let parsed = parse_chunk_sizes("4K,64K,256K,1M,4M,16M").unwrap();
        assert_eq!(
            parsed,
            vec![
                4 * 1024,
                64 * 1024,
                256 * 1024,
                1024 * 1024,
                4 * 1024 * 1024,
                16 * 1024 * 1024,
            ]
        );
        assert!(parse_chunk_size("2K").is_err());
        assert!(parse_chunk_size("5000").is_err());
        assert!(parse_chunk_sizes("").is_err());
    }

    #[test]
    #[ignore = "Donanım disk I/O (O_DIRECT/mmap) ölçümü gerektirir; yerel doğrulama için: cargo test -- --ignored"]
    fn runs_variable_chunk_benchmark_on_existing_file_both_modes() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "velocers_bench_existing_{}_{}.uqff",
            std::process::id(),
            nanos
        ));
        create_benchmark_file(&path, 1024 * 1024).unwrap();

        let cfg = BenchConfig {
            path: path.clone(),
            size_mb: 4,
            chunk_sizes: parse_chunk_sizes("4K,64K,256K").unwrap(),
            mode: BenchMode::Both,
        };

        let report = run_benchmark(&cfg).expect("Kıyaslama başarılı olmalı");
        assert!(report.used_existing_file);
        assert_eq!(report.test_bytes, 1024 * 1024);
        assert_eq!(report.rows.len(), 6);
        assert!(report.optimal_chunk_bytes >= 4096);
        assert!(report.optimal_throughput_mb_s > 0.0);
        // Mevcut ağırlık dosyası silinmemeli!
        assert!(path.exists());

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    #[ignore = "Donanım disk I/O (O_DIRECT/mmap) ölçümü gerektirir; yerel doğrulama için: cargo test -- --ignored"]
    fn runs_directory_benchmark_and_cleans_temp_file() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "velocers_bench_dir_{}_{}",
            std::process::id(),
            nanos
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let cfg = BenchConfig {
            path: dir.clone(),
            size_mb: 1,
            chunk_sizes: parse_chunk_sizes("64K,256K").unwrap(),
            mode: BenchMode::Mmap,
        };

        let report = run_benchmark(&cfg).expect("Dizin kıyaslaması başarılı olmalı");
        assert!(!report.used_existing_file);
        assert_eq!(report.rows.len(), 2);

        // Geçici test dosyası temizlenmiş olmalı.
        let leftover = std::fs::read_dir(&dir).unwrap().count();
        assert_eq!(leftover, 0);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
