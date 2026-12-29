use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};

use super::system::find_disk_metadata;
use super::{DiskBenchmark, DiskTier};

/// `O_DIRECT` için zorunlu hizalama boyutu (bayt). 4 KiB çoğu NVMe/Linux dosya sistemi için uyumludur.
pub const DIRECT_IO_ALIGNMENT: usize = 4096;

/// Ardışık okuma/yazma blok boyutu (4 MiB).
pub const SEQ_BLOCK_SIZE: usize = 4 * 1024 * 1024;

/// Rastgele okuma blok boyutu (1 MiB — MoE uzman katman yükleme desenini temsil eder).
pub const RAND_BLOCK_SIZE: usize = 1024 * 1024;

/// MB/s hesaplamasında NVMe üretici standartlarıyla (ör. 3500 MB/s Gen4, 600 MB/s SATA)
/// uyumlu olması için SI megabayt (1_000_000 bayt) kullanılır.
const BYTES_PER_MB: f64 = 1_000_000.0;

/// Hız testi öncesinde diskte bırakılması gereken minimum güvenlik payı (64 MiB).
const MIN_FREE_SPACE_MARGIN_BYTES: u64 = 64 * 1024 * 1024;

/// Geçici test dosyasını hata veya panik durumunda bile otomatik silen RAII koruyucu.
struct TempFileGuard {
    path: PathBuf,
}

impl TempFileGuard {
    fn new(target_dir: &Path) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let file_name = format!(".velocers_bench_{}_{}.tmp", std::process::id(), nanos);
        Self {
            path: target_dir.join(file_name),
        }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Deterministik PRNG (xorshift64) ile sıkıştırılamayan test verisi üretir.
/// Btrfs/ZFS gibi sıkıştırma veya zero-page optimizasyonu yapan dosya sistemlerinde
/// sahte yüksek hız ölçümünü önler.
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

    fn fill_bytes(&mut self, buf: &mut [u8]) {
        let (chunks, rem) = buf.as_chunks_mut::<8>();
        for chunk in chunks {
            *chunk = self.next_u64().to_le_bytes();
        }
        if !rem.is_empty() {
            let tail = self.next_u64().to_le_bytes();
            rem.copy_from_slice(&tail[..rem.len()]);
        }
    }
}

/// Hedef dizinde `bench_size_mb` MB'lık geçici dosya ile ardışık ve rastgele okuma
/// hızını ölçer. Linux üzerinde işletim sistemi önbelleğini atlamak için `O_DIRECT` kullanır.
pub fn benchmark_disk(target_dir: &Path, bench_size_mb: u64) -> Result<DiskBenchmark> {
    if !target_dir.exists() {
        bail!("Hedef dizin bulunamadı: {}", target_dir.display());
    }
    if !target_dir.is_dir() {
        bail!("Hedef yol bir dizin değil: {}", target_dir.display());
    }
    if bench_size_mb < 4 {
        bail!("Test dosyası boyutu en az 4 MB olmalıdır (verilen: {bench_size_mb} MB)");
    }

    let raw_size_bytes = bench_size_mb
        .checked_mul(1024 * 1024)
        .context("Test dosyası boyutu taşmaya yol açtı")?;

    // O_DIRECT uyumluluğu için dosya boyutunu ardışık blok boyutunun katına yuvarla.
    let seq_block = SEQ_BLOCK_SIZE as u64;
    let test_size_bytes = (raw_size_bytes / seq_block) * seq_block;
    let test_size_bytes = test_size_bytes.max(seq_block);

    let metadata = find_disk_metadata(target_dir);
    if let Some(avail) = metadata.available_space_bytes {
        let required = test_size_bytes.saturating_add(MIN_FREE_SPACE_MARGIN_BYTES);
        if avail < required {
            bail!(
                "Hedef diskte yeterli boş alan yok: gereken {:.2} GiB (güvenlik payı dahil), mevcut {:.2} GiB",
                required as f64 / (1024.0 * 1024.0 * 1024.0),
                avail as f64 / (1024.0 * 1024.0 * 1024.0)
            );
        }
    }

    let canonical_target = target_dir
        .canonicalize()
        .unwrap_or_else(|_| target_dir.to_path_buf());
    let temp_guard = TempFileGuard::new(&canonical_target);

    let raw = run_benchmark_impl(temp_guard.path(), test_size_bytes)?;
    let tier = DiskTier::from_bandwidth_mb_s(raw.sequential_read_mb_s);

    Ok(DiskBenchmark {
        target_path: canonical_target,
        mount_point: metadata.mount_point,
        file_system: metadata.file_system,
        disk_kind: metadata.disk_kind,
        total_space_bytes: metadata.total_space_bytes,
        available_space_bytes: metadata.available_space_bytes,
        test_file_size_bytes: test_size_bytes,
        sequential_block_size_bytes: SEQ_BLOCK_SIZE,
        random_block_size_bytes: RAND_BLOCK_SIZE,
        direct_io_used: raw.direct_io_used,
        fallback_note: raw.fallback_note,
        sequential_write_mb_s: raw.sequential_write_mb_s,
        sequential_read_mb_s: raw.sequential_read_mb_s,
        random_read_mb_s: raw.random_read_mb_s,
        tier,
    })
}

struct RawBenchResult {
    direct_io_used: bool,
    fallback_note: Option<String>,
    sequential_write_mb_s: Option<f64>,
    sequential_read_mb_s: f64,
    random_read_mb_s: f64,
}

fn mb_per_sec(bytes: u64, elapsed: std::time::Duration) -> f64 {
    let secs = elapsed.as_secs_f64();
    if secs <= 0.0 {
        0.0
    } else {
        (bytes as f64 / BYTES_PER_MB) / secs
    }
}

#[cfg(target_os = "linux")]
mod linux_io {
    use std::alloc::{Layout, alloc, dealloc};
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;
    use std::ptr::NonNull;
    use std::time::Instant;

    use anyhow::{Context, Result};

    use super::{
        DIRECT_IO_ALIGNMENT, RAND_BLOCK_SIZE, RawBenchResult, SEQ_BLOCK_SIZE, XorShift64,
        mb_per_sec,
    };

    /// `O_DIRECT` gereksinimlerini karşılayan 4 KiB hizalı bellek tamponu.
    struct AlignedBuffer {
        ptr: NonNull<u8>,
        layout: Layout,
    }

    impl AlignedBuffer {
        fn new(size: usize, align: usize) -> Result<Self> {
            let layout = Layout::from_size_align(size, align)
                .context("Hizalı bellek düzeni oluşturulamadı")?;
            // SAFETY: layout.size() > 0 (çağıran tarafından garanti edilir).
            let raw = unsafe { alloc(layout) };
            let ptr = NonNull::new(raw).context("Hizalı bellek ayrılamadı")?;
            Ok(Self { ptr, layout })
        }

        fn as_slice(&self) -> &[u8] {
            // SAFETY: ptr geçerli, başlatılmış ve layout.size() uzunluğundadır.
            unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.layout.size()) }
        }

        fn as_mut_slice(&mut self) -> &mut [u8] {
            // SAFETY: ptr geçerli, benzersiz erişimli ve layout.size() uzunluğundadır.
            unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.layout.size()) }
        }
    }

    impl Drop for AlignedBuffer {
        fn drop(&mut self) {
            // SAFETY: ptr aynı layout ile `alloc` üzerinden ayrılmıştır.
            unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
        }
    }

    /// Ham POSIX dosya tanımlayıcısını güvenli kapatan RAII sarmalayıcı.
    struct FdGuard(libc::c_int);

    impl FdGuard {
        fn raw(&self) -> libc::c_int {
            self.0
        }
    }

    impl Drop for FdGuard {
        fn drop(&mut self) {
            if self.0 >= 0 {
                // SAFETY: geçerli açık fd yalnızca bir kez kapatılır.
                unsafe {
                    libc::close(self.0);
                }
            }
        }
    }

    fn open_file(
        path: &CString,
        flags: libc::c_int,
        mode: libc::mode_t,
    ) -> std::io::Result<FdGuard> {
        // SAFETY: path geçerli NUL sonlandırılmış C string'dir.
        let fd = unsafe { libc::open(path.as_ptr(), flags, mode) };
        if fd < 0 {
            Err(std::io::Error::last_os_error())
        } else {
            Ok(FdGuard(fd))
        }
    }

    fn advise_dontneed(fd: libc::c_int, len: u64) {
        // SAFETY: fd geçerli açık dosya tanımlayıcısıdır; bu çağrı yalnızca çekirdek ipucudur.
        unsafe {
            libc::posix_fadvise(fd, 0, len as libc::off_t, libc::POSIX_FADV_DONTNEED);
        }
    }

    fn write_all_fd(fd: libc::c_int, mut buf: &[u8]) -> std::io::Result<()> {
        while !buf.is_empty() {
            // SAFETY: fd geçerli, buf geçerli dilimdir.
            let n = unsafe { libc::write(fd, buf.as_ptr().cast::<libc::c_void>(), buf.len()) };
            if n < 0 {
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::EINTR) {
                    continue;
                }
                return Err(err);
            }
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::WriteZero,
                    "write() 0 bayt döndürdü",
                ));
            }
            buf = &buf[n as usize..];
        }
        Ok(())
    }

    fn read_exact_fd(fd: libc::c_int, mut buf: &mut [u8]) -> std::io::Result<()> {
        while !buf.is_empty() {
            // SAFETY: fd geçerli, buf yazılabilir geçerli dilimdir.
            let n = unsafe { libc::read(fd, buf.as_mut_ptr().cast::<libc::c_void>(), buf.len()) };
            if n < 0 {
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::EINTR) {
                    continue;
                }
                return Err(err);
            }
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "Beklenmeyen dosya sonu (EOF)",
                ));
            }
            buf = &mut buf[n as usize..];
        }
        Ok(())
    }

    fn pread_exact_fd(fd: libc::c_int, mut buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
        while !buf.is_empty() {
            // SAFETY: fd geçerli, buf yazılabilir geçerli dilimdir.
            let n = unsafe {
                libc::pread(
                    fd,
                    buf.as_mut_ptr().cast::<libc::c_void>(),
                    buf.len(),
                    offset as libc::off_t,
                )
            };
            if n < 0 {
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::EINTR) {
                    continue;
                }
                return Err(err);
            }
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "pread() sırasında beklenmeyen dosya sonu (EOF)",
                ));
            }
            let read_n = n as usize;
            offset += read_n as u64;
            buf = &mut buf[read_n..];
        }
        Ok(())
    }

    fn run_read_phases(
        c_path: &CString,
        test_size_bytes: u64,
        buffer: &mut [u8],
        direct_io: bool,
    ) -> std::io::Result<(f64, f64)> {
        let flags = if direct_io {
            libc::O_RDONLY | libc::O_DIRECT
        } else {
            libc::O_RDONLY
        };
        let read_fd = open_file(c_path, flags, 0)?;
        advise_dontneed(read_fd.raw(), test_size_bytes);

        let seq_start = Instant::now();
        let mut seq_remaining = test_size_bytes;
        while seq_remaining > 0 {
            let to_read = (seq_remaining as usize).min(buffer.len());
            read_exact_fd(read_fd.raw(), &mut buffer[..to_read])?;
            seq_remaining -= to_read as u64;
        }
        let seq_read_mb_s = mb_per_sec(test_size_bytes, seq_start.elapsed());

        advise_dontneed(read_fd.raw(), test_size_bytes);

        let rand_block = RAND_BLOCK_SIZE as u64;
        let total_blocks = test_size_bytes / rand_block;
        let mut rand_prng = XorShift64::new(0xA5A5_5A5A_1234_5678);
        let rand_buf = &mut buffer[..RAND_BLOCK_SIZE];

        let rand_start = Instant::now();
        for _ in 0..total_blocks {
            let offset = (rand_prng.next_u64() % total_blocks) * rand_block;
            pread_exact_fd(read_fd.raw(), rand_buf, offset)?;
        }
        let rand_read_mb_s = mb_per_sec(total_blocks * rand_block, rand_start.elapsed());

        Ok((seq_read_mb_s, rand_read_mb_s))
    }

    fn write_test_file(
        c_path: &CString,
        test_size_bytes: u64,
        data: &[u8],
        direct_io: bool,
    ) -> std::io::Result<f64> {
        let flags = if direct_io {
            libc::O_CREAT | libc::O_WRONLY | libc::O_TRUNC | libc::O_DIRECT
        } else {
            libc::O_CREAT | libc::O_WRONLY | libc::O_TRUNC
        };
        let write_fd = open_file(c_path, flags, 0o600)?;

        let write_start = Instant::now();
        let mut remaining = test_size_bytes;
        while remaining > 0 {
            let to_write = (remaining as usize).min(data.len());
            write_all_fd(write_fd.raw(), &data[..to_write])?;
            remaining -= to_write as u64;
        }
        // Verinin fiziksel depolamaya ulaştığından emin ol.
        // SAFETY: write_fd geçerli açık dosya tanımlayıcısıdır.
        unsafe {
            libc::fsync(write_fd.raw());
        }
        advise_dontneed(write_fd.raw(), test_size_bytes);
        Ok(mb_per_sec(test_size_bytes, write_start.elapsed()))
    }

    pub fn run(file_path: &Path, test_size_bytes: u64) -> Result<RawBenchResult> {
        let c_path = CString::new(file_path.as_os_str().as_bytes())
            .context("Geçici dosya yolu NUL bayt içeriyor")?;

        let mut buffer = AlignedBuffer::new(SEQ_BLOCK_SIZE, DIRECT_IO_ALIGNMENT)?;
        let mut prng = XorShift64::new(0x517C_C1B7_2722_0A95);
        prng.fill_bytes(buffer.as_mut_slice());

        // 1. Önce O_DIRECT ile yazma ve okuma dene; dosya sistemi desteklemiyorsa (ör. tmpfs/overlayfs)
        //    POSIX_FADV_DONTNEED ile standart I/O moduna sorunsuzca düş.
        let mut direct_io_used = true;
        let mut fallback_note: Option<String> = None;

        let seq_write_mb_s = match write_test_file(
            &c_path,
            test_size_bytes,
            buffer.as_slice(),
            true,
        ) {
            Ok(mb_s) => mb_s,
            Err(err) => {
                direct_io_used = false;
                fallback_note = Some(format!(
                    "O_DIRECT kullanılamadı ({err}); POSIX_FADV_DONTNEED ile standart I/O moduna düşüldü."
                ));
                write_test_file(&c_path, test_size_bytes, buffer.as_slice(), false)
                    .with_context(|| format!("Test dosyası yazılamadı: {}", file_path.display()))?
            }
        };

        let (seq_read_mb_s, rand_read_mb_s) = match run_read_phases(
            &c_path,
            test_size_bytes,
            buffer.as_mut_slice(),
            direct_io_used,
        ) {
            Ok(res) => res,
            Err(err) if direct_io_used => {
                direct_io_used = false;
                fallback_note = Some(format!(
                    "O_DIRECT okuma başarısız ({err}); POSIX_FADV_DONTNEED ile standart I/O moduna düşüldü."
                ));
                run_read_phases(&c_path, test_size_bytes, buffer.as_mut_slice(), false)
                    .context("Standart I/O okuma testi başarısız")?
            }
            Err(err) => return Err(err).context("Disk okuma testi başarısız"),
        };

        Ok(RawBenchResult {
            direct_io_used,
            fallback_note,
            sequential_write_mb_s: Some(seq_write_mb_s),
            sequential_read_mb_s: seq_read_mb_s,
            random_read_mb_s: rand_read_mb_s,
        })
    }
}

#[cfg(target_os = "linux")]
fn run_benchmark_impl(file_path: &Path, test_size_bytes: u64) -> Result<RawBenchResult> {
    linux_io::run(file_path, test_size_bytes)
}

#[cfg(not(target_os = "linux"))]
fn run_benchmark_impl(file_path: &Path, test_size_bytes: u64) -> Result<RawBenchResult> {
    use std::fs::{File, OpenOptions};
    use std::io::{Read, Seek, SeekFrom, Write};
    use std::time::Instant;

    let mut buffer = vec![0u8; SEQ_BLOCK_SIZE];
    let mut prng = XorShift64::new(0x517C_C1B7_2722_0A95);
    prng.fill_bytes(&mut buffer);

    let mut writer = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(file_path)
        .context("Test dosyası oluşturulamadı")?;

    let write_start = Instant::now();
    let mut remaining = test_size_bytes;
    while remaining > 0 {
        let chunk = (remaining as usize).min(buffer.len());
        writer.write_all(&buffer[..chunk])?;
        remaining -= chunk as u64;
    }
    writer.sync_all()?;
    let seq_write_mb_s = mb_per_sec(test_size_bytes, write_start.elapsed());
    drop(writer);

    let mut reader = File::open(file_path).context("Test dosyası açılamadı")?;
    let seq_start = Instant::now();
    let mut seq_rem = test_size_bytes;
    while seq_rem > 0 {
        let chunk = (seq_rem as usize).min(buffer.len());
        reader.read_exact(&mut buffer[..chunk])?;
        seq_rem -= chunk as u64;
    }
    let seq_read_mb_s = mb_per_sec(test_size_bytes, seq_start.elapsed());

    let rand_block = RAND_BLOCK_SIZE as u64;
    let total_blocks = test_size_bytes / rand_block;
    let mut rand_prng = XorShift64::new(0xA5A5_5A5A_1234_5678);
    let rand_start = Instant::now();
    for _ in 0..total_blocks {
        let offset = (rand_prng.next_u64() % total_blocks) * rand_block;
        reader.seek(SeekFrom::Start(offset))?;
        reader.read_exact(&mut buffer[..RAND_BLOCK_SIZE])?;
    }
    let rand_read_mb_s = mb_per_sec(total_blocks * rand_block, rand_start.elapsed());

    Ok(RawBenchResult {
        direct_io_used: false,
        fallback_note: Some(
            "Bu işletim sisteminde O_DIRECT desteklenmiyor; standart I/O kullanıldı.".to_string(),
        ),
        sequential_write_mb_s: Some(seq_write_mb_s),
        sequential_read_mb_s: seq_read_mb_s,
        random_read_mb_s: rand_read_mb_s,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disk_tier_classification() {
        assert_eq!(
            DiskTier::from_bandwidth_mb_s(5200.0),
            DiskTier::Gen4PlusNvme
        );
        assert_eq!(
            DiskTier::from_bandwidth_mb_s(3500.1),
            DiskTier::Gen4PlusNvme
        );
        assert_eq!(DiskTier::from_bandwidth_mb_s(3500.0), DiskTier::Gen3Nvme);
        assert_eq!(DiskTier::from_bandwidth_mb_s(1500.0), DiskTier::Gen3Nvme);
        assert_eq!(DiskTier::from_bandwidth_mb_s(1200.0), DiskTier::EntryNvme);
        assert_eq!(DiskTier::from_bandwidth_mb_s(600.0), DiskTier::EntryNvme);
        assert_eq!(DiskTier::from_bandwidth_mb_s(599.9), DiskTier::SataOrHdd);
        assert_eq!(DiskTier::from_bandwidth_mb_s(120.0), DiskTier::SataOrHdd);
    }

    #[test]
    fn benchmark_rejects_too_small_size() {
        let dir = std::env::temp_dir();
        let err = benchmark_disk(&dir, 1).unwrap_err();
        assert!(err.to_string().contains("en az 4 MB"));
    }
}
