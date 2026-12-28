pub mod cache;
pub mod disk_bench;
pub mod proc_io;
pub mod system;

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::Result;
use serde::{Deserialize, Serialize};

/// Sistem taraması ve disk hızı ölçümü sonucunda üretilen tam donanım profili.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub timestamp_unix_secs: u64,
    pub cpu: CpuInfo,
    pub memory: MemoryInfo,
    pub gpus: Vec<GpuInfo>,
    pub gpu_fallback_reason: Option<String>,
    pub disk: DiskBenchmark,
}

/// CPU çekirdek, frekans ve vektör komut seti bilgileri.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CpuInfo {
    pub brand: String,
    pub arch: String,
    pub physical_cores: usize,
    pub logical_cores: usize,
    pub base_frequency_mhz: u64,
    pub has_avx2: bool,
    pub has_avx512f: bool,
    pub has_neon: bool,
}

impl CpuInfo {
    /// Desteklenen SIMD vektör komut setlerini okunabilir liste olarak döndürür.
    pub fn vector_features_label(&self) -> String {
        let mut features = Vec::new();
        if self.has_avx512f {
            features.push("AVX-512");
        }
        if self.has_avx2 {
            features.push("AVX2");
        }
        if self.has_neon {
            features.push("NEON");
        }
        if features.is_empty() {
            "Yok / Standart".to_string()
        } else {
            features.join(", ")
        }
    }
}

/// Sistem RAM ve takas (swap) bellek kapasitesi bilgileri (bayt cinsinden).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryInfo {
    pub total_bytes: u64,
    pub available_bytes: u64,
    pub used_bytes: u64,
    pub total_swap_bytes: u64,
    pub free_swap_bytes: u64,
}

/// Tespit edilen NVIDIA GPU bilgileri.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuInfo {
    pub index: u32,
    pub name: String,
    pub total_vram_bytes: u64,
    pub free_vram_bytes: u64,
    pub used_vram_bytes: u64,
    pub cuda_driver_version: Option<String>,
}

/// Disk okuma bant genişliğine göre NVMe Sanal RAM uygunluk sınıfı.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DiskTier {
    /// > 3500 MB/s (Gen4/Gen5 NVMe)
    Gen4PlusNvme,
    /// 1500 - 3500 MB/s (Gen3 NVMe)
    Gen3Nvme,
    /// 600 - 1500 MB/s (Giriş seviyesi NVMe / hızlı arayüz)
    EntryNvme,
    /// < 600 MB/s (SATA SSD / HDD)
    SataOrHdd,
}

impl DiskTier {
    pub fn from_bandwidth_mb_s(seq_read_mb_s: f64) -> Self {
        if seq_read_mb_s > 3500.0 {
            Self::Gen4PlusNvme
        } else if seq_read_mb_s >= 1500.0 {
            Self::Gen3Nvme
        } else if seq_read_mb_s >= 600.0 {
            Self::EntryNvme
        } else {
            Self::SataOrHdd
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Gen4PlusNvme => "Gen4/Gen5 NVMe (> 3500 MB/s)",
            Self::Gen3Nvme => "Gen3 NVMe (1500 - 3500 MB/s)",
            Self::EntryNvme => "Giriş NVMe (600 - 1500 MB/s)",
            Self::SataOrHdd => "SATA / HDD (< 600 MB/s)",
        }
    }

    pub fn recommendation(self) -> &'static str {
        match self {
            Self::Gen4PlusNvme => "Sanal RAM (Katman Akışı) İçin Uygun",
            Self::Gen3Nvme => "Orta Düzey MoE Akışı İçin Uygun",
            Self::EntryNvme => "Sınırlı MoE Akışı (Küçük Soğuk Uzmanlar İçin Uygun)",
            Self::SataOrHdd => "Sadece RAM + VRAM Sınırında Model Öner",
        }
    }
}

/// Hedef dizin üzerinde gerçekleştirilen gerçek okuma testi ve disk üst verileri.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiskBenchmark {
    pub target_path: PathBuf,
    pub mount_point: Option<PathBuf>,
    pub file_system: Option<String>,
    pub disk_kind: Option<String>,
    pub total_space_bytes: Option<u64>,
    pub available_space_bytes: Option<u64>,
    pub test_file_size_bytes: u64,
    pub sequential_block_size_bytes: usize,
    pub random_block_size_bytes: usize,
    pub direct_io_used: bool,
    pub fallback_note: Option<String>,
    pub sequential_write_mb_s: Option<f64>,
    pub sequential_read_mb_s: f64,
    pub random_read_mb_s: f64,
    pub tier: DiskTier,
}

/// Donanım (CPU, RAM, GPU) taraması ve hedef disk üzerinde `O_DIRECT` hız testi çalıştırır.
pub fn scan_hardware(target_dir: &Path, bench_size_mb: u64) -> Result<HardwareProfile> {
    let (cpu, memory) = system::detect_cpu_and_memory()?;
    let (gpus, gpu_fallback_reason) = system::detect_gpus();
    let disk = disk_bench::benchmark_disk(target_dir, bench_size_mb)?;

    let timestamp_unix_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    Ok(HardwareProfile {
        timestamp_unix_secs,
        cpu,
        memory,
        gpus,
        gpu_fallback_reason,
        disk,
    })
}

/// Bayt değerini GiB cinsinden okunabilir metne çevirir.
pub fn format_gib(bytes: u64) -> String {
    format!("{:.2} GiB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
}

/// Bayt değerini MiB cinsinden okunabilir metne çevirir.
pub fn format_mib(bytes: u64) -> String {
    format!("{:.0} MiB", bytes as f64 / (1024.0 * 1024.0))
}

/// Donanım profilini terminalde okunabilir özet tablo halinde yazdırır.
pub fn print_summary(profile: &HardwareProfile) {
    const W: usize = 78;
    let bar = "═".repeat(W);
    let sep = "─".repeat(W);

    println!("╔{bar}╗");
    println!(
        "║ {:^width$} ║",
        "VeloceRS Donanım ve NVMe Disk Röntgeni",
        width = W - 2
    );
    println!("╠{bar}╣");

    // CPU
    print_row(W, "CPU Modeli", &profile.cpu.brand);
    print_row(
        W,
        "Mimari / Çekirdek",
        &format!(
            "{} | {} fiziksel / {} mantıksal",
            profile.cpu.arch, profile.cpu.physical_cores, profile.cpu.logical_cores
        ),
    );
    if profile.cpu.base_frequency_mhz > 0 {
        print_row(
            W,
            "CPU Frekansı",
            &format!("{} MHz", profile.cpu.base_frequency_mhz),
        );
    }
    print_row(W, "Vektör Desteği", &profile.cpu.vector_features_label());

    println!("╟{sep}╢");

    // RAM
    print_row(
        W,
        "Sistem RAM",
        &format!(
            "{} toplam | {} boş | {} kullanımda",
            format_gib(profile.memory.total_bytes),
            format_gib(profile.memory.available_bytes),
            format_gib(profile.memory.used_bytes)
        ),
    );
    if profile.memory.total_swap_bytes > 0 {
        print_row(
            W,
            "Swap Alanı",
            &format!(
                "{} toplam | {} boş",
                format_gib(profile.memory.total_swap_bytes),
                format_gib(profile.memory.free_swap_bytes)
            ),
        );
    }

    println!("╟{sep}╢");

    // GPU
    if profile.gpus.is_empty() {
        let note = profile
            .gpu_fallback_reason
            .as_deref()
            .unwrap_or("NVIDIA GPU bulunamadı (CPU + RAM modu)");
        print_row(W, "GPU / CUDA", note);
    } else {
        for gpu in &profile.gpus {
            print_row(W, &format!("GPU [{}]", gpu.index), &gpu.name);
            let driver = gpu
                .cuda_driver_version
                .as_deref()
                .map(|v| format!(" | CUDA {v}"))
                .unwrap_or_default();
            print_row(
                W,
                "GPU VRAM",
                &format!(
                    "{} toplam | {} boş | {} kullanımda{}",
                    format_gib(gpu.total_vram_bytes),
                    format_gib(gpu.free_vram_bytes),
                    format_gib(gpu.used_vram_bytes),
                    driver
                ),
            );
        }
    }

    println!("╟{sep}╢");

    // Disk
    print_row(
        W,
        "Hedef Dizin",
        &profile.disk.target_path.display().to_string(),
    );
    if let Some(mount) = &profile.disk.mount_point {
        let fs = profile.disk.file_system.as_deref().unwrap_or("bilinmiyor");
        let kind = profile.disk.disk_kind.as_deref().unwrap_or("bilinmiyor");
        print_row(
            W,
            "Disk / Dosya Sist.",
            &format!("{} ({kind}, {fs})", mount.display()),
        );
    }
    if let (Some(total), Some(avail)) = (
        profile.disk.total_space_bytes,
        profile.disk.available_space_bytes,
    ) {
        print_row(
            W,
            "Disk Kapasitesi",
            &format!("{} toplam | {} boş", format_gib(total), format_gib(avail)),
        );
    }
    let io_mode = if profile.disk.direct_io_used {
        "O_DIRECT (Önbelleksiz / Gerçek Disk)"
    } else {
        "Standart I/O (POSIX_FADV_DONTNEED)"
    };
    print_row(
        W,
        "Test Yöntemi",
        &format!(
            "{} | {}",
            format_mib(profile.disk.test_file_size_bytes),
            io_mode
        ),
    );
    if let Some(write_mb_s) = profile.disk.sequential_write_mb_s {
        print_row(W, "Ardışık Yazma", &format!("{write_mb_s:.1} MB/s"));
    }
    print_row(
        W,
        "Ardışık Okuma",
        &format!(
            "{:.1} MB/s (blok: {} MiB)",
            profile.disk.sequential_read_mb_s,
            profile.disk.sequential_block_size_bytes / (1024 * 1024)
        ),
    );
    print_row(
        W,
        "Rastgele Okuma",
        &format!(
            "{:.1} MB/s (blok: {} KiB)",
            profile.disk.random_read_mb_s,
            profile.disk.random_block_size_bytes / 1024
        ),
    );
    print_row(W, "Disk Sınıfı", profile.disk.tier.label());
    print_row(W, "VeloceRS Önerisi", profile.disk.tier.recommendation());

    if let Some(note) = &profile.disk.fallback_note {
        println!("╟{sep}╢");
        print_row(W, "Not", note);
    }

    println!("╚{bar}╝");
}

fn print_row(width: usize, key: &str, value: &str) {
    let key_width = 18;
    // İçerik genişliği: "║ " + key(18) + " : " + value + " ║" => width - 2 - 18 - 3 = width - 23
    let val_width = width.saturating_sub(key_width + 5);
    let mut lines = Vec::new();
    let mut current = String::new();

    for word in value.split_whitespace() {
        let word_len = word.chars().count();
        if current.is_empty() {
            if word_len <= val_width {
                current.push_str(word);
            } else {
                let mut chars = word.chars().peekable();
                while chars.peek().is_some() {
                    let part: String = chars.by_ref().take(val_width).collect();
                    lines.push(part);
                }
            }
        } else if current.chars().count() + 1 + word_len <= val_width {
            current.push(' ');
            current.push_str(word);
        } else {
            lines.push(std::mem::take(&mut current));
            if word_len <= val_width {
                current.push_str(word);
            } else {
                let mut chars = word.chars().peekable();
                while chars.peek().is_some() {
                    let part: String = chars.by_ref().take(val_width).collect();
                    lines.push(part);
                }
            }
        }
    }

    if !current.is_empty() || lines.is_empty() {
        lines.push(current);
    }

    for (idx, chunk) in lines.iter().enumerate() {
        let label = if idx == 0 { key } else { "" };
        println!("║ {label:<key_width$} : {chunk:<val_width$} ║");
    }
}
