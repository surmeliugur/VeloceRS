pub mod cache;
pub mod disk_bench;
pub mod proc_io;
pub mod system;

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::i18n::{self, CliLang, pick};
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
    /// `Some(true)`: boş VRAM doğrudan ölçüldü (`0` gerçekten dolu anlamına gelir).
    /// `Some(false)`: boş VRAM ölçülemedi. `None`: eski önbellek/JSON kaydı.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub free_vram_measured: Option<bool>,
}

impl GpuInfo {
    /// Boş VRAM değerinin güvenilir bir ölçüme dayanıp dayanmadığını döndürür.
    /// `free_vram_bytes == 0` tek başına "tamamı boş" veya "ölçülmedi" diye varsayılmaz.
    pub fn measured_free_vram(&self) -> Option<u64> {
        match self.free_vram_measured {
            Some(true) => Some(self.free_vram_bytes),
            Some(false) => None,
            None => {
                if self.free_vram_bytes > 0 || self.used_vram_bytes > 0 {
                    Some(self.free_vram_bytes)
                } else {
                    None
                }
            }
        }
    }

    /// Mevcut VeloceRS CUDA/llama.cpp arka uçlarının kullanabildiği geçerli bir GPU mu?
    pub fn is_cuda_capable(&self) -> bool {
        self.total_vram_bytes > 0 && self.cuda_driver_version.is_some()
    }
}

/// Statik planlayıcı ve uzak GGUF analizörünün ortak kullandığı tek-GPU seçim sonucu.
/// Desteklenmeyen GPU'lar hariç tutulur ve birden fazla GPU belleği toplanmaz.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UsableGpuSelection {
    pub eligible_gpu_count: usize,
    pub ignored_gpu_count: usize,
    pub selected_gpu_index: Option<u32>,
    pub total_vram_bytes: u64,
    pub free_vram_bytes: Option<u64>,
    pub multi_gpu_note: Option<String>,
}

/// Mevcut arka uçların (`llamacpp` / `candle` tek GPU) gerçekten kullanabildiği
/// birincil CUDA GPU'yu seçer; desteklenmeyen GPU'ların belleğini birleştirmez.
pub fn select_usable_gpu_from_slice(gpus: &[GpuInfo]) -> UsableGpuSelection {
    let mut eligible = Vec::new();
    let mut ignored = 0usize;
    for gpu in gpus {
        if gpu.is_cuda_capable() {
            eligible.push(gpu);
        } else {
            ignored += 1;
        }
    }

    if eligible.is_empty() {
        return UsableGpuSelection {
            eligible_gpu_count: 0,
            ignored_gpu_count: ignored,
            selected_gpu_index: None,
            total_vram_bytes: 0,
            free_vram_bytes: None,
            multi_gpu_note: None,
        };
    }

    let best = eligible
        .iter()
        .copied()
        .max_by_key(|g| (g.measured_free_vram().unwrap_or(0), g.total_vram_bytes))
        .expect("eligible non-empty");

    let multi_gpu_note = if eligible.len() > 1 {
        Some(format!(
            "{} CUDA GPU tespit edildi; tek-GPU yerleştirme kuralı gereği yalnızca GPU #{} ({:.2} GiB toplam) hesaba katıldı (VRAM birleştirilmedi).",
            eligible.len(),
            best.index,
            best.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        ))
    } else {
        None
    };

    UsableGpuSelection {
        eligible_gpu_count: eligible.len(),
        ignored_gpu_count: ignored,
        selected_gpu_index: Some(best.index),
        total_vram_bytes: best.total_vram_bytes,
        free_vram_bytes: best.measured_free_vram(),
        multi_gpu_note,
    }
}

impl HardwareProfile {
    /// Mevcut arka uçların (`llamacpp` / `candle` tek GPU) gerçekten kullanabildiği
    /// birincil CUDA GPU'yu seçer; desteklenmeyen GPU'ların belleğini birleştirmez.
    pub fn select_usable_gpu(&self) -> UsableGpuSelection {
        select_usable_gpu_from_slice(&self.gpus)
    }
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
        self.label_for(CliLang::Tr)
    }

    pub fn label_for(self, lang: CliLang) -> &'static str {
        match self {
            Self::Gen4PlusNvme => "Gen4/Gen5 NVMe (> 3500 MB/s)",
            Self::Gen3Nvme => "Gen3 NVMe (1500 - 3500 MB/s)",
            Self::EntryNvme => pick(
                lang,
                "Entry NVMe (600 - 1500 MB/s)",
                "Giriş NVMe (600 - 1500 MB/s)",
            ),
            Self::SataOrHdd => "SATA / HDD (< 600 MB/s)",
        }
    }

    pub fn recommendation(self) -> &'static str {
        self.recommendation_for(CliLang::Tr)
    }

    pub fn recommendation_for(self, lang: CliLang) -> &'static str {
        match self {
            Self::Gen4PlusNvme => pick(
                lang,
                "Suitable for Virtual RAM (Layer Streaming)",
                "Sanal RAM (Katman Akışı) İçin Uygun",
            ),
            Self::Gen3Nvme => pick(
                lang,
                "Suitable for Moderate MoE Streaming",
                "Orta Düzey MoE Akışı İçin Uygun",
            ),
            Self::EntryNvme => pick(
                lang,
                "Limited MoE Streaming (Small Cold Experts)",
                "Sınırlı MoE Akışı (Küçük Soğuk Uzmanlar İçin Uygun)",
            ),
            Self::SataOrHdd => pick(
                lang,
                "Keep Model Within RAM + VRAM Only",
                "Sadece RAM + VRAM Sınırında Model Öner",
            ),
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
    let lang = i18n::current_lang();
    const W: usize = 78;
    let bar = "═".repeat(W);
    let sep = "─".repeat(W);

    println!("╔{bar}╗");
    println!(
        "║ {:^width$} ║",
        pick(
            lang,
            "VeloceRS Hardware & NVMe Disk X-Ray",
            "VeloceRS Donanım ve NVMe Disk Röntgeni"
        ),
        width = W - 2
    );
    println!("╠{bar}╣");

    // CPU
    print_row(W, pick(lang, "CPU Model", "CPU Modeli"), &profile.cpu.brand);
    print_row(
        W,
        pick(lang, "Arch / Cores", "Mimari / Çekirdek"),
        &match lang {
            CliLang::En => format!(
                "{} | {} physical / {} logical",
                profile.cpu.arch, profile.cpu.physical_cores, profile.cpu.logical_cores
            ),
            CliLang::Tr => format!(
                "{} | {} fiziksel / {} mantıksal",
                profile.cpu.arch, profile.cpu.physical_cores, profile.cpu.logical_cores
            ),
        },
    );
    if profile.cpu.base_frequency_mhz > 0 {
        print_row(
            W,
            pick(lang, "CPU Frequency", "CPU Frekansı"),
            &format!("{} MHz", profile.cpu.base_frequency_mhz),
        );
    }
    print_row(
        W,
        pick(lang, "Vector SIMD", "Vektör Desteği"),
        &profile.cpu.vector_features_label(),
    );

    println!("╟{sep}╢");

    // RAM
    print_row(
        W,
        pick(lang, "System RAM", "Sistem RAM"),
        &match lang {
            CliLang::En => format!(
                "{} total | {} free | {} used",
                format_gib(profile.memory.total_bytes),
                format_gib(profile.memory.available_bytes),
                format_gib(profile.memory.used_bytes)
            ),
            CliLang::Tr => format!(
                "{} toplam | {} boş | {} kullanımda",
                format_gib(profile.memory.total_bytes),
                format_gib(profile.memory.available_bytes),
                format_gib(profile.memory.used_bytes)
            ),
        },
    );
    if profile.memory.total_swap_bytes > 0 {
        print_row(
            W,
            pick(lang, "Swap Space", "Swap Alanı"),
            &match lang {
                CliLang::En => format!(
                    "{} total | {} free",
                    format_gib(profile.memory.total_swap_bytes),
                    format_gib(profile.memory.free_swap_bytes)
                ),
                CliLang::Tr => format!(
                    "{} toplam | {} boş",
                    format_gib(profile.memory.total_swap_bytes),
                    format_gib(profile.memory.free_swap_bytes)
                ),
            },
        );
    }

    println!("╟{sep}╢");

    // GPU
    if profile.gpus.is_empty() {
        let note = profile.gpu_fallback_reason.as_deref().unwrap_or(pick(
            lang,
            "No NVIDIA GPU found (CPU + RAM mode)",
            "NVIDIA GPU bulunamadı (CPU + RAM modu)",
        ));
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
                &match lang {
                    CliLang::En => format!(
                        "{} total | {} free | {} used{}",
                        format_gib(gpu.total_vram_bytes),
                        format_gib(gpu.free_vram_bytes),
                        format_gib(gpu.used_vram_bytes),
                        driver
                    ),
                    CliLang::Tr => format!(
                        "{} toplam | {} boş | {} kullanımda{}",
                        format_gib(gpu.total_vram_bytes),
                        format_gib(gpu.free_vram_bytes),
                        format_gib(gpu.used_vram_bytes),
                        driver
                    ),
                },
            );
        }
    }

    println!("╟{sep}╢");

    // Disk
    print_row(
        W,
        pick(lang, "Target Path", "Hedef Dizin"),
        &profile.disk.target_path.display().to_string(),
    );
    if let Some(mount) = &profile.disk.mount_point {
        let unknown = pick(lang, "unknown", "bilinmiyor");
        let fs = profile.disk.file_system.as_deref().unwrap_or(unknown);
        let kind = profile.disk.disk_kind.as_deref().unwrap_or(unknown);
        print_row(
            W,
            pick(lang, "Disk / Filesystem", "Disk / Dosya Sist."),
            &format!("{} ({kind}, {fs})", mount.display()),
        );
    }
    if let (Some(total), Some(avail)) = (
        profile.disk.total_space_bytes,
        profile.disk.available_space_bytes,
    ) {
        print_row(
            W,
            pick(lang, "Disk Capacity", "Disk Kapasitesi"),
            &match lang {
                CliLang::En => format!("{} total | {} free", format_gib(total), format_gib(avail)),
                CliLang::Tr => format!("{} toplam | {} boş", format_gib(total), format_gib(avail)),
            },
        );
    }
    let io_mode = if profile.disk.direct_io_used {
        pick(
            lang,
            "O_DIRECT (Uncached / Real Disk)",
            "O_DIRECT (Önbelleksiz / Gerçek Disk)",
        )
    } else {
        pick(
            lang,
            "Standard I/O (POSIX_FADV_DONTNEED)",
            "Standart I/O (POSIX_FADV_DONTNEED)",
        )
    };
    print_row(
        W,
        pick(lang, "Test Method", "Test Yöntemi"),
        &format!(
            "{} | {}",
            format_mib(profile.disk.test_file_size_bytes),
            io_mode
        ),
    );
    if let Some(write_mb_s) = profile.disk.sequential_write_mb_s {
        print_row(
            W,
            pick(lang, "Sequential Write", "Ardışık Yazma"),
            &format!("{write_mb_s:.1} MB/s"),
        );
    }
    print_row(
        W,
        pick(lang, "Sequential Read", "Ardışık Okuma"),
        &match lang {
            CliLang::En => format!(
                "{:.1} MB/s (block: {} MiB)",
                profile.disk.sequential_read_mb_s,
                profile.disk.sequential_block_size_bytes / (1024 * 1024)
            ),
            CliLang::Tr => format!(
                "{:.1} MB/s (blok: {} MiB)",
                profile.disk.sequential_read_mb_s,
                profile.disk.sequential_block_size_bytes / (1024 * 1024)
            ),
        },
    );
    print_row(
        W,
        pick(lang, "Random Read", "Rastgele Okuma"),
        &match lang {
            CliLang::En => format!(
                "{:.1} MB/s (block: {} KiB)",
                profile.disk.random_read_mb_s,
                profile.disk.random_block_size_bytes / 1024
            ),
            CliLang::Tr => format!(
                "{:.1} MB/s (blok: {} KiB)",
                profile.disk.random_read_mb_s,
                profile.disk.random_block_size_bytes / 1024
            ),
        },
    );
    print_row(
        W,
        pick(lang, "Disk Tier", "Disk Sınıfı"),
        profile.disk.tier.label_for(lang),
    );
    print_row(
        W,
        pick(lang, "Recommendation", "VeloceRS Önerisi"),
        profile.disk.tier.recommendation_for(lang),
    );

    if let Some(note) = &profile.disk.fallback_note {
        println!("╟{sep}╢");
        print_row(W, pick(lang, "Note", "Not"), note);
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
