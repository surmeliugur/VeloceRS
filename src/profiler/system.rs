use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use nvml_wrapper::{Nvml, cuda_driver_version_major, cuda_driver_version_minor};
use sysinfo::{CpuRefreshKind, Disks, MemoryRefreshKind, RefreshKind, System};

use super::{CpuInfo, GpuInfo, MemoryInfo};

/// Hedef dizine karşılık gelen disk üst verileri.
#[derive(Debug, Default, Clone)]
pub struct DiskMetadata {
    pub mount_point: Option<PathBuf>,
    pub file_system: Option<String>,
    pub disk_kind: Option<String>,
    pub total_space_bytes: Option<u64>,
    pub available_space_bytes: Option<u64>,
}

/// CPU (çekirdek, frekans, AVX2/AVX-512/NEON) ve sistem belleği bilgilerini toplar.
pub fn detect_cpu_and_memory() -> Result<(CpuInfo, MemoryInfo)> {
    let refresh = RefreshKind::nothing()
        .with_cpu(CpuRefreshKind::everything())
        .with_memory(MemoryRefreshKind::everything());

    let system =
        System::new_with_specifics(refresh).context("Sistem bilgileri başlatılamadı (sysinfo)")?;

    let cpus = system.cpus();
    let logical_cores = cpus.len();
    let physical_cores = System::physical_core_count().unwrap_or(logical_cores);

    let (brand, base_frequency_mhz) = if let Some(first) = cpus.first() {
        (first.brand().trim().to_string(), first.frequency())
    } else {
        ("Bilinmeyen CPU".to_string(), 0)
    };

    let arch = System::cpu_arch();

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let (has_avx2, has_avx512f, has_neon) = (
        std::arch::is_x86_feature_detected!("avx2"),
        std::arch::is_x86_feature_detected!("avx512f"),
        false,
    );

    #[cfg(target_arch = "aarch64")]
    let (has_avx2, has_avx512f, has_neon) = (
        false,
        false,
        std::arch::is_aarch64_feature_detected!("neon"),
    );

    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    let (has_avx2, has_avx512f, has_neon) = (false, false, false);

    let cpu = CpuInfo {
        brand: if brand.is_empty() {
            "Bilinmeyen CPU".to_string()
        } else {
            brand
        },
        arch,
        physical_cores,
        logical_cores,
        base_frequency_mhz,
        has_avx2,
        has_avx512f,
        has_neon,
    };

    let memory = MemoryInfo {
        total_bytes: system.total_memory(),
        available_bytes: system.available_memory(),
        used_bytes: system.used_memory(),
        total_swap_bytes: system.total_swap(),
        free_swap_bytes: system.free_swap(),
    };

    Ok((cpu, memory))
}

/// NVML üzerinden NVIDIA GPU'ları ve VRAM bilgilerini tespit eder.
///
/// Sistemde NVIDIA GPU veya sürücü yoksa çökmez; boş liste ve açıklayıcı bir not döndürür
/// (CPU + RAM moduna otomatik düşüş).
pub fn detect_gpus() -> (Vec<GpuInfo>, Option<String>) {
    let nvml = match Nvml::init() {
        Ok(nvml) => nvml,
        Err(err) => {
            return (
                Vec::new(),
                Some(format!(
                    "NVIDIA GPU/NVML kullanılamıyor; CPU + RAM moduna düşüldü ({err})"
                )),
            );
        }
    };

    let cuda_driver_version = nvml.sys_cuda_driver_version().ok().map(|v| {
        format!(
            "{}.{}",
            cuda_driver_version_major(v),
            cuda_driver_version_minor(v)
        )
    });

    let device_count = match nvml.device_count() {
        Ok(count) => count,
        Err(err) => {
            return (
                Vec::new(),
                Some(format!(
                    "GPU sayısı okunamadı; CPU + RAM moduna düşüldü ({err})"
                )),
            );
        }
    };

    let mut gpus = Vec::new();
    let mut last_err = None;

    for index in 0..device_count {
        match nvml.device_by_index(index) {
            Ok(device) => {
                let name = device
                    .name()
                    .unwrap_or_else(|_| format!("NVIDIA GPU #{index}"));
                match device.memory_info() {
                    Ok(mem) => {
                        let used = mem.total.saturating_sub(mem.free);
                        gpus.push(GpuInfo {
                            index,
                            name,
                            total_vram_bytes: mem.total,
                            free_vram_bytes: mem.free,
                            used_vram_bytes: used,
                            cuda_driver_version: cuda_driver_version.clone(),
                            free_vram_measured: Some(true),
                        });
                    }
                    Err(err) => {
                        last_err = Some(format!("GPU #{index} VRAM bilgisi okunamadı: {err}"));
                    }
                }
            }
            Err(err) => {
                last_err = Some(format!("GPU #{index} erişilemedi: {err}"));
            }
        }
    }

    if gpus.is_empty() {
        let note = last_err
            .unwrap_or_else(|| "NVIDIA GPU tespit edilmedi; CPU + RAM moduna düşüldü".to_string());
        (gpus, Some(note))
    } else {
        (gpus, None)
    }
}

/// Hedef dizinin bulunduğu disk bölümünü ve kapasite/dosya sistemi üst verilerini bulur.
/// Göreli veya henüz oluşturulmamış dizinlerde en yakın mevcut üst dizini çözümler.
pub fn find_disk_metadata(target_dir: &Path) -> DiskMetadata {
    let Ok(disks) = Disks::new_with_refreshed_list() else {
        return DiskMetadata::default();
    };

    let abs = if target_dir.is_absolute() {
        target_dir.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(target_dir))
            .unwrap_or_else(|_| target_dir.to_path_buf())
    };
    let mut existing = abs.as_path();
    while !existing.exists() {
        let Some(parent) = existing.parent() else {
            break;
        };
        existing = parent;
    }
    let canonical = existing
        .canonicalize()
        .unwrap_or_else(|_| existing.to_path_buf());

    let best = disks
        .iter()
        .filter(|disk| canonical.starts_with(disk.mount_point()))
        .max_by_key(|disk| disk.mount_point().as_os_str().len());

    match best {
        Some(disk) => DiskMetadata {
            mount_point: Some(disk.mount_point().to_path_buf()),
            file_system: Some(disk.file_system().to_string_lossy().into_owned()),
            disk_kind: Some(format!("{:?}", disk.kind())),
            total_space_bytes: Some(disk.total_space()),
            available_space_bytes: Some(disk.available_space()),
        },
        None => DiskMetadata::default(),
    }
}
