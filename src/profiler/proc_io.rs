use std::time::Duration;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

const BYTES_PER_MB: f64 = 1_000_000.0;

/// Linux `/proc/self/io` çekirdek I/O sayaçlarının **süreç düzeyindeki** anlık görüntüsü.
///
/// Not: Sayaçlar tek bir dosya veya tensöre izole değildir; aynı süreçteki tüm iş parçacıklarını,
/// dosya tanımlayıcılarını, çekirdek readahead okumalarını ve eşzamanlı I/O işlemlerini kapsar.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProcIoStats {
    /// Okuma sistem çağrılarından (read/pread vb.) geçen toplam bayt (sayfa önbelleği dahil).
    pub rchar: u64,
    /// Yazma sistem çağrılarından geçen toplam bayt.
    pub wchar: u64,
    /// Okuma sistem çağrısı sayısı.
    pub syscr: u64,
    /// Yazma sistem çağrısı sayısı.
    pub syscw: u64,
    /// Depolama katmanından süreç genelinde okunan bayt sayısı (readahead ve eşzamanlı I/O dahil).
    pub read_bytes: u64,
    /// Depolama katmanına gerçekten yazılan bayt sayısı.
    pub write_bytes: u64,
    /// İptal edilen (silinen/üzerine yazılan) yazma bayt sayısı.
    pub cancelled_write_bytes: u64,
}

impl ProcIoStats {
    /// `/proc/self/io` metin içeriğini ayrıştırır.
    pub fn parse(content: &str) -> Result<Self> {
        let mut stats = Self::default();
        let mut found_any = false;

        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Some((key, val_str)) = trimmed.split_once(':') else {
                continue;
            };
            let val: u64 = val_str
                .trim()
                .parse()
                .with_context(|| format!("/proc/self/io değeri sayısal değil: '{trimmed}'"))?;

            match key.trim() {
                "rchar" => {
                    stats.rchar = val;
                    found_any = true;
                }
                "wchar" => {
                    stats.wchar = val;
                    found_any = true;
                }
                "syscr" => {
                    stats.syscr = val;
                    found_any = true;
                }
                "syscw" => {
                    stats.syscw = val;
                    found_any = true;
                }
                "read_bytes" => {
                    stats.read_bytes = val;
                    found_any = true;
                }
                "write_bytes" => {
                    stats.write_bytes = val;
                    found_any = true;
                }
                "cancelled_write_bytes" => {
                    stats.cancelled_write_bytes = val;
                    found_any = true;
                }
                _ => {}
            }
        }

        if !found_any {
            anyhow::bail!("/proc/self/io içeriğinde bilinen sayaç alanı bulunamadı");
        }

        Ok(stats)
    }

    /// Mevcut sürecin `/proc/self/io` sayaçlarını okur.
    ///
    /// Linux dışı platformlarda veya okuma izni olmayan ortamlarda zarifçe `None` döndürür.
    #[cfg(target_os = "linux")]
    pub fn read_current() -> Option<Self> {
        let content = std::fs::read_to_string("/proc/self/io").ok()?;
        Self::parse(&content).ok()
    }

    #[cfg(not(target_os = "linux"))]
    pub fn read_current() -> Option<Self> {
        None
    }
}

/// İki `/proc/self/io` ölçümü arasındaki **süreç düzeyindeki** fiziksel ve mantıksal okuma farkı.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ProcIoDelta {
    /// Süreç genelinde depolama katmanından okunan bayt (`after.read_bytes - before.read_bytes`;
    /// çekirdek readahead ve eşzamanlı I/O dahil, tek bir tensöre izole değildir).
    pub physical_read_bytes: u64,
    /// `read()`/`pread()` çağrılarından geçen mantıksal bayt (`after.rchar - before.rchar`).
    pub logical_rchar_bytes: u64,
    /// Tahmini sayfa önbelleği (RAM) isabet oranı (`0.0..=1.0`).
    /// Süreç geneli `read_bytes`, `measured_bytes` değerini aşarsa (readahead/eşzamanlı I/O) `0.0`'a sıkıştırılır.
    pub page_cache_hit_ratio: f64,
    /// Süreç geneli fiziksel depolama okuma bant genişliği (MB/s, SI 1_000_000 B/MB).
    pub physical_throughput_mb_s: f64,
}

impl ProcIoDelta {
    /// `before` ve `after` sayaçları ile testte okunan toplam bayt ve süreden farkı hesaplar.
    ///
    /// `mmap` okumaları `rchar` sayacını artırmadığından sayfa önbelleği oranı,
    /// testte gerçekten okunan `measured_bytes` ile fiziksel `read_bytes` farkı üzerinden hesaplanır.
    pub fn compute(
        before: ProcIoStats,
        after: ProcIoStats,
        measured_bytes: u64,
        elapsed: Duration,
    ) -> Self {
        let physical_read_bytes = after.read_bytes.saturating_sub(before.read_bytes);
        let logical_rchar_bytes = after.rchar.saturating_sub(before.rchar);

        let denom = if measured_bytes > 0 {
            measured_bytes
        } else {
            logical_rchar_bytes
        };

        let page_cache_hit_ratio = if denom == 0 {
            0.0
        } else {
            let cached = denom.saturating_sub(physical_read_bytes);
            (cached as f64 / denom as f64).clamp(0.0, 1.0)
        };

        let secs = elapsed.as_secs_f64();
        let physical_throughput_mb_s = if secs > 0.0 {
            (physical_read_bytes as f64 / BYTES_PER_MB) / secs
        } else {
            0.0
        };

        Self {
            physical_read_bytes,
            logical_rchar_bytes,
            page_cache_hit_ratio,
            physical_throughput_mb_s,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_linux_proc_self_io_sample() {
        let sample = "\
rchar: 104857600
wchar: 4096
syscr: 256
syscw: 2
read_bytes: 52428800
write_bytes: 0
cancelled_write_bytes: 128
";
        let stats = ProcIoStats::parse(sample).expect("Geçerli /proc/self/io ayrıştırılmalı");
        assert_eq!(stats.rchar, 104_857_600);
        assert_eq!(stats.wchar, 4096);
        assert_eq!(stats.syscr, 256);
        assert_eq!(stats.syscw, 2);
        assert_eq!(stats.read_bytes, 52_428_800);
        assert_eq!(stats.write_bytes, 0);
        assert_eq!(stats.cancelled_write_bytes, 128);
    }

    #[test]
    fn computes_physical_io_delta_and_cache_ratio() {
        let before = ProcIoStats {
            rchar: 1_000,
            read_bytes: 2_000,
            ..Default::default()
        };
        let after = ProcIoStats {
            rchar: 1_000 + 100_000_000,
            read_bytes: 2_000 + 25_000_000,
            ..Default::default()
        };

        let delta = ProcIoDelta::compute(before, after, 100_000_000, Duration::from_millis(500));
        assert_eq!(delta.physical_read_bytes, 25_000_000);
        assert_eq!(delta.logical_rchar_bytes, 100_000_000);
        assert!((delta.page_cache_hit_ratio - 0.75).abs() < 1e-6);
        assert!((delta.physical_throughput_mb_s - 50.0).abs() < 1e-6);
    }

    #[test]
    fn proc_io_delta_handles_process_wide_readahead_exceeding_measured_bytes() {
        let before = ProcIoStats {
            read_bytes: 500_000,
            ..Default::default()
        };
        let after = ProcIoStats {
            read_bytes: 850_000,
            ..Default::default()
        };

        let delta = ProcIoDelta::compute(before, after, 100_000, Duration::from_millis(100));
        assert_eq!(delta.physical_read_bytes, 350_000);
        assert!((delta.page_cache_hit_ratio - 0.0).abs() < 1e-6);
        assert!((delta.physical_throughput_mb_s - 3.5).abs() < 1e-6);
    }

    #[test]
    fn mmap_full_physical_read_reports_zero_cache_hit() {
        // mmap okuması rchar'ı artırmaz ama read_bytes'ı artırır.
        let before = ProcIoStats::default();
        let after = ProcIoStats {
            rchar: 0,
            read_bytes: 16_000_000,
            ..Default::default()
        };

        let delta = ProcIoDelta::compute(before, after, 16_000_000, Duration::from_millis(10));
        assert_eq!(delta.physical_read_bytes, 16_000_000);
        assert_eq!(delta.logical_rchar_bytes, 0);
        assert!((delta.page_cache_hit_ratio - 0.0).abs() < 1e-6);
        assert!((delta.physical_throughput_mb_s - 1600.0).abs() < 1e-6);
    }

    #[test]
    fn parse_rejects_empty_input() {
        assert!(ProcIoStats::parse("").is_err());
    }
}
