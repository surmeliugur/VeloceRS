use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

/// Belirli bir disk bağlama noktası (mount point) için ölçülmüş en verimli blok boyutları.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MountProfile {
    pub mount_point: PathBuf,
    pub file_system: Option<String>,
    pub optimal_mmap_chunk_bytes: Option<usize>,
    pub optimal_mmap_mb_s: Option<f64>,
    pub optimal_direct_chunk_bytes: Option<usize>,
    pub optimal_direct_mb_s: Option<f64>,
    pub updated_unix_secs: u64,
}

/// `~/.cache/velocers/hardware_profile.json` dosyasında saklanan kalıcı donanım/benchmark önbelleği.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ProfileCache {
    pub version: u32,
    pub mounts: HashMap<String, MountProfile>,
}

impl Default for ProfileCache {
    fn default() -> Self {
        Self {
            version: 1,
            mounts: HashMap::new(),
        }
    }
}

impl ProfileCache {
    /// Varsayılan kalıcı önbellek dosya yolunu döndürür (`~/.cache/velocers/hardware_profile.json`).
    pub fn default_cache_path() -> Option<PathBuf> {
        if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME")
            && !xdg.is_empty()
        {
            return Some(
                PathBuf::from(xdg)
                    .join("velocers")
                    .join("hardware_profile.json"),
            );
        }
        std::env::var_os("HOME").map(|home| {
            PathBuf::from(home)
                .join(".cache")
                .join("velocers")
                .join("hardware_profile.json")
        })
    }

    /// Belirtilen JSON dosyasından önbelleği yükler.
    pub fn load_from(path: &Path) -> Result<Self> {
        let content = std::fs::read_to_string(path)
            .with_context(|| format!("Profil önbelleği okunamadı: {}", path.display()))?;
        let cache: Self = serde_json::from_str(&content)
            .with_context(|| format!("Profil önbelleği geçerli JSON değil: {}", path.display()))?;
        Ok(cache)
    }

    /// Varsayılan önbellek dosyasını yükler; dosya yoksa veya okunamazsa boş `ProfileCache` döndürür.
    pub fn load_default() -> Self {
        Self::default_cache_path()
            .and_then(|p| Self::load_from(&p).ok())
            .unwrap_or_default()
    }

    /// Önbelleği belirtilen yola (üst dizinleri oluşturarak) JSON biçiminde kaydeder.
    pub fn save_to(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("Önbellek dizini oluşturulamadı: {}", parent.display()))?;
        }
        let json = serde_json::to_string_pretty(self)
            .context("Profil önbelleği JSON'a dönüştürülemedi")?;
        std::fs::write(path, json)
            .with_context(|| format!("Profil önbelleği yazılamadı: {}", path.display()))?;
        Ok(())
    }

    /// Önbelleği varsayılan `~/.cache/velocers/hardware_profile.json` konumuna kaydeder.
    pub fn save_default(&self) -> Result<PathBuf> {
        let path = Self::default_cache_path()
            .context("HOME veya XDG_CACHE_HOME ortam değişkeni bulunamadı")?;
        self.save_to(&path)?;
        Ok(path)
    }

    /// Verilen bağlama noktası için ölçülen en hızlı mmap ve/veya O_DIRECT blok boyutunu günceller.
    ///
    /// Mevcut kayıttaki diğer alanlar (ör. yalnızca `--direct-io` çalıştırıldığında önceki mmap ölçümü) korunur.
    pub fn upsert_mount(
        &mut self,
        mount_point: &Path,
        file_system: Option<String>,
        optimal_mmap: Option<(usize, f64)>,
        optimal_direct: Option<(usize, f64)>,
    ) {
        let key = mount_point.to_string_lossy().into_owned();
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        let entry = self.mounts.entry(key).or_insert_with(|| MountProfile {
            mount_point: mount_point.to_path_buf(),
            file_system: file_system.clone(),
            optimal_mmap_chunk_bytes: None,
            optimal_mmap_mb_s: None,
            optimal_direct_chunk_bytes: None,
            optimal_direct_mb_s: None,
            updated_unix_secs: now,
        });

        if file_system.is_some() {
            entry.file_system = file_system;
        }
        if let Some((bytes, mb_s)) = optimal_mmap {
            entry.optimal_mmap_chunk_bytes = Some(bytes);
            entry.optimal_mmap_mb_s = Some(mb_s);
        }
        if let Some((bytes, mb_s)) = optimal_direct {
            entry.optimal_direct_chunk_bytes = Some(bytes);
            entry.optimal_direct_mb_s = Some(mb_s);
        }
        entry.updated_unix_secs = now;
    }

    /// Hedef dosya veya dizin yolu için en uzun eşleşen bağlama noktası profilini döndürür.
    pub fn lookup_for_path(&self, target_path: &Path) -> Option<&MountProfile> {
        let canonical = target_path
            .canonicalize()
            .unwrap_or_else(|_| target_path.to_path_buf());

        self.mounts
            .values()
            .filter(|m| canonical.starts_with(&m.mount_point))
            .max_by_key(|m| m.mount_point.as_os_str().len())
    }

    /// Hedef yolun bulunduğu disk için ölçülmüş en hızlı `mmap+madvise` blok boyutunu döndürür.
    pub fn optimal_mmap_chunk_for_path(&self, target_path: &Path) -> Option<usize> {
        self.lookup_for_path(target_path)
            .and_then(|m| m.optimal_mmap_chunk_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saves_loads_and_merges_mount_profiles() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "velocers_profile_cache_{}_{}.json",
            std::process::id(),
            nanos
        ));

        let mut cache = ProfileCache::default();
        cache.upsert_mount(
            Path::new("/"),
            Some("ext4".into()),
            Some((1024 * 1024, 4120.5)),
            None,
        );
        // İkinci çağrı O_DIRECT eklerken önceki mmap değerini korumalı.
        cache.upsert_mount(
            Path::new("/"),
            Some("ext4".into()),
            None,
            Some((256 * 1024, 4850.0)),
        );
        cache.upsert_mount(
            Path::new("/tmp"),
            Some("tmpfs".into()),
            Some((256 * 1024, 9200.0)),
            Some((4 * 1024 * 1024, 9500.0)),
        );

        cache.save_to(&path).expect("Önbellek kaydedilmeli");
        let loaded = ProfileCache::load_from(&path).expect("Önbellek okunmalı");
        assert_eq!(loaded.version, 1);

        let root_profile = loaded.lookup_for_path(Path::new("/var/log")).unwrap();
        assert_eq!(root_profile.optimal_mmap_chunk_bytes, Some(1024 * 1024));
        assert_eq!(root_profile.optimal_direct_chunk_bytes, Some(256 * 1024));

        // En uzun önek eşleşmesi `/tmp` profilini döndürmeli.
        let tmp_chunk = loaded.optimal_mmap_chunk_for_path(Path::new("/tmp/model.uqff"));
        assert_eq!(tmp_chunk, Some(256 * 1024));

        let _ = std::fs::remove_file(&path);
    }
}
