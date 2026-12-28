use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use memmap2::{Mmap, MmapOptions};
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};

use crate::planner::allocator::AllocationPlan;
use crate::profiler::cache::ProfileCache;

const BYTES_PER_GIB: f64 = 1024.0 * 1024.0 * 1024.0;
const BYTES_PER_MB: f64 = 1_000_000.0;

/// `.uqff` veya ham ağırlık dosyalarında önbellekte ölçüm yoksa kullanılan varsayılan blok boyutu (4 MiB).
pub const DEFAULT_SLAB_BYTES: usize = 4 * 1024 * 1024;
const MIN_SLAB_BYTES: usize = 4096;

/// Belleğe sıfır kopyayla (mmap) eşlenen tek bir tensör veya ağırlık bloğunun konumu.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerSpan {
    pub name: String,
    pub offset: usize,
    pub len: usize,
    pub dtype: Option<String>,
    pub shape: Vec<usize>,
}

/// NVMe Sanal RAM havuzu çalışma zamanı telemetrisi.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PoolTelemetry {
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub evictions: u64,
    pub bytes_streamed_from_nvme: u64,
    pub active_resident_bytes: u64,
    pub quota_bytes: u64,
    pub last_stream_mb_s: f64,
    pub total_layers: usize,
    pub resident_layers: usize,
    pub slab_bytes: usize,
}

/// Model ağırlık boyutunun fiziksel VRAM + RAM sınırını aştığı durumda NVMe taşma özeti.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SpilloverSummary {
    pub total_model_bytes: u64,
    pub physical_vram_plus_ram_bytes: u64,
    pub nvme_spillover_bytes: u64,
    pub spillover_layer_count: usize,
    pub total_layer_count: usize,
    pub slab_bytes: usize,
}

/// Model ağırlıklarını (`.safetensors` / `.uqff`) `memmap2` ile sıfır kopyalı eşleyen,
/// Linux `madvise(MADV_WILLNEED / MADV_DONTNEED)` ve LRU tahliyesiyle `nvme_quota_gb`
/// sınırını koruyan NVMe Sanal RAM yöneticisi.
pub struct NvmeVirtualRamPool {
    #[allow(dead_code)]
    file_path: PathBuf,
    mmap: Mmap,
    quota_bytes: u64,
    slab_bytes: usize,
    layers: HashMap<String, LayerSpan>,
    layer_order: Vec<String>,
    lru: VecDeque<String>,
    resident: HashSet<String>,
    resident_bytes: u64,
    telemetry: PoolTelemetry,
}

#[allow(dead_code)]
impl NvmeVirtualRamPool {
    /// Ağırlık dosyasını sıfır kopyalı `mmap` ile açar; hedef disk için `ProfileCache`'te
    /// kayıtlı `optimal_mmap_chunk_bytes` varsa onu, yoksa varsayılan `4 MiB` blok boyutunu kullanır.
    pub fn open(file_path: &Path, quota_bytes: u64) -> Result<Self> {
        Self::open_with_chunk_size(file_path, quota_bytes, None)
    }

    /// İsteğe bağlı manuel `chunk_size_override` ile havuzu açar.
    ///
    /// Öncelik sırası: `chunk_size_override` -> `ProfileCache::optimal_mmap_chunk_for_path` -> `4 MiB`.
    pub fn open_with_chunk_size(
        file_path: &Path,
        quota_bytes: u64,
        chunk_size_override: Option<usize>,
    ) -> Result<Self> {
        let cache = if chunk_size_override.is_none() {
            Some(ProfileCache::load_default())
        } else {
            None
        };
        Self::open_with_cache(file_path, quota_bytes, chunk_size_override, cache.as_ref())
    }

    /// Testler ve özel önbellek enjeksiyonu için açık `ProfileCache` ile havuzu açar.
    pub fn open_with_cache(
        file_path: &Path,
        quota_bytes: u64,
        chunk_size_override: Option<usize>,
        cache: Option<&ProfileCache>,
    ) -> Result<Self> {
        if quota_bytes == 0 {
            bail!("NVMe Sanal RAM havuzu kotası 0 bayttan büyük olmalıdır.");
        }

        let slab_bytes = resolve_slab_bytes(file_path, chunk_size_override, cache)?;

        let file = File::open(file_path)
            .with_context(|| format!("Model dosyası açılamadı: {}", file_path.display()))?;

        // SAFETY: Dosya yalnızca okuma amaçlı eşlenir; çağıran taraf havuz aktifken
        // dosyanın dışarıdan küçültülmemesini/üzerine yazılmamasını sağlamalıdır.
        let mmap = unsafe { MmapOptions::new().map(&file) }
            .with_context(|| format!("memmap2 eşlemesi başarısız: {}", file_path.display()))?;

        let (layers, layer_order) = index_file(&mmap, file_path, slab_bytes)?;
        let total_layers = layer_order.len();

        let telemetry = PoolTelemetry {
            quota_bytes,
            total_layers,
            slab_bytes,
            ..Default::default()
        };

        Ok(Self {
            file_path: file_path.to_path_buf(),
            mmap,
            quota_bytes,
            slab_bytes,
            layers,
            layer_order,
            lru: VecDeque::new(),
            resident: HashSet::new(),
            resident_bytes: 0,
            telemetry,
        })
    }

    /// `AllocationPlan` içindeki NVMe bütçesini kullanarak havuzu oluşturur.
    pub fn from_allocation_plan(
        file_path: &Path,
        plan: &AllocationPlan,
        chunk_size_override: Option<usize>,
    ) -> Result<Self> {
        let quota_gib = if plan.summary.nvme_budget_gib > 0.0 {
            plan.summary.nvme_budget_gib
        } else {
            (plan.preferences.nvme_quota_gb as f64) * 1_000_000_000.0 / BYTES_PER_GIB
        };
        let quota_bytes = (quota_gib * BYTES_PER_GIB) as u64;
        Self::open_with_chunk_size(file_path, quota_bytes, chunk_size_override)
    }

    /// Toplam ağırlık boyutu fiziksel VRAM + RAM kapasitesini aştığında NVMe'ye taşan
    /// bayt miktarını ve katman sayısını hesaplar.
    pub fn compute_spillover(&self, physical_vram_plus_ram_bytes: u64) -> SpilloverSummary {
        let total_model_bytes = self.mmap.len() as u64;
        let nvme_spillover_bytes = total_model_bytes.saturating_sub(physical_vram_plus_ram_bytes);

        let mut spillover_layer_count = 0usize;
        if nvme_spillover_bytes > 0 {
            let mut covered = 0u64;
            for name in self.layer_order.iter().rev() {
                if covered >= nvme_spillover_bytes {
                    break;
                }
                if let Some(span) = self.layers.get(name) {
                    covered = covered.saturating_add(span.len as u64);
                    spillover_layer_count += 1;
                }
            }
        }

        SpilloverSummary {
            total_model_bytes,
            physical_vram_plus_ram_bytes,
            nvme_spillover_bytes,
            spillover_layer_count,
            total_layer_count: self.layer_order.len(),
            slab_bytes: self.slab_bytes,
        }
    }

    pub fn slab_bytes(&self) -> usize {
        self.slab_bytes
    }

    /// İndekslenen katmanı LRU + kota kontrolüyle ısıtır ve sıfır kopyalı dilim döndürür.
    pub fn read_layer<'a>(&'a mut self, layer_name: &str) -> Result<&'a [u8]> {
        let span = self
            .layers
            .get(layer_name)
            .cloned()
            .with_context(|| format!("Katman bulunamadı: {layer_name}"))?;

        self.touch_or_load(&span)?;

        let end = span
            .offset
            .checked_add(span.len)
            .context("Katman ofset taşması")?;
        let slice = self
            .mmap
            .get(span.offset..end)
            .with_context(|| format!("Katman sınırları mmap dışına taşıyor: {layer_name}"))?;
        Ok(slice)
    }

    /// Verilen katman listesini `MADV_WILLNEED` ile önceden önbelleğe alır.
    /// İade değeri NVMe'den yeni akıtılan toplam bayt sayısıdır.
    pub fn prefetch_layers(&mut self, layer_names: &[&str]) -> Result<u64> {
        let before = self.telemetry.bytes_streamed_from_nvme;
        for name in layer_names {
            if let Some(span) = self.layers.get(*name).cloned() {
                self.touch_or_load(&span)?;
            }
        }
        Ok(self.telemetry.bytes_streamed_from_nvme - before)
    }

    /// Havuzdaki ilk `max_layers` katmanı kota sınırına sığdığı sürece ön-getirir.
    pub fn prefetch_hot_prefix(&mut self, max_layers: usize) -> Result<u64> {
        let before = self.telemetry.bytes_streamed_from_nvme;
        let targets: Vec<LayerSpan> = self
            .layer_order
            .iter()
            .take(max_layers)
            .filter_map(|name| self.layers.get(name).cloned())
            .collect();

        for span in targets {
            if (span.len as u64) > self.quota_bytes {
                continue;
            }
            self.touch_or_load(&span)?;
        }
        Ok(self.telemetry.bytes_streamed_from_nvme - before)
    }

    /// Belirli bir katmanı `MADV_DONTNEED` ile sayfa önbelleğinden boşaltır.
    pub fn evict_layer(&mut self, layer_name: &str) -> bool {
        if !self.resident.remove(layer_name) {
            return false;
        }
        self.lru.retain(|k| k != layer_name);
        if let Some(span) = self.layers.get(layer_name) {
            advise_range(&self.mmap, span.offset, span.len, AdviseKind::DontNeed);
            self.resident_bytes = self.resident_bytes.saturating_sub(span.len as u64);
        }
        self.telemetry.evictions += 1;
        self.sync_telemetry();
        true
    }

    /// Önbellekteki tüm katmanları `MADV_DONTNEED` ile serbest bırakır.
    pub fn evict_all(&mut self) {
        let names: Vec<String> = self.lru.drain(..).collect();
        for name in names {
            if self.resident.remove(&name)
                && let Some(span) = self.layers.get(&name)
            {
                advise_range(&self.mmap, span.offset, span.len, AdviseKind::DontNeed);
                self.resident_bytes = self.resident_bytes.saturating_sub(span.len as u64);
                self.telemetry.evictions += 1;
            }
        }
        self.sync_telemetry();
    }

    pub fn layer_names(&self) -> &[String] {
        &self.layer_order
    }

    pub fn layer_info(&self, name: &str) -> Option<&LayerSpan> {
        self.layers.get(name)
    }

    pub fn file_path(&self) -> &Path {
        &self.file_path
    }

    pub fn file_len(&self) -> usize {
        self.mmap.len()
    }

    pub fn telemetry(&self) -> PoolTelemetry {
        self.telemetry.clone()
    }

    fn touch_or_load(&mut self, span: &LayerSpan) -> Result<()> {
        let span_bytes = span.len as u64;
        if span_bytes > self.quota_bytes {
            bail!(
                "Katman boyutu ({span_bytes} B) NVMe kotasını ({} B) aşıyor: {}",
                self.quota_bytes,
                span.name
            );
        }

        if self.resident.contains(&span.name) {
            self.telemetry.cache_hits += 1;
            self.lru.retain(|k| k != &span.name);
            self.lru.push_back(span.name.clone());
            self.sync_telemetry();
            return Ok(());
        }

        // Kota sınırı doluyorsa en az kullanılan (LRU) katmanları MADV_DONTNEED ile tahliye et.
        while self.resident_bytes.saturating_add(span_bytes) > self.quota_bytes {
            let Some(victim) = self.lru.pop_front() else {
                break;
            };
            if self.resident.remove(&victim)
                && let Some(v_span) = self.layers.get(&victim)
            {
                advise_range(&self.mmap, v_span.offset, v_span.len, AdviseKind::DontNeed);
                self.resident_bytes = self.resident_bytes.saturating_sub(v_span.len as u64);
                self.telemetry.evictions += 1;
            }
        }

        let start = Instant::now();
        advise_range(&self.mmap, span.offset, span.len, AdviseKind::WillNeed);

        // İlk erişimde sayfaların gerçek okuma hızını ölçmek için baş/son baytlara dokun.
        if span.len > 0 {
            let end = span.offset + span.len;
            if let Some(slice) = self.mmap.get(span.offset..end) {
                let mut acc = 0u8;
                let step = 4096.min(slice.len()).max(1);
                let mut i = 0usize;
                while i < slice.len() {
                    acc = acc.wrapping_add(slice[i]);
                    i += step;
                }
                std::hint::black_box(acc);
            }
        }

        let elapsed = start.elapsed().as_secs_f64();
        if elapsed > 0.0 {
            self.telemetry.last_stream_mb_s = (span_bytes as f64 / BYTES_PER_MB) / elapsed;
        }

        self.telemetry.cache_misses += 1;
        self.telemetry.bytes_streamed_from_nvme = self
            .telemetry
            .bytes_streamed_from_nvme
            .saturating_add(span_bytes);
        self.resident.insert(span.name.clone());
        self.lru.push_back(span.name.clone());
        self.resident_bytes = self.resident_bytes.saturating_add(span_bytes);
        self.sync_telemetry();

        Ok(())
    }

    fn sync_telemetry(&mut self) {
        self.telemetry.active_resident_bytes = self.resident_bytes;
        self.telemetry.resident_layers = self.resident.len();
    }
}

fn resolve_slab_bytes(
    file_path: &Path,
    chunk_size_override: Option<usize>,
    cache: Option<&ProfileCache>,
) -> Result<usize> {
    let chosen = if let Some(manual) = chunk_size_override {
        manual
    } else if let Some(cached) = cache.and_then(|c| c.optimal_mmap_chunk_for_path(file_path)) {
        cached
    } else {
        DEFAULT_SLAB_BYTES
    };

    if chosen < MIN_SLAB_BYTES || !chosen.is_multiple_of(MIN_SLAB_BYTES) {
        bail!(
            "NVMe blok boyutu (chunk_size) en az 4096 bayt ve 4 KiB katı olmalıdır (verilen: {chosen} B)."
        );
    }
    Ok(chosen)
}

/// `.safetensors` başlığını ayrıştırır veya `.uqff`/ikili dosyaları dinamik `slab_bytes` bloklarına böler.
fn index_file(
    mmap: &Mmap,
    file_path: &Path,
    slab_bytes: usize,
) -> Result<(HashMap<String, LayerSpan>, Vec<String>)> {
    let is_safetensors = file_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"));

    if is_safetensors {
        let (header_len, metadata) = SafeTensors::read_metadata(mmap).with_context(|| {
            format!(
                "Safetensors üst verisi okunamadı: {}",
                file_path.display()
            )
        })?;
        let data_base = 8usize
            .checked_add(header_len)
            .context("Safetensors başlık boyutu taşması")?;

        let mut spans: Vec<LayerSpan> = metadata
            .tensors()
            .into_iter()
            .map(|(name, info)| {
                let (start, end) = info.data_offsets;
                LayerSpan {
                    name,
                    offset: data_base + start,
                    len: end.saturating_sub(start),
                    dtype: Some(format!("{:?}", info.dtype)),
                    shape: info.shape.clone(),
                }
            })
            .collect();

        spans.sort_by_key(|s| (s.offset, s.name.clone()));

        let mut map = HashMap::with_capacity(spans.len());
        let mut order = Vec::with_capacity(spans.len());
        for span in spans {
            order.push(span.name.clone());
            map.insert(span.name.clone(), span);
        }
        return Ok((map, order));
    }

    // `.uqff` veya diğer ağırlık dosyaları için sabit boyutlu mmap blok indeksi.
    let total_len = mmap.len();
    if total_len == 0 {
        bail!("Ağırlık dosyası boş: {}", file_path.display());
    }

    let mut map = HashMap::new();
    let mut order = Vec::new();
    let mut offset = 0usize;
    let mut idx = 0usize;
    while offset < total_len {
        let len = (total_len - offset).min(slab_bytes);
        let name = format!("chunk_{idx:04}");
        order.push(name.clone());
        map.insert(
            name.clone(),
            LayerSpan {
                name,
                offset,
                len,
                dtype: None,
                shape: vec![len],
            },
        );
        offset += len;
        idx += 1;
    }

    Ok((map, order))
}

#[derive(Clone, Copy)]
enum AdviseKind {
    WillNeed,
    DontNeed,
}

#[cfg(target_os = "linux")]
fn advise_range(mmap: &Mmap, offset: usize, len: usize, kind: AdviseKind) {
    if len == 0 || mmap.is_empty() {
        return;
    }

    // SAFETY: sysconf(_SC_PAGESIZE) yalnızca sistem sayfa boyutunu sorgular.
    let raw_page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let page_size = if raw_page > 0 { raw_page as usize } else { 4096 };

    let start = (offset / page_size) * page_size;
    let end = offset
        .saturating_add(len)
        .div_ceil(page_size)
        .saturating_mul(page_size)
        .min(mmap.len());
    if end <= start {
        return;
    }

    let advice = match kind {
        AdviseKind::WillNeed => libc::MADV_WILLNEED,
        AdviseKind::DontNeed => libc::MADV_DONTNEED,
    };

    // SAFETY: [start, end) aralığı mmap.len() içindedir ve sayfa sınırına hizalıdır.
    unsafe {
        let ptr = mmap.as_ptr().add(start) as *mut libc::c_void;
        libc::madvise(ptr, end - start, advice);
    }
}

#[cfg(not(target_os = "linux"))]
fn advise_range(_mmap: &Mmap, _offset: usize, _len: usize, _kind: AdviseKind) {}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::time::{SystemTime, UNIX_EPOCH};

    use safetensors::tensor::{Dtype, TensorView};

    use super::*;

    struct TempPath(PathBuf);

    impl Drop for TempPath {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn create_synthetic_safetensors(name_suffix: &str) -> (TempPath, Vec<u8>, Vec<u8>) {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "velocers_test_{}_{}_{}.safetensors",
            std::process::id(),
            nanos,
            name_suffix
        ));

        let layer0: Vec<u8> = (0u8..=255).cycle().take(4096).collect();
        let layer1: Vec<u8> = (100u8..=255).chain(0u8..100).cycle().take(4096).collect();
        let layer2: Vec<u8> = (0u8..=255).rev().cycle().take(4096).collect();

        let mut tensors = BTreeMap::new();
        tensors.insert(
            "model.layers.0.mlp".to_string(),
            TensorView::new(Dtype::U8, vec![4096], &layer0).unwrap(),
        );
        tensors.insert(
            "model.layers.1.mlp".to_string(),
            TensorView::new(Dtype::U8, vec![4096], &layer1).unwrap(),
        );
        tensors.insert(
            "model.layers.2.mlp".to_string(),
            TensorView::new(Dtype::U8, vec![4096], &layer2).unwrap(),
        );

        let bytes = safetensors::tensor::serialize(&tensors, None).unwrap();
        std::fs::write(&path, bytes).unwrap();
        (TempPath(path), layer0, layer1)
    }

    #[test]
    fn zero_copy_mmap_reads_synthetic_safetensors_and_enforces_lru_quota() {
        let (temp, expected_l0, expected_l1) = create_synthetic_safetensors("lru");

        // Kota yalnızca 2 katman (8192 bayt) tutabilir; 3. katman LRU tahliyesi tetikler.
        let mut pool = NvmeVirtualRamPool::open(&temp.0, 8192).expect("Havuz açılmalı");
        assert_eq!(pool.layer_names().len(), 3);

        // Katman 0 okuma -> miss
        let l0 = pool.read_layer("model.layers.0.mlp").unwrap();
        assert_eq!(l0, expected_l0.as_slice());

        // Katman 1 okuma -> miss
        let l1 = pool.read_layer("model.layers.1.mlp").unwrap();
        assert_eq!(l1, expected_l1.as_slice());

        // Katman 0 tekrar okuma -> cache hit (LRU'da en yeniye taşınır; kurban Katman 1 olmalı)
        let _ = pool.read_layer("model.layers.0.mlp").unwrap();

        // Katman 2 okuma -> miss + Katman 1 tahliye
        let _ = pool.read_layer("model.layers.2.mlp").unwrap();

        let t = pool.telemetry();
        assert_eq!(t.cache_hits, 1);
        assert_eq!(t.cache_misses, 3);
        assert_eq!(t.evictions, 1);
        assert_eq!(t.bytes_streamed_from_nvme, 12_288);
        assert_eq!(t.active_resident_bytes, 8192);
        assert_eq!(t.resident_layers, 2);

        // Katman 0 hâlâ önbellekte olmalı (hit sayısını 2'ye çıkarır).
        let _ = pool.read_layer("model.layers.0.mlp").unwrap();
        assert_eq!(pool.telemetry().cache_hits, 2);
    }

    #[test]
    fn prefetch_and_evict_all_update_telemetry() {
        let (temp, _, _) = create_synthetic_safetensors("prefetch");
        let mut pool = NvmeVirtualRamPool::open(&temp.0, 16_384).unwrap();

        let streamed = pool
            .prefetch_layers(&["model.layers.0.mlp", "model.layers.2.mlp"])
            .unwrap();
        assert_eq!(streamed, 8192);
        assert_eq!(pool.telemetry().resident_layers, 2);

        pool.evict_all();
        let t = pool.telemetry();
        assert_eq!(t.resident_layers, 0);
        assert_eq!(t.active_resident_bytes, 0);
        assert_eq!(t.evictions, 2);
    }

    #[test]
    fn dynamic_chunk_size_reads_from_profile_cache_and_honors_override() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "velocers_dynamic_slab_{}_{}.uqff",
            std::process::id(),
            nanos
        ));
        let blob = vec![0xABu8; 1024 * 1024]; // 1 MiB
        std::fs::write(&path, &blob).unwrap();
        let _guard = TempPath(path.clone());

        let mut cache = ProfileCache::default();
        let mount_dir = path.parent().unwrap().canonicalize().unwrap();
        cache.upsert_mount(&mount_dir, Some("tmpfs".into()), Some((256 * 1024, 4200.0)), None);

        // 1. ProfileCache'ten 256 KiB çekilmeli -> 1 MiB dosya = 4 blok
        let pool_from_cache =
            NvmeVirtualRamPool::open_with_cache(&path, 2 * 1024 * 1024, None, Some(&cache))
                .expect("Önbellek tabanlı havuz açılmalı");
        assert_eq!(pool_from_cache.slab_bytes(), 256 * 1024);
        assert_eq!(pool_from_cache.layer_names().len(), 4);
        assert_eq!(pool_from_cache.telemetry().slab_bytes, 256 * 1024);

        // 2. Manuel --chunk-size (64 KiB) ProfileCache'i geçersiz kılmalı -> 16 blok
        let pool_override = NvmeVirtualRamPool::open_with_cache(
            &path,
            2 * 1024 * 1024,
            Some(64 * 1024),
            Some(&cache),
        )
        .expect("Manuel blok boyutlu havuz açılmalı");
        assert_eq!(pool_override.slab_bytes(), 64 * 1024);
        assert_eq!(pool_override.layer_names().len(), 16);

        // 3. Spillover hesabı: 1 MiB model, 512 KiB fiziksel VRAM+RAM -> 512 KiB taşma (8 blok)
        let spill = pool_override.compute_spillover(512 * 1024);
        assert_eq!(spill.total_model_bytes, 1024 * 1024);
        assert_eq!(spill.nvme_spillover_bytes, 512 * 1024);
        assert_eq!(spill.spillover_layer_count, 8);
        assert_eq!(spill.total_layer_count, 16);

        // Fiziksel bellek yeterliyse taşma 0 olmalı.
        let no_spill = pool_override.compute_spillover(2 * 1024 * 1024);
        assert_eq!(no_spill.nvme_spillover_bytes, 0);
        assert_eq!(no_spill.spillover_layer_count, 0);
    }
}
