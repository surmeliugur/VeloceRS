use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::File;
use std::hash::Hash;
use std::io::Cursor;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use candle_core::quantized::{GgmlDType, QMatMul, QStorage, QTensor, gguf_file};
use candle_core::{DType, Device, Shape, Tensor};
use candle_nn::var_builder::SimpleBackend;
use memmap2::{Mmap, MmapOptions};
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};

use crate::planner::allocator::AllocationPlan;
use crate::profiler::cache::ProfileCache;
use crate::profiler::proc_io::{ProcIoDelta, ProcIoStats};
use crate::profiler::system::{detect_cpu_and_memory, detect_gpus};
use crate::profiler::{GpuInfo, MemoryInfo, select_usable_gpu_from_slice};

const BYTES_PER_GIB: f64 = 1024.0 * 1024.0 * 1024.0;
const BYTES_PER_MB: f64 = 1_000_000.0;

/// Ham ikili (safetensors/UQFF başlığı olmayan) dosyalarda önbellekte ölçüm yoksa kullanılan
/// varsayılan blok boyutu (4 MiB).
pub const DEFAULT_SLAB_BYTES: usize = 4 * 1024 * 1024;
const MIN_SLAB_BYTES: usize = 4096;
/// LFU sıklık sayaçlarının yarılanma (aging/decay) aralığı (toplam erişim sayısı).
pub const DEFAULT_LFU_DECAY_INTERVAL: u64 = 2048;
/// Popülerlik sayımı (`census`) tablosunun bellek üst sınırı (sınırsız büyümeyi önler).
pub const DEFAULT_MAX_CENSUS_ENTRIES: usize = 16_384;

#[derive(Debug, Clone, Copy)]
struct LfuEntry {
    freq: u32,
    last_access: u64,
}

#[derive(Debug, Clone, Copy)]
struct CensusEntry {
    count: u64,
    last_access: u64,
}

/// Pulsar ve KTransformers'tan ilham alan yaşlandırmalı LFU (Least Frequently Used)
/// + sınırlı popülerlik sayımı (`census`) önbellek tahliye takipçisi.
///
/// - Birincil tahliye ölçütü erişim sıklığı (`freq`), eşitlikte LRU (`last_access`) kullanılır.
/// - Her erişimde kesin olarak artan `tick` değeri sayesinde `(freq, last_access)` ve
///   `(count, last_access)` çiftleri benzersizdir; `BTreeMap` ikincil indeksleri (`order` ve
///   `census_order`) ile hem kurban seçimi hem de sınırlı `census` tahliyesi `O(log N)` maliyetle
///   yapılır.
/// - Her `decay_interval` erişimde hem bellekteki `entries` hem de `census` sayaçları yarılanır
///   ve sıralı indeksler yeniden kurulur; böylece iş yükü değiştiğinde eski sıcak uzmanlar zamanla
///   soğuyup tahliye edilebilir.
/// - Bir sıcak girdi tahliye edilip yeniden yüklendiğinde `census` içindeki yaşlandırılmış
///   sıklık değeriyle (`aged_count`) geri tohumlanır; tek seferlik (`freq = 1`) erişimlere karşı
///   avantajını korur.
/// - `census` tablosu `max_census_entries` ile kesin olarak sınırlıdır; dolduğunda en düşük
///   `(count, last_access)` girdisi çıkarılarak bellek kullanımının sınırsız büyümesi engellenir.
#[derive(Debug, Clone)]
pub(crate) struct AgingLfuTracker<K> {
    entries: HashMap<K, LfuEntry>,
    order: BTreeMap<(u32, u64), K>,
    census: HashMap<K, CensusEntry>,
    census_order: BTreeMap<(u64, u64), K>,
    tick: u64,
    accesses_since_decay: u64,
    decay_interval: u64,
    max_census_entries: usize,
}

impl<K: Eq + Hash + Clone> AgingLfuTracker<K> {
    pub(crate) fn new(decay_interval: u64) -> Self {
        Self::with_limits(decay_interval, DEFAULT_MAX_CENSUS_ENTRIES)
    }

    pub(crate) fn with_limits(decay_interval: u64, max_census_entries: usize) -> Self {
        Self {
            entries: HashMap::new(),
            order: BTreeMap::new(),
            census: HashMap::new(),
            census_order: BTreeMap::new(),
            tick: 0,
            accesses_since_decay: 0,
            decay_interval: decay_interval.max(1),
            max_census_entries: max_census_entries.max(1),
        }
    }

    pub(crate) fn record_access(&mut self, key: K) {
        self.tick = self.tick.saturating_add(1);
        self.accesses_since_decay = self.accesses_since_decay.saturating_add(1);
        if self.accesses_since_decay >= self.decay_interval {
            self.decay();
        }
        let tick = self.tick;

        // Sınırlı `census` güncellemesi: mevcutsa sayacı ve sıralı indeksi güncelle; yoksa ve
        // sınır doluysa en soğuk (en düşük count, eşitlikte en eski) census girdisini O(log M)
        // maliyetle çıkar.
        let aged_count = if let Some(c) = self.census.get_mut(&key) {
            self.census_order.remove(&(c.count, c.last_access));
            c.count = c.count.saturating_add(1);
            c.last_access = tick;
            self.census_order
                .insert((c.count, c.last_access), key.clone());
            c.count
        } else {
            if self.census.len() >= self.max_census_entries
                && let Some((_, coldest)) = self.census_order.pop_first()
            {
                self.census.remove(&coldest);
            }
            self.census.insert(
                key.clone(),
                CensusEntry {
                    count: 1,
                    last_access: tick,
                },
            );
            self.census_order.insert((1, tick), key.clone());
            1
        };

        // Tahliye sonrası yeniden yüklenen sıcak girdi, yaşlandırılmış census sayacıyla
        // tohumlanır; böylece tek seferlik yeni erişimlere karşı avantajını korur.
        let seeded_freq = u32::try_from(aged_count).unwrap_or(u32::MAX).max(1);
        if let Some(e) = self.entries.get_mut(&key) {
            self.order.remove(&(e.freq, e.last_access));
            e.freq = e.freq.saturating_add(1);
            e.last_access = tick;
            self.order.insert((e.freq, e.last_access), key);
        } else {
            self.entries.insert(
                key.clone(),
                LfuEntry {
                    freq: seeded_freq,
                    last_access: tick,
                },
            );
            self.order.insert((seeded_freq, tick), key);
        }
    }

    pub(crate) fn insert_resident(&mut self, key: K) {
        self.record_access(key);
    }

    pub(crate) fn contains(&self, key: &K) -> bool {
        self.entries.contains_key(key)
    }

    pub(crate) fn remove_resident(&mut self, key: &K) -> bool {
        if let Some(entry) = self.entries.remove(key) {
            self.order.remove(&(entry.freq, entry.last_access));
            true
        } else {
            false
        }
    }

    pub(crate) fn clear_resident(&mut self) {
        self.entries.clear();
        self.order.clear();
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(crate) fn resident_keys(&self) -> impl Iterator<Item = &K> {
        self.entries.keys()
    }

    pub(crate) fn select_victim(&self) -> Option<K> {
        self.order.first_key_value().map(|(_, k)| k.clone())
    }

    #[cfg(test)]
    pub(crate) fn census_len(&self) -> usize {
        self.census.len()
    }

    #[cfg(test)]
    pub(crate) fn set_decay_interval(&mut self, interval: u64) {
        self.decay_interval = interval.max(1);
    }

    #[cfg(test)]
    pub(crate) fn assert_invariants(&self)
    where
        K: std::fmt::Debug,
    {
        assert_eq!(
            self.entries.len(),
            self.order.len(),
            "entries ve order boyutları eşit olmalı"
        );
        for (k, e) in &self.entries {
            assert_eq!(
                self.order.get(&(e.freq, e.last_access)),
                Some(k),
                "order indeksi entries kaydıyla eşleşmeli"
            );
        }
        assert_eq!(
            self.census.len(),
            self.census_order.len(),
            "census ve census_order boyutları eşit olmalı"
        );
        assert!(
            self.census.len() <= self.max_census_entries,
            "census boyutu üst sınırı aşmamalı"
        );
        for (k, c) in &self.census {
            assert_eq!(
                self.census_order.get(&(c.count, c.last_access)),
                Some(k),
                "census_order indeksi census kaydıyla eşleşmeli"
            );
        }
    }

    fn decay(&mut self) {
        self.order.clear();
        for (k, entry) in &mut self.entries {
            entry.freq = (entry.freq / 2).max(1);
            self.order
                .insert((entry.freq, entry.last_access), k.clone());
        }
        self.census.retain(|_, entry| {
            entry.count >>= 1;
            entry.count > 0
        });
        self.census_order.clear();
        for (k, entry) in &self.census {
            self.census_order
                .insert((entry.count, entry.last_access), k.clone());
        }
        self.accesses_since_decay = 0;
    }
}

impl<K: Eq + Hash + Clone + Ord> AgingLfuTracker<K> {
    pub(crate) fn top_census(&self, limit: usize) -> Vec<(K, u64)> {
        let mut items: Vec<(K, u64)> = self
            .census
            .iter()
            .map(|(k, c)| (k.clone(), c.count))
            .collect();
        items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        items.truncate(limit);
        items
    }
}

fn default_eviction_policy() -> String {
    "lfu_aging".to_string()
}

/// Bir tensörün veya ağırlık bloğunun model mimarisindeki anlamsal rolü.
///
/// Hem `.safetensors` hem de safetensors kapsayıcılı `.uqff` dosyalarındaki
/// tensör adları çözümlenerek katman ve MoE uzman numaraları çıkarılır.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TensorRole {
    Embedding,
    LmHead,
    Norm {
        layer: Option<usize>,
    },
    Attention {
        layer: usize,
    },
    MlpDense {
        layer: usize,
    },
    MoeRouter {
        layer: usize,
    },
    MoeExpert {
        layer: usize,
        expert_id: usize,
    },
    /// UQFF niceleme üst verisi (ör. `*.format`, `*.scale`, `*.zero_point`).
    QuantMetadata {
        layer: Option<usize>,
    },
    /// Başlıksız ham dosya için sabit boyutlu mmap bloğu.
    RawChunk,
    Other,
}

/// Tensör adından (HuggingFace safetensors, UQFF veya GGUF adlandırması) mimari rolü,
/// katman indeksini ve varsa MoE uzman numarasını çıkarır.
pub fn classify_tensor_role(name: &str) -> TensorRole {
    let lower = name.to_ascii_lowercase();
    let layer = extract_index_after(&lower, "layers.")
        .or_else(|| extract_index_after(&lower, "blk."))
        .or_else(|| extract_index_after(&lower, "h."))
        .or_else(|| extract_index_after(&lower, "blocks."));

    if lower.ends_with(".format")
        || lower.ends_with(".scale")
        || lower.ends_with(".scales")
        || lower.ends_with(".zero_point")
        || lower.ends_with(".qzeros")
    {
        return TensorRole::QuantMetadata { layer };
    }

    if lower.contains("embed_tokens")
        || lower.contains("token_embd")
        || lower.contains("wte")
        || lower.contains("tok_embeddings")
    {
        return TensorRole::Embedding;
    }
    if lower.starts_with("lm_head") || lower.contains(".lm_head") || lower == "output.weight" {
        return TensorRole::LmHead;
    }
    if lower.contains("norm") {
        return TensorRole::Norm { layer };
    }

    if let Some(layer_idx) = layer {
        if let Some(expert_id) = extract_index_after(&lower, "experts.") {
            return TensorRole::MoeExpert {
                layer: layer_idx,
                expert_id,
            };
        }
        // GGUF paketli 3B MoE uzman tensörleri (blk.L.ffn_{gate,up,down}_exps.weight)
        if lower.contains("_exps") {
            return TensorRole::MoeExpert {
                layer: layer_idx,
                expert_id: 0,
            };
        }
        // GGUF ayrık MoE uzmanları (blk.L.ffn_gate.<E>.weight)
        if let Some(expert_id) = extract_index_after(&lower, "ffn_gate.")
            .or_else(|| extract_index_after(&lower, "ffn_up."))
            .or_else(|| extract_index_after(&lower, "ffn_down."))
        {
            return TensorRole::MoeExpert {
                layer: layer_idx,
                expert_id,
            };
        }
        if lower.contains("self_attn") || lower.contains(".attn") {
            return TensorRole::Attention { layer: layer_idx };
        }
        if lower.ends_with("mlp.gate.weight")
            || lower.contains("mlp.gate.")
            || lower.contains("block_sparse_moe.gate")
            || lower.contains("ffn_gate_inp")
            || lower.contains(".router.")
        {
            return TensorRole::MoeRouter { layer: layer_idx };
        }
        if lower.contains(".mlp.") || lower.contains("feed_forward") || lower.contains(".ffn_") {
            return TensorRole::MlpDense { layer: layer_idx };
        }
    }

    TensorRole::Other
}

fn extract_index_after(haystack: &str, marker: &str) -> Option<usize> {
    let pos = haystack.find(marker)?;
    let rest = &haystack[pos + marker.len()..];
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        None
    } else {
        digits.parse().ok()
    }
}

/// Belleğe sıfır kopyayla (`mmap`) eşlenen tek bir tensör veya ağırlık bloğunun konumu.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerSpan {
    pub name: String,
    pub offset: usize,
    pub len: usize,
    pub dtype: Option<String>,
    pub shape: Vec<usize>,
    pub role: TensorRole,
    /// `.uqff` kapsayıcısından çıkarılan niceleme biçimi (ör. `GGUF`, `HQQ`, `FP8`, `AFQ`, `Unquant`).
    pub uqff_quant_format: Option<String>,
}

/// `PoolTelemetry` alanlarının uygulama ve çekirdek düzeyindeki gerçek anlamını açıklar.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolTelemetrySemantics {
    /// LRU bütçesinin uygulama düzeyinde bir `mmap` çalışma-seti bütçesi olduğunu belirtir
    /// (cgroup/`mlock` gibi kesin fiziksel RAM veya disk kotası değildir).
    pub budget_enforcement: String,
    /// `MADV_WILLNEED`/`MADV_DONTNEED` çağrılarının yalnızca tavsiye niteliğinde çekirdek ipuçları
    /// olduğunu belirtir (global OS sayfa önbelleğinin anında boşaltılacağı garanti edilmez).
    pub madvise_behavior: String,
    /// Fiziksel I/O sayacının tek bir tensöre değil, Linux `/proc/self/io` `read_bytes`
    /// üzerinden süreç geneline (readahead ve eşzamanlı I/O dahil) ait olduğunu belirtir.
    pub physical_io_scope: String,
    /// Mantıksal bayt sayacının havuz önbellek ıskalarında dokunulan tensör/blok dilimi
    /// uzunluklarının toplamı olduğunu belirtir.
    pub logical_bytes_scope: String,
    /// Önbellek tahliye politikasını bildirir (`lfu_aging` — sınırlı yaşlandırılmış census
    /// destekli LFU, yeniden yüklemede popülerliği korur, eşitlikte LRU).
    #[serde(default = "default_eviction_policy")]
    pub eviction_policy: String,
}

impl Default for PoolTelemetrySemantics {
    fn default() -> Self {
        Self {
            budget_enforcement: "application_lru_mmap_working_set_budget".to_string(),
            madvise_behavior: "advisory_kernel_hint".to_string(),
            physical_io_scope: "process_wide_proc_self_io_read_bytes".to_string(),
            logical_bytes_scope: "pool_miss_logical_span_bytes".to_string(),
            eviction_policy: default_eviction_policy(),
        }
    }
}

/// NVMe Sanal RAM havuzu çalışma zamanı telemetrisi.
///
/// Üç metrik kesin olarak birbirinden ayrıdır:
/// 1. `logical_bytes_accessed`: Önbellek ıskalarında (miss) uygulama tarafından erişilen mantıksal tensör/blok baytı.
/// 2. `physical_nvme_read_bytes` / `process_physical_read_bytes`: Linux `/proc/self/io` `read_bytes`
///    farkıyla ölçülen **süreç düzeyindeki** fiziksel depolama okuması (çekirdek readahead ve aynı süreçteki
///    eşzamanlı diğer okumaları da içerir; tek bir tensöre izole değildir).
/// 3. `active_resident_bytes` / `tracked_working_set_bytes`: Havuzun LRU kümesinde takip ettiği
///    uygulama düzeyindeki çalışma-seti baytı (`working_set_budget_bytes` / `quota_bytes` ile sınırlanır;
///    OS RSS veya çekirdek sayfa önbelleği boyutu değildir).
///
/// Geriye dönük API uyumluluğu için mevcut alan adları (`quota_bytes`, `active_resident_bytes`,
/// `physical_nvme_read_bytes`) korunmuştur.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PoolTelemetry {
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub evictions: u64,
    /// Havuzda önbellek ıskası (miss) olduğunda mantıksal olarak erişilen toplam tensör/blok baytı.
    pub logical_bytes_accessed: u64,
    /// Linux `/proc/self/io` `read_bytes` farkıyla gözlemlenen süreç geneli fiziksel disk okuması (bayt).
    /// Geriye dönük uyumluluk alanı; `process_physical_read_bytes` ile aynı değeri taşır.
    pub physical_nvme_read_bytes: u64,
    /// `physical_nvme_read_bytes` alanının süreç düzeyindeki açık eşdeğeri (readahead ve eşzamanlı I/O dahil).
    #[serde(default)]
    pub process_physical_read_bytes: u64,
    /// `/proc/self/io` süreç geneli fiziksel I/O ölçümünün bu platformda/süreçte etkin olup olmadığı.
    pub proc_io_verified: bool,
    /// Kümülatif tahmini işletim sistemi sayfa önbelleği isabet oranı (`0.0..=1.0`).
    /// Süreç geneli `read_bytes` değeri mantıksal erişimi aşarsa (readahead/eşzamanlı I/O) `0.0`'a sıkıştırılır.
    pub page_cache_hit_ratio: Option<f64>,
    /// Uygulamanın LRU kümesinde takip ettiği aktif çalışma-seti baytı (OS RSS değildir).
    /// Geriye dönük uyumluluk alanı; `tracked_working_set_bytes` ile aynı değeri taşır.
    pub active_resident_bytes: u64,
    /// Uygulamanın LRU kümesinde takip ettiği çalışma-seti baytının açık eşdeğeri (OS RSS değildir).
    #[serde(default)]
    pub tracked_working_set_bytes: u64,
    /// Uygulama düzeyindeki LRU `mmap` çalışma-seti bütçesi (kesin fiziksel RAM/disk kotası değildir).
    /// Geriye dönük uyumluluk alanı; `working_set_budget_bytes` ile aynı değeri taşır.
    pub quota_bytes: u64,
    /// Uygulama düzeyindeki LRU `mmap` çalışma-seti bütçesinin açık eşdeğeri.
    #[serde(default)]
    pub working_set_budget_bytes: u64,
    /// Son ıskada mantıksal tensör erişim hızı (MB/s).
    pub last_logical_mb_s: f64,
    /// Son ıskada `/proc/self/io` ile ölçülen süreç geneli fiziksel okuma hızı (MB/s).
    pub last_physical_mb_s: Option<f64>,
    pub total_layers: usize,
    pub resident_layers: usize,
    pub slab_bytes: usize,
    /// Sayaç ve bütçe semantiğini makinece okunabilir biçimde tarif eder.
    #[serde(default)]
    pub semantics: PoolTelemetrySemantics,
}

/// Model ağırlık boyutunun fiziksel VRAM + RAM tahminini aştığı durumda planlanan taşma özeti.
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
/// Linux üzerinde tavsiye niteliğinde `madvise(MADV_WILLNEED / MADV_DONTNEED)` ipuçları veren,
/// süreç düzeyinde `/proc/self/io` gözlemi yapan ve LRU takibiyle uygulama düzeyinde bir `mmap`
/// çalışma-seti bütçesi (`quota_bytes`) uygulayan NVMe Sanal RAM havuzu.
///
/// Not: `quota_bytes` kesin bir fiziksel RAM sınırı (cgroup/`mlock` gibi) veya disk kotası değildir;
/// işletim sistemi sayfa önbelleği kendi reclaim politikasını bağımsız yürütür.
pub struct NvmeVirtualRamPool {
    #[allow(dead_code)]
    file_path: PathBuf,
    mmap: Mmap,
    quota_bytes: u64,
    slab_bytes: usize,
    structured_tensors: bool,
    layers: HashMap<String, LayerSpan>,
    layer_order: Vec<String>,
    lfu: AgingLfuTracker<String>,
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

        // SAFETY: Dosya yalnızca salt-okunur eşlenir; çağıran taraf havuz aktifken
        // dosyanın dışarıdan küçültülmemesini/üzerine yazılmamasını sağlamalıdır.
        let mmap = unsafe { MmapOptions::new().map(&file) }
            .with_context(|| format!("memmap2 eşlemesi başarısız: {}", file_path.display()))?;

        let (layers, layer_order, structured_tensors) = index_file(&mmap, file_path, slab_bytes)?;
        let total_layers = layer_order.len();
        let proc_io_verified = ProcIoStats::read_current().is_some();

        let telemetry = PoolTelemetry {
            quota_bytes,
            working_set_budget_bytes: quota_bytes,
            total_layers,
            slab_bytes,
            proc_io_verified,
            semantics: PoolTelemetrySemantics::default(),
            ..Default::default()
        };

        Ok(Self {
            file_path: file_path.to_path_buf(),
            mmap,
            quota_bytes,
            slab_bytes,
            structured_tensors,
            layers,
            layer_order,
            lfu: AgingLfuTracker::new(DEFAULT_LFU_DECAY_INTERVAL),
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
        if quota_bytes == 0 {
            bail!(
                "Bu model NVMe bütçesi olmadan (--nvme-gb 0) havuz olarak açılamaz. Pozitif bir --nvme-gb değeri belirleyin."
            );
        }
        Self::open_with_chunk_size(file_path, quota_bytes, chunk_size_override)
    }

    /// Dosyanın gerçek `.safetensors`/`.uqff` tensör başlığıyla mı (true) yoksa sabit boyutlu
    /// ham bloklarla mı (false) indekslendiğini döndürür.
    pub fn is_structured_tensors(&self) -> bool {
        self.structured_tensors
    }

    /// Belirli bir dönüştürücü (transformer) katmanına ait tüm tensörleri döndürür.
    pub fn spans_for_layer(&self, layer_idx: usize) -> Vec<&LayerSpan> {
        self.layer_order
            .iter()
            .filter_map(|name| self.layers.get(name))
            .filter(|span| matches_layer_idx(&span.role, layer_idx))
            .collect()
    }

    /// Belirli bir katman ve MoE uzman numarasına ait tensörleri döndürür.
    pub fn spans_for_expert(&self, layer_idx: usize, expert_id: usize) -> Vec<&LayerSpan> {
        self.layer_order
            .iter()
            .filter_map(|name| self.layers.get(name))
            .filter(|span| {
                span.role
                    == TensorRole::MoeExpert {
                        layer: layer_idx,
                        expert_id,
                    }
            })
            .collect()
    }

    /// İndekslenen tensörler içindeki benzersiz MoE uzman sayısını döndürür.
    pub fn moe_expert_count(&self) -> usize {
        self.layers
            .values()
            .filter_map(|span| match span.role {
                TensorRole::MoeExpert { expert_id, .. } => Some(expert_id),
                _ => None,
            })
            .collect::<HashSet<_>>()
            .len()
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

    /// `read_layer()` üzerinden alınan sıfır kopyalı `mmap` dilimini doğrudan `candle_core::Tensor`
    /// olarak materyalize eder.
    pub fn read_tensor(
        &mut self,
        tensor_name: &str,
        target_dtype: Option<DType>,
        device: &Device,
    ) -> Result<Tensor> {
        let span = self
            .layers
            .get(tensor_name)
            .cloned()
            .with_context(|| format!("Tensör bulunamadı: {tensor_name}"))?;
        let src_dtype = parse_candle_dtype(span.dtype.as_deref())?;
        let slice = self.read_layer(tensor_name)?;
        let tensor = Tensor::from_raw_buffer(slice, src_dtype, &span.shape, device)
            .with_context(|| format!("Candle tensörü oluşturulamadı: {tensor_name}"))?;
        if let Some(dt) = target_dtype
            && dt != src_dtype
        {
            return tensor
                .to_dtype(dt)
                .with_context(|| format!("Tensör dtype dönüşümü başarısız: {tensor_name}"));
        }
        Ok(tensor)
    }

    /// Verilen katman listesini `MADV_WILLNEED` ile önceden önbelleğe alır.
    /// İade değeri mantıksal olarak yeni erişilen toplam bayt sayısıdır.
    pub fn prefetch_layers(&mut self, layer_names: &[&str]) -> Result<u64> {
        let before = self.telemetry.logical_bytes_accessed;
        for name in layer_names {
            if let Some(span) = self.layers.get(*name).cloned() {
                self.touch_or_load(&span)?;
            }
        }
        Ok(self.telemetry.logical_bytes_accessed - before)
    }

    /// Havuzdaki ilk `max_layers` katmanı kota sınırına sığdığı sürece ön-getirir.
    pub fn prefetch_hot_prefix(&mut self, max_layers: usize) -> Result<u64> {
        let before = self.telemetry.logical_bytes_accessed;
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
        Ok(self.telemetry.logical_bytes_accessed - before)
    }

    /// Belirli bir katmanı LFU+Aging kümesinden çıkarır ve Linux'ta `MADV_DONTNEED` tavsiye ipucu gönderir.
    /// Not: Bu çağrı global OS sayfa önbelleğinin anında boşaltılacağını garanti etmez.
    pub fn evict_layer(&mut self, layer_name: &str) -> bool {
        if !self.lfu.remove_resident(&layer_name.to_string()) {
            return false;
        }
        if let Some(span) = self.layers.get(layer_name) {
            advise_range(&self.mmap, span.offset, span.len, AdviseKind::DontNeed);
            self.resident_bytes = self.resident_bytes.saturating_sub(span.len as u64);
        }
        self.telemetry.evictions += 1;
        self.sync_telemetry();
        true
    }

    /// LFU+Aging kümesindeki tüm katmanları çıkarır ve her aralık için `MADV_DONTNEED` tavsiye ipucu gönderir.
    /// Popülerlik sayımı (`census`) sıcak başlatma için korunur.
    pub fn evict_all(&mut self) {
        let names: Vec<String> = self.lfu.resident_keys().cloned().collect();
        self.lfu.clear_resident();
        for name in names {
            if let Some(span) = self.layers.get(&name) {
                advise_range(&self.mmap, span.offset, span.len, AdviseKind::DontNeed);
                self.resident_bytes = self.resident_bytes.saturating_sub(span.len as u64);
                self.telemetry.evictions += 1;
            }
        }
        self.sync_telemetry();
    }

    /// Pulsar tarzı popülerlik sayımına göre en sık erişilen `limit` katmanı döndürür.
    pub fn hot_census(&self, limit: usize) -> Vec<(String, u64)> {
        self.lfu.top_census(limit)
    }

    #[cfg(test)]
    pub(crate) fn set_lfu_decay_interval(&mut self, interval: u64) {
        self.lfu.set_decay_interval(interval);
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
                "Katman boyutu ({span_bytes} B) uygulama düzeyindeki mmap çalışma-seti bütçesini ({} B) aşıyor: {}",
                self.quota_bytes,
                span.name
            );
        }

        if self.lfu.contains(&span.name) {
            self.telemetry.cache_hits += 1;
            self.lfu.record_access(span.name.clone());
            self.sync_telemetry();
            return Ok(());
        }

        while self.resident_bytes.saturating_add(span_bytes) > self.quota_bytes {
            let Some(victim) = self.lfu.select_victim() else {
                break;
            };
            if self.lfu.remove_resident(&victim)
                && let Some(v_span) = self.layers.get(&victim)
            {
                advise_range(&self.mmap, v_span.offset, v_span.len, AdviseKind::DontNeed);
                self.resident_bytes = self.resident_bytes.saturating_sub(v_span.len as u64);
                self.telemetry.evictions += 1;
            }
        }

        let io_before = ProcIoStats::read_current();
        let start = Instant::now();
        advise_range(&self.mmap, span.offset, span.len, AdviseKind::WillNeed);

        if span.len > 0
            && let Some(slice) = self.mmap.get(span.offset..span.offset + span.len)
        {
            touch_pages(slice);
        }

        let elapsed = start.elapsed();
        let io_after = ProcIoStats::read_current();
        record_miss_telemetry(
            &mut self.telemetry,
            span_bytes,
            elapsed,
            io_before,
            io_after,
        );

        self.lfu.insert_resident(span.name.clone());
        self.resident_bytes = self.resident_bytes.saturating_add(span_bytes);
        self.sync_telemetry();

        Ok(())
    }

    fn sync_telemetry(&mut self) {
        self.telemetry.active_resident_bytes = self.resident_bytes;
        self.telemetry.tracked_working_set_bytes = self.resident_bytes;
        self.telemetry.working_set_budget_bytes = self.quota_bytes;
        self.telemetry.resident_layers = self.lfu.len();
    }
}

fn touch_pages(slice: &[u8]) {
    let mut acc = 0u8;
    let step = 4096.min(slice.len()).max(1);
    let mut i = 0usize;
    while i < slice.len() {
        acc = acc.wrapping_add(slice[i]);
        i += step;
    }
    std::hint::black_box(acc);
}

/// Cache miss sonrasında mantıksal erişim ve süreç düzeyindeki `/proc/self/io` `read_bytes`
/// sayaçlarını günceller (uygulamanın takip ettiği LRU çalışma-seti baytını değiştirmez).
fn record_miss_telemetry(
    tel: &mut PoolTelemetry,
    span_bytes: u64,
    elapsed: std::time::Duration,
    io_before: Option<ProcIoStats>,
    io_after: Option<ProcIoStats>,
) {
    tel.cache_misses += 1;
    tel.logical_bytes_accessed = tel.logical_bytes_accessed.saturating_add(span_bytes);

    let secs = elapsed.as_secs_f64();
    if secs > 0.0 {
        tel.last_logical_mb_s = (span_bytes as f64 / BYTES_PER_MB) / secs;
    }

    if let (Some(b), Some(a)) = (io_before, io_after) {
        let delta = ProcIoDelta::compute(b, a, span_bytes, elapsed);
        tel.proc_io_verified = true;
        tel.physical_nvme_read_bytes = tel
            .physical_nvme_read_bytes
            .saturating_add(delta.physical_read_bytes);
        tel.process_physical_read_bytes = tel.physical_nvme_read_bytes;
        tel.last_physical_mb_s = Some(delta.physical_throughput_mb_s);

        if tel.logical_bytes_accessed > 0 {
            let cached = tel
                .logical_bytes_accessed
                .saturating_sub(tel.process_physical_read_bytes);
            tel.page_cache_hit_ratio =
                Some((cached as f64 / tel.logical_bytes_accessed as f64).clamp(0.0, 1.0));
        }
    }
}

fn matches_layer_idx(role: &TensorRole, target: usize) -> bool {
    matches!(
        *role,
        TensorRole::Norm { layer: Some(l) }
            | TensorRole::Attention { layer: l }
            | TensorRole::MlpDense { layer: l }
            | TensorRole::MoeRouter { layer: l }
            | TensorRole::MoeExpert { layer: l, .. }
            | TensorRole::QuantMetadata { layer: Some(l) }
            if l == target
    )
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

/// UQFF `*.format` skaler tensöründen `QuantizedSerdeType` etiketini çözer.
fn decode_uqff_quant_tag(raw_bytes: &[u8]) -> Option<String> {
    let tag = match raw_bytes.len() {
        1 => raw_bytes[0] as u32,
        4 => u32::from_le_bytes(raw_bytes.try_into().ok()?),
        8 => u64::from_le_bytes(raw_bytes.try_into().ok()?) as u32,
        _ => return None,
    };
    let label = match tag {
        0 => "GGUF",
        1 => "Unquant",
        2 => "HQQ",
        3 => "FP8",
        4 => "AFQ",
        5 => "MXFP4",
        other => return Some(format!("UQFF-Type({other})")),
    };
    Some(label.to_string())
}

/// `.safetensors` ve safetensors kapsayıcılı `.uqff` dosyalarının gerçek tensör başlıklarını
/// ayrıştırır. Yalnızca geçerli bir safetensors/UQFF başlığı bulunamazsa sabit `slab_bytes`
/// bloklarına düşer.
fn index_file(
    mmap: &Mmap,
    file_path: &Path,
    slab_bytes: usize,
) -> Result<(HashMap<String, LayerSpan>, Vec<String>, bool)> {
    let is_gguf_ext = file_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"));
    let is_uqff_ext = file_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("uqff"));
    let is_st_ext = file_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"));

    // GGUF (Q4_K_M, Q8_0, F16, F32 vb.) sıfır kopyalı tensör başlık ayrıştırıcısı.
    if mmap.starts_with(b"GGUF") || is_gguf_ext {
        let mut cursor = Cursor::new(&mmap[..]);
        match gguf_file::Content::read(&mut cursor) {
            Ok(content) => {
                let mut spans: Vec<LayerSpan> = content
                    .tensor_infos
                    .into_iter()
                    .filter_map(|(name, info)| {
                        let elem_count = info.shape.elem_count();
                        let block_size = info.ggml_dtype.block_size();
                        if block_size == 0 || !elem_count.is_multiple_of(block_size) {
                            return None;
                        }
                        let size_in_bytes = (elem_count / block_size) * info.ggml_dtype.type_size();
                        let offset =
                            usize::try_from(content.tensor_data_offset.checked_add(info.offset)?)
                                .ok()?;
                        if offset.checked_add(size_in_bytes)? > mmap.len() {
                            return None;
                        }
                        let dtype_label = format!("GGUF:{:?}", info.ggml_dtype);
                        let role = classify_tensor_role(&name);
                        Some(LayerSpan {
                            name,
                            offset,
                            len: size_in_bytes,
                            dtype: Some(dtype_label),
                            shape: info.shape.dims().to_vec(),
                            role,
                            uqff_quant_format: Some(format!("{:?}", info.ggml_dtype)),
                        })
                    })
                    .collect();

                spans.sort_by_key(|s| (s.offset, s.name.clone()));

                let mut map = HashMap::with_capacity(spans.len());
                let mut order = Vec::with_capacity(spans.len());
                for span in spans {
                    order.push(span.name.clone());
                    map.insert(span.name.clone(), span);
                }
                return Ok((map, order, true));
            }
            Err(err) => {
                let is_unsupported_ggml_dtype = mmap.starts_with(b"GGUF")
                    && err
                        .to_string()
                        .to_ascii_lowercase()
                        .contains("unknown dtype");
                if is_unsupported_ggml_dtype {
                    eprintln!(
                        "[VeloceRS NVMe Pool] '{}' yeni bir GGML niceleme tipi ({err}) içeriyor (ör. MXFP4 / dtype 39); \
                         ham {slab_bytes} B blok (slab) akışına düşülüyor (llama-server tensörleri yerel olarak okur).",
                        file_path.display()
                    );
                } else {
                    return Err(err).with_context(|| {
                        format!("GGUF üst verisi okunamadı: {}", file_path.display())
                    });
                }
            }
        }
    }

    // Hem `.safetensors` hem de `mistral.rs` `.uqff` dosyaları safetensors kapsayıcı başlığı taşır.
    if let Ok((header_len, metadata)) = SafeTensors::read_metadata(mmap) {
        let data_base = 8usize
            .checked_add(header_len)
            .context("Safetensors/UQFF başlık boyutu taşması")?;

        let raw_tensors = metadata.tensors();

        // UQFF `*.format` yardımcı tensörlerinden her ağırlık için niceleme biçimini topla.
        let mut format_hints: HashMap<String, String> = HashMap::new();
        for (name, info) in &raw_tensors {
            if let Some(stem) = name.strip_suffix(".format") {
                let (s, e) = info.data_offsets;
                if let Some(slice) = mmap.get(data_base + s..data_base + e)
                    && let Some(fmt_label) = decode_uqff_quant_tag(slice)
                {
                    format_hints.insert(stem.to_string(), fmt_label);
                }
            }
        }

        let mut spans: Vec<LayerSpan> = raw_tensors
            .into_iter()
            .map(|(name, info)| {
                let (start, end) = info.data_offsets;
                let dtype_str = format!("{:?}", info.dtype);
                let role = classify_tensor_role(&name);
                let uqff_quant_format = format_hints.get(&name).cloned().or_else(|| {
                    if is_uqff_ext
                        && dtype_str == "U8"
                        && !matches!(role, TensorRole::QuantMetadata { .. })
                    {
                        Some("UQFF-Quantized".to_string())
                    } else {
                        None
                    }
                });

                LayerSpan {
                    name,
                    offset: data_base + start,
                    len: end.saturating_sub(start),
                    dtype: Some(dtype_str),
                    shape: info.shape.clone(),
                    role,
                    uqff_quant_format,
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
        return Ok((map, order, true));
    }

    if is_st_ext {
        bail!("Safetensors üst verisi okunamadı: {}", file_path.display());
    }

    // Geçerli safetensors/UQFF başlığı olmayan ham ağırlık dosyaları için sabit blok indeksi.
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
                role: TensorRole::RawChunk,
                uqff_quant_format: None,
            },
        );
        offset += len;
        idx += 1;
    }

    Ok((map, order, false))
}

#[derive(Clone, Copy)]
enum AdviseKind {
    WillNeed,
    DontNeed,
}

/// Linux üzerinde tavsiye niteliğinde (advisory) `madvise` ipucu gönderir.
/// `MADV_WILLNEED` ön-okuma ipucu verir; `MADV_DONTNEED` süreç sayfa tablosu eşlemesini
/// düşürmeyi ister ancak global OS sayfa önbelleğinin anında boşaltılacağını garanti etmez.
/// Linux dışı platformlarda no-op'tur.
#[cfg(target_os = "linux")]
fn advise_range(mmap: &Mmap, offset: usize, len: usize, kind: AdviseKind) {
    if len == 0 || mmap.is_empty() {
        return;
    }

    // SAFETY: sysconf(_SC_PAGESIZE) yalnızca sistem sayfa boyutunu sorgular.
    let raw_page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let page_size = if raw_page > 0 {
        raw_page as usize
    } else {
        4096
    };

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

/// GGUF `GGUF:<Variant>` dtype etiketini `candle_core::quantized::GgmlDType` karşılığına çevirir.
pub fn parse_ggml_dtype(dtype_str: Option<&str>) -> Option<GgmlDType> {
    let raw = dtype_str?.strip_prefix("GGUF:")?;
    match raw {
        "F32" => Some(GgmlDType::F32),
        "F16" => Some(GgmlDType::F16),
        "BF16" => Some(GgmlDType::BF16),
        "Q4_0" => Some(GgmlDType::Q4_0),
        "Q4_1" => Some(GgmlDType::Q4_1),
        "Q5_0" => Some(GgmlDType::Q5_0),
        "Q5_1" => Some(GgmlDType::Q5_1),
        "Q8_0" => Some(GgmlDType::Q8_0),
        "Q8_1" => Some(GgmlDType::Q8_1),
        "Q2K" => Some(GgmlDType::Q2K),
        "Q3K" => Some(GgmlDType::Q3K),
        "Q4K" => Some(GgmlDType::Q4K),
        "Q5K" => Some(GgmlDType::Q5K),
        "Q6K" => Some(GgmlDType::Q6K),
        "Q8K" => Some(GgmlDType::Q8K),
        _ => None,
    }
}

/// Safetensors dtype adını `candle_core::DType` karşılığına çevirir.
pub fn parse_candle_dtype(dtype_str: Option<&str>) -> Result<DType> {
    match dtype_str {
        Some("F32") => Ok(DType::F32),
        Some("F16") => Ok(DType::F16),
        Some("BF16") => Ok(DType::BF16),
        Some("F64") => Ok(DType::F64),
        Some("U8") => Ok(DType::U8),
        Some("U32") => Ok(DType::U32),
        Some("I64") => Ok(DType::I64),
        Some(other) => bail!("Desteklenmeyen safetensors veri tipi: {other}"),
        None => bail!("Tensör veri tipi (dtype) üst verisi eksik"),
    }
}

fn device_cache_tag(device: &Device) -> &'static str {
    match device {
        Device::Cpu => "cpu",
        Device::Cuda(_) => "cuda",
        Device::Metal(_) => "metal",
    }
}

struct MappedShard {
    mmap: Mmap,
    layers: HashMap<String, LayerSpan>,
}

/// Çok parçalı (`model-00001-of-0000N.safetensors`, `*.uqff` + `residual.safetensors`) veya
/// tek dosyalı ağırlık depolarını tek bir global uygulama-düzeyi LRU `mmap` çalışma-seti bütçesi,
/// tavsiye niteliğinde `madvise` ipuçları ve süreç geneli `/proc/self/io` gözlemi altında yöneten
/// NVMe Sanal RAM havuzu.
///
/// Not: `quota_bytes` kesin bir fiziksel RAM/disk sınırı değildir; OS RSS ve sayfa önbelleği
/// Verilen model dosyasının veya dizinindeki tüm ağırlık parçalarının toplam bayt boyutunu ölçer.
pub fn measure_model_weight_bytes(model_path: &Path) -> Result<u64> {
    let shards = discover_weight_shards(model_path)?;
    let mut total = 0u64;
    for path in shards {
        let meta = std::fs::metadata(&path)
            .with_context(|| format!("Model parçası boyutu okunamadı: {}", path.display()))?;
        total = total.saturating_add(meta.len());
    }
    Ok(total)
}

/// Statik planlayıcı ve uzak GGUF analizörüyle aynı tek-GPU ve güvenlik payı kurallarıyla
/// hesaplanan kullanılabilir fiziksel RAM+VRAM bütçesi.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhysicalMemoryBudget {
    pub usable_ram_bytes: u64,
    pub usable_vram_bytes: u64,
    pub total_usable_bytes: u64,
}

impl PhysicalMemoryBudget {
    pub const fn zero() -> Self {
        Self {
            usable_ram_bytes: 0,
            usable_vram_bytes: 0,
            total_usable_bytes: 0,
        }
    }
}

/// `--nvme-gb 0` ve spillover hesapları için kullanılabilir RAM/VRAM bütçesini hesaplar.
/// - `plan` verilmişse statik planlayıcının güvenlik payı düşülmüş bütçesini kullanır.
/// - Çoklu GPU VRAM'i birleştirilmez; sürücüsüz/desteklenmeyen GPU'lar ve ölçülmemiş boş VRAM
///   (`free_vram_measured == Some(false)`) `0` bayt kabul edilir (toplam VRAM'e sessiz düşülmez).
/// - RAM ölçümü eksikse sessizce `total_bytes`'a düşmek yerine açık hata döndürür.
pub fn compute_usable_physical_budget(
    mem: Option<&MemoryInfo>,
    gpus: &[GpuInfo],
    plan: Option<&AllocationPlan>,
) -> Result<PhysicalMemoryBudget> {
    if let Some(p) = plan {
        let usable_vram_bytes = (p.summary.vram_budget_gib.max(0.0) * BYTES_PER_GIB) as u64;
        let usable_ram_bytes = (p.summary.ram_budget_gib.max(0.0) * BYTES_PER_GIB) as u64;
        return Ok(PhysicalMemoryBudget {
            usable_ram_bytes,
            usable_vram_bytes,
            total_usable_bytes: usable_ram_bytes.saturating_add(usable_vram_bytes),
        });
    }

    let Some(mem) = mem else {
        bail!(
            "Kullanılabilir sistem RAM miktarı ölçülemedi; güvenlik nedeniyle --nvme-gb 0 sığma kontrolü geçilemedi."
        );
    };
    if mem.total_bytes == 0 || (mem.available_bytes == 0 && mem.used_bytes == 0) {
        bail!(
            "Kullanılabilir sistem RAM miktarı eksik veya sıfır olarak bildirildi; güvenlik nedeniyle --nvme-gb 0 sığma kontrolü geçilemedi."
        );
    }

    let ram_safety_margin =
        ((mem.available_bytes as f64 * 0.20) as u64).max((2.0 * BYTES_PER_GIB) as u64);
    let usable_ram_bytes = mem.available_bytes.saturating_sub(ram_safety_margin);

    let gpu_sel = select_usable_gpu_from_slice(gpus);
    let usable_vram_bytes = if gpu_sel.eligible_gpu_count > 0 {
        let free = gpu_sel.free_vram_bytes.unwrap_or(0);
        if free == 0 {
            0
        } else {
            let vram_overhead = if gpu_sel.total_vram_bytes <= (6.5 * BYTES_PER_GIB) as u64 {
                (1.2 * BYTES_PER_GIB) as u64
            } else {
                (1.5 * BYTES_PER_GIB) as u64
            };
            free.saturating_sub(vram_overhead)
        }
    } else {
        0
    };

    Ok(PhysicalMemoryBudget {
        usable_ram_bytes,
        usable_vram_bytes,
        total_usable_bytes: usable_ram_bytes.saturating_add(usable_vram_bytes),
    })
}

/// Canlı sistem belleği ve tek kullanılabilir CUDA GPU üzerinden güvenli fiziksel RAM+VRAM
/// bütçesini hesaplar.
pub fn detect_safe_physical_budget(plan: Option<&AllocationPlan>) -> Result<PhysicalMemoryBudget> {
    if plan.is_some() {
        return compute_usable_physical_budget(None, &[], plan);
    }
    let mem = detect_cpu_and_memory().ok().map(|(_, m)| m);
    let (gpus, _) = detect_gpus();
    compute_usable_physical_budget(mem.as_ref(), &gpus, None)
}

/// Spillover telemetrisi için güvenli fiziksel RAM+VRAM bütçesini bayt cinsinden döndürür.
/// Ölçüm başarısız olursa `0` döner (hata fırlatmaz).
pub fn detect_physical_vram_plus_ram_bytes(plan: Option<&AllocationPlan>) -> u64 {
    detect_safe_physical_budget(plan)
        .map(|b| b.total_usable_bytes)
        .unwrap_or(0)
}

/// Model ağırlık boyutuna ek olarak KV-Cache, aktivasyon ve motor çalışma alanı için gereken
/// muhafazakâr toplam bellek miktarını tahmin eder.
pub fn required_runtime_memory_bytes_for_model(model_bytes: u64) -> u64 {
    let pct_margin = (model_bytes as f64 * 0.15) as u64;
    let runtime_overhead = if model_bytes >= 64 * 1024 * 1024 {
        pct_margin.max(512 * 1024 * 1024)
    } else {
        pct_margin
    };
    model_bytes.saturating_add(runtime_overhead)
}

/// `--nvme-gb 0` ile NVMe çalışma-seti katmanı kapalıyken modelin KV-Cache/aktivasyon/runtime
/// tamponuyla birlikte güvenli fiziksel RAM+VRAM bütçesine sığıp sığmadığını doğrular.
pub fn ensure_model_fits_without_nvme_budget(
    model_path: &Path,
    physical_vram_plus_ram_bytes: u64,
) -> Result<u64> {
    let model_bytes = measure_model_weight_bytes(model_path)?;
    let required_bytes = required_runtime_memory_bytes_for_model(model_bytes);
    if physical_vram_plus_ram_bytes == 0 || required_bytes > physical_vram_plus_ram_bytes {
        bail!(
            "Bu model ({:.2} GiB ağırlık, KV-Cache/runtime payıyla ~{:.2} GiB gereken) kullanılabilir güvenli fiziksel RAM+VRAM bütçesine ({:.2} GiB) sığmadığı için NVMe bütçesi olmadan (--nvme-gb 0) yüklenemez. Pozitif bir --nvme-gb değeri belirleyin.",
            model_bytes as f64 / BYTES_PER_GIB,
            required_bytes as f64 / BYTES_PER_GIB,
            physical_vram_plus_ram_bytes as f64 / BYTES_PER_GIB
        );
    }
    Ok(model_bytes)
}

/// çekirdek tarafından bağımsız yönetilir.
pub struct ShardedNvmePool {
    shards: Vec<MappedShard>,
    tensor_to_shard: HashMap<String, usize>,
    tensor_order: Vec<String>,
    /// Paketli 3B GGUF MoE uzman dilimleri (`tensor#expert_E` -> `(shard_idx, offset, len)`)
    packed_spans: HashMap<String, (usize, usize, usize)>,
    quota_bytes: u64,
    /// `true` olduğunda (`--nvme-gb 0`), model fiziksel RAM+VRAM'e sığdığı için NVMe
    /// çalışma-seti katmanı tahliyesi yapılmaz.
    nvme_streaming_disabled: bool,
    slab_bytes: usize,
    lfu: AgingLfuTracker<String>,
    resident_bytes: u64,
    /// `AVX-512_VNNI` repacked karolarını (`OnceLock<PackedX86>`) tokenlar arasında koruyan
    /// RAM sınırlı `QMatMul` LFU+Aging önbelleği.
    qmatmul_cache: HashMap<(String, &'static str), (QMatMul, u64)>,
    qmatmul_lfu: AgingLfuTracker<(String, &'static str)>,
    qmatmul_cache_bytes: u64,
    qmatmul_cache_budget: u64,
    telemetry: PoolTelemetry,
}

#[allow(dead_code)]
impl ShardedNvmePool {
    /// Bir `.safetensors`/`.uqff` dosyasını ya da HuggingFace model dizinini (tekil veya çok parçalı)
    /// sıfır kopyalı olarak eşler.
    pub fn open(
        model_path: &Path,
        quota_bytes: u64,
        chunk_size_override: Option<usize>,
    ) -> Result<Self> {
        let cache = if chunk_size_override.is_none() {
            Some(ProfileCache::load_default())
        } else {
            None
        };
        Self::open_with_cache(model_path, quota_bytes, chunk_size_override, cache.as_ref())
    }

    pub fn open_with_cache(
        model_path: &Path,
        quota_bytes: u64,
        chunk_size_override: Option<usize>,
        cache: Option<&ProfileCache>,
    ) -> Result<Self> {
        Self::open_internal(model_path, quota_bytes, false, chunk_size_override, cache)
    }

    /// Model fiziksel RAM+VRAM bütçesine sığdığında (`--nvme-gb 0`) NVMe çalışma-seti tahliyesi
    /// olmadan salt-okunur shard eşlemesi açar.
    pub fn open_without_nvme_budget(
        model_path: &Path,
        chunk_size_override: Option<usize>,
        cache: Option<&ProfileCache>,
    ) -> Result<Self> {
        Self::open_internal(model_path, 0, true, chunk_size_override, cache)
    }

    fn open_internal(
        model_path: &Path,
        quota_bytes: u64,
        nvme_streaming_disabled: bool,
        chunk_size_override: Option<usize>,
        cache: Option<&ProfileCache>,
    ) -> Result<Self> {
        if !nvme_streaming_disabled && quota_bytes == 0 {
            bail!("ShardedNvmePool kotası 0 bayttan büyük olmalıdır.");
        }

        let shard_paths = discover_weight_shards(model_path)?;
        let slab_bytes = resolve_slab_bytes(&shard_paths[0], chunk_size_override, cache)?;

        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut tensor_to_shard = HashMap::new();
        let mut tensor_order = Vec::new();

        for (shard_idx, path) in shard_paths.iter().enumerate() {
            let file = File::open(path)
                .with_context(|| format!("Ağırlık parçası açılamadı: {}", path.display()))?;
            if !file
                .metadata()
                .with_context(|| format!("Ağırlık parçası metadata okunamadı: {}", path.display()))?
                .file_type()
                .is_file()
            {
                bail!(
                    "Güvenlik politikası: ağırlık parçası normal bir dosya olmalıdır: {}",
                    path.display()
                );
            }
            // SAFETY: Model ağırlık dosyaları yalnızca salt-okunur eşlenir.
            let mmap = unsafe { MmapOptions::new().map(&file) }
                .with_context(|| format!("memmap2 eşlemesi başarısız: {}", path.display()))?;
            let (layers, order, _structured) = index_file(&mmap, path, slab_bytes)?;
            for name in order {
                tensor_to_shard.insert(name.clone(), shard_idx);
                tensor_order.push(name);
            }
            shards.push(MappedShard { mmap, layers });
        }

        let telemetry = PoolTelemetry {
            quota_bytes,
            working_set_budget_bytes: quota_bytes,
            total_layers: tensor_order.len(),
            slab_bytes,
            proc_io_verified: ProcIoStats::read_current().is_some(),
            semantics: PoolTelemetrySemantics::default(),
            ..Default::default()
        };

        let available_ram = crate::profiler::system::detect_cpu_and_memory()
            .map(|(_, m)| m.available_bytes)
            .unwrap_or(8 * 1024 * 1024 * 1024);
        // `candle-core` x86 TileQ4K yeniden paketlemesi Q4_K boyutunu ~2.1x büyüttüğü için
        // ham QMatMul önbellek bütçesi boş RAM'in 1/3'ü ile sınırlandırılır.
        let qmatmul_cache_budget = if nvme_streaming_disabled {
            available_ram / 3
        } else {
            (available_ram / 3).min(quota_bytes)
        };

        Ok(Self {
            shards,
            tensor_to_shard,
            tensor_order,
            packed_spans: HashMap::new(),
            quota_bytes,
            nvme_streaming_disabled,
            slab_bytes,
            lfu: AgingLfuTracker::new(DEFAULT_LFU_DECAY_INTERVAL),
            resident_bytes: 0,
            qmatmul_cache: HashMap::new(),
            qmatmul_lfu: AgingLfuTracker::new(DEFAULT_LFU_DECAY_INTERVAL),
            qmatmul_cache_bytes: 0,
            qmatmul_cache_budget,
            telemetry,
        })
    }

    pub fn contains_tensor(&self, name: &str) -> bool {
        self.tensor_to_shard.contains_key(name)
    }

    pub fn tensor_names(&self) -> &[String] {
        &self.tensor_order
    }

    pub fn layer_info(&self, name: &str) -> Option<&LayerSpan> {
        let &shard_idx = self.tensor_to_shard.get(name)?;
        self.shards[shard_idx].layers.get(name)
    }

    pub fn total_model_bytes(&self) -> u64 {
        self.shards.iter().map(|s| s.mmap.len() as u64).sum()
    }

    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    /// Havuzdaki ağırlıkların GGUF formatında olup olmadığını döndürür.
    pub fn is_gguf(&self) -> bool {
        self.shards.iter().any(|s| s.mmap.starts_with(b"GGUF"))
    }

    /// İlk GGUF parçasının üst veri başlığını (`Content`) sıfır kopyalı `mmap` üzerinden okur.
    pub fn read_gguf_content(&self) -> Result<Option<gguf_file::Content>> {
        let Some(shard) = self.shards.iter().find(|s| s.mmap.starts_with(b"GGUF")) else {
            return Ok(None);
        };
        let mut cursor = Cursor::new(&shard.mmap[..]);
        let content = gguf_file::Content::read(&mut cursor)
            .context("GGUF başlığı mmap üzerinden ayrıştırılamadı")?;
        Ok(Some(content))
    }

    pub fn telemetry(&self) -> PoolTelemetry {
        self.telemetry.clone()
    }

    pub fn compute_spillover(&self, physical_vram_plus_ram_bytes: u64) -> SpilloverSummary {
        let total_model_bytes = self.total_model_bytes();
        let nvme_spillover_bytes = total_model_bytes.saturating_sub(physical_vram_plus_ram_bytes);

        let mut spillover_layer_count = 0usize;
        if nvme_spillover_bytes > 0 {
            let mut covered = 0u64;
            for name in self.tensor_order.iter().rev() {
                if covered >= nvme_spillover_bytes {
                    break;
                }
                if let Some(&shard_idx) = self.tensor_to_shard.get(name)
                    && let Some(span) = self.shards[shard_idx].layers.get(name)
                {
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
            total_layer_count: self.tensor_order.len(),
            slab_bytes: self.slab_bytes,
        }
    }

    /// Belirtilen tensör listesini `MADV_WILLNEED` ile önceden önbelleğe alır.
    pub fn prefetch_layers(&mut self, names: &[&str]) -> Result<u64> {
        let before = self.telemetry.logical_bytes_accessed;
        for name in names {
            let Some(&shard_idx) = self.tensor_to_shard.get(*name) else {
                continue;
            };
            let Some(span) = self.shards[shard_idx].layers.get(*name).cloned() else {
                continue;
            };
            if self.nvme_streaming_disabled || (span.len as u64) <= self.quota_bytes {
                self.touch_or_load(shard_idx, &span)?;
            }
        }
        Ok(self.telemetry.logical_bytes_accessed - before)
    }

    /// Belirli bir katman önekiyle başlayan (ör. `model.layers.4.`) tüm tensörleri
    /// `prefetch_layers()` üzerinden `MADV_WILLNEED` ile ön-getirir.
    pub fn prefetch_prefix(&mut self, prefix: &str) -> Result<u64> {
        let matching: Vec<String> = self
            .tensor_order
            .iter()
            .filter(|name| name.starts_with(prefix))
            .cloned()
            .collect();
        let refs: Vec<&str> = matching.iter().map(String::as_str).collect();
        self.prefetch_layers(&refs)
    }

    /// Pulsar tarzı popülerlik sayımına göre en sık kullanılan `limit` tensör/uzman anahtarını döndürür.
    pub fn hot_expert_census(&self, limit: usize) -> Vec<(String, u64)> {
        self.lfu.top_census(limit)
    }

    #[cfg(test)]
    pub(crate) fn set_lfu_decay_interval(&mut self, interval: u64) {
        self.lfu.set_decay_interval(interval);
        self.qmatmul_lfu.set_decay_interval(interval);
    }

    /// Belirli bir katman önekiyle başlayan tensörleri LFU+Aging kümesinden çıkarır ve Linux'ta
    /// `MADV_DONTNEED` tavsiye ipucu gönderir (global sayfa önbelleği tahliyesi garanti edilmez).
    pub fn evict_prefix(&mut self, prefix: &str) {
        let matching: Vec<String> = self
            .lfu
            .resident_keys()
            .filter(|name| name.starts_with(prefix))
            .cloned()
            .collect();
        for name in matching {
            self.evict_tensor(&name);
        }
    }

    pub fn evict_tensor(&mut self, name: &str) -> bool {
        if !self.lfu.remove_resident(&name.to_string()) {
            return false;
        }
        self.drop_cached_qmatmul_for_key(name);
        if let Some((shard_idx, offset, len)) = self.packed_spans.get(name).copied() {
            advise_range(
                &self.shards[shard_idx].mmap,
                offset,
                len,
                AdviseKind::DontNeed,
            );
            self.resident_bytes = self.resident_bytes.saturating_sub(len as u64);
        } else if let Some(&shard_idx) = self.tensor_to_shard.get(name)
            && let Some(span) = self.shards[shard_idx].layers.get(name)
        {
            advise_range(
                &self.shards[shard_idx].mmap,
                span.offset,
                span.len,
                AdviseKind::DontNeed,
            );
            self.resident_bytes = self.resident_bytes.saturating_sub(span.len as u64);
        }
        self.telemetry.evictions += 1;
        self.sync_telemetry();
        true
    }

    fn get_cached_qmatmul(&mut self, logical_key: &str, device: &Device) -> Option<QMatMul> {
        let tag = device_cache_tag(device);
        let key = (logical_key.to_string(), tag);
        let qm = self.qmatmul_cache.get(&key).map(|(qm, _)| qm.clone())?;
        self.qmatmul_lfu.record_access(key);
        Some(qm)
    }

    fn insert_cached_qmatmul(
        &mut self,
        logical_key: String,
        device: &Device,
        qm: QMatMul,
        raw_bytes: u64,
    ) {
        if raw_bytes == 0 || raw_bytes > self.qmatmul_cache_budget {
            return;
        }
        let key = (logical_key, device_cache_tag(device));
        if let Some((_, old_bytes)) = self.qmatmul_cache.remove(&key) {
            self.qmatmul_cache_bytes = self.qmatmul_cache_bytes.saturating_sub(old_bytes);
            self.qmatmul_lfu.remove_resident(&key);
        }
        while self.qmatmul_cache_bytes.saturating_add(raw_bytes) > self.qmatmul_cache_budget {
            let Some(victim) = self.qmatmul_lfu.select_victim() else {
                break;
            };
            self.qmatmul_lfu.remove_resident(&victim);
            if let Some((_, evicted_bytes)) = self.qmatmul_cache.remove(&victim) {
                self.qmatmul_cache_bytes = self.qmatmul_cache_bytes.saturating_sub(evicted_bytes);
            }
        }
        self.qmatmul_cache.insert(key.clone(), (qm, raw_bytes));
        self.qmatmul_lfu.insert_resident(key);
        self.qmatmul_cache_bytes = self.qmatmul_cache_bytes.saturating_add(raw_bytes);
    }

    fn drop_cached_qmatmul_for_key(&mut self, logical_key: &str) {
        let to_remove: Vec<(String, &'static str)> = self
            .qmatmul_cache
            .keys()
            .filter(|(k, _)| k == logical_key)
            .cloned()
            .collect();
        for key in to_remove {
            if let Some((_, bytes)) = self.qmatmul_cache.remove(&key) {
                self.qmatmul_cache_bytes = self.qmatmul_cache_bytes.saturating_sub(bytes);
            }
            self.qmatmul_lfu.remove_resident(&key);
        }
    }

    /// Tek bir tensörü global LRU + `madvise` havuzundan sıfır kopyalı `&[u8]` dilimi olarak okur.
    pub fn read_layer<'a>(&'a mut self, tensor_name: &str) -> Result<&'a [u8]> {
        let &shard_idx = self
            .tensor_to_shard
            .get(tensor_name)
            .with_context(|| format!("Tensör havuzda bulunamadı: {tensor_name}"))?;
        let span = self.shards[shard_idx]
            .layers
            .get(tensor_name)
            .cloned()
            .with_context(|| format!("Tensör üst verisi eksik: {tensor_name}"))?;

        self.touch_or_load(shard_idx, &span)?;

        let end = span
            .offset
            .checked_add(span.len)
            .context("Tensör ofset taşması")?;
        let slice = self.shards[shard_idx]
            .mmap
            .get(span.offset..end)
            .with_context(|| format!("Tensör sınırları mmap dışında: {tensor_name}"))?;
        Ok(slice)
    }

    /// `read_layer()` ile alınan sıfır kopyalı `&[u8]` dilimini doğrudan çıkarım motorunun
    /// kullanacağı `candle_core::Tensor` nesnesine dönüştürür (hem safetensors hem GGUF destekli).
    pub fn read_tensor(
        &mut self,
        tensor_name: &str,
        target_dtype: Option<DType>,
        device: &Device,
    ) -> Result<Tensor> {
        let span = self
            .layer_info(tensor_name)
            .cloned()
            .with_context(|| format!("Tensör havuzda bulunamadı: {tensor_name}"))?;

        if parse_ggml_dtype(span.dtype.as_deref()).is_some() {
            let qt = self.read_qtensor(tensor_name, device)?;
            let tensor = qt
                .dequantize(device)
                .with_context(|| format!("GGUF tensörü dequantize edilemedi: {tensor_name}"))?;
            if let Some(dt) = target_dtype
                && dt != tensor.dtype()
            {
                return tensor.to_dtype(dt).with_context(|| {
                    format!("GGUF tensör dtype dönüşümü başarısız: {tensor_name}")
                });
            }
            return Ok(tensor);
        }

        let src_dtype = parse_candle_dtype(span.dtype.as_deref())?;
        let slice = self.read_layer(tensor_name)?;

        let tensor = Tensor::from_raw_buffer(slice, src_dtype, &span.shape, device)
            .with_context(|| format!("Candle tensörü oluşturulamadı: {tensor_name}"))?;

        if let Some(dt) = target_dtype
            && dt != src_dtype
        {
            return tensor
                .to_dtype(dt)
                .with_context(|| format!("Tensör dtype dönüşümü başarısız: {tensor_name}"));
        }
        Ok(tensor)
    }

    /// GGUF ağırlığını sıfır kopyalı `mmap` + `madvise` + LRU + `/proc/self/io` havuzundan
    /// doğrudan kuantize `candle_core::quantized::QTensor` (Q4_K, Q8_0 vb.) olarak okur.
    pub fn read_qtensor(&mut self, tensor_name: &str, device: &Device) -> Result<QTensor> {
        let span = self
            .layer_info(tensor_name)
            .cloned()
            .with_context(|| format!("GGUF tensörü havuzda bulunamadı: {tensor_name}"))?;
        let ggml_dtype = parse_ggml_dtype(span.dtype.as_deref()).with_context(|| {
            format!(
                "Tensör desteklenen GGUF kuantize tipinde değil: {tensor_name} ({:?})",
                span.dtype
            )
        })?;
        let slice = self.read_layer(tensor_name)?;
        let storage = QStorage::from_data(Cow::Borrowed(slice), device, ggml_dtype)
            .with_context(|| format!("QStorage oluşturulamadı: {tensor_name}"))?;
        QTensor::new(storage, span.shape)
            .with_context(|| format!("QTensor oluşturulamadı: {tensor_name}"))
    }

    /// Ağırlığı doğrudan çıkarımda çalıştırılabilir `QMatMul` olarak yükler:
    /// GGUF dosyalarında dequantize etmeden kuantize `QMatMul` (Q4_K / Q8_0 / Q6_K),
    /// safetensors dosyalarında ise `QMatMul::Tensor` döndürür.
    ///
    /// Aynı tensör + cihaz için `QMatMul` nesnesi RAM sınırlı önbellekte tutulur; böylece
    /// `candle-core` içindeki `AVX-512_VNNI` (`TileQ4K`) yeniden paketleme karoları tokenlar
    /// arasında yeniden kullanılır.
    pub fn read_qmatmul(
        &mut self,
        tensor_name: &str,
        fallback_dtype: DType,
        device: &Device,
    ) -> Result<QMatMul> {
        let &shard_idx = self
            .tensor_to_shard
            .get(tensor_name)
            .with_context(|| format!("Tensör havuzda bulunamadı: {tensor_name}"))?;
        let span = self.shards[shard_idx]
            .layers
            .get(tensor_name)
            .cloned()
            .with_context(|| format!("Tensör üst verisi eksik: {tensor_name}"))?;
        let span_bytes = span.len as u64;
        let ggml_dtype = parse_ggml_dtype(span.dtype.as_deref());

        self.touch_or_load(shard_idx, &span)?;

        if let Some(cached) = self.get_cached_qmatmul(tensor_name, device) {
            return Ok(cached);
        }

        let end = span
            .offset
            .checked_add(span.len)
            .context("Tensör ofset taşması")?;
        let slice = self.shards[shard_idx]
            .mmap
            .get(span.offset..end)
            .with_context(|| format!("Tensör sınırları mmap dışında: {tensor_name}"))?;

        let qm = if let Some(ggml_dt) = ggml_dtype {
            let storage = QStorage::from_data(Cow::Borrowed(slice), device, ggml_dt)
                .with_context(|| format!("QStorage oluşturulamadı: {tensor_name}"))?;
            let qt = QTensor::new(storage, span.shape)
                .with_context(|| format!("QTensor oluşturulamadı: {tensor_name}"))?;
            QMatMul::from_qtensor(qt)
                .with_context(|| format!("QMatMul oluşturulamadı: {tensor_name}"))?
        } else {
            let src_dtype = parse_candle_dtype(span.dtype.as_deref())?;
            let tensor = Tensor::from_raw_buffer(slice, src_dtype, &span.shape, device)
                .with_context(|| format!("Candle tensörü oluşturulamadı: {tensor_name}"))?;
            let t = if fallback_dtype != src_dtype {
                tensor
                    .to_dtype(fallback_dtype)
                    .with_context(|| format!("Tensör dtype dönüşümü başarısız: {tensor_name}"))?
            } else {
                tensor
            };
            QMatMul::Tensor(t)
        };

        self.insert_cached_qmatmul(tensor_name.to_string(), device, qm.clone(), span_bytes);
        Ok(qm)
    }

    /// Paketli 3B GGUF MoE uzman tensöründen (`[num_experts, out_dim, in_dim]`, ör.
    /// `blk.L.ffn_gate_exps.weight`) **yalnızca seçilen `expert_id` dilimini** sıfır kopyalı
    /// `mmap` + `madvise(MADV_WILLNEED)` + `/proc/self/io` ile okuyarak 2B `QMatMul` döndürür.
    ///
    /// Böylece 128 uzmanlı bir GGUF dosyasında soğuk uzmanların disk sayfalarına hiç dokunulmaz!
    pub fn read_packed_expert_qmatmul(
        &mut self,
        tensor_name: &str,
        expert_id: usize,
        device: &Device,
    ) -> Result<QMatMul> {
        let &shard_idx = self
            .tensor_to_shard
            .get(tensor_name)
            .with_context(|| format!("Paketli MoE tensörü havuzda bulunamadı: {tensor_name}"))?;
        let span = self.shards[shard_idx]
            .layers
            .get(tensor_name)
            .cloned()
            .with_context(|| format!("Paketli MoE tensör üst verisi eksik: {tensor_name}"))?;
        let ggml_dtype = parse_ggml_dtype(span.dtype.as_deref()).with_context(|| {
            format!("Paketli MoE tensörü GGUF kuantize tipinde değil: {tensor_name}")
        })?;

        if span.shape.len() != 3 {
            bail!(
                "Paketli MoE tensörü 3B ([n_experts, out, in]) bekleniyordu, gelen şekil: {:?}",
                span.shape
            );
        }
        let n_experts = span.shape[0];
        let out_dim = span.shape[1];
        let in_dim = span.shape[2];
        if expert_id >= n_experts {
            bail!("Geçersiz uzman indeksi {expert_id} (toplam uzman: {n_experts})");
        }
        if n_experts == 0 || !span.len.is_multiple_of(n_experts) {
            bail!(
                "Paketli MoE tensör bayt uzunluğu ({}) uzman sayısına ({n_experts}) tam bölünmüyor",
                span.len
            );
        }

        let expert_bytes = span.len / n_experts;
        let expert_offset = span
            .offset
            .checked_add(expert_id * expert_bytes)
            .context("Uzman ofset taşması")?;
        let expert_end = expert_offset
            .checked_add(expert_bytes)
            .context("Uzman bitiş taşması")?;

        // Yalnızca seçilen tek uzmanın sayfa aralığını MADV_WILLNEED + LRU + /proc/self/io ile yükle.
        let virtual_key = format!("{tensor_name}#expert_{expert_id}");
        self.packed_spans.entry(virtual_key.clone()).or_insert((
            shard_idx,
            expert_offset,
            expert_bytes,
        ));
        if self.lfu.contains(&virtual_key) {
            self.telemetry.cache_hits += 1;
            self.lfu.record_access(virtual_key.clone());
            self.sync_telemetry();
        } else {
            let need_bytes = expert_bytes as u64;
            if !self.nvme_streaming_disabled {
                if need_bytes > self.quota_bytes {
                    bail!(
                        "Uzman dilimi ({need_bytes} B) uygulama düzeyindeki mmap çalışma-seti bütçesini ({} B) aşıyor: {virtual_key}",
                        self.quota_bytes
                    );
                }
                while self.resident_bytes.saturating_add(need_bytes) > self.quota_bytes {
                    let Some(victim) = self.lfu.select_victim() else {
                        break;
                    };
                    self.evict_victim_key(&victim);
                }
            }
            let io_before = ProcIoStats::read_current();
            let start = Instant::now();
            let mmap = &self.shards[shard_idx].mmap;
            advise_range(mmap, expert_offset, expert_bytes, AdviseKind::WillNeed);
            if let Some(slice) = mmap.get(expert_offset..expert_end) {
                touch_pages(slice);
            }
            let elapsed = start.elapsed();
            let io_after = ProcIoStats::read_current();
            record_miss_telemetry(
                &mut self.telemetry,
                need_bytes,
                elapsed,
                io_before,
                io_after,
            );
            self.lfu.insert_resident(virtual_key.clone());
            self.resident_bytes = self.resident_bytes.saturating_add(need_bytes);
            self.sync_telemetry();
        }

        if let Some(cached) = self.get_cached_qmatmul(&virtual_key, device) {
            return Ok(cached);
        }

        let slice = self.shards[shard_idx]
            .mmap
            .get(expert_offset..expert_end)
            .with_context(|| {
                format!("Paketli MoE uzman aralığı mmap dışında: {tensor_name}[{expert_id}]")
            })?;
        let storage =
            QStorage::from_data(Cow::Borrowed(slice), device, ggml_dtype).with_context(|| {
                format!("Uzman QStorage oluşturulamadı: {tensor_name}[{expert_id}]")
            })?;
        let qt = QTensor::new(storage, vec![out_dim, in_dim])
            .with_context(|| format!("Uzman QTensor oluşturulamadı: {tensor_name}[{expert_id}]"))?;
        let qm = QMatMul::from_qtensor(qt)
            .with_context(|| format!("Uzman QMatMul oluşturulamadı: {tensor_name}[{expert_id}]"))?;
        self.insert_cached_qmatmul(virtual_key, device, qm.clone(), expert_bytes as u64);
        Ok(qm)
    }

    fn touch_or_load(&mut self, shard_idx: usize, span: &LayerSpan) -> Result<()> {
        let span_bytes = span.len as u64;
        if !self.nvme_streaming_disabled && span_bytes > self.quota_bytes {
            bail!(
                "Tensör boyutu ({span_bytes} B) uygulama düzeyindeki mmap çalışma-seti bütçesini ({} B) aşıyor: {}",
                self.quota_bytes,
                span.name
            );
        }

        if self.lfu.contains(&span.name) {
            self.telemetry.cache_hits += 1;
            self.lfu.record_access(span.name.clone());
            self.sync_telemetry();
            return Ok(());
        }

        if !self.nvme_streaming_disabled {
            while self.resident_bytes.saturating_add(span_bytes) > self.quota_bytes {
                let Some(victim) = self.lfu.select_victim() else {
                    break;
                };
                self.evict_victim_key(&victim);
            }
        }

        let io_before = ProcIoStats::read_current();
        let start = Instant::now();
        let mmap = &self.shards[shard_idx].mmap;
        advise_range(mmap, span.offset, span.len, AdviseKind::WillNeed);

        if span.len > 0
            && let Some(slice) = mmap.get(span.offset..span.offset + span.len)
        {
            touch_pages(slice);
        }

        let elapsed = start.elapsed();
        let io_after = ProcIoStats::read_current();
        record_miss_telemetry(
            &mut self.telemetry,
            span_bytes,
            elapsed,
            io_before,
            io_after,
        );

        self.lfu.insert_resident(span.name.clone());
        self.resident_bytes = self.resident_bytes.saturating_add(span_bytes);
        self.sync_telemetry();

        Ok(())
    }

    fn evict_victim_key(&mut self, victim: &str) {
        if !self.lfu.remove_resident(&victim.to_string()) {
            return;
        }
        self.drop_cached_qmatmul_for_key(victim);
        if let Some((v_shard, v_off, v_len)) = self.packed_spans.get(victim).copied() {
            advise_range(
                &self.shards[v_shard].mmap,
                v_off,
                v_len,
                AdviseKind::DontNeed,
            );
            self.resident_bytes = self.resident_bytes.saturating_sub(v_len as u64);
            self.telemetry.evictions += 1;
        } else if let Some(&v_shard) = self.tensor_to_shard.get(victim)
            && let Some(v_span) = self.shards[v_shard].layers.get(victim)
        {
            advise_range(
                &self.shards[v_shard].mmap,
                v_span.offset,
                v_span.len,
                AdviseKind::DontNeed,
            );
            self.resident_bytes = self.resident_bytes.saturating_sub(v_span.len as u64);
            self.telemetry.evictions += 1;
        }
    }

    fn sync_telemetry(&mut self) {
        self.telemetry.active_resident_bytes = self.resident_bytes;
        self.telemetry.tracked_working_set_bytes = self.resident_bytes;
        self.telemetry.working_set_budget_bytes = self.quota_bytes;
        self.telemetry.resident_layers = self.lfu.len();
    }
}

const MAX_SAFETENSORS_INDEX_BYTES: u64 = 32 * 1024 * 1024;
const MAX_ERROR_SNIPPET_CHARS: usize = 120;

fn truncate_for_error(raw: &str) -> String {
    let mut out = String::new();
    let mut truncated = false;
    for (idx, ch) in raw.chars().enumerate() {
        if idx >= MAX_ERROR_SNIPPET_CHARS {
            truncated = true;
            break;
        }
        if ch == '\r' || ch == '\n' || ch == '\0' {
            out.push(' ');
        } else {
            out.push(ch);
        }
    }
    if truncated {
        out.push_str("...");
    }
    out
}

fn validate_relative_shard_path(raw: &str) -> Result<PathBuf> {
    let snippet = truncate_for_error(raw);
    if raw.is_empty() || raw.contains('\0') || raw.contains('\\') {
        bail!("Geçersiz safetensors shard yolu (boş veya yasaklı karakter): \"{snippet}\"");
    }
    let path = Path::new(raw);
    if path.is_absolute() {
        bail!("Güvenlik politikası: mutlak safetensors shard yolu reddedildi: \"{snippet}\"");
    }
    let mut clean = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Normal(seg) => clean.push(seg),
            Component::ParentDir => {
                bail!(
                    "Güvenlik politikası: safetensors shard yolunda '..' (üst dizin kaçışı) reddedildi: \"{snippet}\""
                );
            }
            Component::CurDir => {
                bail!(
                    "Geçersiz safetensors shard yolu ('.' bileşeni desteklenmiyor): \"{snippet}\""
                );
            }
            Component::RootDir | Component::Prefix(_) => {
                bail!(
                    "Güvenlik politikası: mutlak/prefix safetensors shard yolu reddedildi: \"{snippet}\""
                );
            }
        }
    }
    if clean.as_os_str().is_empty() {
        bail!("Geçersiz safetensors shard yolu (boş göreli yol): \"{snippet}\"");
    }
    Ok(clean)
}

fn verify_canonical_regular_file_under_root(
    canonical_root: &Path,
    candidate: &Path,
    label: &str,
) -> Result<PathBuf> {
    let safe_label = truncate_for_error(label);
    let canonical = std::fs::canonicalize(candidate)
        .with_context(|| format!("Güvenlik/erişim hatası: dosya çözümlenemedi ({safe_label})"))?;
    if !canonical.starts_with(canonical_root) || canonical == canonical_root {
        bail!("Güvenlik politikası: shard/indeks yolu model kökü dışına çıkıyor ({safe_label})");
    }
    let meta = std::fs::metadata(&canonical)
        .with_context(|| format!("Dosya metadata okunamadı ({safe_label})"))?;
    if !meta.file_type().is_file() {
        bail!("Güvenlik politikası: hedef normal bir dosya değil ({safe_label})");
    }
    Ok(canonical)
}

/// Model yolundan `.safetensors` ve `.uqff` parçalarını keşfeder (`index.json`, tekil dosya veya dizin).
/// `model.safetensors.index.json` güvenilmeyen girdi kabul edilir:
/// - `weight_map` değerleri mutlak yol, `..`, `.`, `\` ve NUL açısından doğrulanır.
/// - Her shard `canonicalize` edilip model kökünün altında normal bir dosya olduğu doğrulanır.
/// - Geçersiz indeks durumunda sessiz geri dönüş (fallback) yapılmaz; sınırlı/açıklayıcı hata döner.
fn discover_weight_shards(model_path: &Path) -> Result<Vec<PathBuf>> {
    match std::fs::metadata(model_path) {
        Ok(meta) if meta.file_type().is_file() => {
            let canonical = std::fs::canonicalize(model_path).with_context(|| {
                format!("Model dosyası çözümlenemedi: {}", model_path.display())
            })?;
            let canon_meta = std::fs::metadata(&canonical).with_context(|| {
                format!("Model dosyası metadata okunamadı: {}", canonical.display())
            })?;
            if !canon_meta.file_type().is_file() {
                bail!(
                    "Model yolu normal bir dosya değil: {}",
                    model_path.display()
                );
            }
            return Ok(vec![canonical]);
        }
        Ok(meta) if !meta.is_dir() => {
            bail!(
                "Model yolu normal bir dosya veya dizin değil: {}",
                model_path.display()
            );
        }
        Err(_) => bail!("Model yolu bulunamadı: {}", model_path.display()),
        Ok(_) => {}
    }

    let canonical_root = std::fs::canonicalize(model_path)
        .with_context(|| format!("Model dizini çözümlenemedi: {}", model_path.display()))?;

    let index_path = canonical_root.join("model.safetensors.index.json");
    match std::fs::symlink_metadata(&index_path) {
        Ok(_) => {
            let safe_index = verify_canonical_regular_file_under_root(
                &canonical_root,
                &index_path,
                "model.safetensors.index.json",
            )?;
            let index_len = std::fs::metadata(&safe_index)
                .with_context(|| {
                    format!(
                        "İndeks dosyası metadata okunamadı: {}",
                        safe_index.display()
                    )
                })?
                .len();
            if index_len > MAX_SAFETENSORS_INDEX_BYTES {
                bail!(
                    "Güvenlik politikası: model.safetensors.index.json boyutu üst sınırı aşıyor ({index_len} > {MAX_SAFETENSORS_INDEX_BYTES} bayt)."
                );
            }

            let raw = std::fs::read_to_string(&safe_index)
                .with_context(|| format!("İndeks dosyası okunamadı: {}", safe_index.display()))?;
            let parsed: serde_json::Value = serde_json::from_str(&raw)
                .with_context(|| format!("Geçersiz indeks JSON: {}", safe_index.display()))?;
            let Some(weight_map) = parsed.get("weight_map").and_then(|v| v.as_object()) else {
                bail!(
                    "Geçersiz model.safetensors.index.json: eksik veya geçersiz 'weight_map' nesnesi."
                );
            };
            if weight_map.is_empty() {
                bail!("Geçersiz model.safetensors.index.json: 'weight_map' boş.");
            }

            let mut unique_shards = BTreeSet::new();
            for (tensor_name, val) in weight_map {
                let Some(raw_shard) = val.as_str() else {
                    let safe_tensor = truncate_for_error(tensor_name);
                    bail!(
                        "Geçersiz model.safetensors.index.json: '{safe_tensor}' için shard değeri metin (string) değil."
                    );
                };
                let rel_path = validate_relative_shard_path(raw_shard)?;
                let canonical_shard = verify_canonical_regular_file_under_root(
                    &canonical_root,
                    &canonical_root.join(&rel_path),
                    raw_shard,
                )?;
                unique_shards.insert(canonical_shard);
            }

            if unique_shards.is_empty() {
                bail!("Geçersiz model.safetensors.index.json: geçerli shard bulunamadı.");
            }
            return Ok(unique_shards.into_iter().collect());
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => {
            return Err(e).with_context(|| {
                format!("İndeks dosyası denetlenemedi: {}", index_path.display())
            });
        }
    }

    let single = canonical_root.join("model.safetensors");
    match std::fs::symlink_metadata(&single) {
        Ok(_) => {
            let safe_single = verify_canonical_regular_file_under_root(
                &canonical_root,
                &single,
                "model.safetensors",
            )?;
            return Ok(vec![safe_single]);
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => {
            return Err(e).with_context(|| {
                format!("Tekil model dosyası denetlenemedi: {}", single.display())
            });
        }
    }

    let mut found = Vec::new();
    for entry in std::fs::read_dir(&canonical_root)
        .with_context(|| format!("Model dizini okunamadı: {}", canonical_root.display()))?
    {
        let entry = entry.with_context(|| {
            format!(
                "Model dizini girdisi okunamadı: {}",
                canonical_root.display()
            )
        })?;
        let path = entry.path();
        let is_model_ext = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| {
                ext.eq_ignore_ascii_case("safetensors")
                    || ext.eq_ignore_ascii_case("uqff")
                    || ext.eq_ignore_ascii_case("gguf")
            });
        if is_model_ext {
            let name = entry.file_name().to_string_lossy().into_owned();
            let safe = verify_canonical_regular_file_under_root(&canonical_root, &path, &name)?;
            found.push(safe);
        }
    }
    found.sort();

    if found.is_empty() {
        bail!(
            "Model dizininde .gguf, .safetensors veya .uqff dosyası bulunamadı: {}",
            canonical_root.display()
        );
    }

    Ok(found)
}

/// `ShardedNvmePool` havuzunu doğrudan `candle_nn::VarBuilder` arka ucuna bağlayan adaptör.
pub struct NvmeVarBackend {
    pool: Arc<Mutex<ShardedNvmePool>>,
}

#[allow(dead_code)]
impl NvmeVarBackend {
    pub fn new(pool: Arc<Mutex<ShardedNvmePool>>) -> Self {
        Self { pool }
    }
}

impl SimpleBackend for NvmeVarBackend {
    fn get(
        &self,
        s: Shape,
        name: &str,
        _h: candle_nn::Init,
        dtype: DType,
        dev: &Device,
    ) -> candle_core::Result<Tensor> {
        let tensor = self.get_unchecked(name, dtype, dev)?;
        if tensor.shape() != &s {
            return Err(candle_core::Error::UnexpectedShape {
                msg: format!("NVMe tensör şekli uyuşmuyor: {name}"),
                expected: s,
                got: tensor.shape().clone(),
            });
        }
        Ok(tensor)
    }

    fn get_unchecked(&self, name: &str, dtype: DType, dev: &Device) -> candle_core::Result<Tensor> {
        let mut guard = self
            .pool
            .lock()
            .map_err(|_| candle_core::Error::Msg("ShardedNvmePool kilidi zehirlendi".into()))?;
        guard
            .read_tensor(name, Some(dtype), dev)
            .map_err(|err| candle_core::Error::Msg(err.to_string()))
    }

    fn contains_tensor(&self, name: &str) -> bool {
        self.pool
            .lock()
            .map(|guard| guard.contains_tensor(name))
            .unwrap_or(false)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::time::{SystemTime, UNIX_EPOCH};

    use safetensors::tensor::{Dtype as StDtype, TensorView};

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
            "model.layers.0.mlp.gate_proj.weight".to_string(),
            TensorView::new(StDtype::U8, vec![4096], &layer0).unwrap(),
        );
        tensors.insert(
            "model.layers.1.mlp.gate_proj.weight".to_string(),
            TensorView::new(StDtype::U8, vec![4096], &layer1).unwrap(),
        );
        tensors.insert(
            "model.layers.2.mlp.gate_proj.weight".to_string(),
            TensorView::new(StDtype::U8, vec![4096], &layer2).unwrap(),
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
        assert!(pool.is_structured_tensors());
        assert_eq!(pool.layer_names().len(), 3);

        let l0 = pool
            .read_layer("model.layers.0.mlp.gate_proj.weight")
            .unwrap();
        assert_eq!(l0, expected_l0.as_slice());

        let l1 = pool
            .read_layer("model.layers.1.mlp.gate_proj.weight")
            .unwrap();
        assert_eq!(l1, expected_l1.as_slice());

        // Katman 0 tekrar okuma -> cache hit (kurban Katman 1 olmalı)
        let _ = pool
            .read_layer("model.layers.0.mlp.gate_proj.weight")
            .unwrap();

        // Katman 2 okuma -> miss + Katman 1 tahliye
        let _ = pool
            .read_layer("model.layers.2.mlp.gate_proj.weight")
            .unwrap();

        let t = pool.telemetry();
        assert_eq!(t.cache_hits, 1);
        assert_eq!(t.cache_misses, 3);
        assert_eq!(t.evictions, 1);
        assert_eq!(t.logical_bytes_accessed, 12_288);
        // Süreç geneli fiziksel I/O sayacı mantıksal bayttan ve takip edilen çalışma setinden bağımsızdır.
        assert_eq!(t.process_physical_read_bytes, t.physical_nvme_read_bytes);
        assert_eq!(t.active_resident_bytes, 8192);
        assert_eq!(t.tracked_working_set_bytes, 8192);
        assert_eq!(t.quota_bytes, 8192);
        assert_eq!(t.working_set_budget_bytes, 8192);
        assert!(t.logical_bytes_accessed > t.tracked_working_set_bytes);
        assert_eq!(t.resident_layers, 2);
        assert_eq!(
            t.semantics.budget_enforcement,
            "application_lru_mmap_working_set_budget"
        );
        assert_eq!(t.semantics.madvise_behavior, "advisory_kernel_hint");
        assert_eq!(
            t.semantics.physical_io_scope,
            "process_wide_proc_self_io_read_bytes"
        );
        assert_eq!(
            t.semantics.logical_bytes_scope,
            "pool_miss_logical_span_bytes"
        );

        let _ = pool
            .read_layer("model.layers.0.mlp.gate_proj.weight")
            .unwrap();
        assert_eq!(pool.telemetry().cache_hits, 2);
        assert_eq!(pool.telemetry().semantics.eviction_policy, "lfu_aging");
    }

    #[test]
    fn lfu_aging_protects_hot_experts_from_one_shot_cache_thrashing() {
        let (temp, _, _) = create_synthetic_safetensors("lfu_thrash");
        // Kota yalnızca 2 katman (8192 B) tutabilir.
        let mut pool = NvmeVirtualRamPool::open(&temp.0, 8192).unwrap();

        // L0 (sıcak uzman) 4 kez çağrılır -> freq=4.
        for _ in 0..4 {
            let _ = pool
                .read_layer("model.layers.0.mlp.gate_proj.weight")
                .unwrap();
        }
        // L1 (tek seferlik soğuk uzman) L0'dan DAHA YAKIN zamanda 1 kez çağrılır -> freq=1.
        let _ = pool
            .read_layer("model.layers.1.mlp.gate_proj.weight")
            .unwrap();

        // L2 geldiğinde standart LRU olsaydı L0'ı atardı; LFU+Aging ise soğuk L1'i tahliye etmeli!
        let _ = pool
            .read_layer("model.layers.2.mlp.gate_proj.weight")
            .unwrap();

        assert_eq!(pool.telemetry().evictions, 1);
        let hits_before = pool.telemetry().cache_hits;
        let _ = pool
            .read_layer("model.layers.0.mlp.gate_proj.weight")
            .unwrap();
        assert_eq!(
            pool.telemetry().cache_hits,
            hits_before + 1,
            "Sıcak L0 önbellekte kalmış olmalı (cache hit)"
        );

        let census = pool.hot_census(3);
        assert_eq!(census[0].0, "model.layers.0.mlp.gate_proj.weight");
        assert!(census[0].1 >= 5);
    }

    #[test]
    fn lfu_aging_decays_stale_hot_entries_on_phase_shift() {
        let (temp, _, _) = create_synthetic_safetensors("lfu_decay");
        let mut pool = NvmeVirtualRamPool::open(&temp.0, 8192).unwrap();
        pool.set_lfu_decay_interval(4);

        // İlk fazda L0 çok popüler (freq yükselir).
        let _ = pool
            .read_layer("model.layers.0.mlp.gate_proj.weight")
            .unwrap();
        let _ = pool
            .read_layer("model.layers.0.mlp.gate_proj.weight")
            .unwrap();
        let _ = pool
            .read_layer("model.layers.0.mlp.gate_proj.weight")
            .unwrap();
        // İkinci fazda L1 tekrar tekrar çağrılıp aging/decay tetiklenir; eski sıcak L0 soğur.
        for _ in 0..8 {
            let _ = pool
                .read_layer("model.layers.1.mlp.gate_proj.weight")
                .unwrap();
        }
        // L2 geldiğinde artık soğumuş olan L0 tahliye edilmeli, aktif L1 korunmalı.
        let _ = pool
            .read_layer("model.layers.2.mlp.gate_proj.weight")
            .unwrap();

        let hits_before = pool.telemetry().cache_hits;
        let _ = pool
            .read_layer("model.layers.1.mlp.gate_proj.weight")
            .unwrap();
        assert_eq!(
            pool.telemetry().cache_hits,
            hits_before + 1,
            "Yeni fazda aktif L1 önbellekte korunmuş olmalı"
        );
        let misses_before = pool.telemetry().cache_misses;
        let _ = pool
            .read_layer("model.layers.0.mlp.gate_proj.weight")
            .unwrap();
        assert_eq!(
            pool.telemetry().cache_misses,
            misses_before + 1,
            "Eski fazdan kalan L0 decay sonrası tahliye edilmiş olmalı"
        );
    }

    #[test]
    fn parses_real_uqff_safetensors_header_into_layers_and_moe_experts() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "velocers_real_uqff_{}_{}.uqff",
            std::process::id(),
            nanos
        ));

        let attn_bytes = vec![0x11u8; 2048];
        let exp0_bytes = vec![0x22u8; 4096];
        let exp3_bytes = vec![0x33u8; 4096];
        let gguf_tag = 0u32.to_le_bytes(); // QuantizedSerdeType::Gguf = 0
        let afq_tag = 4u32.to_le_bytes(); // QuantizedSerdeType::Afq = 4

        let mut tensors = BTreeMap::new();
        tensors.insert(
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            TensorView::new(StDtype::U8, vec![2048], &attn_bytes).unwrap(),
        );
        tensors.insert(
            "model.layers.0.self_attn.q_proj.weight.format".to_string(),
            TensorView::new(StDtype::U8, vec![4], &gguf_tag).unwrap(),
        );
        tensors.insert(
            "model.layers.0.mlp.experts.0.gate_proj.weight".to_string(),
            TensorView::new(StDtype::U8, vec![4096], &exp0_bytes).unwrap(),
        );
        tensors.insert(
            "model.layers.0.mlp.experts.0.gate_proj.weight.format".to_string(),
            TensorView::new(StDtype::U8, vec![4], &gguf_tag).unwrap(),
        );
        tensors.insert(
            "model.layers.0.mlp.experts.3.gate_proj.weight".to_string(),
            TensorView::new(StDtype::U8, vec![4096], &exp3_bytes).unwrap(),
        );
        tensors.insert(
            "model.layers.0.mlp.experts.3.gate_proj.weight.format".to_string(),
            TensorView::new(StDtype::U8, vec![4], &afq_tag).unwrap(),
        );

        let bytes = safetensors::tensor::serialize(&tensors, None).unwrap();
        std::fs::write(&path, bytes).unwrap();
        let _guard = TempPath(path.clone());

        let mut pool = NvmeVirtualRamPool::open(&path, 64 * 1024).expect("UQFF havuzu açılmalı");
        assert!(
            pool.is_structured_tensors(),
            "UQFF dosyası sabit bloklar yerine gerçek tensör başlığıyla ayrıştırılmalı"
        );
        assert_eq!(pool.moe_expert_count(), 2);
        assert_eq!(pool.spans_for_layer(0).len(), 6);

        let exp0 = pool
            .layer_info("model.layers.0.mlp.experts.0.gate_proj.weight")
            .unwrap();
        assert_eq!(
            exp0.role,
            TensorRole::MoeExpert {
                layer: 0,
                expert_id: 0
            }
        );
        assert_eq!(exp0.uqff_quant_format.as_deref(), Some("GGUF"));

        let exp3 = pool
            .layer_info("model.layers.0.mlp.experts.3.gate_proj.weight")
            .unwrap();
        assert_eq!(
            exp3.role,
            TensorRole::MoeExpert {
                layer: 0,
                expert_id: 3
            }
        );
        assert_eq!(exp3.uqff_quant_format.as_deref(), Some("AFQ"));
        assert_eq!(pool.spans_for_expert(0, 3).len(), 1);

        let raw_exp3 = pool
            .read_layer("model.layers.0.mlp.experts.3.gate_proj.weight")
            .unwrap();
        assert_eq!(raw_exp3, exp3_bytes.as_slice());
    }

    #[test]
    fn prefetch_and_evict_all_update_telemetry() {
        let (temp, _, _) = create_synthetic_safetensors("prefetch");
        let mut pool = NvmeVirtualRamPool::open(&temp.0, 16_384).unwrap();

        let accessed = pool
            .prefetch_layers(&[
                "model.layers.0.mlp.gate_proj.weight",
                "model.layers.2.mlp.gate_proj.weight",
            ])
            .unwrap();
        assert_eq!(accessed, 8192);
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
        // Safetensors başlığı olmayan ham ikili dosya -> sabit slab_bytes bölme yolu.
        let path = std::env::temp_dir().join(format!(
            "velocers_dynamic_slab_{}_{}.bin",
            std::process::id(),
            nanos
        ));
        let blob = vec![0xABu8; 1024 * 1024]; // 1 MiB
        std::fs::write(&path, &blob).unwrap();
        let _guard = TempPath(path.clone());

        let mut cache = ProfileCache::default();
        let mount_dir = path.parent().unwrap().canonicalize().unwrap();
        cache.upsert_mount(
            &mount_dir,
            Some("tmpfs".into()),
            Some((256 * 1024, 4200.0)),
            None,
        );

        // 1. ProfileCache'ten 256 KiB çekilmeli -> 1 MiB dosya = 4 blok
        let pool_from_cache =
            NvmeVirtualRamPool::open_with_cache(&path, 2 * 1024 * 1024, None, Some(&cache))
                .expect("Önbellek tabanlı havuz açılmalı");
        assert!(!pool_from_cache.is_structured_tensors());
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

        let no_spill = pool_override.compute_spillover(2 * 1024 * 1024);
        assert_eq!(no_spill.nvme_spillover_bytes, 0);
        assert_eq!(no_spill.spillover_layer_count, 0);
    }

    #[test]
    fn physical_io_telemetry_distinguishes_logical_and_physical_bytes() {
        let mut tel = PoolTelemetry::default();
        let before = ProcIoStats {
            read_bytes: 1_000_000,
            ..Default::default()
        };
        let after = ProcIoStats {
            read_bytes: 1_250_000, // Gerçek fiziksel disk okuması: 250 KB
            ..Default::default()
        };

        // Mantıksal katman boyutu 1 MB ama çekirdek yalnızca 250 KB fiziksel okudu -> %75 sayfa önbelleği!
        record_miss_telemetry(
            &mut tel,
            1_000_000,
            std::time::Duration::from_millis(10),
            Some(before),
            Some(after),
        );

        assert!(tel.proc_io_verified);
        assert_eq!(tel.logical_bytes_accessed, 1_000_000);
        assert_eq!(tel.physical_nvme_read_bytes, 250_000);
        assert_eq!(tel.process_physical_read_bytes, 250_000);
        // record_miss_telemetry takip edilen çalışma setini değiştirmez.
        assert_eq!(tel.tracked_working_set_bytes, 0);
        assert!((tel.page_cache_hit_ratio.unwrap() - 0.75).abs() < 1e-6);
        assert!((tel.last_logical_mb_s - 100.0).abs() < 1e-6);
        assert!((tel.last_physical_mb_s.unwrap() - 25.0).abs() < 1e-6);
    }

    #[test]
    fn telemetry_separates_logical_process_io_and_tracked_working_set_including_readahead() {
        let mut tel = PoolTelemetry {
            quota_bytes: 2_000_000,
            working_set_budget_bytes: 2_000_000,
            active_resident_bytes: 500_000,
            tracked_working_set_bytes: 500_000,
            ..Default::default()
        };

        // Süreç geneli read_bytes (350 KB), mantıksal ıska boyutunu (100 KB) aşabilir (readahead / eşzamanlı I/O).
        let before = ProcIoStats {
            read_bytes: 1_000_000,
            ..Default::default()
        };
        let after = ProcIoStats {
            read_bytes: 1_350_000,
            ..Default::default()
        };
        record_miss_telemetry(
            &mut tel,
            100_000,
            std::time::Duration::from_millis(10),
            Some(before),
            Some(after),
        );

        assert_eq!(tel.logical_bytes_accessed, 100_000);
        assert_eq!(tel.physical_nvme_read_bytes, 350_000);
        assert_eq!(tel.process_physical_read_bytes, 350_000);
        assert_eq!(tel.tracked_working_set_bytes, 500_000);
        assert_eq!(tel.working_set_budget_bytes, 2_000_000);
        assert_eq!(tel.page_cache_hit_ratio, Some(0.0));

        // Eski JSON biçimi (yeni metadata alanları olmadan) serde(default) ile hatasız ayrıştırılmalı.
        let legacy_json = r#"{
            "cache_hits": 2,
            "cache_misses": 1,
            "evictions": 0,
            "logical_bytes_accessed": 4096,
            "physical_nvme_read_bytes": 1024,
            "proc_io_verified": true,
            "page_cache_hit_ratio": 0.75,
            "active_resident_bytes": 4096,
            "quota_bytes": 8192,
            "last_logical_mb_s": 10.0,
            "last_physical_mb_s": 2.5,
            "total_layers": 2,
            "resident_layers": 1,
            "slab_bytes": 4096
        }"#;
        let decoded: PoolTelemetry =
            serde_json::from_str(legacy_json).expect("Eski PoolTelemetry JSON okunmalı");
        assert_eq!(decoded.quota_bytes, 8192);
        assert_eq!(
            decoded.semantics.budget_enforcement,
            "application_lru_mmap_working_set_budget"
        );
    }

    #[test]
    fn qmatmul_cache_reuses_qtensor_arc_on_hit_and_drops_on_eviction() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "velocers_qmatmul_cache_{}_{}.gguf",
            std::process::id(),
            nanos
        ));

        let rows = 16usize;
        let cols = 256usize;
        let data = vec![0.05f32; rows * cols];
        let t = Tensor::from_vec(data, (rows, cols), &Device::Cpu).unwrap();
        let qt = QTensor::quantize(&t, GgmlDType::Q4K).unwrap();
        let tensors = vec![("blk.0.attn_q.weight", &qt)];
        let mut f = File::create(&path).unwrap();
        gguf_file::write(&mut f, &[], &tensors).unwrap();
        drop(f);
        let _guard = TempPath(path.clone());

        let mut pool = ShardedNvmePool::open_with_cache(&path, 4 * 1024 * 1024, None, None)
            .expect("GGUF havuzu açılmalı");

        let q1 = pool
            .read_qmatmul("blk.0.attn_q.weight", DType::F32, &Device::Cpu)
            .unwrap();
        let q2 = pool
            .read_qmatmul("blk.0.attn_q.weight", DType::F32, &Device::Cpu)
            .unwrap();

        let (a1, a2) = match (q1, q2) {
            (QMatMul::QTensor(a), QMatMul::QTensor(b)) => (a, b),
            _ => panic!("GGUF tensörü QMatMul::QTensor olarak dönmeli"),
        };
        assert!(
            std::sync::Arc::ptr_eq(&a1, &a2),
            "Önbellek isabetinde aynı Arc<QTensor> (repacked AVX-512 karoları) korunmalı"
        );
        assert_eq!(pool.telemetry().cache_hits, 1);
        assert_eq!(pool.telemetry().working_set_budget_bytes, 4 * 1024 * 1024);
        assert_eq!(
            pool.telemetry().tracked_working_set_bytes,
            pool.telemetry().active_resident_bytes
        );
        assert_eq!(
            pool.telemetry().process_physical_read_bytes,
            pool.telemetry().physical_nvme_read_bytes
        );
        assert_eq!(
            pool.telemetry().semantics.madvise_behavior,
            "advisory_kernel_hint"
        );

        assert!(pool.evict_tensor("blk.0.attn_q.weight"));
        assert_eq!(pool.telemetry().tracked_working_set_bytes, 0);
        assert_eq!(pool.telemetry().active_resident_bytes, 0);
        let q3 = pool
            .read_qmatmul("blk.0.attn_q.weight", DType::F32, &Device::Cpu)
            .unwrap();
        let a3 = match q3 {
            QMatMul::QTensor(c) => c,
            _ => panic!("GGUF tensörü QMatMul::QTensor olarak dönmeli"),
        };
        assert!(
            !std::sync::Arc::ptr_eq(&a1, &a3),
            "Tahliye sonrası yeni Arc<QTensor> oluşturulmalı"
        );
    }

    #[test]
    fn gguf_with_unknown_dtype_falls_back_to_raw_slab_indexing() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "velocers_mxfp4_fallback_{}_{}.gguf",
            std::process::id(),
            nanos
        ));

        // Minimal geçerli GGUF v3 başlığı: 1 tensör, GGML dtype 39 (MXFP4), 0 metadata.
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes()); // version 3
        bytes.extend_from_slice(&1u64.to_le_bytes()); // tensor_count = 1
        bytes.extend_from_slice(&0u64.to_le_bytes()); // metadata_kv_count = 0
        let name = b"blk.0.ffn_gate_exps.weight";
        bytes.extend_from_slice(&(name.len() as u64).to_le_bytes());
        bytes.extend_from_slice(name);
        bytes.extend_from_slice(&1u32.to_le_bytes()); // n_dims = 1
        bytes.extend_from_slice(&1024u64.to_le_bytes()); // dim[0] = 1024
        bytes.extend_from_slice(&39u32.to_le_bytes()); // ggml_dtype = 39 (MXFP4)
        bytes.extend_from_slice(&0u64.to_le_bytes()); // relative offset = 0
        bytes.resize(bytes.len().next_multiple_of(32), 0); // 32B hizalama
        bytes.extend(vec![0x5Au8; 64 * 1024]); // 64 KiB tensör verisi
        std::fs::write(&path, &bytes).unwrap();
        let _guard = TempPath(path.clone());

        let mut pool =
            NvmeVirtualRamPool::open_with_cache(&path, 128 * 1024, Some(16 * 1024), None)
                .expect("MXFP4 (dtype 39) GGUF ham slab akışına düşerek açılmalı");
        assert!(!pool.is_structured_tensors());
        assert_eq!(pool.slab_bytes(), 16 * 1024);
        assert!(!pool.layer_names().is_empty());
        let chunk = pool.read_layer("chunk_0000").unwrap();
        assert_eq!(chunk.len(), 16 * 1024);

        // Bozuk/geçersiz GGUF dosyası hâlâ hata döndürmeli.
        let bad_path = std::env::temp_dir().join(format!(
            "velocers_corrupt_{}_{}.gguf",
            std::process::id(),
            nanos
        ));
        std::fs::write(&bad_path, b"NOT_GGUF_DATA").unwrap();
        let _bad_guard = TempPath(bad_path.clone());
        assert!(NvmeVirtualRamPool::open_with_cache(&bad_path, 64 * 1024, None, None).is_err());
    }

    #[test]
    fn lfu_reloaded_hot_entry_retains_aged_census_advantage_over_one_shot_access() {
        let (temp, _, _) = create_synthetic_safetensors("lfu_reload_hot");
        // Kota yalnızca 2 katman (8192 B) tutabilir.
        let mut pool = NvmeVirtualRamPool::open(&temp.0, 8192).unwrap();

        // L0 sıcak hale getirilir (5 erişim -> census=5).
        for _ in 0..5 {
            let _ = pool
                .read_layer("model.layers.0.mlp.gate_proj.weight")
                .unwrap();
        }
        // L0 tahliye edilir; LFU resident kümesinden çıkar ama yaşlandırılmış census kaydı kalır.
        assert!(pool.evict_layer("model.layers.0.mlp.gate_proj.weight"));

        // L1 tek seferlik soğuk erişimle yüklenir (census=1, freq=1).
        let _ = pool
            .read_layer("model.layers.1.mlp.gate_proj.weight")
            .unwrap();
        // L0 yeniden yüklenir -> aged census (6) ile tohumlanmalı (tek seferlik L1=1'den baskın).
        let _ = pool
            .read_layer("model.layers.0.mlp.gate_proj.weight")
            .unwrap();
        // L2 geldiğinde tek seferlik L1 tahliye edilmeli, sıcak L0 bellekte kalmalı!
        let _ = pool
            .read_layer("model.layers.2.mlp.gate_proj.weight")
            .unwrap();

        let hits_before = pool.telemetry().cache_hits;
        let _ = pool
            .read_layer("model.layers.0.mlp.gate_proj.weight")
            .unwrap();
        assert_eq!(
            pool.telemetry().cache_hits,
            hits_before + 1,
            "Tahliye edilip yeniden yüklenen sıcak L0 census avantajıyla bellekte kalmalı"
        );

        let misses_before = pool.telemetry().cache_misses;
        let _ = pool
            .read_layer("model.layers.1.mlp.gate_proj.weight")
            .unwrap();
        assert_eq!(
            pool.telemetry().cache_misses,
            misses_before + 1,
            "Tek seferlik L1 tahliye edilmiş olmalı"
        );
    }

    #[test]
    fn lfu_reloaded_stale_hot_entry_loses_advantage_after_workload_phase_shift() {
        let (temp, _, _) = create_synthetic_safetensors("lfu_reload_stale");
        let mut pool = NvmeVirtualRamPool::open(&temp.0, 8192).unwrap();
        pool.set_lfu_decay_interval(4);

        // Faz 1: L0 6 kez okunur, sonra tahliye edilir.
        for _ in 0..6 {
            let _ = pool
                .read_layer("model.layers.0.mlp.gate_proj.weight")
                .unwrap();
        }
        assert!(pool.evict_layer("model.layers.0.mlp.gate_proj.weight"));

        // Faz 2: İş yükü L1'e kayar ve birden fazla decay döngüsü geçer; eski L0 census'u erir.
        for _ in 0..16 {
            let _ = pool
                .read_layer("model.layers.1.mlp.gate_proj.weight")
                .unwrap();
        }

        // Artık soğumuş L0 geri yüklenir, ardından L2 eklenir -> aktif L1 korunmalı, eski L0 atılmalı.
        let _ = pool
            .read_layer("model.layers.0.mlp.gate_proj.weight")
            .unwrap();
        let _ = pool
            .read_layer("model.layers.2.mlp.gate_proj.weight")
            .unwrap();

        let hits_before = pool.telemetry().cache_hits;
        let _ = pool
            .read_layer("model.layers.1.mlp.gate_proj.weight")
            .unwrap();
        assert_eq!(
            pool.telemetry().cache_hits,
            hits_before + 1,
            "Aktif Faz 2 girdisi L1 bellekte korunmalı"
        );

        let misses_before = pool.telemetry().cache_misses;
        let _ = pool
            .read_layer("model.layers.0.mlp.gate_proj.weight")
            .unwrap();
        assert_eq!(
            pool.telemetry().cache_misses,
            misses_before + 1,
            "Yaşlandırma sonrası yeniden yüklenen eski L0 tahliye edilmiş olmalı"
        );
    }

    #[test]
    fn lfu_census_is_strictly_bounded_and_preserves_hot_keys() {
        let mut tracker = AgingLfuTracker::with_limits(1000, 4);

        for _ in 0..5 {
            tracker.record_access("hot_a".to_string());
        }
        for _ in 0..4 {
            tracker.record_access("hot_b".to_string());
        }

        // 50 farklı tek seferlik anahtar akıtılır -> census asla 4'ü aşmamalı.
        for i in 0..50 {
            tracker.record_access(format!("cold_{i}"));
            assert!(
                tracker.census_len() <= 4,
                "census boyutu ({}) üst sınırı (4) aşmamalı",
                tracker.census_len()
            );
        }

        let top = tracker.top_census(4);
        assert_eq!(top.len(), 4);
        assert_eq!(top[0], ("hot_a".to_string(), 5));
        assert_eq!(top[1], ("hot_b".to_string(), 4));
        tracker.assert_invariants();
    }

    #[test]
    fn aging_lfu_index_invariants_across_insert_evict_remove_clear_and_decay() {
        let mut tracker = AgingLfuTracker::with_limits(5, 6);
        tracker.assert_invariants();

        // Insert ve tekrar erişim
        for k in ["a", "b", "c", "d"] {
            tracker.insert_resident(k.to_string());
        }
        tracker.assert_invariants();

        // "a" sıcak, "b" ılık, "c" ve "d" tek seferlik ("c" daha eski).
        tracker.record_access("a".to_string());
        tracker.record_access("a".to_string());
        tracker.record_access("b".to_string());
        tracker.assert_invariants();

        // İlk kurban en düşük freq ve en eski last_access -> "c" olmalı.
        let v1 = tracker.select_victim().expect("kurban seçilmeli");
        assert_eq!(v1, "c");
        assert!(tracker.remove_resident(&v1));
        assert!(!tracker.remove_resident(&v1)); // çift silme güvenli olmalı
        tracker.assert_invariants();

        // Census baskısı ve birden fazla decay döngüsü
        for i in 0..20 {
            tracker.record_access(format!("stream_{i}"));
            tracker.assert_invariants();
        }
        // Sıcak "a" resident'tan çıkarıldığında census'un hala tutarlı kaldığını doğrula.
        let _ = tracker.remove_resident(&"a".to_string());
        tracker.assert_invariants();

        // clear_resident yalnızca resident/order temizler; census korunur.
        let census_before_clear = tracker.census_len();
        tracker.clear_resident();
        assert_eq!(tracker.len(), 0);
        assert_eq!(tracker.select_victim(), None);
        assert_eq!(tracker.census_len(), census_before_clear);
        tracker.assert_invariants();

        // Temizleme sonrası yeniden ekleme ve tahliye
        tracker.insert_resident("fresh_1".to_string());
        tracker.insert_resident("fresh_2".to_string());
        assert_eq!(tracker.select_victim().as_deref(), Some("fresh_1"));
        tracker.assert_invariants();
    }

    #[test]
    fn multi_eviction_quota_pressure_keeps_pool_telemetry_and_census_consistent() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "velocers_multi_evict_{}_{}.safetensors",
            std::process::id(),
            nanos
        ));

        let small = vec![0x11u8; 2048];
        let large = vec![0x99u8; 6144];
        let mut tensors = BTreeMap::new();
        for i in 0..4 {
            tensors.insert(
                format!("model.layers.{i}.mlp.gate_proj.weight"),
                TensorView::new(StDtype::U8, vec![2048], &small).unwrap(),
            );
        }
        tensors.insert(
            "model.layers.4.mlp.gate_proj.weight".to_string(),
            TensorView::new(StDtype::U8, vec![6144], &large).unwrap(),
        );
        let bytes = safetensors::tensor::serialize(&tensors, None).unwrap();
        std::fs::write(&path, bytes).unwrap();
        let _guard = TempPath(path.clone());

        // Kota 8 KiB: başlangıçta 4 adet 2 KiB katman tam sığar.
        let mut pool = NvmeVirtualRamPool::open(&path, 8192).expect("Havuz açılmalı");
        for i in 0..4 {
            let _ = pool
                .read_layer(&format!("model.layers.{i}.mlp.gate_proj.weight"))
                .unwrap();
        }
        // Katman 2'yi en sıcak yap (freq yükselir).
        for _ in 0..5 {
            let _ = pool
                .read_layer("model.layers.2.mlp.gate_proj.weight")
                .unwrap();
        }
        assert_eq!(pool.telemetry().active_resident_bytes, 8192);
        assert_eq!(pool.telemetry().resident_layers, 4);

        // 6 KiB'lık katman 4 geldiğinde yer açmak için 3 küçük katman (0, 1, 3) aynı anda
        // tahliye edilmeli; yalnızca en sıcak katman 2 (2 KiB) kalmalı (2 + 6 = 8 KiB).
        let _ = pool
            .read_layer("model.layers.4.mlp.gate_proj.weight")
            .unwrap();

        let t = pool.telemetry();
        assert_eq!(t.evictions, 3, "3 küçük katman aynı anda tahliye edilmeli");
        assert_eq!(t.resident_layers, 2, "Katman 2 ve katman 4 resident olmalı");
        assert_eq!(t.active_resident_bytes, 8192);
        assert_eq!(t.tracked_working_set_bytes, 8192);
        assert_eq!(t.cache_misses, 5);
        assert_eq!(t.cache_hits, 5);
        assert_eq!(t.logical_bytes_accessed, 4 * 2048 + 6144);
        assert_eq!(
            pool.hot_census(1)[0].0,
            "model.layers.2.mlp.gate_proj.weight"
        );

        // En sıcak katman 2 hala cache hit vermeli.
        let hits_before = pool.telemetry().cache_hits;
        let _ = pool
            .read_layer("model.layers.2.mlp.gate_proj.weight")
            .unwrap();
        assert_eq!(pool.telemetry().cache_hits, hits_before + 1);
    }

    #[test]
    #[ignore = "LFU tahliye performans kıyaslaması; çalıştırmak için: cargo test --release --lib bench_aging_lfu_eviction_under_realistic_moe_pressure -- --ignored --nocapture"]
    fn bench_aging_lfu_eviction_under_realistic_moe_pressure() {
        struct Scenario {
            name: &'static str,
            resident_count: usize,
            max_census_entries: usize,
            inserts: usize,
            max_evicts_per_insert: usize,
        }

        let scenarios = [
            Scenario {
                name: "A (30B-class MoE)",
                resident_count: 6_144,
                max_census_entries: DEFAULT_MAX_CENSUS_ENTRIES,
                inserts: 2_000,
                max_evicts_per_insert: 3, // avg 2 evictions/insert (~4,000 total)
            },
            Scenario {
                name: "B (235B-class MoE)",
                resident_count: 18_432,
                max_census_entries: DEFAULT_MAX_CENSUS_ENTRIES,
                inserts: 2_000,
                max_evicts_per_insert: 3, // avg 2 evictions/insert (~4,000 total) + census pressure
            },
            Scenario {
                name: "C (397B-class MoE)",
                resident_count: 36_864,
                max_census_entries: DEFAULT_MAX_CENSUS_ENTRIES,
                inserts: 500,
                max_evicts_per_insert: 3, // avg 2 evictions/insert (~1,000 total) + heavy census pressure
            },
        ];

        for s in scenarios {
            let mut tracker =
                AgingLfuTracker::with_limits(DEFAULT_LFU_DECAY_INTERVAL, s.max_census_entries);
            // Başlangıç havuzunu deterministik olarak doldur.
            for i in 0..s.resident_count {
                tracker.insert_resident(format!(
                    "blk.{}.ffn_gate_exps.weight#expert_{}",
                    i / 128,
                    i % 128
                ));
            }
            // Zipf benzeri sıcak küme oluştur.
            for round in 0..4u32 {
                for hot in 0..64usize {
                    if round < (64 - hot) as u32 / 16 + 1 {
                        tracker.record_access(format!(
                            "blk.{}.ffn_gate_exps.weight#expert_{}",
                            hot / 128,
                            hot % 128
                        ));
                    }
                }
            }

            let mut evictions = 0usize;
            let mut select_victim_ns = 0u128;
            let mut record_access_ns = 0u128;
            let total_start = Instant::now();

            let mut next_key = s.resident_count;
            for step in 0..s.inserts {
                // Her adımda birkaç sıcak erişim (Zipf benzeri) karıştır.
                let hot_idx = (step.wrapping_mul(2654435761)) % 64;
                let hot_key = format!(
                    "blk.{}.ffn_gate_exps.weight#expert_{}",
                    hot_idx / 128,
                    hot_idx % 128
                );
                let t0 = Instant::now();
                tracker.record_access(hot_key);
                record_access_ns += t0.elapsed().as_nanos();

                // Çoklu tahliye baskısı: 1..=max_evicts_per_insert (ortalama 2).
                let evict_count = (step % s.max_evicts_per_insert) + 1;
                for _ in 0..evict_count {
                    let t1 = Instant::now();
                    let victim = tracker.select_victim();
                    select_victim_ns += t1.elapsed().as_nanos();
                    if let Some(v) = victim {
                        assert!(tracker.remove_resident(&v));
                        evictions += 1;
                    }
                }

                // Çıkarılanlar yerine yeni/tekrar eden anahtar ekle.
                let new_key = if step % 5 == 0 {
                    // Önceden tahliye edilen bazı sıcak/ılık anahtarları yeniden yükle
                    let reload_idx = step % 512;
                    format!(
                        "blk.{}.ffn_gate_exps.weight#expert_{}",
                        reload_idx / 128,
                        reload_idx % 128
                    )
                } else {
                    let k = format!(
                        "blk.{}.ffn_gate_exps.weight#expert_{}",
                        next_key / 128,
                        next_key % 128
                    );
                    next_key += 1;
                    k
                };
                let t2 = Instant::now();
                tracker.insert_resident(new_key);
                record_access_ns += t2.elapsed().as_nanos();
            }

            let total_elapsed = total_start.elapsed();
            let total_ms = total_elapsed.as_secs_f64() * 1000.0;
            let us_per_eviction_total =
                total_elapsed.as_secs_f64() * 1_000_000.0 / (evictions.max(1) as f64);
            let us_per_select = (select_victim_ns as f64) / 1000.0 / (evictions.max(1) as f64);
            let record_ms = (record_access_ns as f64) / 1_000_000.0;

            println!(
                "[{}] resident={} census={}/{} evictions={} total={:.2}ms ({:.2}us/evict) select_victim={:.2}us/evict record_access={:.2}ms",
                s.name,
                tracker.len(),
                tracker.census_len(),
                s.max_census_entries,
                evictions,
                total_ms,
                us_per_eviction_total,
                us_per_select,
                record_ms
            );
            assert!(tracker.census_len() <= s.max_census_entries);
            assert!(evictions > 0);
            tracker.assert_invariants();
        }
    }

    fn write_minimal_safetensors(path: &Path, tensor_name: &str, values: &[f32]) {
        let mut raw_bytes = Vec::with_capacity(values.len() * 4);
        for v in values {
            raw_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let header = serde_json::json!({
            tensor_name: {
                "dtype": "F32",
                "shape": [values.len()],
                "data_offsets": [0, raw_bytes.len()]
            }
        });
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + raw_bytes.len());
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&raw_bytes);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(path, file_bytes).unwrap();
    }

    fn make_temp_model_root(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "velocers_shard_sec_{tag}_{}_{}",
            std::process::id(),
            nanos
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn discover_weight_shards_rejects_absolute_path_without_fallback() {
        let base = make_temp_model_root("abs");
        let model_dir = base.join("model");
        let outside = base.join("outside.safetensors");
        std::fs::create_dir_all(&model_dir).unwrap();
        write_minimal_safetensors(&outside, "secret.weight", &[1.0, 2.0]);
        // Geçerli model.safetensors var: hata durumunda sessiz fallback OLMAMALI.
        write_minimal_safetensors(
            &model_dir.join("model.safetensors"),
            "fallback.weight",
            &[9.0],
        );

        for bad_target in [
            outside.to_string_lossy().to_string(),
            "/etc/passwd".to_string(),
        ] {
            let idx = serde_json::json!({
                "weight_map": { "layer.0.weight": bad_target }
            });
            std::fs::write(
                model_dir.join("model.safetensors.index.json"),
                serde_json::to_vec(&idx).unwrap(),
            )
            .unwrap();
            assert!(
                discover_weight_shards(&model_dir).is_err(),
                "mutlak yol reddedilmeli: {bad_target}"
            );
            assert!(
                ShardedNvmePool::open_with_cache(&model_dir, 1024 * 1024, None, None).is_err(),
                "fallback ile açılmamalı: {bad_target}"
            );
        }

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn discover_weight_shards_rejects_parent_traversal_and_invalid_components_without_fallback() {
        let base = make_temp_model_root("traversal");
        let model_dir = base.join("model");
        let outside = base.join("outside.safetensors");
        std::fs::create_dir_all(&model_dir).unwrap();
        write_minimal_safetensors(&outside, "secret.weight", &[1.0, 2.0]);
        write_minimal_safetensors(
            &model_dir.join("model.safetensors"),
            "fallback.weight",
            &[9.0],
        );

        let long_escape = format!("../{}.safetensors", "a".repeat(500));
        let invalid_cases = [
            serde_json::json!({ "weight_map": { "a": "../outside.safetensors" } }),
            serde_json::json!({ "weight_map": { "a": "sub/../../outside.safetensors" } }),
            serde_json::json!({ "weight_map": { "a": "./model.safetensors" } }),
            serde_json::json!({ "weight_map": { "a": "sub\\model.safetensors" } }),
            serde_json::json!({ "weight_map": { "a": "" } }),
            serde_json::json!({ "weight_map": { "a": 123 } }),
            serde_json::json!({ "weight_map": {} }),
            serde_json::json!({ "metadata": {} }),
            serde_json::json!({ "weight_map": { "a": long_escape } }),
        ];

        for (i, idx) in invalid_cases.iter().enumerate() {
            std::fs::write(
                model_dir.join("model.safetensors.index.json"),
                serde_json::to_vec(idx).unwrap(),
            )
            .unwrap();
            let err = discover_weight_shards(&model_dir)
                .expect_err(&format!("vaka #{i} reddedilmeli: {idx}"));
            let msg = err.to_string();
            assert!(
                msg.len() <= 400,
                "hata mesajı sınırlı olmalı (len={}): {msg}",
                msg.len()
            );
            assert!(
                ShardedNvmePool::open_with_cache(&model_dir, 1024 * 1024, None, None).is_err(),
                "vaka #{i} için sessiz fallback olmamalı"
            );
        }

        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(unix)]
    #[test]
    fn discover_weight_shards_rejects_symlink_escaping_model_root() {
        let base = make_temp_model_root("symlink");
        let model_dir = base.join("model");
        let outside = base.join("outside.safetensors");
        std::fs::create_dir_all(&model_dir).unwrap();
        write_minimal_safetensors(&outside, "secret.weight", &[1.0, 2.0]);
        write_minimal_safetensors(
            &model_dir.join("model.safetensors"),
            "fallback.weight",
            &[9.0],
        );

        // 1. Shard dosyasının kök dışına çıkan symlink olması
        let sym_shard = model_dir.join("shard-00001.safetensors");
        std::os::unix::fs::symlink(&outside, &sym_shard).unwrap();
        let idx = serde_json::json!({
            "weight_map": { "layer.0.weight": "shard-00001.safetensors" }
        });
        std::fs::write(
            model_dir.join("model.safetensors.index.json"),
            serde_json::to_vec(&idx).unwrap(),
        )
        .unwrap();
        assert!(discover_weight_shards(&model_dir).is_err());
        assert!(ShardedNvmePool::open_with_cache(&model_dir, 1024 * 1024, None, None).is_err());

        // 2. İndeks dosyasının kendisinin kök dışına çıkan symlink olması
        let outside_idx = base.join("evil.index.json");
        std::fs::write(&outside_idx, serde_json::to_vec(&idx).unwrap()).unwrap();
        let idx_path = model_dir.join("model.safetensors.index.json");
        std::fs::remove_file(&idx_path).unwrap();
        std::os::unix::fs::symlink(&outside_idx, &idx_path).unwrap();
        assert!(discover_weight_shards(&model_dir).is_err());
        assert!(ShardedNvmePool::open_with_cache(&model_dir, 1024 * 1024, None, None).is_err());

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn discover_weight_shards_loads_valid_multishard_and_single_file_models() {
        let base = make_temp_model_root("valid");

        // 1. Geçerli çok-parçalı model (alt dizin dahil)
        let multi_dir = base.join("multi");
        std::fs::create_dir_all(&multi_dir).unwrap();
        let s1 = multi_dir.join("model-00001-of-00003.safetensors");
        let s2 = multi_dir.join("model-00002-of-00003.safetensors");
        let s3 = multi_dir.join("shards/model-00003-of-00003.safetensors");
        write_minimal_safetensors(&s1, "layer.0.weight", &[1.0, 2.0, 3.0, 4.0]);
        write_minimal_safetensors(&s2, "layer.1.weight", &[5.0, 6.0, 7.0, 8.0]);
        write_minimal_safetensors(&s3, "layer.2.weight", &[9.0, 10.0, 11.0, 12.0]);
        let idx = serde_json::json!({
            "weight_map": {
                "layer.0.weight": "model-00001-of-00003.safetensors",
                "layer.1.weight": "model-00002-of-00003.safetensors",
                "layer.2.weight": "shards/model-00003-of-00003.safetensors"
            }
        });
        std::fs::write(
            multi_dir.join("model.safetensors.index.json"),
            serde_json::to_vec(&idx).unwrap(),
        )
        .unwrap();

        let canon_multi = std::fs::canonicalize(&multi_dir).unwrap();
        let shards = discover_weight_shards(&multi_dir).unwrap();
        assert_eq!(shards.len(), 3);
        for s in &shards {
            assert!(s.starts_with(&canon_multi));
            assert!(s.is_file());
        }
        let mut pool =
            ShardedNvmePool::open_with_cache(&multi_dir, 1024 * 1024, None, None).unwrap();
        assert_eq!(
            pool.read_tensor("layer.0.weight", Some(DType::F32), &Device::Cpu)
                .unwrap()
                .dims(),
            &[4]
        );
        assert_eq!(
            pool.read_tensor("layer.1.weight", Some(DType::F32), &Device::Cpu)
                .unwrap()
                .dims(),
            &[4]
        );
        assert_eq!(
            pool.read_tensor("layer.2.weight", Some(DType::F32), &Device::Cpu)
                .unwrap()
                .dims(),
            &[4]
        );

        // 2. Tek-dosya model (dizin içinde model.safetensors ve doğrudan dosya yolu)
        let single_dir = base.join("single");
        let single_file = single_dir.join("model.safetensors");
        write_minimal_safetensors(&single_file, "only.weight", &[42.0, 43.0]);

        let dir_shards = discover_weight_shards(&single_dir).unwrap();
        assert_eq!(
            dir_shards,
            vec![std::fs::canonicalize(&single_file).unwrap()]
        );
        let mut dir_pool =
            ShardedNvmePool::open_with_cache(&single_dir, 1024 * 1024, None, None).unwrap();
        assert_eq!(
            dir_pool
                .read_tensor("only.weight", Some(DType::F32), &Device::Cpu)
                .unwrap()
                .dims(),
            &[2]
        );

        let file_shards = discover_weight_shards(&single_file).unwrap();
        assert_eq!(
            file_shards,
            vec![std::fs::canonicalize(&single_file).unwrap()]
        );
        let mut file_pool =
            ShardedNvmePool::open_with_cache(&single_file, 1024 * 1024, None, None).unwrap();
        assert_eq!(
            file_pool
                .read_tensor("only.weight", Some(DType::F32), &Device::Cpu)
                .unwrap()
                .dims(),
            &[2]
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn physical_budget_enforces_single_gpu_ignores_driverless_and_requires_measured_ram() {
        let gib = 1024u64 * 1024 * 1024;
        let mem = MemoryInfo {
            total_bytes: 32 * gib,
            available_bytes: 20 * gib,
            used_bytes: 12 * gib,
            total_swap_bytes: 0,
            free_swap_bytes: 0,
        };

        // 1. Çoklu GPU VRAM'i birleştirilmemeli; sürücüsüz ve ölçülmemiş boş VRAM yoksayılmalı.
        let gpus = vec![
            GpuInfo {
                index: 0,
                name: "CUDA 4G".into(),
                total_vram_bytes: 4 * gib,
                free_vram_bytes: 4 * gib,
                used_vram_bytes: 0,
                cuda_driver_version: Some("12.4".into()),
                free_vram_measured: Some(true),
            },
            GpuInfo {
                index: 1,
                name: "CUDA 8G".into(),
                total_vram_bytes: 8 * gib,
                free_vram_bytes: 8 * gib,
                used_vram_bytes: 0,
                cuda_driver_version: Some("12.4".into()),
                free_vram_measured: Some(true),
            },
            GpuInfo {
                index: 2,
                name: "No Driver".into(),
                total_vram_bytes: 24 * gib,
                free_vram_bytes: 24 * gib,
                used_vram_bytes: 0,
                cuda_driver_version: None,
                free_vram_measured: Some(true),
            },
            GpuInfo {
                index: 3,
                name: "Unmeasured Free".into(),
                total_vram_bytes: 16 * gib,
                free_vram_bytes: 16 * gib,
                used_vram_bytes: 0,
                cuda_driver_version: Some("12.4".into()),
                free_vram_measured: Some(false),
            },
        ];
        let budget = compute_usable_physical_budget(Some(&mem), &gpus, None).unwrap();
        // RAM: 20 GiB - max(20%, 2 GiB) = 16 GiB. GPU #1: 8 GiB - 1.5 GiB = 6.5 GiB.
        assert_eq!(budget.usable_ram_bytes, 16 * gib);
        assert_eq!(budget.usable_vram_bytes, (6.5 * BYTES_PER_GIB) as u64);
        assert_eq!(
            budget.total_usable_bytes,
            budget.usable_ram_bytes + budget.usable_vram_bytes
        );

        // 2. Sadece sürücüsüz / ölçülmemiş GPU varsa usable_vram_bytes = 0 olmalı.
        let unsupported_only = vec![gpus[2].clone(), gpus[3].clone()];
        let cpu_budget =
            compute_usable_physical_budget(Some(&mem), &unsupported_only, None).unwrap();
        assert_eq!(cpu_budget.usable_vram_bytes, 0);
        assert_eq!(cpu_budget.usable_ram_bytes, 16 * gib);

        // 3. RAM ölçümü eksik/sıfır ise sessiz fallback yerine hata dönmeli.
        assert!(compute_usable_physical_budget(None, &gpus, None).is_err());
        let zero_mem = MemoryInfo {
            total_bytes: 0,
            available_bytes: 0,
            used_bytes: 0,
            total_swap_bytes: 0,
            free_swap_bytes: 0,
        };
        assert!(compute_usable_physical_budget(Some(&zero_mem), &gpus, None).is_err());

        // 4. Çok az RAM (1 GiB kullanılabilir) 2 GiB güvenlik payı altında 0 usable RAM üretmeli.
        let low_mem = MemoryInfo {
            total_bytes: 4 * gib,
            available_bytes: gib,
            used_bytes: 3 * gib,
            total_swap_bytes: 0,
            free_swap_bytes: 0,
        };
        let low_budget =
            compute_usable_physical_budget(Some(&low_mem), &unsupported_only, None).unwrap();
        assert_eq!(low_budget.usable_ram_bytes, 0);
        assert_eq!(low_budget.total_usable_bytes, 0);
    }

    #[test]
    fn ensure_model_fits_without_nvme_budget_rejects_borderline_and_accepts_safe_small_model() {
        let model_file = std::env::temp_dir().join(format!(
            "velocers_borderline_fit_{}_{}.gguf",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let raw_len = 1024 * 1024u64; // 1 MiB sentetik model
        std::fs::write(&model_file, vec![0u8; raw_len as usize]).unwrap();

        let required = required_runtime_memory_bytes_for_model(raw_len);
        assert!(required > raw_len, "runtime/KV payı eklenmeli");

        // Ham dosya boyutuna tam eşit bütçe sınırda sayılmalı ve reddedilmeli.
        let err = ensure_model_fits_without_nvme_budget(&model_file, raw_len)
            .expect_err("sınırda model KV-Cache/runtime payı yüzünden reddedilmeli");
        assert!(err.to_string().contains("NVMe bütçesi olmadan"));
        assert!(err.to_string().contains("KV-Cache/runtime"));

        // Runtime payı dahil bütçede güvenli küçük model kabul edilmeli.
        let accepted = ensure_model_fits_without_nvme_budget(&model_file, required).unwrap();
        assert_eq!(accepted, raw_len);

        let _ = std::fs::remove_file(&model_file);
    }
}
