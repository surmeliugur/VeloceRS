use anyhow::{Result, bail};
use serde::Serialize;

use crate::i18n::{self, CliLang, pick};
use crate::profiler::{DiskTier, HardwareProfile};

use super::{Architecture, ModelSpec, UserPreferences, default_catalog};

const BYTES_PER_GIB: f64 = 1024.0 * 1024.0 * 1024.0;
const BYTES_PER_GB: f64 = 1_000_000_000.0;

/// 4 katmanlı VeloceRS bellek hiyerarşisi.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum MemoryTier {
    /// Katman 3: GPU VRAM (CUDA)
    Vram,
    /// Katman 2: Sistem RAM (CPU)
    Ram,
    /// Katman 1: NVMe Sanal RAM (memmap2)
    Nvme,
    /// Katman 0: Bulut (HuggingFace Hub HTTP Range)
    Cloud,
}

impl MemoryTier {
    pub fn label(self) -> &'static str {
        self.label_for(CliLang::Tr)
    }

    pub fn label_for(self, lang: CliLang) -> &'static str {
        match self {
            Self::Vram => pick(lang, "Tier 3: GPU VRAM", "Katman 3: GPU VRAM"),
            Self::Ram => pick(lang, "Tier 2: System RAM", "Katman 2: Sistem RAM"),
            Self::Nvme => pick(lang, "Tier 1: NVMe mmap", "Katman 1: NVMe mmap"),
            Self::Cloud => pick(lang, "Tier 0: Cloud (HF)", "Katman 0: Bulut (HF)"),
        }
    }
}

/// Tek bir model bileşeninin (veya KV-Cache'in) bellek katmanına atanması.
#[derive(Debug, Clone, Serialize)]
pub struct LayerAssignment {
    pub layer_name: String,
    pub tier: MemoryTier,
    pub size_gib: f64,
    pub notes: String,
}

/// Her katmandaki bütçe ve kullanılan alan özeti (GiB).
#[derive(Debug, Clone, Serialize)]
pub struct TierSummary {
    pub vram_used_gib: f64,
    pub vram_budget_gib: f64,
    pub ram_used_gib: f64,
    pub ram_budget_gib: f64,
    pub nvme_used_gib: f64,
    pub nvme_budget_gib: f64,
    pub cloud_on_demand_gib: f64,
}

/// Modelin seçilen donanımdaki sığma ve performans durumu.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum FitStatus {
    /// Model ve KV-Cache rahat bir bellek payı ile yerleşti.
    Optimal,
    /// Model sığıyor ancak VRAM veya RAM boşluğu dar.
    Tight,
    /// GPU yok veya kullanılamıyor; CPU + RAM (+ varsa NVMe) modunda çalışacak.
    CpuOnlyFallback,
}

impl FitStatus {
    pub fn label(self) -> &'static str {
        self.label_for(CliLang::Tr)
    }

    pub fn label_for(self, lang: CliLang) -> &'static str {
        match self {
            Self::Optimal => "Optimal",
            Self::Tight => pick(
                lang,
                "Tight / High Memory Usage",
                "Sıkı / Yüksek Bellek Kullanımı",
            ),
            Self::CpuOnlyFallback => {
                pick(lang, "CPU + RAM Mode (No GPU)", "CPU + RAM Modu (GPU Yok)")
            }
        }
    }
}

/// Gerçek çalışma koşullarındaki statik olmayan bellek tüketimi bileşenleri (GiB).
///
/// Yalnızca model ağırlıklarını değil; CUDA/motor bağlamını, prefill/decode aktivasyonları
/// ile geçici matmul tamponlarını ve eşzamanlı istek + PagedAttention parçalanma payı dahil
/// KV-Cache gereksinimini açıkça modeller.
#[derive(Debug, Clone, Serialize)]
pub struct RuntimeMemoryModel {
    /// CUDA bağlamı, cuBLAS/Candle çalışma alanı veya CPU yürütücü taban bellek ihtiyacı (GiB).
    pub engine_runtime_overhead_gib: f64,
    /// Prefill/decode ara aktivasyonları ve geçici tensör tamponları (GiB).
    pub activations_and_scratch_gib: f64,
    /// Eşzamanlı bağlamlar için ham KV-Cache boyutu (GiB).
    pub kv_cache_base_gib: f64,
    /// PagedAttention blok parçalanması ve önek önbelleği ek payı (~%10, GiB).
    pub kv_cache_fragmentation_gib: f64,
    /// Hesaba katılan eşzamanlı dizi (`--max-seqs`) sayısı.
    pub concurrent_seqs: usize,
}

impl RuntimeMemoryModel {
    pub fn total_kv_cache_gib(&self) -> f64 {
        self.kv_cache_base_gib + self.kv_cache_fragmentation_gib
    }

    pub fn total_non_weight_gib(&self) -> f64 {
        self.engine_runtime_overhead_gib
            + self.activations_and_scratch_gib
            + self.total_kv_cache_gib()
    }
}

/// Bir model için hesaplanan 4 katmanlı bellek dağıtım planı.
#[derive(Debug, Clone, Serialize)]
pub struct AllocationPlan {
    pub model: ModelSpec,
    pub preferences: UserPreferences,
    pub context_tokens: u32,
    pub runtime_overhead: RuntimeMemoryModel,
    pub summary: TierSummary,
    pub layers: Vec<LayerAssignment>,
    pub warnings: Vec<String>,
    pub fit_status: FitStatus,
    pub score: f64,
}

/// Modelin gerçek çalışma koşullarındaki motor, aktivasyon ve KV-Cache bellek ihtiyacını hesaplar.
pub fn estimate_runtime_memory(
    model: &ModelSpec,
    context_tokens: u32,
    has_gpu: bool,
    is_agent: bool,
) -> RuntimeMemoryModel {
    let concurrent_seqs = if is_agent { 2 } else { 1 };
    let engine_runtime_overhead_gib = if has_gpu { 0.45 } else { 0.30 };
    // Aktivasyonlar aktif parametre sayısı ve bağlam uzunluğu (prefill chunk) ile büyür.
    let activations_and_scratch_gib =
        0.20 + 0.03 * model.active_params_b + 0.04 * (context_tokens as f64 / 4096.0);
    let kv_cache_base_gib = model.kv_cache_per_1k_tokens_gib
        * (context_tokens as f64 / 1024.0)
        * (concurrent_seqs as f64);
    // PagedAttention blok parçalanması + küçük önek önbelleği payı (%10)
    let kv_cache_fragmentation_gib = kv_cache_base_gib * 0.10;

    RuntimeMemoryModel {
        engine_runtime_overhead_gib,
        activations_and_scratch_gib,
        kv_cache_base_gib,
        kv_cache_fragmentation_gib,
        concurrent_seqs,
    }
}

/// Donanım profili ve kullanıcı tercihleri için kullanılabilir katman bütçelerini (GiB) hesaplar.
fn compute_budgets(
    profile: &HardwareProfile,
    prefs: &UserPreferences,
) -> (f64, f64, f64, Vec<String>) {
    let mut warnings = Vec::new();

    // GPU VRAM: statik planlayıcı ve uzak analizör aynı tek-GPU kuralını kullanır;
    // desteklenmeyen GPU'lar hariç tutulur, birden fazla GPU belleği birleştirilmez.
    let gpu_sel = profile.select_usable_gpu();
    let raw_free_vram_bytes = gpu_sel.free_vram_bytes.unwrap_or(0);
    let vram_budget_gib = (raw_free_vram_bytes as f64 / BYTES_PER_GIB) * 0.90;
    if gpu_sel.eligible_gpu_count == 0 {
        if gpu_sel.ignored_gpu_count > 0 {
            warnings.push(format!(
                "{} GPU desteklenmediği için (CUDA sürücüsü veya VRAM eksik) hariç tutuldu; CPU + RAM moduna düşüldü.",
                gpu_sel.ignored_gpu_count
            ));
        } else {
            warnings.push(
                "NVIDIA GPU tespit edilmedi; tüm kritik katmanlar Sistem RAM'e alınacak.".into(),
            );
        }
    } else if gpu_sel.free_vram_bytes.is_none() {
        warnings.push(
            "Seçilen GPU için boş VRAM ölçülemedi; güvenlik nedeniyle VRAM bütçesi 0 kabul edildi."
                .into(),
        );
    } else if raw_free_vram_bytes == 0 {
        warnings.push(
            "Seçilen GPU'da boş VRAM 0 bayt olarak ölçüldü; tüm katmanlar Sistem RAM'e alınacak."
                .into(),
        );
    }
    if let Some(note) = gpu_sel.multi_gpu_note {
        warnings.push(note);
    }
    if gpu_sel.eligible_gpu_count > 0 && gpu_sel.ignored_gpu_count > 0 {
        warnings.push(format!(
            "{} desteklenmeyen GPU bellek hesabından hariç tutuldu.",
            gpu_sel.ignored_gpu_count
        ));
    }

    // Sistem RAM: işletim sistemi ve editör/ajan süreçleri için %20 pay bırakılır.
    let ram_budget_gib = (profile.memory.available_bytes as f64 / BYTES_PER_GIB) * 0.80;

    // NVMe Sanal RAM: < 600 MB/s disklerde katman akışı kapatılır.
    let requested_gib = (prefs.nvme_quota_gb as f64 * BYTES_PER_GB) / BYTES_PER_GIB;
    let nvme_budget_gib = if profile.disk.tier == DiskTier::SataOrHdd {
        if prefs.nvme_quota_gb > 0 {
            warnings.push(
                "Disk hızı < 600 MB/s (SATA/HDD) olduğu için NVMe Sanal RAM katman akışı devre dışı bırakıldı."
                    .into(),
            );
        }
        0.0
    } else if requested_gib <= 0.0 {
        0.0
    } else if let Some(avail_bytes) = profile.disk.available_space_bytes {
        let max_safe_gib = (avail_bytes as f64 / BYTES_PER_GIB) * 0.90;
        if requested_gib > max_safe_gib {
            warnings.push(format!(
                "İstenen NVMe kotası ({:.1} GiB) mevcut boş alanı aşıyor; güvenli sınır {:.1} GiB olarak uygulandı.",
                requested_gib, max_safe_gib
            ));
            max_safe_gib.max(0.0)
        } else {
            requested_gib
        }
    } else {
        requested_gib
    };

    (vram_budget_gib, ram_budget_gib, nvme_budget_gib, warnings)
}

/// Bir `ModelSpec` bileşenini verilen öncelik sırasıyla VRAM / RAM / NVMe katmanlarına dağıtır.
fn allocate_single_model(
    model: &ModelSpec,
    profile: &HardwareProfile,
    prefs: &UserPreferences,
) -> Option<AllocationPlan> {
    let (vram_budget, ram_budget, nvme_budget, mut warnings) = compute_budgets(profile, prefs);
    let context_tokens = prefs.target_context_tokens();
    let has_gpu = !profile.gpus.is_empty();
    let runtime_overhead = estimate_runtime_memory(
        model,
        context_tokens,
        has_gpu,
        prefs.agent.requires_tool_calling(),
    );
    let kv_total_gib = runtime_overhead.total_kv_cache_gib();

    let mut vram_used = 0.0;
    let mut ram_used = 0.0;
    let mut nvme_used = 0.0;
    let mut layers = Vec::new();

    let mut assign_prefer_vram = |name: &str, size_gib: f64, note_vram: &str, note_ram: &str| {
        if size_gib <= 0.0 {
            return true;
        }
        let vram_free = (vram_budget - vram_used).max(0.0);
        if vram_free >= size_gib {
            vram_used += size_gib;
            layers.push(LayerAssignment {
                layer_name: name.to_string(),
                tier: MemoryTier::Vram,
                size_gib,
                notes: note_vram.to_string(),
            });
            true
        } else {
            // Sığan kısmı VRAM'e, taşan kısmı RAM'e yerleştir.
            if vram_free >= 0.25 {
                let overflow = size_gib - vram_free;
                let ram_free = (ram_budget - ram_used).max(0.0);
                if ram_free < overflow {
                    return false;
                }
                vram_used += vram_free;
                ram_used += overflow;
                layers.push(LayerAssignment {
                    layer_name: format!("{name} (sıcak)"),
                    tier: MemoryTier::Vram,
                    size_gib: vram_free,
                    notes: format!("{note_vram} (kısmi VRAM)"),
                });
                layers.push(LayerAssignment {
                    layer_name: format!("{name} (taşma)"),
                    tier: MemoryTier::Ram,
                    size_gib: overflow,
                    notes: note_ram.to_string(),
                });
                true
            } else {
                let ram_free = (ram_budget - ram_used).max(0.0);
                if ram_free < size_gib {
                    return false;
                }
                ram_used += size_gib;
                layers.push(LayerAssignment {
                    layer_name: name.to_string(),
                    tier: MemoryTier::Ram,
                    size_gib,
                    notes: note_ram.to_string(),
                });
                true
            }
        }
    };

    // Önce gerçek çalışma zamanı bellek gereksinimlerini (motor/CUDA bağlamı + aktivasyonlar)
    // açıkça ayır; böylece ağırlıklar VRAM'i %100 doldurup OOM'a yol açmaz.
    if !assign_prefer_vram(
        if has_gpu {
            "CUDA & Motor Çalışma Alanı"
        } else {
            "Motor Çalışma Alanı (CPU)"
        },
        runtime_overhead.engine_runtime_overhead_gib,
        "Sürücü/bağlam",
        "RAM çalışma",
    ) {
        return None;
    }
    if !assign_prefer_vram(
        "Aktivasyonlar & Geçici Tampon",
        runtime_overhead.activations_and_scratch_gib,
        "Prefill/matmul",
        "RAM geçici",
    ) {
        return None;
    }

    // Katman 3 (VRAM) ağırlık ve KV-Cache öncelik sırası: Embedding+LM Head, Attention+MoE Router, KV-Cache
    let embed_note = "Giriş/çıkış";
    let attn_note = match model.architecture {
        Architecture::MoE => "Attn & Router",
        Architecture::Dense => "Attention",
    };
    if !assign_prefer_vram(
        "Embedding + LM Head",
        model.embedding_and_lm_head_gib,
        embed_note,
        "RAM'e taşındı",
    ) {
        return None;
    }
    if !assign_prefer_vram(
        match model.architecture {
            Architecture::MoE => "Attention + MoE Router",
            Architecture::Dense => "Attention Katmanları",
        },
        model.attention_and_router_gib,
        attn_note,
        "RAM'e taşındı",
    ) {
        return None;
    }
    if !assign_prefer_vram(
        &format!(
            "KV-Cache ({}k x{} +%10)",
            context_tokens / 1024,
            runtime_overhead.concurrent_seqs
        ),
        kv_total_gib,
        "Ajan bağlamı",
        "RAM KV-Cache",
    ) {
        return None;
    }

    // Katman 2 (Sistem RAM): aktif uzmanlar / sıcak orta katmanlar.
    let hot_size = model.active_or_hot_layers_gib;
    if hot_size > 0.0 {
        let ram_free = (ram_budget - ram_used).max(0.0);
        if ram_free >= hot_size {
            ram_used += hot_size;
            layers.push(LayerAssignment {
                layer_name: match model.architecture {
                    Architecture::MoE => "Aktif MoE Uzmanları".to_string(),
                    Architecture::Dense => "Orta Katmanlar".to_string(),
                },
                tier: MemoryTier::Ram,
                size_gib: hot_size,
                notes: "Sıcak katman".to_string(),
            });
        } else if nvme_budget > 0.0 {
            let overflow = hot_size - ram_free;
            if nvme_budget - nvme_used < overflow {
                return None;
            }
            if ram_free > 0.0 {
                ram_used += ram_free;
                layers.push(LayerAssignment {
                    layer_name: "Aktif Katmanlar (RAM)".to_string(),
                    tier: MemoryTier::Ram,
                    size_gib: ram_free,
                    notes: "RAM bütçesi".to_string(),
                });
            }
            nvme_used += overflow;
            layers.push(LayerAssignment {
                layer_name: "Aktif Katmanlar (NVMe taşma)".to_string(),
                tier: MemoryTier::Nvme,
                size_gib: overflow,
                notes: "SSD taşması".to_string(),
            });
            warnings.push("Aktif katmanların bir kısmı RAM'den NVMe mmap katmanına taştı; çıkarım hızı düşebilir.".into());
        } else {
            return None;
        }
    }

    // Katman 1 (NVMe Sanal RAM - memmap2): soğuk MoE uzmanları (veya büyük Dense taşması).
    let cold_size = model.cold_experts_gib;
    if cold_size > 0.0 {
        let nvme_streaming_allowed = nvme_budget > 0.0
            && model.min_nvme_tier.is_some()
            && profile.disk.tier != DiskTier::SataOrHdd;

        if nvme_streaming_allowed && (nvme_budget - nvme_used) >= cold_size {
            nvme_used += cold_size;
            layers.push(LayerAssignment {
                layer_name: match model.architecture {
                    Architecture::MoE => "Soğuk MoE Uzmanları".to_string(),
                    Architecture::Dense => "Soğuk Model Katmanları".to_string(),
                },
                tier: MemoryTier::Nvme,
                size_gib: cold_size,
                notes: "memmap2 akışı".to_string(),
            });
        } else if (ram_budget - ram_used) >= cold_size {
            // NVMe kotası yoksa ama RAM yeterliyse tamamen RAM'de tut.
            ram_used += cold_size;
            layers.push(LayerAssignment {
                layer_name: match model.architecture {
                    Architecture::MoE => "Soğuk MoE Uzmanları (RAM)".to_string(),
                    Architecture::Dense => "Ek Model Katmanları (RAM)".to_string(),
                },
                tier: MemoryTier::Ram,
                size_gib: cold_size,
                notes: "Bellekte tut.".to_string(),
            });
        } else {
            return None;
        }
    }

    // Katman 0 (Bulut): HTTP Range ile parça parça indirilecek toplam ağırlık miktarı.
    let cloud_on_demand_gib = model.total_weight_gib();
    layers.push(LayerAssignment {
        layer_name: "Uzak Ağırlık Deposu".to_string(),
        tier: MemoryTier::Cloud,
        size_gib: cloud_on_demand_gib,
        notes: "HTTP Range".to_string(),
    });

    // Disk hızı uyarısı: modelin önerilen NVMe sınıfı karşılanmıyorsa not düş.
    if nvme_used > 0.0
        && let Some(min_tier) = model.min_nvme_tier
        && disk_tier_rank(profile.disk.tier) < disk_tier_rank(min_tier)
    {
        warnings.push(format!(
            "{} için önerilen disk sınıfı {}, mevcut disk {}.",
            model.name,
            min_tier.label(),
            profile.disk.tier.label()
        ));
    }

    let ram_ratio = if ram_budget > 0.0 {
        ram_used / ram_budget
    } else {
        1.0
    };
    let fit_status = if profile.gpus.is_empty() {
        FitStatus::CpuOnlyFallback
    } else if ram_ratio > 0.85 {
        FitStatus::Tight
    } else {
        FitStatus::Optimal
    };

    let score = compute_candidate_score(model, profile, nvme_used, ram_ratio, fit_status);

    Some(AllocationPlan {
        model: model.clone(),
        preferences: prefs.clone(),
        context_tokens,
        runtime_overhead,
        summary: TierSummary {
            vram_used_gib: vram_used,
            vram_budget_gib: vram_budget,
            ram_used_gib: ram_used,
            ram_budget_gib: ram_budget,
            nvme_used_gib: nvme_used,
            nvme_budget_gib: nvme_budget,
            cloud_on_demand_gib,
        },
        layers,
        warnings,
        fit_status,
        score,
    })
}

fn disk_tier_rank(tier: DiskTier) -> u8 {
    match tier {
        DiskTier::SataOrHdd => 0,
        DiskTier::EntryNvme => 1,
        DiskTier::Gen3Nvme => 2,
        DiskTier::Gen4PlusNvme => 3,
    }
}

/// Aday modeli kapasite, mimari (MoE akış avantajı), disk hızı ve bellek payına göre puanlar.
fn compute_candidate_score(
    model: &ModelSpec,
    profile: &HardwareProfile,
    nvme_used_gib: f64,
    ram_ratio: f64,
    fit_status: FitStatus,
) -> f64 {
    let mut score = model.total_params_b * 2.0;

    // MoE modeller az aktif parametre ile NVMe akışında Dense'e göre çok daha hızlıdır.
    if model.architecture == Architecture::MoE {
        score += 25.0;
        if disk_tier_rank(profile.disk.tier) >= disk_tier_rank(DiskTier::Gen3Nvme) {
            score += 15.0;
        }
        if profile.disk.tier == DiskTier::Gen4PlusNvme {
            score += 10.0;
        }
        // Düşük aktif parametre oranı avantajı (ör. 3B/30B veya 4B/26B).
        score += (model.total_params_b / model.active_params_b.max(1.0)).min(12.0);
    } else if nvme_used_gib > 0.0 {
        // Büyük Dense modellerin her token'da NVMe'den okunması ciddi darboğaz yaratır.
        score -= 60.0 + nvme_used_gib * 2.5;
    }

    // Geniş RAM/VRAM payı olan konfigürasyonlar daha kararlıdır.
    if ram_ratio > 0.85 {
        score -= 12.0;
    }
    if fit_status == FitStatus::Optimal {
        score += 5.0;
    }

    // Tool Calling desteğine sahip modeller genel amaçlı ve ajan senaryolarında tercih edilir.
    if model.supports_tool_calling {
        score += 8.0;
    }

    score
}

/// Uygun tüm aday modelleri puana göre büyükten küçüğe sıralanmış olarak döndürür.
pub fn rank_candidates(profile: &HardwareProfile, prefs: &UserPreferences) -> Vec<AllocationPlan> {
    let mut candidates: Vec<AllocationPlan> = default_catalog()
        .iter()
        .filter(|m| m.modality == prefs.modality)
        .filter(|m| !prefs.agent.requires_tool_calling() || m.supports_tool_calling)
        .filter_map(|m| allocate_single_model(m, profile, prefs))
        .collect();

    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
    candidates
}

/// Donanım profili ve tercihlere en uygun tekil modeli ve katman dağıtım planını seçer.
pub fn select_best_model(
    profile: &HardwareProfile,
    prefs: &UserPreferences,
) -> Result<AllocationPlan> {
    let candidates = rank_candidates(profile, prefs);
    if let Some(best) = candidates.into_iter().next() {
        return Ok(best);
    }

    bail!(
        "Seçilen modalite ({}) ve donanım sınırlarına uyan uygun model bulunamadı (ajan: {}).",
        prefs.modality,
        prefs.agent
    )
}

/// Katman dağıtım planını terminalde okunabilir tablo halinde yazdırır.
pub fn print_allocation_plan(plan: &AllocationPlan) {
    let lang = i18n::current_lang();
    const W: usize = 82;
    let bar = "═".repeat(W);
    let sep = "─".repeat(W);

    println!();
    println!("╔{bar}╗");
    println!(
        "║ {:^width$} ║",
        pick(
            lang,
            "VeloceRS Model Selection & 4-Tier Memory Allocation Plan",
            "VeloceRS Model Seçimi ve 4 Katmanlı Bellek Dağıtım Planı"
        ),
        width = W - 2
    );
    println!("╠{bar}╣");

    print_kv(
        W,
        pick(lang, "Recommended Model", "Önerilen Model"),
        &format!("{} ({})", plan.model.name, plan.model.quantization),
    );
    print_kv(
        W,
        pick(lang, "Architecture", "Mimari"),
        &match lang {
            CliLang::En => format!(
                "{} | {:.0}B total / {:.0}B active",
                plan.model.architecture.label(),
                plan.model.total_params_b,
                plan.model.active_params_b
            ),
            CliLang::Tr => format!(
                "{} | {:.0}B toplam / {:.0}B aktif",
                plan.model.architecture.label(),
                plan.model.total_params_b,
                plan.model.active_params_b
            ),
        },
    );
    print_kv(
        W,
        pick(lang, "Modality", "Modalite"),
        plan.model.modality.label(),
    );
    print_kv(
        W,
        pick(lang, "Agent / Protocol", "Ajan / Protokol"),
        &format!(
            "{} -> {}",
            plan.preferences.agent.label(),
            plan.preferences.agent.protocol_label()
        ),
    );
    print_kv(
        W,
        "Tool Calling",
        if plan.model.supports_tool_calling {
            pick(lang, "Verified (Yes)", "Doğrulanmış (Evet)")
        } else {
            pick(lang, "Not supported", "Desteklenmiyor")
        },
    );
    print_kv(
        W,
        pick(lang, "Context Window", "Bağlam Penceresi"),
        &format!(
            "{} tokens ({}k, max_seqs={})",
            plan.context_tokens,
            plan.context_tokens / 1024,
            plan.runtime_overhead.concurrent_seqs
        ),
    );
    print_kv(
        W,
        pick(lang, "Runtime Overhead", "Çalışma Payı"),
        &match lang {
            CliLang::En => format!(
                "Engine {:.2} + Activations {:.2} + KV {:.2} = {:.2} GiB",
                plan.runtime_overhead.engine_runtime_overhead_gib,
                plan.runtime_overhead.activations_and_scratch_gib,
                plan.runtime_overhead.total_kv_cache_gib(),
                plan.runtime_overhead.total_non_weight_gib()
            ),
            CliLang::Tr => format!(
                "Motor {:.2} + Aktivasyon {:.2} + KV {:.2} = {:.2} GiB",
                plan.runtime_overhead.engine_runtime_overhead_gib,
                plan.runtime_overhead.activations_and_scratch_gib,
                plan.runtime_overhead.total_kv_cache_gib(),
                plan.runtime_overhead.total_non_weight_gib()
            ),
        },
    );
    print_kv(
        W,
        pick(lang, "Fit Status", "Sığma Durumu"),
        plan.fit_status.label_for(lang),
    );
    print_kv(
        W,
        pick(lang, "Description", "Açıklama"),
        plan.model.description,
    );

    println!("╟{sep}╢");
    println!(
        "║ {:<22} │ {:>10} / {:>10} │ {:<29} ║",
        pick(lang, "Tier Summary", "Katman Özeti"),
        pick(lang, "Used", "Kullanım"),
        pick(lang, "Budget", "Bütçe"),
        pick(lang, "Status", "Durum")
    );
    println!("╟{sep}╢");

    print_budget_row(
        pick(lang, "Tier 3: GPU VRAM", "Katman 3: GPU VRAM"),
        plan.summary.vram_used_gib,
        plan.summary.vram_budget_gib,
        pick(
            lang,
            "Critical layers & KV-Cache",
            "Kritik katmanlar & KV-Cache",
        ),
    );
    print_budget_row(
        pick(lang, "Tier 2: System RAM", "Katman 2: Sistem RAM"),
        plan.summary.ram_used_gib,
        plan.summary.ram_budget_gib,
        pick(
            lang,
            "Active experts & hot layers",
            "Aktif uzmanlar & sıcak katman",
        ),
    );
    print_budget_row(
        pick(lang, "Tier 1: NVMe mmap", "Katman 1: NVMe mmap"),
        plan.summary.nvme_used_gib,
        plan.summary.nvme_budget_gib,
        if plan.summary.nvme_used_gib > 0.0 {
            pick(
                lang,
                "Zero-copy cold experts",
                "Sıfır kopyalı soğuk uzmanlar",
            )
        } else {
            pick(lang, "Unused", "Kullanılmıyor")
        },
    );
    println!(
        "║ {:<22} │ {:>6.2} GiB {} │ {:<29} ║",
        pick(lang, "Tier 0: Cloud (HF)", "Katman 0: Bulut (HF)"),
        plan.summary.cloud_on_demand_gib,
        pick(lang, "(on-demand) ", "(talep anı) "),
        pick(lang, "HTTP Range slice fetch", "HTTP Range dilim indirme")
    );

    println!("╟{sep}╢");
    println!(
        "║ {:<28} │ {:<20} │ {:>9} │ {:<14} ║",
        pick(lang, "Component / Layer", "Bileşen / Katman"),
        pick(lang, "Target Tier", "Hedef Bellek"),
        pick(lang, "Size", "Boyut"),
        pick(lang, "Notes", "Not")
    );
    println!("╟{sep}╢");

    for layer in &plan.layers {
        println!(
            "║ {:<28} │ {:<20} │ {:>5.2} GiB │ {:<14} ║",
            truncate_chars(&layer.layer_name, 28),
            truncate_chars(layer.tier.label_for(lang), 20),
            layer.size_gib,
            truncate_chars(&layer.notes, 14)
        );
    }

    if !plan.warnings.is_empty() {
        println!("╟{sep}╢");
        for warn in &plan.warnings {
            print_kv(W, pick(lang, "Warning", "Uyarı"), warn);
        }
    }

    println!("╚{bar}╝");
}

fn print_budget_row(label: &str, used: f64, budget: f64, status: &str) {
    println!(
        "║ {:<22} │ {:>6.2} GiB / {:>6.2} GiB │ {:<29} ║",
        label, used, budget, status
    );
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    let count = text.chars().count();
    if count <= max_chars {
        text.to_string()
    } else if max_chars > 1 {
        let mut s: String = text.chars().take(max_chars - 1).collect();
        s.push('…');
        s
    } else {
        text.chars().take(max_chars).collect()
    }
}

fn print_kv(width: usize, key: &str, value: &str) {
    let key_width = 18;
    let val_width = width.saturating_sub(key_width + 5);
    let mut lines = Vec::new();
    let mut current = String::new();

    for word in value.split_whitespace() {
        let word_len = word.chars().count();
        if current.is_empty() {
            current.push_str(&truncate_chars(word, val_width));
        } else if current.chars().count() + 1 + word_len <= val_width {
            current.push(' ');
            current.push_str(word);
        } else {
            lines.push(std::mem::take(&mut current));
            current.push_str(&truncate_chars(word, val_width));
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

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::planner::{AgentTarget, Modality};
    use crate::profiler::{CpuInfo, DiskBenchmark, GpuInfo, MemoryInfo};

    fn make_profile(
        free_vram_gib: f64,
        avail_ram_gib: f64,
        avail_disk_gib: f64,
        seq_read_mb_s: f64,
        with_gpu: bool,
    ) -> HardwareProfile {
        let gpus = if with_gpu {
            vec![GpuInfo {
                index: 0,
                name: "Test RTX 3050 4GB".into(),
                total_vram_bytes: (4.0 * BYTES_PER_GIB) as u64,
                free_vram_bytes: (free_vram_gib * BYTES_PER_GIB) as u64,
                used_vram_bytes: ((4.0 - free_vram_gib).max(0.0) * BYTES_PER_GIB) as u64,
                cuda_driver_version: Some("13.0".into()),
                free_vram_measured: Some(true),
            }]
        } else {
            vec![]
        };

        HardwareProfile {
            timestamp_unix_secs: 0,
            cpu: CpuInfo {
                brand: "Test CPU".into(),
                arch: "x86_64".into(),
                physical_cores: 8,
                logical_cores: 16,
                base_frequency_mhz: 2300,
                has_avx2: true,
                has_avx512f: true,
                has_neon: false,
            },
            memory: MemoryInfo {
                total_bytes: (32.0 * BYTES_PER_GIB) as u64,
                available_bytes: (avail_ram_gib * BYTES_PER_GIB) as u64,
                used_bytes: ((32.0 - avail_ram_gib).max(0.0) * BYTES_PER_GIB) as u64,
                total_swap_bytes: 0,
                free_swap_bytes: 0,
            },
            gpus,
            gpu_fallback_reason: if with_gpu {
                None
            } else {
                Some("GPU yok".into())
            },
            disk: DiskBenchmark {
                target_path: PathBuf::from("/tmp"),
                mount_point: Some(PathBuf::from("/")),
                file_system: Some("ext4".into()),
                disk_kind: Some("SSD".into()),
                total_space_bytes: Some((500.0 * BYTES_PER_GIB) as u64),
                available_space_bytes: Some((avail_disk_gib * BYTES_PER_GIB) as u64),
                test_file_size_bytes: 256 * 1024 * 1024,
                sequential_block_size_bytes: 4 * 1024 * 1024,
                random_block_size_bytes: 1024 * 1024,
                direct_io_used: true,
                fallback_note: None,
                sequential_write_mb_s: Some(3000.0),
                sequential_read_mb_s: seq_read_mb_s,
                random_read_mb_s: seq_read_mb_s * 0.8,
                tier: DiskTier::from_bandwidth_mb_s(seq_read_mb_s),
            },
        }
    }

    #[test]
    fn selects_qwen3_moe_for_4gb_vram_32gb_ram_200gb_gen4_nvme_text_agent() {
        let profile = make_profile(3.7, 26.0, 250.0, 4800.0, true);
        let prefs = UserPreferences {
            modality: Modality::TextAndCode,
            nvme_quota_gb: 200,
            agent: AgentTarget::ClaudeCode,
        };

        let plan = select_best_model(&profile, &prefs).expect("Plan üretilmeli");
        assert!(plan.model.supports_tool_calling);
        assert_eq!(plan.model.architecture, Architecture::MoE);
        assert_eq!(plan.model.id, "qwen3-30b-a3b");
        assert!(plan.summary.vram_used_gib <= plan.summary.vram_budget_gib + 1e-6);
        assert!(plan.summary.ram_used_gib <= plan.summary.ram_budget_gib + 1e-6);
        assert!(plan.summary.nvme_used_gib > 0.0);
        assert!(plan.summary.nvme_used_gib <= plan.summary.nvme_budget_gib + 1e-6);
    }

    #[test]
    fn selects_gemma4_moe_for_multimodal_gen4_nvme() {
        let profile = make_profile(3.7, 26.0, 250.0, 4800.0, true);
        let prefs = UserPreferences {
            modality: Modality::Multimodal,
            nvme_quota_gb: 200,
            agent: AgentTarget::OpenCode,
        };

        let plan = select_best_model(&profile, &prefs).expect("Çok modlu plan üretilmeli");
        assert_eq!(plan.model.id, "gemma-4-26b-a4b");
        assert!(plan.model.supports_vision);
        assert!(plan.model.supports_tool_calling);
        assert!(plan.summary.nvme_used_gib > 0.0);
    }

    #[test]
    fn disables_nvme_streaming_on_sata_and_picks_dense_model() {
        // 12 GiB RAM + 3.7 GiB VRAM + SATA disk -> 13+ GiB MoE sığmaz, NVMe=0 ile Dense seçilir.
        let profile = make_profile(3.7, 12.0, 250.0, 450.0, true);
        let prefs = UserPreferences {
            modality: Modality::TextAndCode,
            nvme_quota_gb: 200,
            agent: AgentTarget::Hermes,
        };

        let plan = select_best_model(&profile, &prefs).expect("SATA uyumlu plan üretilmeli");
        assert_eq!(plan.summary.nvme_budget_gib, 0.0);
        assert_eq!(plan.summary.nvme_used_gib, 0.0);
        assert_eq!(plan.model.architecture, Architecture::Dense);
        assert!(plan.model.supports_tool_calling);
        assert!(!plan.warnings.is_empty());
    }

    #[test]
    fn cpu_only_fallback_works_without_gpu() {
        let profile = make_profile(0.0, 24.0, 150.0, 4200.0, false);
        let prefs = UserPreferences {
            modality: Modality::TextAndCode,
            nvme_quota_gb: 100,
            agent: AgentTarget::None,
        };

        let plan = select_best_model(&profile, &prefs).expect("CPU-only plan üretilmeli");
        assert_eq!(plan.fit_status, FitStatus::CpuOnlyFallback);
        assert_eq!(plan.summary.vram_used_gib, 0.0);
        assert!(plan.summary.ram_used_gib > 0.0);
    }

    #[test]
    fn agent_selection_filters_out_non_tool_calling_models() {
        let profile = make_profile(3.7, 24.0, 200.0, 4500.0, true);
        for agent in [
            AgentTarget::ClaudeCode,
            AgentTarget::Hermes,
            AgentTarget::OpenCode,
            AgentTarget::JCode,
        ] {
            let prefs = UserPreferences {
                modality: Modality::Multimodal,
                nvme_quota_gb: 100,
                agent,
            };
            let ranked = rank_candidates(&profile, &prefs);
            assert!(!ranked.is_empty());
            assert!(ranked.iter().all(|p| p.model.supports_tool_calling));
        }
    }

    #[test]
    fn clamps_nvme_quota_to_available_disk_space() {
        let profile = make_profile(3.7, 24.0, 50.0, 4500.0, true);
        let prefs = UserPreferences {
            modality: Modality::TextAndCode,
            nvme_quota_gb: 200,
            agent: AgentTarget::None,
        };

        let plan = select_best_model(&profile, &prefs).expect("Plan üretilmeli");
        assert!(plan.summary.nvme_budget_gib <= 45.1);
        assert!(plan.warnings.iter().any(|w| w.contains("güvenli sınır")));
    }

    #[test]
    fn allocator_explicitly_accounts_for_runtime_activations_and_kv_overhead() {
        let profile = make_profile(3.7, 24.0, 200.0, 4800.0, true);
        let prefs = UserPreferences {
            modality: Modality::TextAndCode,
            nvme_quota_gb: 200,
            agent: AgentTarget::JCode,
        };

        let plan = select_best_model(&profile, &prefs).expect("Plan üretilmeli");
        assert!(plan.runtime_overhead.engine_runtime_overhead_gib >= 0.4);
        assert!(plan.runtime_overhead.activations_and_scratch_gib > 0.25);
        assert!(plan.runtime_overhead.kv_cache_fragmentation_gib > 0.0);
        assert_eq!(plan.runtime_overhead.concurrent_seqs, 2);

        // Çalışma zamanı bileşenleri katman tablosunda açıkça yer almalı.
        assert!(
            plan.layers
                .iter()
                .any(|l| l.layer_name.contains("Çalışma Alanı"))
        );
        assert!(
            plan.layers
                .iter()
                .any(|l| l.layer_name.contains("Aktivasyonlar"))
        );
        assert!(
            plan.layers
                .iter()
                .any(|l| l.layer_name.contains("KV-Cache"))
        );

        // Toplam kullanılan bellek (ağırlıklar + çalışma payı) bütçeleri aşmamalı.
        assert!(plan.summary.vram_used_gib <= plan.summary.vram_budget_gib + 1e-6);
        assert!(plan.summary.ram_used_gib <= plan.summary.ram_budget_gib + 1e-6);
        let allocated_sum: f64 = plan
            .layers
            .iter()
            .filter(|l| l.tier != MemoryTier::Cloud)
            .map(|l| l.size_gib)
            .sum();
        assert!(
            allocated_sum
                >= plan.model.total_weight_gib() + plan.runtime_overhead.total_non_weight_gib()
                    - 0.05
        );
    }
}
