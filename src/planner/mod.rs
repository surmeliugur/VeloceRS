pub mod allocator;

use std::fmt;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::profiler::DiskTier;
use allocator::AllocationPlan;

/// Kullanıcının model kullanım modalitesi.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Modality {
    /// Yalnızca metin ve kod üretimi/analizi
    TextAndCode,
    /// Çok modlu (görüntü ve/veya ses + metin)
    Multimodal,
}

impl Modality {
    pub fn label(self) -> &'static str {
        match self {
            Self::TextAndCode => "Metin / Kod (Text & Code)",
            Self::Multimodal => "Çok Modlu (Vision / Audio)",
        }
    }
}

impl fmt::Display for Modality {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Bağlanacak yerel kodlama ajanı hedefi.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AgentTarget {
    ClaudeCode,
    Hermes,
    OpenCode,
    JCode,
    None,
}

impl AgentTarget {
    /// Ajan bağlantısı seçildiğinde Tool / Function Calling desteği zorunludur.
    pub fn requires_tool_calling(self) -> bool {
        !matches!(self, Self::None)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::ClaudeCode => "Claude Code",
            Self::Hermes => "Hermes",
            Self::OpenCode => "OpenCode",
            Self::JCode => "JCode",
            Self::None => "Hayır (Yerel kullanım)",
        }
    }

    pub fn protocol_label(self) -> &'static str {
        match self {
            Self::ClaudeCode => "Anthropic (/v1/messages)",
            Self::Hermes | Self::OpenCode | Self::JCode => "OpenAI (/v1/chat/completions)",
            Self::None => "Doğrudan yerel çıkarım",
        }
    }
}

impl fmt::Display for AgentTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Etkileşimli sihirbazdan (veya CLI bayraklarından) toplanan kullanıcı tercihleri.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserPreferences {
    pub modality: Modality,
    pub nvme_quota_gb: u64,
    pub agent: AgentTarget,
}

impl UserPreferences {
    /// Ajan kullanımı için 16k, yerel kullanım için 8k hedef bağlam penceresi döndürür.
    pub fn target_context_tokens(&self) -> u32 {
        if self.agent.requires_tool_calling() {
            16_384
        } else {
            8_192
        }
    }
}

/// Model mimarisi türü.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Architecture {
    Dense,
    MoE,
}

impl Architecture {
    pub fn label(self) -> &'static str {
        match self {
            Self::Dense => "Dense",
            Self::MoE => "MoE (Mixture-of-Experts)",
        }
    }
}

/// `velocers serve` / `velocers run` için kalıcı tercih edilen çıkarım arka ucu.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PreferredBackend {
    #[default]
    Auto,
    Llamacpp,
    Candle,
    Mistralrs,
}

impl PreferredBackend {
    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Llamacpp => "llamacpp",
            Self::Candle => "candle",
            Self::Mistralrs => "mistralrs",
        }
    }
}

impl fmt::Display for PreferredBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// VeloceRS model kataloğundaki bir model tanımı.
#[derive(Debug, Clone, Serialize)]
pub struct ModelSpec {
    pub id: &'static str,
    pub name: &'static str,
    pub repo_id: &'static str,
    /// `llamacpp` / gömülü GGUF motorları için doğrulanmış HuggingFace GGUF repo kimliği.
    pub gguf_repo_id: Option<&'static str>,
    /// Önceden nicelemeli UQFF deposuysa ağırlık dosya adı (ör. `q4k-0.uqff`).
    pub uqff_file: Option<&'static str>,
    pub modality: Modality,
    pub architecture: Architecture,
    pub total_params_b: f64,
    pub active_params_b: f64,
    pub quantization: &'static str,
    pub supports_tool_calling: bool,
    pub supports_vision: bool,
    pub supports_audio: bool,
    /// Katman 3 (VRAM) öncelikli: Embedding + LM Head ağırlıkları (GiB)
    pub embedding_and_lm_head_gib: f64,
    /// Katman 3 (VRAM) öncelikli: Attention + MoE Router ağırlıkları (GiB)
    pub attention_and_router_gib: f64,
    /// Katman 2 (RAM) öncelikli: Aktif uzmanlar veya sıcak orta katmanlar (GiB)
    pub active_or_hot_layers_gib: f64,
    /// Katman 1 (NVMe mmap) öncelikli: Soğuk MoE uzmanları / taşan ağırlıklar (GiB)
    pub cold_experts_gib: f64,
    /// Her 1024 token bağlam için yaklaşık KV-Cache bellek ihtiyacı (GiB)
    pub kv_cache_per_1k_tokens_gib: f64,
    /// NVMe akışı gerektiriyorsa önerilen minimum disk sınıfı
    pub min_nvme_tier: Option<DiskTier>,
    pub description: &'static str,
}

impl ModelSpec {
    /// Modelin toplam ağırlık boyutunu (GiB) döndürür.
    pub fn total_weight_gib(&self) -> f64 {
        self.embedding_and_lm_head_gib
            + self.attention_and_router_gib
            + self.active_or_hot_layers_gib
            + self.cold_experts_gib
    }

    /// Seçilen çıkarım arka ucu için en uygun model/depo kimliğini döndürür.
    pub fn resolve_model_for_backend(&self, backend: PreferredBackend) -> &str {
        match backend {
            PreferredBackend::Llamacpp => self.gguf_repo_id.unwrap_or(self.repo_id),
            PreferredBackend::Auto | PreferredBackend::Candle | PreferredBackend::Mistralrs => {
                self.repo_id
            }
        }
    }

    /// Bu model için önerilen en hızlı varsayılan çıkarım arka ucunu belirler.
    pub fn recommended_backend(&self) -> PreferredBackend {
        if self.gguf_repo_id.is_some()
            && (self.architecture == Architecture::MoE
                || self.repo_id.to_ascii_uppercase().ends_with("-GGUF"))
        {
            PreferredBackend::Llamacpp
        } else if self.uqff_file.is_some() {
            PreferredBackend::Mistralrs
        } else {
            PreferredBackend::Auto
        }
    }
}

/// Desteklenen temel model kataloğunu döndürür.
pub fn default_catalog() -> Vec<ModelSpec> {
    vec![
        // --- Metin / Kod (MoE, Tool Calling ✅) ---
        ModelSpec {
            id: "qwen3-30b-a3b",
            name: "Qwen3-30B-A3B",
            repo_id: "Qwen/Qwen3-30B-A3B",
            gguf_repo_id: Some("unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M"),
            uqff_file: None,
            modality: Modality::TextAndCode,
            architecture: Architecture::MoE,
            total_params_b: 30.0,
            active_params_b: 3.0,
            quantization: "Q4_K_M / UQFF-4bit",
            supports_tool_calling: true,
            supports_vision: false,
            supports_audio: false,
            embedding_and_lm_head_gib: 1.10,
            attention_and_router_gib: 1.80,
            active_or_hot_layers_gib: 5.60,
            cold_experts_gib: 10.00,
            kv_cache_per_1k_tokens_gib: 0.06,
            min_nvme_tier: Some(DiskTier::Gen3Nvme),
            description: "3B aktif parametreli yüksek hızlı MoE; kodlama ajanları için ideal.",
        },
        ModelSpec {
            id: "qwen3-coder-30b-a3b",
            name: "Qwen3-Coder-30B-A3B",
            repo_id: "Qwen/Qwen3-Coder-30B-A3B-Instruct",
            gguf_repo_id: Some("unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_M"),
            uqff_file: None,
            modality: Modality::TextAndCode,
            architecture: Architecture::MoE,
            total_params_b: 30.0,
            active_params_b: 3.0,
            quantization: "Q4_K_M / UQFF-4bit",
            supports_tool_calling: true,
            supports_vision: false,
            supports_audio: false,
            embedding_and_lm_head_gib: 1.10,
            attention_and_router_gib: 1.80,
            active_or_hot_layers_gib: 5.80,
            cold_experts_gib: 10.10,
            kv_cache_per_1k_tokens_gib: 0.06,
            min_nvme_tier: Some(DiskTier::Gen3Nvme),
            description: "Kod üretimi ve araç çağırma için özelleştirilmiş MoE model.",
        },
        ModelSpec {
            id: "glm-4.7-flash",
            name: "GLM-4.7-Flash",
            repo_id: "THUDM/GLM-4.7-Flash",
            gguf_repo_id: None,
            uqff_file: None,
            modality: Modality::TextAndCode,
            architecture: Architecture::MoE,
            total_params_b: 30.0,
            active_params_b: 3.0,
            quantization: "UQFF-4bit",
            supports_tool_calling: true,
            supports_vision: false,
            supports_audio: false,
            embedding_and_lm_head_gib: 1.00,
            attention_and_router_gib: 1.60,
            active_or_hot_layers_gib: 4.90,
            cold_experts_gib: 10.00,
            kv_cache_per_1k_tokens_gib: 0.05,
            min_nvme_tier: Some(DiskTier::Gen3Nvme),
            description: "Düşük bellek izine sahip, ajan uyumlu hızlı MoE model.",
        },
        ModelSpec {
            id: "gpt-oss-20b",
            name: "gpt-oss-20B",
            repo_id: "ggml-org/gpt-oss-20b-GGUF",
            gguf_repo_id: Some("ggml-org/gpt-oss-20b-GGUF"),
            uqff_file: None,
            modality: Modality::TextAndCode,
            architecture: Architecture::MoE,
            total_params_b: 21.0,
            active_params_b: 3.6,
            quantization: "MXFP4 / GGUF",
            supports_tool_calling: true,
            supports_vision: false,
            supports_audio: false,
            embedding_and_lm_head_gib: 0.85,
            attention_and_router_gib: 1.35,
            active_or_hot_layers_gib: 5.20,
            cold_experts_gib: 5.60,
            kv_cache_per_1k_tokens_gib: 0.05,
            min_nvme_tier: None,
            description: "21B toplam / 3.6B aktif parametreli MXFP4 MoE; 4 GB VRAM + 32 GB RAM + 50 GB NVMe'de JCode için ideal.",
        },
        ModelSpec {
            id: "llama-3.3-70b-instruct",
            name: "Llama-3.3-70B-Instruct",
            repo_id: "meta-llama/Llama-3.3-70B-Instruct",
            gguf_repo_id: None,
            uqff_file: None,
            modality: Modality::TextAndCode,
            architecture: Architecture::Dense,
            total_params_b: 70.0,
            active_params_b: 70.0,
            quantization: "Q4_K_M",
            supports_tool_calling: true,
            supports_vision: false,
            supports_audio: false,
            embedding_and_lm_head_gib: 1.50,
            attention_and_router_gib: 6.50,
            active_or_hot_layers_gib: 14.50,
            cold_experts_gib: 20.00,
            kv_cache_per_1k_tokens_gib: 0.16,
            min_nvme_tier: Some(DiskTier::Gen4PlusNvme),
            description: "Yüksek kapasiteli 70B Dense model; geniş RAM ve Gen4 NVMe önerilir.",
        },
        // --- Metin / Kod (Dense, SATA/Düşük RAM uyumlu) ---
        ModelSpec {
            id: "qwen3-14b",
            name: "Qwen3-14B",
            repo_id: "Qwen/Qwen3-14B",
            gguf_repo_id: None,
            uqff_file: None,
            modality: Modality::TextAndCode,
            architecture: Architecture::Dense,
            total_params_b: 14.0,
            active_params_b: 14.0,
            quantization: "Q4_K_M",
            supports_tool_calling: true,
            supports_vision: false,
            supports_audio: false,
            embedding_and_lm_head_gib: 0.90,
            attention_and_router_gib: 1.90,
            active_or_hot_layers_gib: 6.20,
            cold_experts_gib: 0.0,
            kv_cache_per_1k_tokens_gib: 0.08,
            min_nvme_tier: None,
            description: "RAM + VRAM sınırında çalışan dengeli 14B model (tool calling destekli).",
        },
        ModelSpec {
            id: "qwen3-8b",
            name: "Qwen3-8B",
            repo_id: "Qwen/Qwen3-8B",
            gguf_repo_id: None,
            uqff_file: None,
            modality: Modality::TextAndCode,
            architecture: Architecture::Dense,
            total_params_b: 8.0,
            active_params_b: 8.0,
            quantization: "Q4_K_M",
            supports_tool_calling: true,
            supports_vision: false,
            supports_audio: false,
            embedding_and_lm_head_gib: 0.60,
            attention_and_router_gib: 1.10,
            active_or_hot_layers_gib: 3.50,
            cold_experts_gib: 0.0,
            kv_cache_per_1k_tokens_gib: 0.06,
            min_nvme_tier: None,
            description: "Düşük VRAM/RAM ve SATA disk sistemleri için kompakt ajan uyumlu model.",
        },
        ModelSpec {
            id: "qwen2.5-coder-3b",
            name: "Qwen2.5-Coder-3B",
            repo_id: "Qwen/Qwen2.5-Coder-3B-Instruct",
            gguf_repo_id: None,
            uqff_file: None,
            modality: Modality::TextAndCode,
            architecture: Architecture::Dense,
            total_params_b: 3.0,
            active_params_b: 3.0,
            quantization: "Q4_K_M",
            supports_tool_calling: false,
            supports_vision: false,
            supports_audio: false,
            embedding_and_lm_head_gib: 0.30,
            attention_and_router_gib: 0.50,
            active_or_hot_layers_gib: 1.30,
            cold_experts_gib: 0.0,
            kv_cache_per_1k_tokens_gib: 0.04,
            min_nvme_tier: None,
            description: "Çok düşük donanımlar için ultra hafif yerel kod modeli.",
        },
        // --- Çok Modlu (Vision / Audio) ---
        ModelSpec {
            id: "gemma-4-26b-a4b",
            name: "Gemma-4-26B-A4B",
            repo_id: "google/gemma-4-26b-a4b-it",
            gguf_repo_id: None,
            uqff_file: None,
            modality: Modality::Multimodal,
            architecture: Architecture::MoE,
            total_params_b: 26.0,
            active_params_b: 4.0,
            quantization: "Q4_K_M / UQFF-4bit",
            supports_tool_calling: true,
            supports_vision: true,
            supports_audio: true,
            embedding_and_lm_head_gib: 1.30,
            attention_and_router_gib: 1.80,
            active_or_hot_layers_gib: 5.40,
            cold_experts_gib: 8.00,
            kv_cache_per_1k_tokens_gib: 0.07,
            min_nvme_tier: Some(DiskTier::Gen3Nvme),
            description: "Görüntü, ses ve araç çağırma destekli 26B/4B aktif çok modlu MoE.",
        },
        ModelSpec {
            id: "gemma-4-12b-it-uqff",
            name: "Gemma-4-12B-it-UQFF",
            repo_id: "mistralrs-community/gemma-4-12B-it-UQFF",
            gguf_repo_id: None,
            uqff_file: Some("q4k-0.uqff"),
            modality: Modality::Multimodal,
            architecture: Architecture::Dense,
            total_params_b: 12.0,
            active_params_b: 12.0,
            quantization: "UQFF-Q4K",
            supports_tool_calling: true,
            supports_vision: true,
            supports_audio: false,
            embedding_and_lm_head_gib: 0.90,
            attention_and_router_gib: 1.60,
            active_or_hot_layers_gib: 5.20,
            cold_experts_gib: 0.0,
            kv_cache_per_1k_tokens_gib: 0.07,
            min_nvme_tier: None,
            description: "Hazır UQFF (q4k-0.uqff) 12B çok modlu model; 4 GB VRAM + 32 GB RAM'de doğrudan çalışır.",
        },
        ModelSpec {
            id: "qwen2.5-vl-7b",
            name: "Qwen2.5-VL-7B-Instruct",
            repo_id: "Qwen/Qwen2.5-VL-7B-Instruct",
            gguf_repo_id: None,
            uqff_file: None,
            modality: Modality::Multimodal,
            architecture: Architecture::Dense,
            total_params_b: 7.0,
            active_params_b: 7.0,
            quantization: "Q4_K_M",
            supports_tool_calling: true,
            supports_vision: true,
            supports_audio: false,
            embedding_and_lm_head_gib: 0.80,
            attention_and_router_gib: 1.20,
            active_or_hot_layers_gib: 3.60,
            cold_experts_gib: 0.0,
            kv_cache_per_1k_tokens_gib: 0.06,
            min_nvme_tier: None,
            description: "RAM + VRAM sınırında çalışan görsel + metin çok modlu model.",
        },
        ModelSpec {
            id: "qwen2.5-omni-3b",
            name: "Qwen2.5-Omni-3B",
            repo_id: "Qwen/Qwen2.5-Omni-3B",
            gguf_repo_id: None,
            uqff_file: None,
            modality: Modality::Multimodal,
            architecture: Architecture::Dense,
            total_params_b: 3.0,
            active_params_b: 3.0,
            quantization: "Q4_K_M",
            supports_tool_calling: false,
            supports_vision: true,
            supports_audio: true,
            embedding_and_lm_head_gib: 0.45,
            attention_and_router_gib: 0.65,
            active_or_hot_layers_gib: 1.70,
            cold_experts_gib: 0.0,
            kv_cache_per_1k_tokens_gib: 0.05,
            min_nvme_tier: None,
            description: "Çok düşük bellekli sistemler için hafif görüntü/ses modeli.",
        },
    ]
}

/// `velocers init` sonunda `~/.config/velocers/active_plan.json` dosyasına kaydedilen ve
/// `velocers serve` / `velocers run` tarafından otomatik yüklenen kalıcı çalışma planı.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ActivePlan {
    pub version: u32,
    pub model_id: String,
    pub model_name: String,
    #[serde(default)]
    pub preferred_backend: PreferredBackend,
    #[serde(default)]
    pub gguf_repo_id: Option<String>,
    #[serde(default)]
    pub weights_path: Option<PathBuf>,
    pub from_uqff: Option<String>,
    pub nvme_quota_gb: u64,
    pub agent: AgentTarget,
    pub port: u16,
    pub context_tokens: u32,
    pub saved_unix_secs: u64,
}

impl ActivePlan {
    /// Varsayılan kalıcı plan yolunu döndürür (`~/.config/velocers/active_plan.json`).
    pub fn default_plan_path() -> Option<PathBuf> {
        if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME")
            && !xdg.is_empty()
        {
            return Some(PathBuf::from(xdg).join("velocers").join("active_plan.json"));
        }
        std::env::var_os("HOME").map(|home| {
            PathBuf::from(home)
                .join(".config")
                .join("velocers")
                .join("active_plan.json")
        })
    }

    /// Hesaplanan `AllocationPlan`'dan kalıcı `ActivePlan` oluşturur.
    /// `backend_override` verilmezse model mimarisi ve GGUF/UQFF eşlemesine göre
    /// en hızlı önerilen arka uç otomatik seçilir.
    pub fn from_allocation_plan(
        plan: &AllocationPlan,
        port: u16,
        backend_override: Option<PreferredBackend>,
    ) -> Self {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let preferred_backend = backend_override
            .filter(|b| *b != PreferredBackend::Auto)
            .unwrap_or_else(|| plan.model.recommended_backend());
        let resolved_model_id = plan
            .model
            .resolve_model_for_backend(preferred_backend)
            .to_string();
        Self {
            version: 2,
            model_id: resolved_model_id,
            model_name: plan.model.name.to_string(),
            preferred_backend,
            gguf_repo_id: plan.model.gguf_repo_id.map(str::to_string),
            weights_path: None,
            from_uqff: plan.model.uqff_file.map(str::to_string),
            nvme_quota_gb: plan.preferences.nvme_quota_gb,
            agent: plan.preferences.agent,
            port,
            context_tokens: plan.context_tokens,
            saved_unix_secs: now,
        }
    }

    /// Verilen arka uç için plandaki en uygun model kimliğini döndürür.
    pub fn model_for_backend(&self, backend: PreferredBackend) -> &str {
        if backend == PreferredBackend::Llamacpp
            && let Some(ref gguf) = self.gguf_repo_id
        {
            return gguf.as_str();
        }
        self.model_id.as_str()
    }

    pub fn save_to(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).with_context(|| {
                format!(
                    "Plan yapılandırma dizini oluşturulamadı: {}",
                    parent.display()
                )
            })?;
        }
        let json =
            serde_json::to_string_pretty(self).context("Aktif plan JSON'a dönüştürülemedi")?;
        std::fs::write(path, json)
            .with_context(|| format!("Aktif plan yazılamadı: {}", path.display()))?;
        Ok(())
    }

    pub fn save_default(&self) -> Result<PathBuf> {
        let path = Self::default_plan_path()
            .context("HOME veya XDG_CONFIG_HOME ortam değişkeni bulunamadı")?;
        self.save_to(&path)?;
        Ok(path)
    }

    pub fn load_from(path: &Path) -> Result<Self> {
        let content = std::fs::read_to_string(path)
            .with_context(|| format!("Aktif plan okunamadı: {}", path.display()))?;
        let plan: Self = serde_json::from_str(&content)
            .with_context(|| format!("Aktif plan geçerli JSON değil: {}", path.display()))?;
        Ok(plan)
    }

    pub fn load_default() -> Option<(PathBuf, Self)> {
        let path = Self::default_plan_path()?;
        let plan = Self::load_from(&path).ok()?;
        Some((path, plan))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_plan_saves_and_loads_roundtrip() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "velocers_active_plan_{}_{}.json",
            std::process::id(),
            nanos
        ));

        let plan = ActivePlan {
            version: 2,
            model_id: "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_M".into(),
            model_name: "Qwen3-Coder-30B-A3B".into(),
            preferred_backend: PreferredBackend::Llamacpp,
            gguf_repo_id: Some("unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_M".into()),
            weights_path: None,
            from_uqff: None,
            nvme_quota_gb: 50,
            agent: AgentTarget::JCode,
            port: 8080,
            context_tokens: 16_384,
            saved_unix_secs: 1_700_000_000,
        };

        plan.save_to(&path).expect("Plan kaydedilmeli");
        let loaded = ActivePlan::load_from(&path).expect("Plan yüklenmeli");
        assert_eq!(loaded, plan);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn active_plan_legacy_v1_json_defaults_backend_and_gguf_cleanly() {
        let legacy_json = r#"{
            "version": 1,
            "model_id": "mistralrs-community/gemma-4-12B-it-UQFF",
            "model_name": "Gemma-4-12B-it-UQFF",
            "from_uqff": "q4k-0.uqff",
            "nvme_quota_gb": 100,
            "agent": "JCode",
            "port": 8080,
            "context_tokens": 16384,
            "saved_unix_secs": 1700000000
        }"#;
        let parsed: ActivePlan =
            serde_json::from_str(legacy_json).expect("Eski v1 ActivePlan okunmalı");
        assert_eq!(parsed.preferred_backend, PreferredBackend::Auto);
        assert_eq!(parsed.gguf_repo_id, None);
        assert_eq!(parsed.from_uqff.as_deref(), Some("q4k-0.uqff"));
    }

    #[test]
    fn catalog_recommends_llamacpp_with_gguf_for_moe_and_mistralrs_for_uqff() {
        let catalog = default_catalog();
        let qwen_coder = catalog
            .iter()
            .find(|m| m.id == "qwen3-coder-30b-a3b")
            .unwrap();
        assert_eq!(qwen_coder.recommended_backend(), PreferredBackend::Llamacpp);
        assert_eq!(
            qwen_coder.resolve_model_for_backend(PreferredBackend::Llamacpp),
            "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_M"
        );

        let gpt_oss = catalog.iter().find(|m| m.id == "gpt-oss-20b").unwrap();
        assert_eq!(gpt_oss.recommended_backend(), PreferredBackend::Llamacpp);
        assert_eq!(
            gpt_oss.resolve_model_for_backend(PreferredBackend::Llamacpp),
            "ggml-org/gpt-oss-20b-GGUF"
        );

        let gemma_uqff = catalog
            .iter()
            .find(|m| m.id == "gemma-4-12b-it-uqff")
            .unwrap();
        assert_eq!(
            gemma_uqff.recommended_backend(),
            PreferredBackend::Mistralrs
        );
    }
}
