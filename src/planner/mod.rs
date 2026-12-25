pub mod allocator;

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::profiler::DiskTier;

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

/// VeloceRS model kataloğundaki bir model tanımı.
#[derive(Debug, Clone, Serialize)]
pub struct ModelSpec {
    pub id: &'static str,
    pub name: &'static str,
    pub repo_id: &'static str,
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
}

/// Desteklenen temel model kataloğunu döndürür.
pub fn default_catalog() -> Vec<ModelSpec> {
    vec![
        // --- Metin / Kod (MoE, Tool Calling ✅) ---
        ModelSpec {
            id: "qwen3-30b-a3b",
            name: "Qwen3-30B-A3B",
            repo_id: "Qwen/Qwen3-30B-A3B",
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
            id: "llama-3.3-70b-instruct",
            name: "Llama-3.3-70B-Instruct",
            repo_id: "meta-llama/Llama-3.3-70B-Instruct",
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
            id: "qwen2.5-vl-7b",
            name: "Qwen2.5-VL-7B-Instruct",
            repo_id: "Qwen/Qwen2.5-VL-7B-Instruct",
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
