use std::any::Any;
use std::collections::{BTreeMap, HashSet};
use std::future::Future;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail};
use candle_core::quantized::tokenizer::TokenizerFromGguf;
use candle_core::quantized::{QMatMul, QTensor, gguf_file};
use candle_core::{DType, Device, IndexOp, Module, Tensor};
use candle_nn::ops::{rms_norm, silu, softmax_last_dim};
use rayon::prelude::*;
use serde::Deserialize;
use tokenizers::Tokenizer;
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc};

use crate::bridge::{
    BackendOverloadedError, CanonicalContentBlock, CanonicalRequest, CanonicalResponse,
    CanonicalRole, CanonicalToolCall, InferenceBackend, PromptTooLongError, StopReason,
    StreamEvent, Usage,
};
use crate::profiler::system::{detect_cpu_and_memory, detect_gpus};

use super::nvme_pool::{
    PoolTelemetry, ShardedNvmePool, SpilloverSummary, ensure_model_fits_without_nvme_budget,
};

// Güvenilmeyen model metadata'sı için makul ve taşma güvenli üst sınırlar.
const MAX_MODEL_LAYERS: usize = 512;
const MAX_HIDDEN_SIZE: usize = 131_072;
const MAX_ATTENTION_HEADS: usize = 1024;
const MAX_HEAD_DIM: usize = 4096;
const MAX_CONFIG_CONTEXT_LEN: usize = 4_194_304;
const MAX_SUPPORTED_SEQ_LEN: usize = 32_768;
const MAX_LOCAL_EXPERTS: usize = 4096;

/// HuggingFace `config.json` ayrıştırıcısı (Llama / Qwen2 / Qwen3 / Mistral / Gemma / MoE uyumlu).
#[derive(Debug, Clone, Deserialize)]
pub struct CandleModelConfig {
    #[serde(default)]
    pub model_type: Option<String>,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    #[serde(default)]
    pub head_dim: Option<usize>,
    #[serde(default)]
    pub rms_norm_eps: Option<f64>,
    #[serde(default)]
    pub rope_theta: Option<f64>,
    #[serde(default)]
    pub max_position_embeddings: Option<usize>,
    #[serde(default)]
    pub tie_word_embeddings: Option<bool>,
    #[serde(default)]
    pub eos_token_id: Option<EosTokenId>,
    #[serde(default, alias = "num_experts")]
    pub num_local_experts: Option<usize>,
    #[serde(default)]
    pub num_experts_per_tok: Option<usize>,
    #[serde(default)]
    pub norm_topk_prob: Option<bool>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum EosTokenId {
    Single(u32),
    Multiple(Vec<u32>),
}

impl CandleModelConfig {
    pub fn kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads.max(1))
    }

    pub fn rms_norm_eps(&self) -> f32 {
        self.rms_norm_eps.unwrap_or(1e-5) as f32
    }

    pub fn rope_theta(&self) -> f64 {
        self.rope_theta.unwrap_or(10_000.0)
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_position_embeddings
            .unwrap_or(8192)
            .min(MAX_SUPPORTED_SEQ_LEN)
    }

    /// Güvenilmeyen `config.json` / GGUF başlık değerlerini sıfır, tutarsız ve taşma
    /// riskli alanlara karşı doğrular.
    pub fn validate(&self) -> Result<()> {
        if self.num_hidden_layers == 0 || self.num_hidden_layers > MAX_MODEL_LAYERS {
            bail!(
                "Geçersiz model yapılandırması: num_hidden_layers={} (izin verilen: 1..={MAX_MODEL_LAYERS}).",
                self.num_hidden_layers
            );
        }
        if self.hidden_size == 0 || self.hidden_size > MAX_HIDDEN_SIZE {
            bail!(
                "Geçersiz model yapılandırması: hidden_size={} (izin verilen: 1..={MAX_HIDDEN_SIZE}).",
                self.hidden_size
            );
        }
        if self.num_attention_heads == 0 || self.num_attention_heads > MAX_ATTENTION_HEADS {
            bail!(
                "Geçersiz model yapılandırması: num_attention_heads={} (izin verilen: 1..={MAX_ATTENTION_HEADS}).",
                self.num_attention_heads
            );
        }

        let kv_heads = self.kv_heads();
        if kv_heads == 0
            || kv_heads > self.num_attention_heads
            || !self.num_attention_heads.is_multiple_of(kv_heads)
        {
            bail!(
                "Geçersiz model yapılandırması: num_key_value_heads={kv_heads}, num_attention_heads={} değerini tam bölmeli ve 1..={} aralığında olmalı.",
                self.num_attention_heads,
                self.num_attention_heads
            );
        }

        if self.head_dim.is_none() && !self.hidden_size.is_multiple_of(self.num_attention_heads) {
            bail!(
                "Geçersiz model yapılandırması: hidden_size={} değeri num_attention_heads={} ile tam bölünmüyor.",
                self.hidden_size,
                self.num_attention_heads
            );
        }
        let head_dim = self.head_dim();
        if !(2..=MAX_HEAD_DIM).contains(&head_dim) || !head_dim.is_multiple_of(2) {
            bail!(
                "Geçersiz model yapılandırması: head_dim={head_dim} (RoPE için 2..={MAX_HEAD_DIM} aralığında çift sayı olmalı)."
            );
        }

        if let Some(ctx) = self.max_position_embeddings
            && (ctx == 0 || ctx > MAX_CONFIG_CONTEXT_LEN)
        {
            bail!(
                "Geçersiz model yapılandırması: max_position_embeddings={ctx} (izin verilen: 1..={MAX_CONFIG_CONTEXT_LEN})."
            );
        }

        if let Some(eps) = self.rms_norm_eps
            && (!eps.is_finite() || eps <= 0.0)
        {
            bail!("Geçersiz model yapılandırması: rms_norm_eps={eps} pozitif ve sonlu olmalı.");
        }
        if let Some(theta) = self.rope_theta
            && (!theta.is_finite() || theta <= 0.0)
        {
            bail!("Geçersiz model yapılandırması: rope_theta={theta} pozitif ve sonlu olmalı.");
        }

        if let Some(experts) = self.num_local_experts
            && experts > 0
        {
            if experts > MAX_LOCAL_EXPERTS {
                bail!(
                    "Geçersiz model yapılandırması: num_local_experts={experts} (en fazla {MAX_LOCAL_EXPERTS})."
                );
            }
            if let Some(used) = self.num_experts_per_tok
                && (used == 0 || used > experts)
            {
                bail!(
                    "Geçersiz model yapılandırması: num_experts_per_tok={used} (1..={experts} aralığında olmalı)."
                );
            }
        }

        let _ = self
            .num_attention_heads
            .checked_mul(head_dim)
            .context("Model yapılandırması boyut taşması: num_attention_heads * head_dim")?;
        let _ = self
            .max_seq_len()
            .checked_mul(head_dim / 2)
            .context("Model yapılandırması boyut taşması: max_seq_len * (head_dim / 2)")?;

        Ok(())
    }

    pub fn eos_ids(&self) -> HashSet<u32> {
        let mut set = HashSet::new();
        if let Some(ref eos) = self.eos_token_id {
            match eos {
                EosTokenId::Single(id) => {
                    set.insert(*id);
                }
                EosTokenId::Multiple(ids) => {
                    for id in ids {
                        set.insert(*id);
                    }
                }
            }
        }
        set
    }

    pub fn is_moe(&self) -> bool {
        self.num_local_experts.unwrap_or(0) > 0 && self.num_experts_per_tok.unwrap_or(0) > 0
    }

    /// GGUF dosya başlığındaki (`Content::metadata`) anahtarlardan model yapılandırmasını çıkarır
    /// (`llama`, `qwen2`, `qwen3`, `qwen3moe`, `gemma2`, `gemma3`, `gptoss`, `mistral` uyumlu).
    pub fn from_gguf(ct: &gguf_file::Content) -> Result<Self> {
        let arch = ct
            .metadata
            .get("general.architecture")
            .and_then(|v| v.to_string().ok())
            .cloned()
            .unwrap_or_else(|| "llama".to_string());

        let md_usize = |suffix: &str| -> Option<usize> {
            let key = format!("{arch}.{suffix}");
            let val = ct.metadata.get(&key)?;
            match val {
                gguf_file::Value::U32(n) => Some(*n as usize),
                gguf_file::Value::U64(n) => usize::try_from(*n).ok(),
                gguf_file::Value::I32(n) => usize::try_from(*n).ok(),
                gguf_file::Value::I64(n) => usize::try_from(*n).ok(),
                gguf_file::Value::U16(n) => Some(*n as usize),
                gguf_file::Value::U8(n) => Some(*n as usize),
                _ => None,
            }
        };

        let md_f64 = |suffix: &str| -> Option<f64> {
            let key = format!("{arch}.{suffix}");
            let val = ct.metadata.get(&key)?;
            match val {
                gguf_file::Value::F32(v) => Some(*v as f64),
                gguf_file::Value::F64(v) => Some(*v),
                gguf_file::Value::U32(v) => Some(*v as f64),
                gguf_file::Value::U64(v) => Some(*v as f64),
                _ => None,
            }
        };

        let hidden_size = md_usize("embedding_length")
            .with_context(|| format!("GGUF metadata eksik: {arch}.embedding_length"))?;
        let num_hidden_layers = md_usize("block_count")
            .with_context(|| format!("GGUF metadata eksik: {arch}.block_count"))?;
        let num_attention_heads = md_usize("attention.head_count")
            .with_context(|| format!("GGUF metadata eksik: {arch}.attention.head_count"))?;
        let num_key_value_heads = md_usize("attention.head_count_kv");
        let head_dim = md_usize("attention.key_length");
        let rms_norm_eps = md_f64("attention.layer_norm_rms_epsilon");
        let rope_theta = md_f64("rope.freq_base");
        let max_position_embeddings = md_usize("context_length");
        let num_local_experts = md_usize("expert_count");
        let num_experts_per_tok = md_usize("expert_used_count");

        let eos_token_id = ct
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| match v {
                gguf_file::Value::U32(n) => Some(EosTokenId::Single(*n)),
                gguf_file::Value::I32(n) if *n >= 0 => Some(EosTokenId::Single(*n as u32)),
                gguf_file::Value::U64(n) => Some(EosTokenId::Single(*n as u32)),
                _ => None,
            });

        Ok(Self {
            model_type: Some(arch),
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rms_norm_eps,
            rope_theta,
            max_position_embeddings,
            tie_word_embeddings: Some(!ct.tensor_infos.contains_key("output.weight")),
            eos_token_id,
            num_local_experts,
            num_experts_per_tok,
            norm_topk_prob: Some(true),
        })
    }
}

/// Ağırlık adlandırma şeması (HuggingFace safetensors veya llama.cpp GGUF).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WeightNaming {
    HuggingFace,
    Gguf,
}

impl WeightNaming {
    fn embed_tokens(self) -> &'static str {
        match self {
            Self::HuggingFace => "model.embed_tokens.weight",
            Self::Gguf => "token_embd.weight",
        }
    }

    fn final_norm(self) -> &'static str {
        match self {
            Self::HuggingFace => "model.norm.weight",
            Self::Gguf => "output_norm.weight",
        }
    }

    fn lm_head(self) -> &'static str {
        match self {
            Self::HuggingFace => "lm_head.weight",
            Self::Gguf => "output.weight",
        }
    }

    fn layer_prefix(self, layer_idx: usize) -> String {
        match self {
            Self::HuggingFace => format!("model.layers.{layer_idx}"),
            Self::Gguf => format!("blk.{layer_idx}"),
        }
    }

    fn input_norm(self, layer_idx: usize) -> String {
        match self {
            Self::HuggingFace => format!("model.layers.{layer_idx}.input_layernorm.weight"),
            Self::Gguf => format!("blk.{layer_idx}.attn_norm.weight"),
        }
    }

    fn post_norm(self, layer_idx: usize) -> String {
        match self {
            Self::HuggingFace => {
                format!("model.layers.{layer_idx}.post_attention_layernorm.weight")
            }
            Self::Gguf => format!("blk.{layer_idx}.ffn_norm.weight"),
        }
    }

    fn attn_proj(self, layer_idx: usize, which: &str) -> String {
        match (self, which) {
            (Self::HuggingFace, "q") => format!("model.layers.{layer_idx}.self_attn.q_proj.weight"),
            (Self::HuggingFace, "k") => format!("model.layers.{layer_idx}.self_attn.k_proj.weight"),
            (Self::HuggingFace, "v") => format!("model.layers.{layer_idx}.self_attn.v_proj.weight"),
            (Self::HuggingFace, "o") => format!("model.layers.{layer_idx}.self_attn.o_proj.weight"),
            (Self::Gguf, "q") => format!("blk.{layer_idx}.attn_q.weight"),
            (Self::Gguf, "k") => format!("blk.{layer_idx}.attn_k.weight"),
            (Self::Gguf, "v") => format!("blk.{layer_idx}.attn_v.weight"),
            (Self::Gguf, "o") => format!("blk.{layer_idx}.attn_output.weight"),
            _ => unreachable!(),
        }
    }

    fn attn_bias(self, layer_idx: usize, which: &str) -> String {
        match (self, which) {
            (Self::HuggingFace, "q") => format!("model.layers.{layer_idx}.self_attn.q_proj.bias"),
            (Self::HuggingFace, "k") => format!("model.layers.{layer_idx}.self_attn.k_proj.bias"),
            (Self::HuggingFace, "v") => format!("model.layers.{layer_idx}.self_attn.v_proj.bias"),
            (Self::HuggingFace, "o") => format!("model.layers.{layer_idx}.self_attn.o_proj.bias"),
            (Self::Gguf, "q") => format!("blk.{layer_idx}.attn_q.bias"),
            (Self::Gguf, "k") => format!("blk.{layer_idx}.attn_k.bias"),
            (Self::Gguf, "v") => format!("blk.{layer_idx}.attn_v.bias"),
            (Self::Gguf, "o") => format!("blk.{layer_idx}.attn_output.bias"),
            _ => unreachable!(),
        }
    }

    fn qk_norm(self, layer_idx: usize, which: &str) -> String {
        match (self, which) {
            (Self::HuggingFace, "q") => format!("model.layers.{layer_idx}.self_attn.q_norm.weight"),
            (Self::HuggingFace, "k") => format!("model.layers.{layer_idx}.self_attn.k_norm.weight"),
            (Self::Gguf, "q") => format!("blk.{layer_idx}.attn_q_norm.weight"),
            (Self::Gguf, "k") => format!("blk.{layer_idx}.attn_k_norm.weight"),
            _ => unreachable!(),
        }
    }

    fn dense_mlp(self, layer_idx: usize, which: &str) -> String {
        match (self, which) {
            (Self::HuggingFace, "gate") => format!("model.layers.{layer_idx}.mlp.gate_proj.weight"),
            (Self::HuggingFace, "up") => format!("model.layers.{layer_idx}.mlp.up_proj.weight"),
            (Self::HuggingFace, "down") => format!("model.layers.{layer_idx}.mlp.down_proj.weight"),
            (Self::Gguf, "gate") => format!("blk.{layer_idx}.ffn_gate.weight"),
            (Self::Gguf, "up") => format!("blk.{layer_idx}.ffn_up.weight"),
            (Self::Gguf, "down") => format!("blk.{layer_idx}.ffn_down.weight"),
            _ => unreachable!(),
        }
    }

    fn attn_prefetch_prefix(self, layer_idx: usize) -> String {
        match self {
            Self::HuggingFace => format!("model.layers.{layer_idx}.self_attn."),
            Self::Gguf => format!("blk.{layer_idx}.attn_"),
        }
    }

    fn router_prefetch_prefix(self, layer_idx: usize) -> String {
        match self {
            Self::HuggingFace => format!("model.layers.{layer_idx}.mlp.gate"),
            Self::Gguf => format!("blk.{layer_idx}.ffn_gate_inp"),
        }
    }
}

/// Katman-içi hibrit cihaz yerleşim planı:
/// - `attn_device`: Attention (Q/K/V/O) + KV-Cache + RoPE + Router (düşük VRAM GPU veya CPU)
/// - `expert_device`: Seyrek MoE uzmanları (RAM + NVMe mmap + Rayon çok-çekirdekli Q4K)
#[derive(Debug, Clone)]
pub struct HybridDevicePlan {
    pub attn_device: Device,
    pub attn_dtype: DType,
    pub expert_device: Device,
    pub expert_dtype: DType,
    pub split_moe_to_cpu: bool,
}

impl HybridDevicePlan {
    pub fn resolve(prefer_cuda: bool, split_moe_to_cpu: bool, is_gguf: bool) -> Self {
        let (attn_device, raw_dtype) = select_compute_device(prefer_cuda);
        // GGUF kuantize matmul (Q4_K/Q8_0) CPU ve hibrit akışta F32 ile sıfır tip uyuşmazlığı verir.
        let attn_dtype = if is_gguf && matches!(attn_device, Device::Cpu) {
            DType::F32
        } else {
            raw_dtype
        };
        let (expert_device, expert_dtype) = if split_moe_to_cpu {
            (Device::Cpu, DType::F32)
        } else {
            (attn_device.clone(), attn_dtype)
        };
        Self {
            attn_device,
            attn_dtype,
            expert_device,
            expert_dtype,
            split_moe_to_cpu,
        }
    }

    pub fn is_heterogeneous(&self) -> bool {
        !matches!(self.attn_device, Device::Cpu) && matches!(self.expert_device, Device::Cpu)
    }
}

/// Gömülü tek-binary Candle çıkarım motoru yapılandırması.
#[derive(Debug, Clone)]
pub struct CandleEmbeddedConfig {
    pub model_path: PathBuf,
    pub model_id: String,
    pub nvme_quota_bytes: u64,
    pub chunk_size_override: Option<usize>,
    pub prefer_cuda: bool,
    pub evict_cold_layers: bool,
    /// `true` olduğunda Attention + KV-Cache + Router GPU'da, büyük MoE uzmanları ise
    /// 8+ çekirdekli CPU RAM LRU + NVMe mmap üzerinde çalışır (4 GiB VRAM için ideal).
    pub split_moe_to_cpu: bool,
}

/// Katman 3 (GPU VRAM veya sabit CPU belleği) üzerinde sabitlenen kritik ağırlıklar.
struct PinnedTier3 {
    embed_tokens: Tensor,
    final_norm: Tensor,
    lm_head: QMatMul,
    rope_cos: Tensor,
    rope_sin: Tensor,
}

/// Candle gömülü motorunun varsayılan eşzamanlı aktif üretim sınırı.
/// Düşük VRAM KV-cache taşmasını, Rayon iş parçacığı çakışmasını ve NVMe LRU çalkantısını önler.
pub const DEFAULT_CANDLE_MAX_CONCURRENT: usize = 1;

/// Aktif üretim sürerken FIFO sırada bekleyebilecek maksimum istek sayısı.
/// Bu sınır aşıldığında yeni istekler `BackendOverloadedError` (HTTP `503`) ile hemen reddedilir.
pub const DEFAULT_CANDLE_MAX_QUEUED: usize = 4;

/// Candle yürütme kuyruğunun anlık doluluk özeti.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CandleQueueSnapshot {
    pub active: usize,
    pub queued: usize,
    pub max_concurrent: usize,
    pub max_queued: usize,
}

#[cfg(test)]
type StepHookFn = Arc<dyn Fn(&dyn Fn() -> bool) -> Result<()> + Send + Sync>;

struct QueueSlotGuard {
    queued: Arc<AtomicUsize>,
}

impl QueueSlotGuard {
    fn new(queued: Arc<AtomicUsize>) -> Self {
        queued.fetch_add(1, Ordering::AcqRel);
        Self { queued }
    }
}

impl Drop for QueueSlotGuard {
    fn drop(&mut self) {
        self.queued.fetch_sub(1, Ordering::AcqRel);
    }
}

struct ExecutionPermit {
    exec: Option<OwnedSemaphorePermit>,
    admission: Option<OwnedSemaphorePermit>,
    active: Arc<AtomicUsize>,
}

impl Drop for ExecutionPermit {
    fn drop(&mut self) {
        self.active.fetch_sub(1, Ordering::AcqRel);
        drop(self.exec.take());
        drop(self.admission.take());
    }
}

struct CancelOnDrop {
    flag: Arc<AtomicBool>,
    armed: bool,
}

impl CancelOnDrop {
    fn new(flag: Arc<AtomicBool>) -> Self {
        Self { flag, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.flag.store(true, Ordering::Release);
        }
    }
}

struct CandleScheduler {
    max_concurrent: usize,
    max_queued: usize,
    admission_sem: Arc<Semaphore>,
    exec_sem: Arc<Semaphore>,
    active: Arc<AtomicUsize>,
    queued: Arc<AtomicUsize>,
}

impl CandleScheduler {
    fn new(max_concurrent: usize, max_queued: usize) -> Self {
        let max_concurrent = max_concurrent.max(1);
        let total_capacity = max_concurrent.saturating_add(max_queued);
        Self {
            max_concurrent,
            max_queued,
            admission_sem: Arc::new(Semaphore::new(total_capacity)),
            exec_sem: Arc::new(Semaphore::new(max_concurrent)),
            active: Arc::new(AtomicUsize::new(0)),
            queued: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn snapshot(&self) -> CandleQueueSnapshot {
        CandleQueueSnapshot {
            active: self.active.load(Ordering::Acquire),
            queued: self.queued.load(Ordering::Acquire),
            max_concurrent: self.max_concurrent,
            max_queued: self.max_queued,
        }
    }

    async fn acquire_permit(&self) -> Result<ExecutionPermit> {
        let admission = self
            .admission_sem
            .clone()
            .try_acquire_owned()
            .map_err(|_| {
                anyhow::Error::new(BackendOverloadedError {
                    backend: "candle-embedded",
                    active: self.active.load(Ordering::Acquire),
                    queued: self.queued.load(Ordering::Acquire),
                    max_concurrent: self.max_concurrent,
                    max_queued: self.max_queued,
                })
            })?;

        let queue_guard = QueueSlotGuard::new(Arc::clone(&self.queued));
        let exec = self
            .exec_sem
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| anyhow::anyhow!("Candle yürütme kuyruğu kapatıldı"))?;
        drop(queue_guard);

        self.active.fetch_add(1, Ordering::AcqRel);
        Ok(ExecutionPermit {
            exec: Some(exec),
            admission: Some(admission),
            active: Arc::clone(&self.active),
        })
    }
}

struct CandleEngineCore {
    model_id: String,
    model_config: CandleModelConfig,
    naming: WeightNaming,
    is_gguf: bool,
    tokenizer: Arc<Tokenizer>,
    devices: HybridDevicePlan,
    pinned: Arc<PinnedTier3>,
    pool: Arc<Mutex<ShardedNvmePool>>,
    last_telemetry: Arc<Mutex<PoolTelemetry>>,
    spillover: SpilloverSummary,
    evict_cold_layers: bool,
    eos_ids: HashSet<u32>,
    req_counter: AtomicU64,
    #[cfg(test)]
    step_hook: Arc<Mutex<Option<StepHookFn>>>,
}

/// Harici alt süreç gerektirmeden `candle-core` + `candle-nn` + `Rayon` + `ShardedNvmePool`
/// (sıfır kopyalı `memmap2` + `madvise` + LRU) ile hem `.safetensors` hem de kuantize `.gguf`
/// (Q4_K_M / Q8_0 / Q6_K) üzerinde katman-içi hibrit (GPU Attention + CPU/NVMe Sparse MoE)
/// çıkarım yapan tek-binary VeloceRS motoru.
///
/// Hem streaming (`stream_complete`) hem de streaming olmayan (`complete`) çıkarımlar Tokio
/// async iş parçacıklarını bloke etmeden `spawn_blocking` üzerinde ve sınırlı FIFO kuyruk /
/// `503` backpressure korumasıyla çalıştırılır.
pub struct CandleEmbeddedBackend {
    core: Arc<CandleEngineCore>,
    scheduler: Arc<CandleScheduler>,
}

impl CandleEmbeddedBackend {
    /// Varsayılan eşzamanlılık ve kuyruk sınırlarını özelleştirir.
    /// `max_concurrent` en az `1` olarak sınırlandırılır.
    pub fn with_concurrency_limits(mut self, max_concurrent: usize, max_queued: usize) -> Self {
        self.scheduler = Arc::new(CandleScheduler::new(max_concurrent, max_queued));
        self
    }

    /// Aktif ve kuyrukta bekleyen istek sayılarının anlık görüntüsünü döndürür.
    pub fn queue_snapshot(&self) -> CandleQueueSnapshot {
        self.scheduler.snapshot()
    }

    #[cfg(test)]
    fn set_test_step_hook(&self, hook: Option<StepHookFn>) {
        if let Ok(mut guard) = self.core.step_hook.lock() {
            *guard = hook;
        }
    }

    #[cfg(test)]
    fn with_test_step_hook<F>(self, hook: F) -> Self
    where
        F: Fn(&dyn Fn() -> bool) -> Result<()> + Send + Sync + 'static,
    {
        self.set_test_step_hook(Some(Arc::new(hook)));
        self
    }

    /// Bir `.gguf` dosyasını veya HuggingFace model dizinini (`config.json`, `tokenizer.json`,
    /// `*.safetensors` / `*.gguf`) açar; Katman 3 (Embedding / Norm / LM Head) ağırlıklarını
    /// `attn_device` üzerinde sabitler ve çözücü katmanlarını `ShardedNvmePool` üzerinde sıfır
    /// kopyalı eşlenmiş halde hazır tutar.
    pub fn load(config: CandleEmbeddedConfig) -> Result<Self> {
        Self::load_with_physical_budget(config, None)
    }

    /// `--nvme-gb 0` doğrulaması için isteğe bağlı açık fiziksel RAM+VRAM bütçesiyle modeli yükler.
    pub fn load_with_physical_budget(
        config: CandleEmbeddedConfig,
        physical_budget_override: Option<u64>,
    ) -> Result<Self> {
        let model_dir = if config.model_path.is_file() {
            config
                .model_path
                .parent()
                .context("Ağırlık dosyasının üst dizini bulunamadı")?
                .to_path_buf()
        } else {
            config.model_path.clone()
        };

        let mut pool = if config.nvme_quota_bytes == 0 {
            let physical_bytes =
                physical_budget_override.unwrap_or_else(detect_physical_vram_plus_ram_bytes);
            ensure_model_fits_without_nvme_budget(&config.model_path, physical_bytes)?;
            ShardedNvmePool::open_without_nvme_budget(
                &config.model_path,
                config.chunk_size_override,
                None,
            )?
        } else {
            ShardedNvmePool::open(
                &config.model_path,
                config.nvme_quota_bytes,
                config.chunk_size_override,
            )?
        };
        let is_gguf = pool.is_gguf();

        let (model_config, tokenizer) = if is_gguf {
            let ct = pool
                .read_gguf_content()?
                .context("GGUF başlığı okunamadı")?;
            let cfg = if model_dir.join("config.json").is_file() {
                let raw = std::fs::read_to_string(model_dir.join("config.json"))?;
                match serde_json::from_str(&raw) {
                    Ok(parsed) => parsed,
                    Err(json_err) => CandleModelConfig::from_gguf(&ct).with_context(|| {
                        format!(
                            "config.json ayrıştırılamadı ({json_err}) ve GGUF başlık metadata geri dönüşü de başarısız oldu"
                        )
                    })?,
                }
            } else {
                CandleModelConfig::from_gguf(&ct)?
            };
            cfg.validate()?;
            let tok = if model_dir.join("tokenizer.json").is_file() {
                Tokenizer::from_file(model_dir.join("tokenizer.json"))
                    .map_err(|err| anyhow::anyhow!("tokenizer.json yüklenemedi: {err}"))?
            } else {
                Tokenizer::from_gguf(&ct)
                    .map_err(|err| anyhow::anyhow!("GGUF gömülü tokenizer yüklenemedi: {err}"))?
            };
            (cfg, tok)
        } else {
            let cfg_path = model_dir.join("config.json");
            let cfg_raw = std::fs::read_to_string(&cfg_path).with_context(|| {
                format!("Model yapılandırması okunamadı: {}", cfg_path.display())
            })?;
            let cfg: CandleModelConfig = serde_json::from_str(&cfg_raw)
                .with_context(|| format!("config.json ayrıştırılamadı: {}", cfg_path.display()))?;
            cfg.validate()?;
            let tok_path = model_dir.join("tokenizer.json");
            let tok = Tokenizer::from_file(&tok_path).map_err(|err| {
                anyhow::anyhow!("tokenizer.json yüklenemedi ({}): {err}", tok_path.display())
            })?;
            (cfg, tok)
        };

        let naming = if pool.contains_tensor("token_embd.weight") {
            WeightNaming::Gguf
        } else {
            WeightNaming::HuggingFace
        };

        let devices =
            HybridDevicePlan::resolve(config.prefer_cuda, config.split_moe_to_cpu, is_gguf);
        let physical_bytes = detect_physical_vram_plus_ram_bytes();
        let spillover = pool.compute_spillover(physical_bytes);

        // Katman 3 (Sabitlenen kritik tensörler): Embedding, Final Norm ve LM Head -> attn_device.
        let embed_tokens = pool
            .read_tensor(
                naming.embed_tokens(),
                Some(devices.attn_dtype),
                &devices.attn_device,
            )
            .with_context(|| format!("{} yüklenemedi", naming.embed_tokens()))?;
        let final_norm = pool
            .read_tensor(
                naming.final_norm(),
                Some(devices.attn_dtype),
                &devices.attn_device,
            )
            .with_context(|| format!("{} yüklenemedi", naming.final_norm()))?;
        let lm_head = if model_config.tie_word_embeddings.unwrap_or(false)
            || !pool.contains_tensor(naming.lm_head())
        {
            QMatMul::Tensor(embed_tokens.clone())
        } else {
            pool.read_qmatmul(naming.lm_head(), devices.attn_dtype, &devices.attn_device)
                .with_context(|| format!("{} yüklenemedi", naming.lm_head()))?
        };

        let (rope_cos, rope_sin) = build_rope_tables(
            model_config.head_dim(),
            model_config.max_seq_len(),
            model_config.rope_theta(),
            devices.attn_dtype,
            &devices.attn_device,
        )?;

        let mut eos_ids = model_config.eos_ids();
        for tok_str in ["<|im_end|>", "<|endoftext|>", "</s>", "<end_of_turn>"] {
            if let Some(id) = tokenizer.token_to_id(tok_str) {
                eos_ids.insert(id);
            }
        }

        let pinned = Arc::new(PinnedTier3 {
            embed_tokens,
            final_norm,
            lm_head,
            rope_cos,
            rope_sin,
        });
        let initial_telemetry = pool.telemetry();

        let core = Arc::new(CandleEngineCore {
            model_id: config.model_id,
            model_config,
            naming,
            is_gguf,
            tokenizer: Arc::new(tokenizer),
            devices,
            pinned,
            pool: Arc::new(Mutex::new(pool)),
            last_telemetry: Arc::new(Mutex::new(initial_telemetry)),
            spillover,
            evict_cold_layers: config.evict_cold_layers,
            eos_ids,
            req_counter: AtomicU64::new(1),
            #[cfg(test)]
            step_hook: Arc::new(Mutex::new(None)),
        });

        Ok(Self {
            core,
            scheduler: Arc::new(CandleScheduler::new(
                DEFAULT_CANDLE_MAX_CONCURRENT,
                DEFAULT_CANDLE_MAX_QUEUED,
            )),
        })
    }

    pub fn device_label(&self) -> &'static str {
        self.core.device_label()
    }

    pub fn is_gguf(&self) -> bool {
        self.core.is_gguf
    }

    pub fn device_plan(&self) -> &HybridDevicePlan {
        &self.core.devices
    }

    pub fn spillover_summary(&self) -> &SpilloverSummary {
        &self.core.spillover
    }

    pub fn pool_telemetry(&self) -> Option<PoolTelemetry> {
        self.core.pool_telemetry()
    }

    pub fn shard_count(&self) -> usize {
        self.core.pool.lock().map(|p| p.shard_count()).unwrap_or(0)
    }

    pub fn is_moe(&self) -> bool {
        self.core.model_config.is_moe()
    }

    pub fn model_type_label(&self) -> &str {
        self.core
            .model_config
            .model_type
            .as_deref()
            .unwrap_or("transformer")
    }
}

impl CandleEngineCore {
    fn device_label(&self) -> &'static str {
        if self.devices.is_heterogeneous() {
            if self.is_gguf {
                "Hybrid: Attention+KV on CUDA[0] | Sparse MoE on CPU/NVMe (Rayon GGUF Q4K)"
            } else {
                "Hybrid: Attention+KV on CUDA[0] | Sparse MoE on CPU/NVMe (Rayon)"
            }
        } else {
            match self.devices.attn_device {
                Device::Cpu if self.is_gguf => "CPU (Candle pure-Rust Rayon + GGUF Q4K/SIMD)",
                Device::Cpu => "CPU (Candle pure-Rust Rayon + SIMD)",
                Device::Cuda(_) => "CUDA GPU (Candle native)",
                Device::Metal(_) => "Metal GPU (Candle native)",
            }
        }
    }

    fn pool_telemetry(&self) -> Option<PoolTelemetry> {
        if let Ok(pool) = self.pool.try_lock() {
            let snap = pool.telemetry();
            if let Ok(mut cached) = self.last_telemetry.lock() {
                *cached = snap.clone();
            }
            return Some(snap);
        }
        self.last_telemetry.lock().ok().map(|s| s.clone())
    }

    fn refresh_telemetry_snapshot(&self) {
        if let Ok(pool) = self.pool.lock() {
            let snap = pool.telemetry();
            if let Ok(mut cached) = self.last_telemetry.lock() {
                *cached = snap;
            }
        }
    }

    fn next_id(&self) -> String {
        let n = self.req_counter.fetch_add(1, Ordering::Relaxed);
        format!("msg_candle_{n:06}")
    }

    /// Tek bir ileri yayılım (prefill veya tek-token decode) adımını tüm katmanları
    /// `ShardedNvmePool` üzerinden katman-içi hibrit (Attention/KV -> `attn_device`,
    /// MoE Experts -> `expert_device` + Rayon) olarak çalıştırır.
    fn forward_step(
        &self,
        input_ids: &[u32],
        seqlen_offset: usize,
        kv_caches: &mut [Option<(Tensor, Tensor)>],
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<Tensor> {
        let seq_len = input_ids.len();
        if seq_len == 0 {
            bail!("Boş token dizisi forward_step içinde işlenemez.");
        }
        let max_seq_len = self.model_config.max_seq_len();
        if seqlen_offset
            .checked_add(seq_len)
            .is_none_or(|end| end > max_seq_len)
        {
            return Err(PromptTooLongError {
                prompt_tokens: seqlen_offset.saturating_add(seq_len),
                max_seq_len,
            }
            .into());
        }
        let attn_dev = &self.devices.attn_device;
        let attn_dt = self.devices.attn_dtype;
        let ids_tensor = Tensor::new(input_ids, attn_dev)?;
        let mut hidden = self
            .pinned
            .embed_tokens
            .index_select(&ids_tensor, 0)?
            .unsqueeze(0)?;

        let n_layers = self.model_config.num_hidden_layers;
        let n_heads = self.model_config.num_attention_heads;
        let n_kv_heads = self.model_config.kv_heads();
        let head_dim = self.model_config.head_dim();
        let eps = self.model_config.rms_norm_eps();
        let is_moe_model = self.model_config.is_moe();

        let cos = self.pinned.rope_cos.narrow(0, seqlen_offset, seq_len)?;
        let sin = self.pinned.rope_sin.narrow(0, seqlen_offset, seq_len)?;

        for (layer_idx, kv_slot) in kv_caches.iter_mut().enumerate().take(n_layers) {
            if is_cancelled() {
                bail!("Candle çıkarım isteği iptal edildi");
            }
            let prefix = self.naming.layer_prefix(layer_idx);

            // 1. Öngörülü NVMe ön-getirme (Lookahead Prefetch):
            //    MoE modellerinde soğuk uzmanları gereksiz yere okumamak için yalnızca
            //    sonraki katmanın attention + router tensörleri ön-getirilir.
            if layer_idx + 1 < n_layers
                && let Ok(mut pool) = self.pool.lock()
            {
                let next_idx = layer_idx + 1;
                if is_moe_model {
                    let _ = pool.prefetch_prefix(&self.naming.attn_prefetch_prefix(next_idx));
                    let _ = pool.prefetch_prefix(&self.naming.router_prefetch_prefix(next_idx));
                } else {
                    let _ =
                        pool.prefetch_prefix(&format!("{}.", self.naming.layer_prefix(next_idx)));
                }
            }

            // 2. Input RMSNorm + Self-Attention (QMatMul: GGUF'ta doğrudan Q4_K/Q8_0, safetensors'ta Tensor)
            let (in_norm_w, q_w, q_b, k_w, k_b, v_w, v_b, o_w, o_b, q_norm_w, k_norm_w) = {
                let mut pool = self
                    .pool
                    .lock()
                    .map_err(|_| anyhow::anyhow!("ShardedNvmePool kilidi zehirlendi"))?;
                let in_norm =
                    pool.read_tensor(&self.naming.input_norm(layer_idx), Some(attn_dt), attn_dev)?;
                let q_w =
                    pool.read_qmatmul(&self.naming.attn_proj(layer_idx, "q"), attn_dt, attn_dev)?;
                let q_b = read_optional_tensor(
                    &mut pool,
                    &self.naming.attn_bias(layer_idx, "q"),
                    attn_dt,
                    attn_dev,
                )?;
                let k_w =
                    pool.read_qmatmul(&self.naming.attn_proj(layer_idx, "k"), attn_dt, attn_dev)?;
                let k_b = read_optional_tensor(
                    &mut pool,
                    &self.naming.attn_bias(layer_idx, "k"),
                    attn_dt,
                    attn_dev,
                )?;
                let v_w =
                    pool.read_qmatmul(&self.naming.attn_proj(layer_idx, "v"), attn_dt, attn_dev)?;
                let v_b = read_optional_tensor(
                    &mut pool,
                    &self.naming.attn_bias(layer_idx, "v"),
                    attn_dt,
                    attn_dev,
                )?;
                let o_w =
                    pool.read_qmatmul(&self.naming.attn_proj(layer_idx, "o"), attn_dt, attn_dev)?;
                let o_b = read_optional_tensor(
                    &mut pool,
                    &self.naming.attn_bias(layer_idx, "o"),
                    attn_dt,
                    attn_dev,
                )?;
                let q_norm = read_optional_tensor(
                    &mut pool,
                    &self.naming.qk_norm(layer_idx, "q"),
                    attn_dt,
                    attn_dev,
                )?;
                let k_norm = read_optional_tensor(
                    &mut pool,
                    &self.naming.qk_norm(layer_idx, "k"),
                    attn_dt,
                    attn_dev,
                )?;
                (
                    in_norm, q_w, q_b, k_w, k_b, v_w, v_b, o_w, o_b, q_norm, k_norm,
                )
            };

            let normed = rms_norm(&hidden, &in_norm_w, eps)?;
            let mut q = qlinear_3d(&normed, &q_w, q_b.as_ref())?
                .reshape((1, seq_len, n_heads, head_dim))?
                .transpose(1, 2)?;
            let mut k = qlinear_3d(&normed, &k_w, k_b.as_ref())?
                .reshape((1, seq_len, n_kv_heads, head_dim))?
                .transpose(1, 2)?;
            let v = qlinear_3d(&normed, &v_w, v_b.as_ref())?
                .reshape((1, seq_len, n_kv_heads, head_dim))?
                .transpose(1, 2)?;

            if let Some(qn) = q_norm_w {
                q = rms_norm(&q.contiguous()?, &qn, eps)?;
            }
            if let Some(kn) = k_norm_w {
                k = rms_norm(&k.contiguous()?, &kn, eps)?;
            }

            q = candle_nn::rotary_emb::rope(&q.contiguous()?, &cos, &sin)?;
            k = candle_nn::rotary_emb::rope(&k.contiguous()?, &cos, &sin)?;

            let (k_full, v_full) = match kv_slot.take() {
                Some((prev_k, prev_v)) => (
                    Tensor::cat(&[&prev_k, &k], 2)?,
                    Tensor::cat(&[&prev_v, &v], 2)?,
                ),
                None => (k, v),
            };
            *kv_slot = Some((k_full.clone(), v_full.clone()));

            let total_seq_len = k_full.dim(2)?;
            let k_rep = repeat_kv(k_full, n_heads / n_kv_heads.max(1))?;
            let v_rep = repeat_kv(v_full, n_heads / n_kv_heads.max(1))?;

            let scale = 1.0 / (head_dim as f64).sqrt();
            let mut att = (q
                .contiguous()?
                .matmul(&k_rep.transpose(2, 3)?.contiguous()?)?
                * scale)?;

            if seq_len > 1 {
                let mask =
                    build_causal_mask(seq_len, total_seq_len, seqlen_offset, attn_dt, attn_dev)?;
                att = att.broadcast_add(&mask)?;
            }

            let probs = softmax_last_dim(&att)?;
            let ctx = probs
                .matmul(&v_rep.contiguous()?)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((1, seq_len, n_heads * head_dim))?;
            let attn_out = qlinear_3d(&ctx, &o_w, o_b.as_ref())?;
            hidden = (&hidden + &attn_out)?;

            // 3. Post-Attention RMSNorm + Dense SwiGLU veya Katman-İçi Hibrit Rayon Seyrek MoE
            let post_norm_w = {
                let mut pool = self
                    .pool
                    .lock()
                    .map_err(|_| anyhow::anyhow!("ShardedNvmePool kilidi zehirlendi"))?;
                pool.read_tensor(&self.naming.post_norm(layer_idx), Some(attn_dt), attn_dev)?
            };
            let mlp_in = rms_norm(&hidden, &post_norm_w, eps)?;
            let mlp_out = self.forward_mlp(layer_idx, &mlp_in)?;
            hidden = (&hidden + &mlp_out)?;

            // 4. Sıkı bellek modunda tamamlanan katmanı LRU kümesinden çıkar ve tavsiye
            //    niteliğinde MADV_DONTNEED ipucu gönder (global OS önbellek tahliyesi garanti edilmez).
            if self.evict_cold_layers
                && let Ok(mut pool) = self.pool.lock()
            {
                pool.evict_prefix(&format!("{prefix}."));
            }
        }

        // Katman 3 (Sabit): Son RMSNorm ve yalnızca son token üzerinde kuantize LM Head.
        let last_hidden = hidden.narrow(1, seq_len - 1, 1)?;
        let normed_out = rms_norm(&last_hidden, &self.pinned.final_norm, eps)?;
        let logits = qlinear_3d(&normed_out, &self.pinned.lm_head, None)?
            .squeeze(0)?
            .squeeze(0)?;
        Ok(logits)
    }

    /// Dense SwiGLU veya seyrek MoE (yalnızca aktif top-k uzmanları NVMe'den okuyup
    /// Rayon ile tüm çekirdeklere paralel dağıtan) MLP bloğu.
    fn forward_mlp(&self, layer_idx: usize, x: &Tensor) -> Result<Tensor> {
        let layer_prefix = self.naming.layer_prefix(layer_idx);

        enum MoeLayout {
            HfQwen {
                gate: String,
                experts_prefix: String,
            },
            HfMixtral {
                gate: String,
                experts_prefix: String,
            },
            GgufPacked {
                gate: String,
                gate_exps: String,
                up_exps: String,
                down_exps: String,
            },
            GgufSplit {
                gate: String,
                prefix: String,
            },
        }

        let moe_layout = {
            let pool = self
                .pool
                .lock()
                .map_err(|_| anyhow::anyhow!("ShardedNvmePool kilidi zehirlendi"))?;
            let qwen_gate = format!("{layer_prefix}.mlp.gate.weight");
            let mixtral_gate = format!("{layer_prefix}.block_sparse_moe.gate.weight");
            let gguf_gate = format!("{layer_prefix}.ffn_gate_inp.weight");
            let gguf_packed_g = format!("{layer_prefix}.ffn_gate_exps.weight");

            if pool.contains_tensor(&gguf_gate) {
                if pool.contains_tensor(&gguf_packed_g) {
                    Some(MoeLayout::GgufPacked {
                        gate: gguf_gate,
                        gate_exps: gguf_packed_g,
                        up_exps: format!("{layer_prefix}.ffn_up_exps.weight"),
                        down_exps: format!("{layer_prefix}.ffn_down_exps.weight"),
                    })
                } else {
                    Some(MoeLayout::GgufSplit {
                        gate: gguf_gate,
                        prefix: layer_prefix.clone(),
                    })
                }
            } else if pool.contains_tensor(&qwen_gate) {
                Some(MoeLayout::HfQwen {
                    gate: qwen_gate,
                    experts_prefix: format!("{layer_prefix}.mlp.experts"),
                })
            } else if pool.contains_tensor(&mixtral_gate) {
                Some(MoeLayout::HfMixtral {
                    gate: mixtral_gate,
                    experts_prefix: format!("{layer_prefix}.block_sparse_moe.experts"),
                })
            } else {
                None
            }
        };

        if let Some(layout) = moe_layout {
            return match layout {
                MoeLayout::HfQwen {
                    gate,
                    experts_prefix,
                } => self.forward_sparse_moe(x, &gate, ExpertSource::HfQwen(experts_prefix)),
                MoeLayout::HfMixtral {
                    gate,
                    experts_prefix,
                } => self.forward_sparse_moe(x, &gate, ExpertSource::HfMixtral(experts_prefix)),
                MoeLayout::GgufPacked {
                    gate,
                    gate_exps,
                    up_exps,
                    down_exps,
                } => self.forward_sparse_moe(
                    x,
                    &gate,
                    ExpertSource::GgufPacked {
                        gate_exps,
                        up_exps,
                        down_exps,
                    },
                ),
                MoeLayout::GgufSplit { gate, prefix } => {
                    self.forward_sparse_moe(x, &gate, ExpertSource::GgufSplit(prefix))
                }
            };
        }

        // Standart Dense SwiGLU MLP (QMatMul ile GGUF Q4_K / safetensors uyumlu)
        let exp_dev = &self.devices.expert_device;
        let exp_dt = self.devices.expert_dtype;
        let (gate_w, up_w, down_w) = {
            let mut pool = self
                .pool
                .lock()
                .map_err(|_| anyhow::anyhow!("ShardedNvmePool kilidi zehirlendi"))?;
            let g =
                pool.read_qmatmul(&self.naming.dense_mlp(layer_idx, "gate"), exp_dt, exp_dev)?;
            let u = pool.read_qmatmul(&self.naming.dense_mlp(layer_idx, "up"), exp_dt, exp_dev)?;
            let d =
                pool.read_qmatmul(&self.naming.dense_mlp(layer_idx, "down"), exp_dt, exp_dev)?;
            (g, u, d)
        };

        let x_mlp = if self.devices.is_heterogeneous() {
            x.to_device(exp_dev)?.to_dtype(exp_dt)?
        } else {
            x.clone()
        };
        let gate = silu(&qlinear_3d(&x_mlp, &gate_w, None)?)?;
        let up = qlinear_3d(&x_mlp, &up_w, None)?;
        let out = qlinear_3d(&(&gate * &up)?, &down_w, None)?;
        if self.devices.is_heterogeneous() {
            Ok(out
                .to_device(&self.devices.attn_device)?
                .to_dtype(self.devices.attn_dtype)?)
        } else {
            Ok(out)
        }
    }

    /// Gerçek seyrek + çok-çekirdekli (Rayon) + katman-içi hibrit MoE yürütücüsü:
    /// 1. Router `attn_device` (GPU/CPU) üzerinde top-k aktif uzmanları seçer.
    /// 2. `ShardedNvmePool` üzerinden YALNIZCA aktif yönlendirilen uzmanların bayt dilimleri
    ///    sıfır kopyalı `QMatMul` olarak `expert_device` (CPU RAM/NVMe) üzerine alınır;
    ///    soğuk uzmanların disk sayfalarına hiç dokunulmaz!
    /// 3. Aktif uzmanlar **Rayon `into_par_iter()`** ile tüm fiziksel CPU çekirdeklerine paralel
    ///    dağıtılarak hesaplanır ve sonuç tekrar `attn_device`'a döndürülür.
    fn forward_sparse_moe(
        &self,
        x: &Tensor,
        gate_name: &str,
        source: ExpertSource,
    ) -> Result<Tensor> {
        let (_b, seq_len, hidden_size) = x.dims3()?;
        let top_k = self.model_config.num_experts_per_tok.unwrap_or(2).max(1);
        let norm_topk = self.model_config.norm_topk_prob.unwrap_or(true);

        // 1. Router (attn_device: RTX 3050 VRAM veya CPU)
        let router_w = {
            let mut pool = self
                .pool
                .lock()
                .map_err(|_| anyhow::anyhow!("ShardedNvmePool kilidi zehirlendi"))?;
            pool.read_qmatmul(
                gate_name,
                self.devices.attn_dtype,
                &self.devices.attn_device,
            )?
        };

        let router_logits = qlinear_3d(x, &router_w, None)?.squeeze(0)?; // (seq_len, n_experts)
        let router_probs = softmax_last_dim(&router_logits.to_dtype(DType::F32)?)?;
        let probs_2d: Vec<Vec<f32>> = router_probs.to_vec2()?;

        // Her uzman için: (token_indeksi, yönlendirme_ağırlığı) listesi çıkar.
        let mut expert_assignments: BTreeMap<usize, Vec<(usize, f32)>> = BTreeMap::new();
        for (tok_idx, row) in probs_2d.iter().enumerate() {
            let mut indexed: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
            indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
            indexed.truncate(top_k);
            let sum: f32 = if norm_topk {
                indexed.iter().map(|(_, p)| *p).sum::<f32>().max(1e-9)
            } else {
                1.0
            };
            for (expert_id, prob) in indexed {
                expert_assignments
                    .entry(expert_id)
                    .or_default()
                    .push((tok_idx, prob / sum));
            }
        }

        // 2. Küçük aktivasyon vektörünü expert_device (CPU RAM)'a taşı.
        let exp_dev = &self.devices.expert_device;
        let exp_dt = self.devices.expert_dtype;
        let x_2d_exp = x.squeeze(0)?.to_device(exp_dev)?.to_dtype(exp_dt)?;

        struct ExpertJob {
            gate: QMatMul,
            up: QMatMul,
            down: QMatMul,
            assignments: Vec<(usize, f32)>,
        }

        // 3. YALNIZCA aktif uzman ağırlıklarını ShardedNvmePool'dan sıfır kopyalı QMatMul olarak al.
        let mut loaded_jobs: Vec<ExpertJob> = Vec::with_capacity(expert_assignments.len());
        {
            let mut pool = self
                .pool
                .lock()
                .map_err(|_| anyhow::anyhow!("ShardedNvmePool kilidi zehirlendi"))?;

            for (expert_id, assignments) in expert_assignments {
                let (gate, up, down) = match &source {
                    ExpertSource::HfQwen(prefix) => (
                        pool.read_qmatmul(
                            &format!("{prefix}.{expert_id}.gate_proj.weight"),
                            exp_dt,
                            exp_dev,
                        )?,
                        pool.read_qmatmul(
                            &format!("{prefix}.{expert_id}.up_proj.weight"),
                            exp_dt,
                            exp_dev,
                        )?,
                        pool.read_qmatmul(
                            &format!("{prefix}.{expert_id}.down_proj.weight"),
                            exp_dt,
                            exp_dev,
                        )?,
                    ),
                    ExpertSource::HfMixtral(prefix) => (
                        pool.read_qmatmul(
                            &format!("{prefix}.{expert_id}.w1.weight"),
                            exp_dt,
                            exp_dev,
                        )?,
                        pool.read_qmatmul(
                            &format!("{prefix}.{expert_id}.w3.weight"),
                            exp_dt,
                            exp_dev,
                        )?,
                        pool.read_qmatmul(
                            &format!("{prefix}.{expert_id}.w2.weight"),
                            exp_dt,
                            exp_dev,
                        )?,
                    ),
                    ExpertSource::GgufSplit(prefix) => (
                        pool.read_qmatmul(
                            &format!("{prefix}.ffn_gate.{expert_id}.weight"),
                            exp_dt,
                            exp_dev,
                        )?,
                        pool.read_qmatmul(
                            &format!("{prefix}.ffn_up.{expert_id}.weight"),
                            exp_dt,
                            exp_dev,
                        )?,
                        pool.read_qmatmul(
                            &format!("{prefix}.ffn_down.{expert_id}.weight"),
                            exp_dt,
                            exp_dev,
                        )?,
                    ),
                    ExpertSource::GgufPacked {
                        gate_exps,
                        up_exps,
                        down_exps,
                    } => (
                        pool.read_packed_expert_qmatmul(gate_exps, expert_id, exp_dev)?,
                        pool.read_packed_expert_qmatmul(up_exps, expert_id, exp_dev)?,
                        pool.read_packed_expert_qmatmul(down_exps, expert_id, exp_dev)?,
                    ),
                };
                loaded_jobs.push(ExpertJob {
                    gate,
                    up,
                    down,
                    assignments,
                });
            }
        }

        // 4. Rayon ile tüm aktif uzmanları CPU çekirdeklerine paralel dağıt!
        let partial_results: Result<Vec<Vec<(usize, Tensor)>>> = loaded_jobs
            .into_par_iter()
            .map(|job| -> Result<Vec<(usize, Tensor)>> {
                let ExpertJob {
                    gate: gate_w,
                    up: up_w,
                    down: down_w,
                    assignments,
                } = job;
                let mut local_out = Vec::with_capacity(assignments.len());
                for (tok_idx, weight) in assignments {
                    let tok_x = x_2d_exp.i(tok_idx)?.unsqueeze(0)?; // (1, hidden)
                    // Fused GEMV mümkünse (her iki ağırlık QTensor ise) tek SIMD geçişinde gate + up hesapla.
                    let (g_lin, u_lin) = match (&gate_w, &up_w) {
                        (QMatMul::QTensor(gq), QMatMul::QTensor(uq)) => {
                            let tok_f32 = if tok_x.dtype() == DType::F32 {
                                tok_x.clone()
                            } else {
                                tok_x.to_dtype(DType::F32)?
                            };
                            match QTensor::gemv_fused_shared_lhs(
                                &[gq.as_ref(), uq.as_ref()],
                                &tok_f32,
                            )? {
                                Some(mut pair) if pair.len() == 2 => {
                                    let u = pair.pop().unwrap().to_dtype(tok_x.dtype())?;
                                    let g = pair.pop().unwrap().to_dtype(tok_x.dtype())?;
                                    (g, u)
                                }
                                _ => (qlinear_2d(&tok_x, &gate_w)?, qlinear_2d(&tok_x, &up_w)?),
                            }
                        }
                        _ => (qlinear_2d(&tok_x, &gate_w)?, qlinear_2d(&tok_x, &up_w)?),
                    };
                    let act = (&silu(&g_lin)? * &u_lin)?;
                    let expert_out = qlinear_2d(&act, &down_w)?;
                    let scaled = (expert_out * (weight as f64))?;
                    local_out.push((tok_idx, scaled));
                }
                Ok(local_out)
            })
            .collect();

        let mut token_outputs: Vec<Option<Tensor>> = vec![None; seq_len];
        for batch in partial_results? {
            for (tok_idx, scaled) in batch {
                token_outputs[tok_idx] = match token_outputs[tok_idx].take() {
                    Some(acc) => Some((&acc + &scaled)?),
                    None => Some(scaled),
                };
            }
        }

        let rows: Vec<Tensor> = token_outputs
            .into_iter()
            .map(|opt| match opt {
                Some(t) => Ok(t),
                None => Tensor::zeros((1, hidden_size), exp_dt, exp_dev),
            })
            .collect::<candle_core::Result<Vec<_>>>()?;

        let stacked = Tensor::cat(&rows, 0)?.unsqueeze(0)?;
        if self.devices.is_heterogeneous() {
            Ok(stacked
                .to_device(&self.devices.attn_device)?
                .to_dtype(self.devices.attn_dtype)?)
        } else {
            Ok(stacked)
        }
    }

    fn run_generation(
        &self,
        req: &CanonicalRequest,
        stream_tx: Option<mpsc::Sender<StreamEvent>>,
        cancel: &AtomicBool,
    ) -> Result<CanonicalResponse> {
        let is_cancelled = || {
            cancel.load(Ordering::Acquire)
                || stream_tx.as_ref().is_some_and(mpsc::Sender::is_closed)
        };
        if is_cancelled() {
            bail!("Candle çıkarım isteği iptal edildi");
        }

        let id = self.next_id();
        let model = if req.model.trim().is_empty() {
            self.model_id.clone()
        } else {
            req.model.clone()
        };

        let prompt = format_chat_prompt(req);
        let encoding = self
            .tokenizer
            .encode(prompt, true)
            .map_err(|err| anyhow::anyhow!("Tokenize hatası: {err}"))?;
        let prompt_ids: Vec<u32> = encoding.get_ids().to_vec();
        if prompt_ids.is_empty() {
            bail!("Boş prompt token dizisi üretildi");
        }
        let max_seq_len = self.model_config.max_seq_len();
        if prompt_ids.len() > max_seq_len {
            return Err(PromptTooLongError {
                prompt_tokens: prompt_ids.len(),
                max_seq_len,
            }
            .into());
        }

        if let Some(ref tx) = stream_tx
            && tx
                .blocking_send(StreamEvent::Start {
                    id: id.clone(),
                    model: model.clone(),
                })
                .is_err()
        {
            bail!("Candle çıkarım isteği iptal edildi");
        }

        #[cfg(test)]
        {
            let hook = self.step_hook.lock().ok().and_then(|g| g.clone());
            if let Some(hook) = hook {
                hook(&is_cancelled)?;
            }
        }
        if is_cancelled() {
            bail!("Candle çıkarım isteği iptal edildi");
        }

        let max_new_tokens = req.max_tokens.unwrap_or(256).min(4096) as usize;
        let temperature = req.temperature.unwrap_or(0.0);
        let mut rng_state = 0x9E37_79B9_7F4A_7C15u64 ^ (prompt_ids.len() as u64);

        let mut kv_caches: Vec<Option<(Tensor, Tensor)>> =
            vec![None; self.model_config.num_hidden_layers];

        // Prefill
        let mut logits = self.forward_step(&prompt_ids, 0, &mut kv_caches, &is_cancelled)?;

        let mut generated_ids: Vec<u32> = Vec::with_capacity(max_new_tokens);
        let mut emitted_text = String::new();
        let mut tool_parser = ToolCallStreamParser::new();
        let mut stop_reason = StopReason::MaxTokens;

        for seqlen_offset in (prompt_ids.len()..).take(max_new_tokens) {
            if is_cancelled() {
                bail!("Candle çıkarım isteği iptal edildi");
            }
            let next_token = sample_next_token(&logits, temperature, &mut rng_state)?;
            if self.eos_ids.contains(&next_token) {
                stop_reason = StopReason::EndTurn;
                break;
            }

            generated_ids.push(next_token);

            if let Ok(full_decoded) = self.tokenizer.decode(&generated_ids, true)
                && full_decoded.len() > emitted_text.len()
                && full_decoded.is_char_boundary(emitted_text.len())
            {
                let delta = full_decoded[emitted_text.len()..].to_string();
                emitted_text = full_decoded;
                if !delta.is_empty() {
                    let events = tool_parser.push_chunk(&delta);
                    if let Some(ref tx) = stream_tx {
                        for ev in events {
                            if tx.blocking_send(ev).is_err() {
                                bail!("Candle çıkarım isteği iptal edildi");
                            }
                        }
                    }
                }
            }

            if generated_ids.len() >= max_new_tokens {
                break;
            }
            if seqlen_offset.saturating_add(1) >= max_seq_len {
                break;
            }

            logits =
                self.forward_step(&[next_token], seqlen_offset, &mut kv_caches, &is_cancelled)?;
        }

        if !generated_ids.is_empty()
            && let Ok(full_decoded) = self.tokenizer.decode(&generated_ids, true)
            && full_decoded.len() > emitted_text.len()
            && full_decoded.is_char_boundary(emitted_text.len())
        {
            let tail = full_decoded[emitted_text.len()..].to_string();
            let events = tool_parser.push_chunk(&tail);
            if let Some(ref tx) = stream_tx {
                for ev in events {
                    if tx.blocking_send(ev).is_err() {
                        bail!("Candle çıkarım isteği iptal edildi");
                    }
                }
            }
        }

        let (trailing_events, content, final_stop) = tool_parser.finish(stop_reason);
        if let Some(ref tx) = stream_tx {
            for ev in trailing_events {
                if tx.blocking_send(ev).is_err() {
                    bail!("Candle çıkarım isteği iptal edildi");
                }
            }
        }

        let usage = Usage {
            input_tokens: prompt_ids.len() as u32,
            output_tokens: generated_ids.len() as u32,
        };

        self.refresh_telemetry_snapshot();
        if let Some(tel) = self.pool_telemetry() {
            let cache_pct = tel
                .page_cache_hit_ratio
                .map(|r| format!("{:.0}%", r * 100.0))
                .unwrap_or_else(|| "N/A".to_string());
            let phys_mb_s = tel
                .last_physical_mb_s
                .map(|s| format!("{s:.1} MB/s"))
                .unwrap_or_else(|| "N/A".to_string());
            eprintln!(
                "[VeloceRS Candle+NVMe] device={} hits={} misses={} evictions={} logical={} B ({:.1} MB/s) physical_io={} B ({}, page_cache={}) | tokens={}/{}",
                self.device_label(),
                tel.cache_hits,
                tel.cache_misses,
                tel.evictions,
                tel.logical_bytes_accessed,
                tel.last_logical_mb_s,
                tel.physical_nvme_read_bytes,
                phys_mb_s,
                cache_pct,
                usage.input_tokens,
                usage.output_tokens,
            );
        }

        if let Some(ref tx) = stream_tx {
            let _ = tx.blocking_send(StreamEvent::Finish {
                stop_reason: final_stop,
                usage,
            });
        }

        Ok(CanonicalResponse {
            id,
            model,
            content,
            stop_reason: final_stop,
            usage,
        })
    }
}

fn format_panic_payload(payload: &(dyn Any + Send)) -> String {
    if let Some(msg) = payload.downcast_ref::<&str>() {
        (*msg).to_string()
    } else if let Some(msg) = payload.downcast_ref::<String>() {
        msg.clone()
    } else {
        "bilinmeyen panik".to_string()
    }
}

fn run_generation_guarded(
    core: &CandleEngineCore,
    req: &CanonicalRequest,
    stream_tx: Option<mpsc::Sender<StreamEvent>>,
    cancel: &AtomicBool,
) -> Result<CanonicalResponse> {
    match catch_unwind(AssertUnwindSafe(|| {
        core.run_generation(req, stream_tx, cancel)
    })) {
        Ok(res) => res,
        Err(payload) => bail!(
            "Candle blocking worker panikledi: {}",
            format_panic_payload(&*payload)
        ),
    }
}

impl InferenceBackend for CandleEmbeddedBackend {
    fn list_models(&self) -> Vec<String> {
        vec![self.core.model_id.clone()]
    }

    fn complete<'a>(
        &'a self,
        req: CanonicalRequest,
    ) -> Pin<Box<dyn Future<Output = Result<CanonicalResponse>> + Send + 'a>> {
        Box::pin(async move {
            let permit = self.scheduler.acquire_permit().await?;
            let core = Arc::clone(&self.core);
            let cancel = Arc::new(AtomicBool::new(false));
            let mut cancel_guard = CancelOnDrop::new(Arc::clone(&cancel));

            let handle = tokio::task::spawn_blocking(move || {
                let _permit = permit;
                run_generation_guarded(&core, &req, None, &cancel)
            });

            let join_res = handle.await;
            cancel_guard.disarm();

            match join_res {
                Ok(res) => res,
                Err(err) if err.is_panic() => {
                    bail!(
                        "Candle blocking worker panikledi: {}",
                        format_panic_payload(&*err.into_panic())
                    )
                }
                Err(err) => bail!("Candle blocking worker görevi iptal edildi: {err}"),
            }
        })
    }

    fn stream_complete<'a>(
        &'a self,
        req: CanonicalRequest,
    ) -> Pin<Box<dyn Future<Output = Result<mpsc::Receiver<StreamEvent>>> + Send + 'a>> {
        Box::pin(async move {
            let permit = self.scheduler.acquire_permit().await?;
            let core = Arc::clone(&self.core);
            let cancel = Arc::new(AtomicBool::new(false));
            let (tx, rx) = mpsc::channel::<StreamEvent>(64);

            tokio::task::spawn_blocking(move || {
                let _permit = permit;
                if let Err(err) = run_generation_guarded(&core, &req, Some(tx.clone()), &cancel)
                    && !tx.is_closed()
                {
                    let _ = tx.blocking_send(StreamEvent::Error(err.to_string()));
                }
            });

            Ok(rx)
        })
    }

    fn pool_telemetry(&self) -> Option<PoolTelemetry> {
        CandleEmbeddedBackend::pool_telemetry(self)
    }

    fn spillover_summary(&self) -> Option<SpilloverSummary> {
        Some(self.core.spillover.clone())
    }
}

fn select_compute_device(prefer_cuda: bool) -> (Device, DType) {
    #[cfg(feature = "cuda")]
    if prefer_cuda && let Ok(cuda_dev) = Device::new_cuda(0) {
        return (cuda_dev, DType::BF16);
    }
    let _ = prefer_cuda;
    (Device::Cpu, DType::F32)
}

fn detect_physical_vram_plus_ram_bytes() -> u64 {
    let ram_bytes = detect_cpu_and_memory()
        .map(|(_, mem)| mem.available_bytes)
        .unwrap_or(0);
    let (gpus, _) = detect_gpus();
    let vram_bytes: u64 = gpus.iter().map(|g| g.free_vram_bytes).sum();
    ram_bytes.saturating_add(vram_bytes)
}

fn read_optional_tensor(
    pool: &mut ShardedNvmePool,
    name: &str,
    dtype: DType,
    device: &Device,
) -> Result<Option<Tensor>> {
    if pool.contains_tensor(name) {
        Ok(Some(pool.read_tensor(name, Some(dtype), device)?))
    } else {
        Ok(None)
    }
}

enum ExpertSource {
    HfQwen(String),
    HfMixtral(String),
    GgufSplit(String),
    GgufPacked {
        gate_exps: String,
        up_exps: String,
        down_exps: String,
    },
}

fn qlinear_2d(x: &Tensor, weight: &QMatMul) -> Result<Tensor> {
    let orig_dtype = x.dtype();
    let x_in = if matches!(weight, QMatMul::QTensor(_)) && orig_dtype != DType::F32 {
        x.to_dtype(DType::F32)?
    } else {
        x.clone()
    };
    let y = weight.forward(&x_in)?;
    if y.dtype() != orig_dtype {
        Ok(y.to_dtype(orig_dtype)?)
    } else {
        Ok(y)
    }
}

fn qlinear_3d(x: &Tensor, weight: &QMatMul, bias: Option<&Tensor>) -> Result<Tensor> {
    let orig_dtype = x.dtype();
    let x_in = if matches!(weight, QMatMul::QTensor(_)) && orig_dtype != DType::F32 {
        x.to_dtype(DType::F32)?
    } else {
        x.clone()
    };
    let mut y = weight.forward(&x_in)?;
    if y.dtype() != orig_dtype {
        y = y.to_dtype(orig_dtype)?;
    }
    if let Some(b_vec) = bias {
        y = y.broadcast_add(b_vec)?;
    }
    Ok(y)
}

fn repeat_kv(x: Tensor, n_rep: usize) -> Result<Tensor> {
    if n_rep <= 1 {
        return Ok(x);
    }
    let (b, n_kv, seq_len, head_dim) = x.dims4()?;
    let expanded = x
        .unsqueeze(2)?
        .expand((b, n_kv, n_rep, seq_len, head_dim))?
        .reshape((b, n_kv * n_rep, seq_len, head_dim))?;
    Ok(expanded)
}

fn build_rope_tables(
    head_dim: usize,
    max_seq_len: usize,
    theta: f64,
    dtype: DType,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let half = head_dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| 1.0f32 / (theta.powf((2 * i) as f64 / head_dim as f64) as f32))
        .collect();

    let mut cos_data = Vec::with_capacity(max_seq_len * half);
    let mut sin_data = Vec::with_capacity(max_seq_len * half);
    for pos in 0..max_seq_len {
        for &freq in &inv_freq {
            let angle = (pos as f32) * freq;
            cos_data.push(angle.cos());
            sin_data.push(angle.sin());
        }
    }

    let cos = Tensor::from_vec(cos_data, (max_seq_len, half), device)?.to_dtype(dtype)?;
    let sin = Tensor::from_vec(sin_data, (max_seq_len, half), device)?.to_dtype(dtype)?;
    Ok((cos, sin))
}

fn build_causal_mask(
    seq_len: usize,
    total_seq_len: usize,
    seqlen_offset: usize,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    let mut mask = vec![0.0f32; seq_len * total_seq_len];
    for i in 0..seq_len {
        let allowed_max = seqlen_offset + i;
        for j in 0..total_seq_len {
            if j > allowed_max {
                mask[i * total_seq_len + j] = -1e9;
            }
        }
    }
    Ok(Tensor::from_vec(mask, (1, 1, seq_len, total_seq_len), device)?.to_dtype(dtype)?)
}

fn sample_next_token(logits: &Tensor, temperature: f32, rng_state: &mut u64) -> Result<u32> {
    let vals: Vec<f32> = logits.to_dtype(DType::F32)?.to_vec1()?;
    if vals.is_empty() {
        bail!("Logit vektörü boş");
    }

    if temperature <= 1e-5 {
        let (best_idx, _) = vals
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        return Ok(best_idx as u32);
    }

    let max_v = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = vals
        .iter()
        .map(|&v| ((v - max_v) / temperature).exp())
        .collect();
    let sum: f32 = probs.iter().sum::<f32>().max(1e-9);
    for p in &mut probs {
        *p /= sum;
    }

    // Xorshift64 deterministik hızlı örnekleme
    let mut x = *rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *rng_state = x;
    let r = (x as f64) / (u64::MAX as f64);

    let mut cdf = 0.0f64;
    for (idx, &p) in probs.iter().enumerate() {
        cdf += p as f64;
        if r <= cdf {
            return Ok(idx as u32);
        }
    }
    Ok((probs.len() - 1) as u32)
}

fn format_chat_prompt(req: &CanonicalRequest) -> String {
    let mut out = String::new();

    if !req.tools.is_empty() {
        out.push_str("<|im_start|>system\nAvailable tools:\n");
        for tool in &req.tools {
            out.push_str(&format!(
                "- {}: {} (schema: {})\n",
                tool.name,
                tool.description.as_deref().unwrap_or(""),
                tool.input_schema
            ));
        }
        out.push_str("To invoke a tool, wrap JSON in <tool_call>{\"name\":\"...\",\"arguments\":{...}}</tool_call>.\n<|im_end|>\n");
    }

    for msg in &req.messages {
        let role = match msg.role {
            CanonicalRole::System => "system",
            CanonicalRole::User => "user",
            CanonicalRole::Assistant => "assistant",
            CanonicalRole::Tool => "tool",
        };
        out.push_str(&format!("<|im_start|>{role}\n"));
        for block in &msg.content {
            match block {
                CanonicalContentBlock::Text(t) => {
                    out.push_str(t);
                    out.push('\n');
                }
                CanonicalContentBlock::ToolUse(tc) => {
                    out.push_str(&format!(
                        "<tool_call>{{\"name\":\"{}\",\"arguments\":{}}}</tool_call>\n",
                        tc.name, tc.arguments
                    ));
                }
                CanonicalContentBlock::ToolResult {
                    tool_use_id,
                    content,
                    ..
                } => {
                    out.push_str(&format!("[tool_result:{tool_use_id}] {content}\n"));
                }
            }
        }
        out.push_str("<|im_end|>\n");
    }

    out.push_str("<|im_start|>assistant\n");
    out
}

const TOOL_CALL_OPEN_TAG: &str = "<tool_call>";
const TOOL_CALL_CLOSE_TAG: &str = "</tool_call>";
const TOOL_ARGS_STREAM_CHUNK_BYTES: usize = 32;

enum ToolParserState {
    Normal,
    InToolCall(String),
}

/// Token akışından `<tool_call>...</tool_call>` bloklarını canlı olarak ayrıştırır.
/// Normal metni ham olarak sızdırmadan yayınlar; geçerli tool call'ları `ToolCallStart` ve
/// parçalanmış `ToolCallArgsDelta` olaylarına dönüştürür. Hem streaming hem de streaming
/// olmayan yanıtlar aynı parser'ı paylaşarak tam anlam eşdeğerliği sağlar.
pub(crate) struct ToolCallStreamParser {
    state: ToolParserState,
    pending_text: String,
    canonical_blocks: Vec<CanonicalContentBlock>,
    next_tool_index: usize,
    saw_tool_call: bool,
}

impl ToolCallStreamParser {
    pub(crate) fn new() -> Self {
        Self {
            state: ToolParserState::Normal,
            pending_text: String::new(),
            canonical_blocks: Vec::new(),
            next_tool_index: 0,
            saw_tool_call: false,
        }
    }

    pub(crate) fn push_chunk(&mut self, chunk: &str) -> Vec<StreamEvent> {
        let mut out = Vec::new();
        if chunk.is_empty() {
            return out;
        }
        self.pending_text.push_str(chunk);

        loop {
            match std::mem::replace(&mut self.state, ToolParserState::Normal) {
                ToolParserState::Normal => {
                    if let Some(open_idx) = self.pending_text.find(TOOL_CALL_OPEN_TAG) {
                        let prefix = self.pending_text[..open_idx].to_string();
                        self.pending_text
                            .drain(..open_idx + TOOL_CALL_OPEN_TAG.len());
                        self.push_text_block(&prefix, &mut out);
                        self.state = ToolParserState::InToolCall(String::new());
                    } else {
                        let keep =
                            longest_tag_prefix_suffix(&self.pending_text, TOOL_CALL_OPEN_TAG);
                        let flush_len = self.pending_text.len() - keep;
                        if flush_len > 0 {
                            let emit = self.pending_text[..flush_len].to_string();
                            self.pending_text.drain(..flush_len);
                            self.push_text_block(&emit, &mut out);
                        }
                        self.state = ToolParserState::Normal;
                        break;
                    }
                }
                ToolParserState::InToolCall(mut buf) => {
                    buf.push_str(&self.pending_text);
                    self.pending_text.clear();

                    if let Some(close_idx) = buf.find(TOOL_CALL_CLOSE_TAG) {
                        let inner = buf[..close_idx].to_string();
                        let rest = buf[close_idx + TOOL_CALL_CLOSE_TAG.len()..].to_string();
                        self.state = ToolParserState::Normal;
                        self.pending_text = rest;
                        self.handle_closed_tool_call(&inner, &mut out);
                    } else {
                        self.state = ToolParserState::InToolCall(buf);
                        break;
                    }
                }
            }
        }

        out
    }

    pub(crate) fn finish(
        mut self,
        default_stop: StopReason,
    ) -> (Vec<StreamEvent>, Vec<CanonicalContentBlock>, StopReason) {
        let mut out = Vec::new();
        match std::mem::replace(&mut self.state, ToolParserState::Normal) {
            ToolParserState::Normal => {
                let tail = std::mem::take(&mut self.pending_text);
                self.push_text_block(&tail, &mut out);
            }
            ToolParserState::InToolCall(mut buf) => {
                buf.push_str(&self.pending_text);
                self.pending_text.clear();
                let raw = format!("{TOOL_CALL_OPEN_TAG}{buf}");
                self.push_text_block(&raw, &mut out);
            }
        }

        if self.canonical_blocks.is_empty() {
            self.canonical_blocks
                .push(CanonicalContentBlock::Text(String::new()));
        }

        let final_stop = if self.saw_tool_call {
            StopReason::ToolUse
        } else {
            default_stop
        };
        (out, self.canonical_blocks, final_stop)
    }

    fn push_text_block(&mut self, text: &str, out: &mut Vec<StreamEvent>) {
        if text.is_empty() {
            return;
        }
        out.push(StreamEvent::TextDelta(text.to_string()));
        if let Some(CanonicalContentBlock::Text(existing)) = self.canonical_blocks.last_mut() {
            existing.push_str(text);
        } else {
            self.canonical_blocks
                .push(CanonicalContentBlock::Text(text.to_string()));
        }
    }

    fn emit_valid_tool_call(
        &mut self,
        name: String,
        arguments: serde_json::Value,
        out: &mut Vec<StreamEvent>,
    ) {
        let index = self.next_tool_index;
        self.next_tool_index += 1;
        let id = format!("call_candle_{index}");
        self.saw_tool_call = true;

        out.push(StreamEvent::ToolCallStart {
            index,
            id: id.clone(),
            name: name.clone(),
        });

        let args_json = serde_json::to_string(&arguments).unwrap_or_else(|_| "{}".to_string());
        for chunk in split_utf8_byte_chunks(&args_json, TOOL_ARGS_STREAM_CHUNK_BYTES) {
            out.push(StreamEvent::ToolCallArgsDelta {
                index,
                arguments_delta: chunk,
            });
        }

        self.canonical_blocks
            .push(CanonicalContentBlock::ToolUse(CanonicalToolCall {
                id,
                name,
                arguments,
            }));
    }

    fn handle_closed_tool_call(&mut self, inner: &str, out: &mut Vec<StreamEvent>) {
        if let Some((name, arguments)) = parse_tool_call_json(inner) {
            self.emit_valid_tool_call(name, arguments, out);
            return;
        }

        if let Some(nested_idx) = inner.rfind(TOOL_CALL_OPEN_TAG) {
            let nested_inner = &inner[nested_idx + TOOL_CALL_OPEN_TAG.len()..];
            if let Some((name, arguments)) = parse_tool_call_json(nested_inner) {
                let prefix = format!("{TOOL_CALL_OPEN_TAG}{}", &inner[..nested_idx]);
                self.push_text_block(&prefix, out);
                self.emit_valid_tool_call(name, arguments, out);
                return;
            }
        }

        let raw = format!("{TOOL_CALL_OPEN_TAG}{inner}{TOOL_CALL_CLOSE_TAG}");
        self.push_text_block(&raw, out);
    }
}

fn longest_tag_prefix_suffix(text: &str, tag: &str) -> usize {
    let max_len = tag.len().saturating_sub(1).min(text.len());
    for len in (1..=max_len).rev() {
        let start = text.len() - len;
        if text.is_char_boundary(start) && text.ends_with(&tag[..len]) {
            return len;
        }
    }
    0
}

fn split_utf8_byte_chunks(s: &str, max_bytes: usize) -> Vec<String> {
    if s.is_empty() {
        return Vec::new();
    }
    let limit = max_bytes.max(1);
    let mut chunks = Vec::new();
    let mut start = 0usize;

    while start < s.len() {
        let mut end = (start + limit).min(s.len());
        while end > start && !s.is_char_boundary(end) {
            end -= 1;
        }
        if end == start {
            end = start + s[start..].chars().next().map_or(1, char::len_utf8);
        }
        chunks.push(s[start..end].to_string());
        start = end;
    }

    chunks
}

fn parse_tool_call_json(raw: &str) -> Option<(String, serde_json::Value)> {
    let val: serde_json::Value = serde_json::from_str(raw.trim()).ok()?;
    let obj = val.as_object()?;
    let name = obj.get("name")?.as_str()?.trim();
    if name.is_empty() {
        return None;
    }

    let arguments = match obj.get("arguments") {
        None | Some(serde_json::Value::Null) => serde_json::json!({}),
        Some(serde_json::Value::Object(map)) => serde_json::Value::Object(map.clone()),
        Some(serde_json::Value::String(s)) => {
            let parsed: serde_json::Value = serde_json::from_str(s.trim()).ok()?;
            if parsed.is_object() {
                parsed
            } else {
                return None;
            }
        }
        Some(_) => return None,
    };

    Some((name.to_string(), arguments))
}

/// Model metni içinde `<tool_call>{...}</tool_call>` etiketi varsa `CanonicalContentBlock::ToolUse`
/// olarak ayrıştırır (streaming parser ile birebir aynı mantık).
#[cfg(test)]
fn parse_optional_tool_calls(
    text: &str,
    default_stop: StopReason,
) -> (Vec<CanonicalContentBlock>, StopReason) {
    let mut parser = ToolCallStreamParser::new();
    let _ = parser.push_chunk(text);
    let (_events, blocks, final_stop) = parser.finish(default_stop);
    (blocks, final_stop)
}

/// Verilen yolun gömülü Candle motoruyla yüklenebilir bir `.gguf` dosyası/dizini ya da
/// HuggingFace safetensors dizini (`config.json` + `tokenizer.json`) olup olmadığını denetler.
pub fn is_candle_model_path(path: &Path) -> bool {
    if path.is_file() {
        if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
        {
            return true;
        }
        return path.parent().is_some_and(|dir| {
            dir.join("config.json").exists() && dir.join("tokenizer.json").exists()
        });
    }
    if !path.is_dir() {
        return false;
    }
    if path.join("config.json").exists() && path.join("tokenizer.json").exists() {
        return true;
    }
    std::fs::read_dir(path)
        .ok()
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok())
        .any(|e| {
            e.path()
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
        })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::time::{SystemTime, UNIX_EPOCH};

    use safetensors::tensor::{Dtype as StDtype, TensorView};
    use serde_json::json;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};

    use super::*;
    use crate::bridge::{AppState, CanonicalMessage, build_router};

    struct TempDirGuard(PathBuf);

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn write_minimal_tokenizer(dir: &Path) {
        let tok_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                { "id": 0, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
                { "id": 1, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
                { "id": 2, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true }
            ],
            "normalizer": null,
            "pre_tokenizer": { "type": "Whitespace" },
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "<|endoftext|>": 0,
                    "<|im_start|>": 1,
                    "<|im_end|>": 2,
                    "system": 3,
                    "user": 4,
                    "assistant": 5,
                    "merhaba": 6,
                    "velocers": 7,
                    "rust": 8,
                    "nvme": 9,
                    "candle": 10,
                    "<unk>": 11
                },
                "unk_token": "<unk>"
            }
        });
        std::fs::write(
            dir.join("tokenizer.json"),
            serde_json::to_string_pretty(&tok_json).unwrap(),
        )
        .unwrap();
    }

    /// Gerçek bir küçük Dense Llama/Qwen3 safetensors modeli üretir (`2` katman, `hidden=16`, GQA `4/2`).
    fn create_synthetic_dense_model(tag: &str) -> TempDirGuard {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "velocers_candle_dense_{}_{}_{}",
            std::process::id(),
            nanos,
            tag
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let vocab = 12usize;
        let hidden = 16usize;
        let inter = 32usize;
        let n_heads = 4usize;
        let n_kv = 2usize;
        let head_dim = hidden / n_heads; // 4
        let n_layers = 2usize;

        let config = json!({
            "model_type": "qwen3",
            "hidden_size": hidden,
            "intermediate_size": inter,
            "num_hidden_layers": n_layers,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv,
            "head_dim": head_dim,
            "vocab_size": vocab,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "max_position_embeddings": 128,
            "tie_word_embeddings": false,
            "eos_token_id": [0, 2]
        });
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_string_pretty(&config).unwrap(),
        )
        .unwrap();
        write_minimal_tokenizer(&dir);

        let mut raw_bufs: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
        let insert_f32 = |bufs: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
                          name: String,
                          shape: Vec<usize>,
                          val: f32| {
            let count: usize = shape.iter().product();
            let vals: Vec<f32> = (0..count).map(|i| val + ((i % 7) as f32) * 0.01).collect();
            bufs.insert(name, (shape, f32_bytes(&vals)));
        };

        insert_f32(
            &mut raw_bufs,
            "model.embed_tokens.weight".into(),
            vec![vocab, hidden],
            0.05,
        );
        insert_f32(&mut raw_bufs, "model.norm.weight".into(), vec![hidden], 1.0);
        // Token 8 ("rust") için yüksek logit verecek şekilde lm_head ağırlığı
        let mut lm = vec![0.01f32; vocab * hidden];
        for j in 0..hidden {
            lm[8 * hidden + j] = 0.5;
        }
        raw_bufs.insert(
            "lm_head.weight".into(),
            (vec![vocab, hidden], f32_bytes(&lm)),
        );

        for i in 0..n_layers {
            let p = format!("model.layers.{i}");
            insert_f32(
                &mut raw_bufs,
                format!("{p}.input_layernorm.weight"),
                vec![hidden],
                1.0,
            );
            insert_f32(
                &mut raw_bufs,
                format!("{p}.post_attention_layernorm.weight"),
                vec![hidden],
                1.0,
            );
            insert_f32(
                &mut raw_bufs,
                format!("{p}.self_attn.q_proj.weight"),
                vec![n_heads * head_dim, hidden],
                0.02,
            );
            insert_f32(
                &mut raw_bufs,
                format!("{p}.self_attn.k_proj.weight"),
                vec![n_kv * head_dim, hidden],
                0.02,
            );
            insert_f32(
                &mut raw_bufs,
                format!("{p}.self_attn.v_proj.weight"),
                vec![n_kv * head_dim, hidden],
                0.02,
            );
            insert_f32(
                &mut raw_bufs,
                format!("{p}.self_attn.o_proj.weight"),
                vec![hidden, n_heads * head_dim],
                0.02,
            );
            insert_f32(
                &mut raw_bufs,
                format!("{p}.self_attn.q_norm.weight"),
                vec![head_dim],
                1.0,
            );
            insert_f32(
                &mut raw_bufs,
                format!("{p}.self_attn.k_norm.weight"),
                vec![head_dim],
                1.0,
            );
            insert_f32(
                &mut raw_bufs,
                format!("{p}.mlp.gate_proj.weight"),
                vec![inter, hidden],
                0.02,
            );
            insert_f32(
                &mut raw_bufs,
                format!("{p}.mlp.up_proj.weight"),
                vec![inter, hidden],
                0.02,
            );
            insert_f32(
                &mut raw_bufs,
                format!("{p}.mlp.down_proj.weight"),
                vec![hidden, inter],
                0.02,
            );
        }

        let views: BTreeMap<String, TensorView<'_>> = raw_bufs
            .iter()
            .map(|(k, (shape, bytes))| {
                (
                    k.clone(),
                    TensorView::new(StDtype::F32, shape.clone(), bytes).unwrap(),
                )
            })
            .collect();
        let st_bytes = safetensors::tensor::serialize(&views, None).unwrap();
        std::fs::write(dir.join("model.safetensors"), st_bytes).unwrap();

        TempDirGuard(dir)
    }

    /// 4 uzmanlı (`top_k = 2`) seyrek MoE safetensors modeli üretir; yalnızca 0 ve 1. uzmanların
    /// seçilmesini garantileyerek soğuk uzmanların (2 ve 3) NVMe'den hiç okunmadığını doğrular.
    fn create_synthetic_moe_model() -> TempDirGuard {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "velocers_candle_moe_{}_{}",
            std::process::id(),
            nanos
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let vocab = 12usize;
        let hidden = 8usize;
        let inter = 16usize;
        let n_heads = 2usize;
        let n_kv = 2usize;
        let head_dim = hidden / n_heads;
        let n_experts = 4usize;

        let config = json!({
            "model_type": "qwen3_moe",
            "hidden_size": hidden,
            "intermediate_size": inter,
            "num_hidden_layers": 1,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv,
            "head_dim": head_dim,
            "vocab_size": vocab,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "max_position_embeddings": 64,
            "tie_word_embeddings": true,
            "eos_token_id": 0,
            "num_local_experts": n_experts,
            "num_experts_per_tok": 2,
            "norm_topk_prob": true
        });
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_string_pretty(&config).unwrap(),
        )
        .unwrap();
        write_minimal_tokenizer(&dir);

        let mut raw_bufs: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
        let insert_const = |bufs: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
                            name: String,
                            shape: Vec<usize>,
                            val: f32| {
            let count: usize = shape.iter().product();
            bufs.insert(name, (shape, f32_bytes(&vec![val; count])));
        };

        insert_const(
            &mut raw_bufs,
            "model.embed_tokens.weight".into(),
            vec![vocab, hidden],
            0.25,
        );
        insert_const(&mut raw_bufs, "model.norm.weight".into(), vec![hidden], 1.0);
        insert_const(
            &mut raw_bufs,
            "model.layers.0.input_layernorm.weight".into(),
            vec![hidden],
            1.0,
        );
        insert_const(
            &mut raw_bufs,
            "model.layers.0.post_attention_layernorm.weight".into(),
            vec![hidden],
            1.0,
        );
        insert_const(
            &mut raw_bufs,
            "model.layers.0.self_attn.q_proj.weight".into(),
            vec![hidden, hidden],
            0.05,
        );
        insert_const(
            &mut raw_bufs,
            "model.layers.0.self_attn.k_proj.weight".into(),
            vec![hidden, hidden],
            0.05,
        );
        insert_const(
            &mut raw_bufs,
            "model.layers.0.self_attn.v_proj.weight".into(),
            vec![hidden, hidden],
            0.05,
        );
        insert_const(
            &mut raw_bufs,
            "model.layers.0.self_attn.o_proj.weight".into(),
            vec![hidden, hidden],
            0.05,
        );

        // Router gate: uzman 0 ve 1 pozitif yüksek, uzman 2 ve 3 negatif -> sadece 0 & 1 seçilir!
        let mut gate = vec![0.0f32; n_experts * hidden];
        for j in 0..hidden {
            gate[j] = 5.0;
            gate[hidden + j] = 4.0;
            gate[2 * hidden + j] = -5.0;
            gate[3 * hidden + j] = -6.0;
        }
        raw_bufs.insert(
            "model.layers.0.mlp.gate.weight".into(),
            (vec![n_experts, hidden], f32_bytes(&gate)),
        );

        for e in 0..n_experts {
            insert_const(
                &mut raw_bufs,
                format!("model.layers.0.mlp.experts.{e}.gate_proj.weight"),
                vec![inter, hidden],
                0.05,
            );
            insert_const(
                &mut raw_bufs,
                format!("model.layers.0.mlp.experts.{e}.up_proj.weight"),
                vec![inter, hidden],
                0.05,
            );
            insert_const(
                &mut raw_bufs,
                format!("model.layers.0.mlp.experts.{e}.down_proj.weight"),
                vec![hidden, inter],
                0.05,
            );
        }

        let views: BTreeMap<String, TensorView<'_>> = raw_bufs
            .iter()
            .map(|(k, (shape, bytes))| {
                (
                    k.clone(),
                    TensorView::new(StDtype::F32, shape.clone(), bytes).unwrap(),
                )
            })
            .collect();
        let st_bytes = safetensors::tensor::serialize(&views, None).unwrap();
        std::fs::write(dir.join("model.safetensors"), st_bytes).unwrap();

        TempDirGuard(dir)
    }

    #[tokio::test]
    async fn embedded_candle_streams_dense_layers_from_nvme_with_lru_eviction() {
        let model_dir = create_synthetic_dense_model("lru");

        // Küçük NVMe kotası (8 KiB) -> tüm 2 katman aynı anda sığamaz, LRU tahliyesi zorunlu!
        let cfg = CandleEmbeddedConfig {
            model_path: model_dir.0.clone(),
            model_id: "synthetic/qwen3-tiny".into(),
            nvme_quota_bytes: 8 * 1024,
            chunk_size_override: None,
            prefer_cuda: false,
            evict_cold_layers: true,
            split_moe_to_cpu: true,
        };

        let backend = CandleEmbeddedBackend::load(cfg).expect("Gömülü Candle motoru yüklenmeli");
        assert_eq!(backend.shard_count(), 1);
        assert!(!backend.is_moe());

        let req = CanonicalRequest {
            model: "synthetic/qwen3-tiny".into(),
            messages: vec![CanonicalMessage {
                role: CanonicalRole::User,
                content: vec![CanonicalContentBlock::Text("merhaba velocers".into())],
            }],
            tools: Vec::new(),
            max_tokens: Some(4),
            temperature: Some(0.0),
            stream: false,
        };

        let resp = backend
            .complete(req)
            .await
            .expect("Çıkarım başarılı olmalı");
        assert_eq!(resp.usage.output_tokens, 4);
        match &resp.content[0] {
            CanonicalContentBlock::Text(text) => {
                assert!(
                    text.contains("rust"),
                    "Beklenen yüksek logitli 'rust' tokenı üretilmeli, gelen: {text}"
                );
            }
            other => panic!("Beklenen metin yanıtı, gelen: {other:?}"),
        }

        let tel = backend.pool_telemetry().expect("NVMe telemetrisi olmalı");
        assert!(tel.logical_bytes_accessed > 0);
        assert!(
            tel.evictions > 0,
            "Sıkı kota + evict_cold_layers tahliye üretmeli"
        );
    }

    #[tokio::test]
    async fn embedded_candle_moe_only_streams_active_routed_experts() {
        let model_dir = create_synthetic_moe_model();

        let cfg = CandleEmbeddedConfig {
            model_path: model_dir.0.clone(),
            model_id: "synthetic/qwen3-moe-tiny".into(),
            nvme_quota_bytes: 1024 * 1024,
            chunk_size_override: None,
            prefer_cuda: false,
            evict_cold_layers: false,
            split_moe_to_cpu: true,
        };

        let backend = CandleEmbeddedBackend::load(cfg).expect("MoE Candle motoru yüklenmeli");
        assert!(backend.is_moe());

        let req = CanonicalRequest {
            model: "synthetic/qwen3-moe-tiny".into(),
            messages: vec![CanonicalMessage {
                role: CanonicalRole::User,
                content: vec![CanonicalContentBlock::Text("merhaba".into())],
            }],
            tools: Vec::new(),
            max_tokens: Some(2),
            temperature: Some(0.0),
            stream: false,
        };

        let resp = backend
            .complete(req)
            .await
            .expect("MoE çıkarımı başarılı olmalı");
        assert_eq!(resp.usage.output_tokens, 2);

        // Toplam tensör: embed(1) + norm(1) + layer0 norms/attn/gate(7) + 4 uzman * 3(12) = 21 tensör.
        // Yalnızca uzman 0 ve 1 (6 tensör) okunmalı; soğuk uzman 2 ve 3 (6 tensör) HİÇ okunmamalı!
        let tel = backend.pool_telemetry().unwrap();
        assert_eq!(tel.total_layers, 21);
        assert_eq!(
            tel.resident_layers, 15,
            "Soğuk 2 uzman (6 tensör) NVMe'den hiç okunmamalı!"
        );
    }

    #[tokio::test]
    async fn embedded_candle_serves_live_openai_and_anthropic_sse_over_axum() {
        let model_dir = create_synthetic_dense_model("http");
        let cfg = CandleEmbeddedConfig {
            model_path: model_dir.0.clone(),
            model_id: "synthetic/qwen3-tiny".into(),
            nvme_quota_bytes: 1024 * 1024,
            chunk_size_override: None,
            prefer_cuda: false,
            evict_cold_layers: false,
            split_moe_to_cpu: true,
        };

        let engine = Arc::new(CandleEmbeddedBackend::load(cfg).unwrap());
        let state = Arc::new(AppState::with_backend_for_test(
            "synthetic/qwen3-tiny",
            engine,
            "candle-embedded",
        ));
        let app = build_router(state);

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        // OpenAI SSE canlı token akışı testi
        let body = json!({
            "model": "synthetic/qwen3-tiny",
            "stream": true,
            "max_tokens": 3,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": "merhaba"}]
        })
        .to_string();

        let mut stream = TcpStream::connect(addr).await.unwrap();
        let req_raw = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(req_raw.as_bytes()).await.unwrap();
        let mut resp_raw = String::new();
        stream.read_to_string(&mut resp_raw).await.unwrap();

        assert!(resp_raw.contains("200 OK"));
        assert!(resp_raw.to_ascii_lowercase().contains("text/event-stream"));
        assert!(resp_raw.contains("chat.completion.chunk"));
        assert!(resp_raw.contains("rust"));
        assert!(resp_raw.contains("data: [DONE]"));

        // Anthropic /v1/messages SSE canlı token akışı testi
        let ant_body = json!({
            "model": "synthetic/qwen3-tiny",
            "stream": true,
            "max_tokens": 2,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": "merhaba"}]
        })
        .to_string();
        let mut stream2 = TcpStream::connect(addr).await.unwrap();
        let req_raw2 = format!(
            "POST /v1/messages HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{ant_body}",
            ant_body.len()
        );
        stream2.write_all(req_raw2.as_bytes()).await.unwrap();
        let mut resp_raw2 = String::new();
        stream2.read_to_string(&mut resp_raw2).await.unwrap();

        assert!(resp_raw2.contains("200 OK"));
        assert!(resp_raw2.contains("event: message_start"));
        assert!(resp_raw2.contains("event: content_block_delta"));
        assert!(resp_raw2.contains("rust"));
        assert!(resp_raw2.contains("event: message_stop"));
    }

    #[tokio::test]
    async fn embedded_candle_gguf_q4k_packed_moe_streams_only_active_experts_with_rayon() {
        use candle_core::quantized::{GgmlDType, QTensor};

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "velocers_candle_gguf_q4k_{}_{}",
            std::process::id(),
            nanos
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let _guard = TempDirGuard(dir.clone());
        write_minimal_tokenizer(&dir);

        // Q4_K blok boyutu = 256 -> hidden = 256, inter = 256, 4 uzman (top_k = 2)
        let vocab = 12usize;
        let hidden = 256usize;
        let inter = 256usize;
        let n_heads = 4usize;
        let n_kv = 2usize;
        let head_dim = hidden / n_heads; // 64
        let n_experts = 4usize;
        let dev = Device::Cpu;

        let make_qt = |vals: Vec<f32>, shape: &[usize], dt: GgmlDType| -> QTensor {
            let t = Tensor::from_vec(vals, shape, &dev).unwrap();
            QTensor::quantize(&t, dt).unwrap()
        };

        let emb = make_qt(
            vec![0.15f32; vocab * hidden],
            &[vocab, hidden],
            GgmlDType::Q8_0,
        );
        let out_norm = make_qt(vec![1.0f32; hidden], &[hidden], GgmlDType::F32);
        let mut lm_vals = vec![0.01f32; vocab * hidden];
        for j in 0..hidden {
            lm_vals[8 * hidden + j] = 0.5; // token 8 = "rust"
        }
        let lm_head = make_qt(lm_vals, &[vocab, hidden], GgmlDType::Q8_0);

        let in_norm = make_qt(vec![1.0f32; hidden], &[hidden], GgmlDType::F32);
        let post_norm = make_qt(vec![1.0f32; hidden], &[hidden], GgmlDType::F32);
        let q_w = make_qt(
            vec![0.02f32; n_heads * head_dim * hidden],
            &[n_heads * head_dim, hidden],
            GgmlDType::Q4K,
        );
        let k_w = make_qt(
            vec![0.02f32; n_kv * head_dim * hidden],
            &[n_kv * head_dim, hidden],
            GgmlDType::Q4K,
        );
        let v_w = make_qt(
            vec![0.02f32; n_kv * head_dim * hidden],
            &[n_kv * head_dim, hidden],
            GgmlDType::Q4K,
        );
        let o_w = make_qt(
            vec![0.02f32; hidden * n_heads * head_dim],
            &[hidden, n_heads * head_dim],
            GgmlDType::Q4K,
        );

        // Router gate: uzman 0 ve 1 pozitif, 2 ve 3 negatif -> sadece uzman 0 ve 1 seçilir!
        let mut gate_vals = vec![0.0f32; n_experts * hidden];
        for j in 0..hidden {
            gate_vals[j] = 5.0;
            gate_vals[hidden + j] = 4.0;
            gate_vals[2 * hidden + j] = -5.0;
            gate_vals[3 * hidden + j] = -6.0;
        }
        let router = make_qt(gate_vals, &[n_experts, hidden], GgmlDType::F32);

        // Paketli 3B Q4_K uzman tensörleri: [4, 256, 256]
        let gate_exps = make_qt(
            vec![0.02f32; n_experts * inter * hidden],
            &[n_experts, inter, hidden],
            GgmlDType::Q4K,
        );
        let up_exps = make_qt(
            vec![0.02f32; n_experts * inter * hidden],
            &[n_experts, inter, hidden],
            GgmlDType::Q4K,
        );
        let down_exps = make_qt(
            vec![0.02f32; n_experts * hidden * inter],
            &[n_experts, hidden, inter],
            GgmlDType::Q4K,
        );

        let arch = gguf_file::Value::String("qwen3moe".into());
        let emb_len = gguf_file::Value::U32(hidden as u32);
        let blocks = gguf_file::Value::U32(1);
        let heads = gguf_file::Value::U32(n_heads as u32);
        let kv_heads = gguf_file::Value::U32(n_kv as u32);
        let k_len = gguf_file::Value::U32(head_dim as u32);
        let eps = gguf_file::Value::F32(1e-5);
        let rope = gguf_file::Value::F32(10000.0);
        let ctx_len = gguf_file::Value::U32(128);
        let exp_cnt = gguf_file::Value::U32(n_experts as u32);
        let exp_used = gguf_file::Value::U32(2);
        let eos_v = gguf_file::Value::U32(0);

        let metadata: Vec<(&str, &gguf_file::Value)> = vec![
            ("general.architecture", &arch),
            ("qwen3moe.embedding_length", &emb_len),
            ("qwen3moe.block_count", &blocks),
            ("qwen3moe.attention.head_count", &heads),
            ("qwen3moe.attention.head_count_kv", &kv_heads),
            ("qwen3moe.attention.key_length", &k_len),
            ("qwen3moe.attention.layer_norm_rms_epsilon", &eps),
            ("qwen3moe.rope.freq_base", &rope),
            ("qwen3moe.context_length", &ctx_len),
            ("qwen3moe.expert_count", &exp_cnt),
            ("qwen3moe.expert_used_count", &exp_used),
            ("tokenizer.ggml.eos_token_id", &eos_v),
        ];

        let tensors: Vec<(&str, &QTensor)> = vec![
            ("token_embd.weight", &emb),
            ("output_norm.weight", &out_norm),
            ("output.weight", &lm_head),
            ("blk.0.attn_norm.weight", &in_norm),
            ("blk.0.ffn_norm.weight", &post_norm),
            ("blk.0.attn_q.weight", &q_w),
            ("blk.0.attn_k.weight", &k_w),
            ("blk.0.attn_v.weight", &v_w),
            ("blk.0.attn_output.weight", &o_w),
            ("blk.0.ffn_gate_inp.weight", &router),
            ("blk.0.ffn_gate_exps.weight", &gate_exps),
            ("blk.0.ffn_up_exps.weight", &up_exps),
            ("blk.0.ffn_down_exps.weight", &down_exps),
        ];

        let gguf_path = dir.join("tiny-qwen3-moe-q4k.gguf");
        let mut f = std::fs::File::create(&gguf_path).unwrap();
        gguf_file::write(&mut f, &metadata, &tensors).unwrap();
        drop(f);

        assert!(is_candle_model_path(&gguf_path));

        let cfg = CandleEmbeddedConfig {
            model_path: gguf_path,
            model_id: "synthetic/qwen3-moe-q4k-gguf".into(),
            nvme_quota_bytes: 16 * 1024 * 1024,
            chunk_size_override: None,
            prefer_cuda: false,
            evict_cold_layers: false,
            split_moe_to_cpu: true,
        };

        let backend = CandleEmbeddedBackend::load(cfg).expect("Q4_K GGUF MoE motoru yüklenmeli");
        assert!(backend.is_gguf());
        assert!(backend.is_moe());
        assert_eq!(backend.model_type_label(), "qwen3moe");
        assert!(backend.device_label().contains("GGUF Q4K"));

        let req = CanonicalRequest {
            model: "synthetic/qwen3-moe-q4k-gguf".into(),
            messages: vec![CanonicalMessage {
                role: CanonicalRole::User,
                content: vec![CanonicalContentBlock::Text("merhaba velocers".into())],
            }],
            tools: Vec::new(),
            max_tokens: Some(3),
            temperature: Some(0.0),
            stream: false,
        };

        let resp = backend
            .complete(req)
            .await
            .expect("GGUF Q4_K MoE çıkarımı başarılı olmalı");
        assert_eq!(resp.usage.output_tokens, 3);
        match &resp.content[0] {
            CanonicalContentBlock::Text(text) => assert!(text.contains("rust"), "gelen: {text}"),
            other => panic!("Beklenen metin, gelen: {other:?}"),
        }

        // 10 temel tensör + YALNIZCA aktif 2 uzman x 3 matris (6 sanal dilim) = 16 yerleşik öğe;
        // soğuk uzman 2 ve 3'ün (6 dilim) disk sayfalarına hiç dokunulmamış olmalı!
        let tel = backend.pool_telemetry().unwrap();
        assert_eq!(tel.resident_layers, 16);
        assert!(tel.logical_bytes_accessed > 0);
    }

    struct ScriptedCandleParserBackend {
        model: String,
        chunks: Vec<String>,
        default_stop: StopReason,
    }

    impl ScriptedCandleParserBackend {
        fn new(model: &str, chunks: Vec<&str>, default_stop: StopReason) -> Self {
            Self {
                model: model.to_string(),
                chunks: chunks.into_iter().map(str::to_string).collect(),
                default_stop,
            }
        }
    }

    impl InferenceBackend for ScriptedCandleParserBackend {
        fn list_models(&self) -> Vec<String> {
            vec![self.model.clone()]
        }

        fn complete<'a>(
            &'a self,
            _req: CanonicalRequest,
        ) -> Pin<Box<dyn Future<Output = Result<CanonicalResponse>> + Send + 'a>> {
            Box::pin(async move {
                let full_text: String = self.chunks.concat();
                let mut parser = ToolCallStreamParser::new();
                let _ = parser.push_chunk(&full_text);
                let (_events, content, final_stop) = parser.finish(self.default_stop);
                Ok(CanonicalResponse {
                    id: "resp_scripted_0".to_string(),
                    model: self.model.clone(),
                    content,
                    stop_reason: final_stop,
                    usage: Usage {
                        input_tokens: 12,
                        output_tokens: 24,
                    },
                })
            })
        }

        fn stream_complete<'a>(
            &'a self,
            _req: CanonicalRequest,
        ) -> Pin<Box<dyn Future<Output = Result<mpsc::Receiver<StreamEvent>>> + Send + 'a>>
        {
            let model = self.model.clone();
            let chunks = self.chunks.clone();
            let default_stop = self.default_stop;
            Box::pin(async move {
                let (tx, rx) = mpsc::channel::<StreamEvent>(64);
                tokio::spawn(async move {
                    let _ = tx
                        .send(StreamEvent::Start {
                            id: "resp_scripted_0".to_string(),
                            model,
                        })
                        .await;
                    let mut parser = ToolCallStreamParser::new();
                    for chunk in &chunks {
                        for ev in parser.push_chunk(chunk) {
                            if tx.send(ev).await.is_err() {
                                return;
                            }
                        }
                    }
                    let (trailing, _blocks, final_stop) = parser.finish(default_stop);
                    for ev in trailing {
                        if tx.send(ev).await.is_err() {
                            return;
                        }
                    }
                    let _ = tx
                        .send(StreamEvent::Finish {
                            stop_reason: final_stop,
                            usage: Usage {
                                input_tokens: 12,
                                output_tokens: 24,
                            },
                        })
                        .await;
                });
                Ok(rx)
            })
        }
    }

    type ParsedToolCall = (String, String, serde_json::Value);
    type IndexedToolCall = (usize, String, String, serde_json::Value);
    type StreamParseResult = (String, Vec<IndexedToolCall>, Vec<usize>, StopReason);
    type SseExtractResult = (String, Vec<ParsedToolCall>, BTreeMap<usize, usize>, String);

    fn collect_stream_events(chunks: &[&str], default_stop: StopReason) -> StreamParseResult {
        let mut parser = ToolCallStreamParser::new();
        let mut all_events = Vec::new();
        for c in chunks {
            all_events.extend(parser.push_chunk(c));
        }
        let (trailing, _blocks, final_stop) = parser.finish(default_stop);
        all_events.extend(trailing);

        let mut text = String::new();
        let mut starts: BTreeMap<usize, (String, String, String)> = BTreeMap::new();
        let mut delta_counts: BTreeMap<usize, usize> = BTreeMap::new();

        for ev in all_events {
            match ev {
                StreamEvent::TextDelta(t) => text.push_str(&t),
                StreamEvent::ToolCallStart { index, id, name } => {
                    starts.insert(index, (id, name, String::new()));
                }
                StreamEvent::ToolCallArgsDelta {
                    index,
                    arguments_delta,
                } => {
                    *delta_counts.entry(index).or_default() += 1;
                    starts
                        .get_mut(&index)
                        .expect("ToolCallStart must precede ToolCallArgsDelta")
                        .2
                        .push_str(&arguments_delta);
                }
                _ => {}
            }
        }

        let calls = starts
            .into_iter()
            .map(|(idx, (id, name, raw_args))| {
                let parsed = serde_json::from_str(&raw_args).expect("args must be valid JSON");
                (idx, id, name, parsed)
            })
            .collect();
        let counts = delta_counts.into_values().collect();
        (text, calls, counts, final_stop)
    }

    fn split_by_max_bytes(s: &str, step: usize) -> Vec<String> {
        let mut out = Vec::new();
        let mut start = 0;
        while start < s.len() {
            let mut end = (start + step).min(s.len());
            while end < s.len() && !s.is_char_boundary(end) {
                end += 1;
            }
            out.push(s[start..end].to_string());
            start = end;
        }
        out
    }

    fn parse_canonical_summary(
        blocks: Vec<CanonicalContentBlock>,
    ) -> (String, Vec<(String, String, serde_json::Value)>) {
        let mut text = String::new();
        let mut calls = Vec::new();
        for block in blocks {
            match block {
                CanonicalContentBlock::Text(t) => text.push_str(&t),
                CanonicalContentBlock::ToolUse(tc) => calls.push((tc.id, tc.name, tc.arguments)),
                CanonicalContentBlock::ToolResult { .. } => {}
            }
        }
        (text, calls)
    }

    async fn send_http_json(
        addr: std::net::SocketAddr,
        path: &str,
        body: &serde_json::Value,
    ) -> String {
        let payload = body.to_string();
        let mut stream = TcpStream::connect(addr).await.unwrap();
        let req_raw = format!(
            "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        );
        stream.write_all(req_raw.as_bytes()).await.unwrap();
        let mut resp_raw = String::new();
        stream.read_to_string(&mut resp_raw).await.unwrap();
        resp_raw
    }

    fn split_http_body(raw: &str) -> &str {
        raw.split_once("\r\n\r\n")
            .map(|(_, b)| b)
            .expect("HTTP yanıtında gövde ayracı olmalı")
    }

    fn extract_openai_sse(body: &str) -> SseExtractResult {
        let mut text = String::new();
        let mut calls: BTreeMap<usize, (String, String, String)> = BTreeMap::new();
        let mut arg_deltas: BTreeMap<usize, usize> = BTreeMap::new();
        let mut finish_reason = String::new();
        let mut saw_done = false;

        for line in body.lines() {
            let Some(data) = line.strip_prefix("data: ") else {
                continue;
            };
            if data == "[DONE]" {
                saw_done = true;
                continue;
            }
            let val: serde_json::Value = serde_json::from_str(data).unwrap();
            let choice = &val["choices"][0];
            if let Some(c) = choice["delta"]["content"].as_str() {
                text.push_str(c);
            }
            if let Some(tcs) = choice["delta"]["tool_calls"].as_array() {
                for tc in tcs {
                    let idx = tc["index"].as_u64().unwrap() as usize;
                    let entry = calls.entry(idx).or_default();
                    if let Some(id) = tc["id"].as_str() {
                        entry.0 = id.to_string();
                    }
                    if let Some(name) = tc["function"]["name"].as_str() {
                        entry.1 = name.to_string();
                    }
                    if let Some(arg) = tc["function"]["arguments"].as_str()
                        && !arg.is_empty()
                    {
                        *arg_deltas.entry(idx).or_default() += 1;
                        entry.2.push_str(arg);
                    }
                }
            }
            if let Some(fr) = choice["finish_reason"].as_str() {
                finish_reason = fr.to_string();
            }
        }
        assert!(saw_done, "OpenAI SSE yanıtı data: [DONE] ile bitmeli");

        let parsed_calls = calls
            .into_values()
            .map(|(id, name, raw)| {
                let args: serde_json::Value = serde_json::from_str(&raw).unwrap();
                (id, name, args)
            })
            .collect();
        (text, parsed_calls, arg_deltas, finish_reason)
    }

    fn extract_anthropic_sse(body: &str) -> SseExtractResult {
        let mut text = String::new();
        let mut blocks: BTreeMap<usize, (String, String, String)> = BTreeMap::new();
        let mut tool_indices: Vec<usize> = Vec::new();
        let mut arg_deltas: BTreeMap<usize, usize> = BTreeMap::new();
        let mut open_block: Option<usize> = None;
        let mut stop_reason = String::new();
        let mut saw_message_stop = false;

        for raw_event in body.split("\n\n") {
            let mut ev_name = None;
            let mut ev_data = None;
            for line in raw_event.lines() {
                if let Some(e) = line.strip_prefix("event: ") {
                    ev_name = Some(e);
                } else if let Some(d) = line.strip_prefix("data: ") {
                    ev_data = Some(d);
                }
            }
            let (Some(ev), Some(data)) = (ev_name, ev_data) else {
                continue;
            };
            let val: serde_json::Value = serde_json::from_str(data).unwrap();
            match ev {
                "content_block_start" => {
                    assert!(
                        open_block.is_none(),
                        "Önceki content_block kapatılmadan yeni blok açıldı: {open_block:?}"
                    );
                    let idx = val["index"].as_u64().unwrap() as usize;
                    open_block = Some(idx);
                    if val["content_block"]["type"] == "tool_use" {
                        let id = val["content_block"]["id"].as_str().unwrap().to_string();
                        let name = val["content_block"]["name"].as_str().unwrap().to_string();
                        blocks.insert(idx, (id, name, String::new()));
                        tool_indices.push(idx);
                    }
                }
                "content_block_delta" => {
                    let idx = val["index"].as_u64().unwrap() as usize;
                    assert_eq!(open_block, Some(idx), "Delta yalnızca açık blokta gelmeli");
                    match val["delta"]["type"].as_str() {
                        Some("text_delta") => {
                            text.push_str(val["delta"]["text"].as_str().unwrap());
                        }
                        Some("input_json_delta") => {
                            let part = val["delta"]["partial_json"].as_str().unwrap();
                            if !part.is_empty() {
                                *arg_deltas.entry(idx).or_default() += 1;
                                blocks.get_mut(&idx).unwrap().2.push_str(part);
                            }
                        }
                        _ => {}
                    }
                }
                "content_block_stop" => {
                    let idx = val["index"].as_u64().unwrap() as usize;
                    assert_eq!(
                        open_block,
                        Some(idx),
                        "Kapatılan blok açık blokla eşleşmeli"
                    );
                    open_block = None;
                }
                "message_delta" => {
                    assert!(
                        open_block.is_none(),
                        "message_delta öncesi tüm bloklar kapanmalı"
                    );
                    if let Some(sr) = val["delta"]["stop_reason"].as_str() {
                        stop_reason = sr.to_string();
                    }
                }
                "message_stop" => saw_message_stop = true,
                _ => {}
            }
        }
        assert!(
            saw_message_stop,
            "Anthropic SSE yanıtı message_stop ile bitmeli"
        );

        let parsed_calls = tool_indices
            .into_iter()
            .map(|idx| {
                let (id, name, raw) = blocks.remove(&idx).unwrap();
                let args: serde_json::Value = serde_json::from_str(&raw).unwrap();
                (id, name, args)
            })
            .collect();
        (text, parsed_calls, arg_deltas, stop_reason)
    }

    #[test]
    fn tool_call_stream_parser_handles_split_chunks_multiple_calls_and_malformed_json() {
        // 1) Normal metinde '<' ve 1-3 baytlık parçalara bölünmüş tek tool call (UTF-8 dahil).
        let single_full = "Karşılaştırma: a < b <tool_call>{\"name\":\"write_file\",\"arguments\":{\"path\":\"src/örnek.rs\",\"content\":\"merhaba dünya şğıöüç\"}}</tool_call>";
        let tiny_chunks = split_by_max_bytes(single_full, 2);
        let tiny_refs: Vec<&str> = tiny_chunks.iter().map(String::as_str).collect();
        let (st_text, st_calls, st_deltas, st_stop) =
            collect_stream_events(&tiny_refs, StopReason::EndTurn);
        let (ns_blocks, ns_stop) = parse_optional_tool_calls(single_full, StopReason::EndTurn);
        let (ns_text, ns_calls) = parse_canonical_summary(ns_blocks);
        assert_eq!(st_text, "Karşılaştırma: a < b ");
        assert!(!st_text.contains("<tool_call>") && !st_text.contains("</tool_call>"));
        assert_eq!(st_text, ns_text);
        assert_eq!(st_stop, StopReason::ToolUse);
        assert_eq!(st_stop, ns_stop);
        assert_eq!(st_calls.len(), 1);
        assert!(
            st_deltas[0] > 1,
            "Uzun argümanlar birden fazla delta üretmeli"
        );
        assert_eq!(
            (
                st_calls[0].1.clone(),
                st_calls[0].2.clone(),
                st_calls[0].3.clone()
            ),
            ns_calls[0]
        );

        // 2) Önek metin + birden fazla tool call + stringified JSON argüman.
        let multi = "Önce dosyaları kontrol ediyorum. <tool_call>{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"Cargo.toml\\\"}\"}</tool_call> ve sonra <tool_call>{\"name\":\"list_dir\",\"arguments\":null}</tool_call>";
        let multi_chunks = split_by_max_bytes(multi, 3);
        let multi_refs: Vec<&str> = multi_chunks.iter().map(String::as_str).collect();
        let (m_text, m_calls, _, m_stop) = collect_stream_events(&multi_refs, StopReason::EndTurn);
        let (m_ns_blocks, m_ns_stop) = parse_optional_tool_calls(multi, StopReason::EndTurn);
        let (m_ns_text, m_ns_calls) = parse_canonical_summary(m_ns_blocks);
        assert_eq!(m_text, m_ns_text);
        assert_eq!(m_stop, StopReason::ToolUse);
        assert_eq!(m_stop, m_ns_stop);
        assert_eq!(m_calls.len(), 2);
        assert_eq!(m_calls[0].3, json!({"path": "Cargo.toml"}));
        assert_eq!(m_calls[1].3, json!({}));
        assert_eq!(m_calls[0].1, m_ns_calls[0].0);
        assert_eq!(m_calls[1].1, m_ns_calls[1].0);

        // 3) Bozuk JSON, eksik name ve object olmayan arguments ham metin olarak kalmalı.
        for bad in [
            "<tool_call>{bozuk json</tool_call>",
            "<tool_call>{\"arguments\":{\"a\":1}}</tool_call>",
            "<tool_call>{\"name\":\"  \",\"arguments\":{}}</tool_call>",
            "<tool_call>{\"name\":\"run\",\"arguments\":[1,2,3]}</tool_call>",
            "<tool_call>{\"name\":\"run\",\"arguments\":\"[1,2]\"}</tool_call>",
        ] {
            let (bt, bc, _, bs) = collect_stream_events(&[bad], StopReason::EndTurn);
            let (nb, nbs) = parse_optional_tool_calls(bad, StopReason::EndTurn);
            let (nt, nc) = parse_canonical_summary(nb);
            assert!(
                bc.is_empty() && nc.is_empty(),
                "Geçersiz JSON tool üretmemeli: {bad}"
            );
            assert_eq!(bt, bad);
            assert_eq!(bt, nt);
            assert_eq!(bs, StopReason::EndTurn);
            assert_eq!(bs, nbs);
        }

        // 4) Kapanmamış / kesilmiş <tool_call> (MaxTokens).
        let unclosed =
            "Başlangıç <tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.rs\"";
        let (ut, uc, _, us) = collect_stream_events(
            &[
                "Başlangıç <to",
                "ol_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.rs\"",
            ],
            StopReason::MaxTokens,
        );
        let (unb, uns) = parse_optional_tool_calls(unclosed, StopReason::MaxTokens);
        let (unt, unc) = parse_canonical_summary(unb);
        assert!(uc.is_empty() && unc.is_empty());
        assert_eq!(ut, unclosed);
        assert_eq!(ut, unt);
        assert_eq!(us, StopReason::MaxTokens);
        assert_eq!(us, uns);

        // 5) İç içe geçerli <tool_call> kurtarma + karışık geçerli ve bozuk çağrı.
        let mixed = "<tool_call>bozuk <tool_call>{\"name\":\"ping\",\"arguments\":{\"host\":\"127.0.0.1\"}}</tool_call> <tool_call>{bad}</tool_call>";
        let (mt, mc, _, ms) = collect_stream_events(&[mixed], StopReason::EndTurn);
        let (mnb, mns) = parse_optional_tool_calls(mixed, StopReason::EndTurn);
        let (mnt, mnc) = parse_canonical_summary(mnb);
        assert_eq!(ms, StopReason::ToolUse);
        assert_eq!(ms, mns);
        assert_eq!(mc.len(), 1);
        assert_eq!(mc[0].2, "ping");
        assert_eq!(mnc.len(), 1);
        assert_eq!(mt, mnt);
        assert!(mt.contains("<tool_call>bozuk "));
        assert!(mt.contains("<tool_call>{bad}</tool_call>"));
    }

    #[tokio::test]
    async fn deterministic_candle_tool_calling_openai_and_anthropic_stream_parity() {
        // Senaryo A: Önek metin + 2 parçalanmış tool call (ilki >32 bayt argümanlı).
        let backend_a = Arc::new(ScriptedCandleParserBackend::new(
            "synthetic/candle-tool",
            vec![
                "Dosyayı incel",
                "iyorum <to",
                "ol_call>{\"name\":\"read_fi",
                "le\",\"arguments\":{\"path\":\"src/engine/candle_engine.rs\",\"start_line\":1,\"end_line\":120}}",
                "</tool_",
                "call> şimdi kontrol <tool_call>{\"name\":\"cargo_test\",",
                "\"arguments\":{\"filter\":\"tool_call\"}}</tool_call>",
            ],
            StopReason::EndTurn,
        ));
        let app_a = build_router(Arc::new(AppState::with_backend_for_test(
            "synthetic/candle-tool",
            backend_a,
            "candle-embedded",
        )));
        let listener_a = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr_a = listener_a.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(
                listener_a,
                app_a.into_make_service_with_connect_info::<std::net::SocketAddr>(),
            )
            .await;
        });

        // OpenAI stream: false vs stream: true
        let oai_ns_raw = send_http_json(
            addr_a,
            "/v1/chat/completions",
            &json!({
                "model": "synthetic/candle-tool",
                "stream": false,
                "messages": [{"role": "user", "content": "incele"}]
            }),
        )
        .await;
        assert!(oai_ns_raw.contains("200 OK"));
        let oai_ns: serde_json::Value = serde_json::from_str(split_http_body(&oai_ns_raw)).unwrap();
        let oai_ns_text = oai_ns["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("");
        let oai_ns_calls: Vec<(String, String, serde_json::Value)> =
            oai_ns["choices"][0]["message"]["tool_calls"]
                .as_array()
                .unwrap()
                .iter()
                .map(|tc| {
                    let id = tc["id"].as_str().unwrap().to_string();
                    let name = tc["function"]["name"].as_str().unwrap().to_string();
                    let args: serde_json::Value =
                        serde_json::from_str(tc["function"]["arguments"].as_str().unwrap())
                            .unwrap();
                    (id, name, args)
                })
                .collect();
        let oai_ns_finish = oai_ns["choices"][0]["finish_reason"].as_str().unwrap();

        let oai_st_raw = send_http_json(
            addr_a,
            "/v1/chat/completions",
            &json!({
                "model": "synthetic/candle-tool",
                "stream": true,
                "messages": [{"role": "user", "content": "incele"}]
            }),
        )
        .await;
        assert!(oai_st_raw.contains("200 OK"));
        let (oai_st_text, oai_st_calls, oai_arg_deltas, oai_st_finish) =
            extract_openai_sse(split_http_body(&oai_st_raw));
        assert!(!oai_st_text.contains("<tool_call>") && !oai_st_text.contains("</tool_call>"));
        assert_eq!(oai_st_text, oai_ns_text);
        assert_eq!(oai_st_calls.len(), 2);
        assert_eq!(oai_st_calls, oai_ns_calls);
        assert_eq!(oai_st_finish, oai_ns_finish);
        assert_eq!(oai_st_finish, "tool_calls");
        assert!(
            oai_arg_deltas.values().any(|&c| c > 1),
            "En az bir OpenAI tool call birden fazla argüman delta parçası üretmeli: {oai_arg_deltas:?}"
        );

        // Anthropic stream: false vs stream: true
        let ant_ns_raw = send_http_json(
            addr_a,
            "/v1/messages",
            &json!({
                "model": "synthetic/candle-tool",
                "stream": false,
                "max_tokens": 128,
                "messages": [{"role": "user", "content": "incele"}]
            }),
        )
        .await;
        assert!(ant_ns_raw.contains("200 OK"));
        let ant_ns: serde_json::Value = serde_json::from_str(split_http_body(&ant_ns_raw)).unwrap();
        let mut ant_ns_text = String::new();
        let mut ant_ns_calls = Vec::new();
        for blk in ant_ns["content"].as_array().unwrap() {
            match blk["type"].as_str() {
                Some("text") => ant_ns_text.push_str(blk["text"].as_str().unwrap()),
                Some("tool_use") => ant_ns_calls.push((
                    blk["id"].as_str().unwrap().to_string(),
                    blk["name"].as_str().unwrap().to_string(),
                    blk["input"].clone(),
                )),
                _ => {}
            }
        }
        let ant_ns_stop = ant_ns["stop_reason"].as_str().unwrap();

        let ant_st_raw = send_http_json(
            addr_a,
            "/v1/messages",
            &json!({
                "model": "synthetic/candle-tool",
                "stream": true,
                "max_tokens": 128,
                "messages": [{"role": "user", "content": "incele"}]
            }),
        )
        .await;
        assert!(ant_st_raw.contains("200 OK"));
        let (ant_st_text, ant_st_calls, ant_arg_deltas, ant_st_stop) =
            extract_anthropic_sse(split_http_body(&ant_st_raw));
        assert!(!ant_st_text.contains("<tool_call>") && !ant_st_text.contains("</tool_call>"));
        assert_eq!(ant_st_text, ant_ns_text);
        assert_eq!(ant_st_calls.len(), 2);
        assert_eq!(ant_st_calls, ant_ns_calls);
        assert_eq!(ant_st_stop, ant_ns_stop);
        assert_eq!(ant_st_stop, "tool_use");
        assert!(
            ant_arg_deltas.values().any(|&c| c > 1),
            "En az bir Anthropic tool_use birden fazla input_json_delta parçası üretmeli: {ant_arg_deltas:?}"
        );

        // Senaryo B: Bozuk kapalı JSON + kapanmamış <tool_call> (MaxTokens).
        let backend_b = Arc::new(ScriptedCandleParserBackend::new(
            "synthetic/candle-tool",
            vec![
                "Not: <tool_call>{bad json</tool_call> ",
                "kesik <tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"x\"",
            ],
            StopReason::MaxTokens,
        ));
        let app_b = build_router(Arc::new(AppState::with_backend_for_test(
            "synthetic/candle-tool",
            backend_b,
            "candle-embedded",
        )));
        let listener_b = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr_b = listener_b.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(
                listener_b,
                app_b.into_make_service_with_connect_info::<std::net::SocketAddr>(),
            )
            .await;
        });

        let oai_b_ns: serde_json::Value = serde_json::from_str(split_http_body(
            &send_http_json(
                addr_b,
                "/v1/chat/completions",
                &json!({"model": "synthetic/candle-tool", "stream": false, "messages": [{"role": "user", "content": "x"}]}),
            )
            .await,
        ))
        .unwrap();
        let (oai_b_st_text, oai_b_st_calls, _, oai_b_st_finish) = extract_openai_sse(split_http_body(
            &send_http_json(
                addr_b,
                "/v1/chat/completions",
                &json!({"model": "synthetic/candle-tool", "stream": true, "messages": [{"role": "user", "content": "x"}]}),
            )
            .await,
        ));
        assert!(
            oai_b_ns["choices"][0]["message"]
                .get("tool_calls")
                .is_none()
        );
        assert!(oai_b_st_calls.is_empty());
        assert_eq!(
            oai_b_st_text,
            oai_b_ns["choices"][0]["message"]["content"]
                .as_str()
                .unwrap()
        );
        assert_eq!(oai_b_st_finish, "length");
        assert_eq!(
            oai_b_st_finish,
            oai_b_ns["choices"][0]["finish_reason"].as_str().unwrap()
        );

        let ant_b_ns: serde_json::Value = serde_json::from_str(split_http_body(
            &send_http_json(
                addr_b,
                "/v1/messages",
                &json!({"model": "synthetic/candle-tool", "stream": false, "max_tokens": 64, "messages": [{"role": "user", "content": "x"}]}),
            )
            .await,
        ))
        .unwrap();
        let (ant_b_st_text, ant_b_st_calls, _, ant_b_st_stop) = extract_anthropic_sse(split_http_body(
            &send_http_json(
                addr_b,
                "/v1/messages",
                &json!({"model": "synthetic/candle-tool", "stream": true, "max_tokens": 64, "messages": [{"role": "user", "content": "x"}]}),
            )
            .await,
        ));
        assert!(
            !ant_b_ns["content"]
                .as_array()
                .unwrap()
                .iter()
                .any(|b| b["type"] == "tool_use")
        );
        assert!(ant_b_st_calls.is_empty());
        assert_eq!(
            ant_b_st_text,
            ant_b_ns["content"][0]["text"].as_str().unwrap()
        );
        assert_eq!(ant_b_st_stop, "max_tokens");
        assert_eq!(ant_b_st_stop, ant_b_ns["stop_reason"].as_str().unwrap());
    }

    async fn send_http_get(addr: std::net::SocketAddr, path: &str) -> String {
        let mut stream = TcpStream::connect(addr).await.unwrap();
        let req_raw = format!("GET {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
        stream.write_all(req_raw.as_bytes()).await.unwrap();
        let mut resp_raw = String::new();
        stream.read_to_string(&mut resp_raw).await.unwrap();
        resp_raw
    }

    fn make_synthetic_req(model: &str, max_tokens: u32) -> CanonicalRequest {
        CanonicalRequest {
            model: model.to_string(),
            messages: vec![CanonicalMessage {
                role: CanonicalRole::User,
                content: vec![CanonicalContentBlock::Text("merhaba".into())],
            }],
            tools: Vec::new(),
            max_tokens: Some(max_tokens),
            temperature: Some(0.0),
            stream: false,
        }
    }

    async fn wait_until<F>(desc: &str, mut cond: F)
    where
        F: FnMut() -> bool,
    {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !cond() {
            assert!(
                std::time::Instant::now() < deadline,
                "Zaman aşımı beklenirken: {desc}"
            );
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn non_streaming_candle_complete_does_not_block_health_and_telemetry() {
        let model_dir = create_synthetic_dense_model("nonblock");
        let cfg = CandleEmbeddedConfig {
            model_path: model_dir.0.clone(),
            model_id: "synthetic/qwen3-nonblock".into(),
            nvme_quota_bytes: 1024 * 1024,
            chunk_size_override: None,
            prefer_cuda: false,
            evict_cold_layers: false,
            split_moe_to_cpu: true,
        };

        let (entered_tx, entered_rx) = tokio::sync::oneshot::channel::<()>();
        let entered_tx = Arc::new(Mutex::new(Some(entered_tx)));
        let (release_tx, release_rx) = std::sync::mpsc::sync_channel::<()>(1);
        let release_rx = Arc::new(Mutex::new(release_rx));

        let engine = Arc::new(
            CandleEmbeddedBackend::load(cfg)
                .unwrap()
                .with_test_step_hook(move |_is_cancelled| {
                    if let Some(tx) = entered_tx.lock().unwrap().take() {
                        let _ = tx.send(());
                    }
                    let _ = release_rx
                        .lock()
                        .unwrap()
                        .recv_timeout(std::time::Duration::from_secs(10));
                    Ok(())
                }),
        );

        let state = Arc::new(AppState::with_backend_for_test(
            "synthetic/qwen3-nonblock",
            Arc::clone(&engine) as Arc<dyn InferenceBackend>,
            "candle-embedded",
        ));
        let app = build_router(state);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(
                listener,
                app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
            )
            .await;
        });

        let slow_req = tokio::spawn(async move {
            send_http_json(
                addr,
                "/v1/chat/completions",
                &json!({
                    "model": "synthetic/qwen3-nonblock",
                    "stream": false,
                    "max_tokens": 2,
                    "temperature": 0.0,
                    "messages": [{"role": "user", "content": "merhaba"}]
                }),
            )
            .await
        });

        tokio::time::timeout(std::time::Duration::from_secs(5), entered_rx)
            .await
            .expect("Blocking worker çıkarıma girmeli")
            .unwrap();

        // Tek iş parçacıklı Tokio runtime'da yavaş çıkarım sürerken health ve telemetry yanıt vermeli.
        let health_raw = tokio::time::timeout(
            std::time::Duration::from_secs(3),
            send_http_get(addr, "/health"),
        )
        .await
        .expect("GET /health yavaş çıkarım sırasında bloke olmamalı");
        assert!(health_raw.contains("200 OK"), "health: {health_raw}");
        let health_json: serde_json::Value =
            serde_json::from_str(split_http_body(&health_raw)).unwrap();
        assert_eq!(health_json["status"], "ok");

        let tel_raw = tokio::time::timeout(
            std::time::Duration::from_secs(3),
            send_http_get(addr, "/api/telemetry"),
        )
        .await
        .expect("GET /api/telemetry yavaş çıkarım sırasında bloke olmamalı");
        assert!(tel_raw.contains("200 OK"), "telemetry: {tel_raw}");
        let tel_json: serde_json::Value = serde_json::from_str(split_http_body(&tel_raw)).unwrap();
        assert!(!tel_json["pool_telemetry"].is_null());

        let _ = release_tx.send(());
        let resp_raw = tokio::time::timeout(std::time::Duration::from_secs(5), slow_req)
            .await
            .unwrap()
            .unwrap();
        assert!(resp_raw.contains("200 OK"), "completion: {resp_raw}");
        let resp_json: serde_json::Value =
            serde_json::from_str(split_http_body(&resp_raw)).unwrap();
        assert!(resp_json["choices"][0]["message"]["content"].is_string());

        let snap = engine.queue_snapshot();
        assert_eq!(snap.active, 0);
        assert_eq!(snap.queued, 0);
    }

    #[tokio::test]
    async fn candle_backpressure_queues_within_limit_and_rejects_overflow_with_503() {
        let model_dir = create_synthetic_dense_model("backpressure");
        let cfg = CandleEmbeddedConfig {
            model_path: model_dir.0.clone(),
            model_id: "synthetic/qwen3-bp".into(),
            nvme_quota_bytes: 1024 * 1024,
            chunk_size_override: None,
            prefer_cuda: false,
            evict_cold_layers: false,
            split_moe_to_cpu: true,
        };

        let call_num = Arc::new(AtomicUsize::new(0));
        let (entered_tx, entered_rx) = tokio::sync::oneshot::channel::<()>();
        let entered_tx = Arc::new(Mutex::new(Some(entered_tx)));
        let (release_tx, release_rx) = std::sync::mpsc::sync_channel::<()>(1);
        let release_rx = Arc::new(Mutex::new(release_rx));

        let engine = Arc::new(
            CandleEmbeddedBackend::load(cfg)
                .unwrap()
                .with_concurrency_limits(1, 1)
                .with_test_step_hook(move |_is_cancelled| {
                    if call_num.fetch_add(1, Ordering::AcqRel) == 0 {
                        if let Some(tx) = entered_tx.lock().unwrap().take() {
                            let _ = tx.send(());
                        }
                        let _ = release_rx
                            .lock()
                            .unwrap()
                            .recv_timeout(std::time::Duration::from_secs(10));
                    }
                    Ok(())
                }),
        );

        let state = Arc::new(AppState::with_backend_for_test(
            "synthetic/qwen3-bp",
            Arc::clone(&engine) as Arc<dyn InferenceBackend>,
            "candle-embedded",
        ));
        let app = build_router(state);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(
                listener,
                app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
            )
            .await;
        });

        // İstek 1: aktif slotu tutar.
        let req1 = tokio::spawn(async move {
            send_http_json(
                addr,
                "/v1/chat/completions",
                &json!({
                    "model": "synthetic/qwen3-bp",
                    "stream": false,
                    "max_tokens": 1,
                    "messages": [{"role": "user", "content": "merhaba"}]
                }),
            )
            .await
        });
        tokio::time::timeout(std::time::Duration::from_secs(5), entered_rx)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(engine.queue_snapshot().active, 1);

        // İstek 2: kuyruk slotunu doldurur (max_queued = 1).
        let req2 = tokio::spawn(async move {
            send_http_json(
                addr,
                "/v1/chat/completions",
                &json!({
                    "model": "synthetic/qwen3-bp",
                    "stream": false,
                    "max_tokens": 1,
                    "messages": [{"role": "user", "content": "merhaba"}]
                }),
            )
            .await
        });
        wait_until("istek 2 kuyruğa girmeli", || {
            engine.queue_snapshot().queued == 1
        })
        .await;

        // İstek 3 (OpenAI stream: false) ve İstek 4 (Anthropic stream: true) -> hemen 503.
        let req3_raw = send_http_json(
            addr,
            "/v1/chat/completions",
            &json!({
                "model": "synthetic/qwen3-bp",
                "stream": false,
                "max_tokens": 1,
                "messages": [{"role": "user", "content": "merhaba"}]
            }),
        )
        .await;
        assert!(
            req3_raw.contains("503 Service Unavailable"),
            "req3: {req3_raw}"
        );
        assert!(req3_raw.to_ascii_lowercase().contains("retry-after: 1"));
        let req3_json: serde_json::Value =
            serde_json::from_str(split_http_body(&req3_raw)).unwrap();
        assert_eq!(req3_json["error"]["type"], "server_overloaded");
        assert_eq!(req3_json["error"]["code"], "overloaded");

        let req4_raw = send_http_json(
            addr,
            "/v1/messages",
            &json!({
                "model": "synthetic/qwen3-bp",
                "stream": true,
                "max_tokens": 1,
                "messages": [{"role": "user", "content": "merhaba"}]
            }),
        )
        .await;
        assert!(
            req4_raw.contains("503 Service Unavailable"),
            "req4: {req4_raw}"
        );
        assert!(req4_raw.to_ascii_lowercase().contains("retry-after: 1"));
        let req4_json: serde_json::Value =
            serde_json::from_str(split_http_body(&req4_raw)).unwrap();
        assert_eq!(req4_json["error"]["type"], "overloaded_error");

        // İstek 1 serbest bırakıldığında hem İstek 1 hem kuyruktaki İstek 2 tamamlanmalı.
        let _ = release_tx.send(());
        let r1 = req1.await.unwrap();
        let r2 = req2.await.unwrap();
        assert!(r1.contains("200 OK"), "req1: {r1}");
        assert!(r2.contains("200 OK"), "req2: {r2}");
        assert_eq!(engine.queue_snapshot().active, 0);
        assert_eq!(engine.queue_snapshot().queued, 0);
    }

    #[tokio::test]
    async fn candle_worker_error_and_panic_release_permits_and_keep_backend_healthy() {
        let model_dir = create_synthetic_dense_model("errpanic");
        let cfg = CandleEmbeddedConfig {
            model_path: model_dir.0.clone(),
            model_id: "synthetic/qwen3-err".into(),
            nvme_quota_bytes: 1024 * 1024,
            chunk_size_override: None,
            prefer_cuda: false,
            evict_cold_layers: false,
            split_moe_to_cpu: true,
        };

        let engine = CandleEmbeddedBackend::load(cfg).unwrap();

        // 3a) Worker hatası (Err)
        engine.set_test_step_hook(Some(Arc::new(|_c| bail!("sentetik worker hatası"))));
        let err = engine
            .complete(make_synthetic_req("synthetic/qwen3-err", 1))
            .await
            .expect_err("Worker hatası iletilmeli");
        assert!(
            err.to_string().contains("sentetik worker hatası"),
            "err: {err}"
        );
        assert_eq!(engine.queue_snapshot().active, 0);
        assert_eq!(engine.queue_snapshot().queued, 0);

        let mut rx = engine
            .stream_complete(make_synthetic_req("synthetic/qwen3-err", 1))
            .await
            .unwrap();
        let mut saw_stream_err = false;
        while let Some(ev) = rx.recv().await {
            if let StreamEvent::Error(msg) = ev {
                assert!(msg.contains("sentetik worker hatası"), "stream err: {msg}");
                saw_stream_err = true;
            }
        }
        assert!(
            saw_stream_err,
            "Streaming worker hatası StreamEvent::Error üretmeli"
        );
        wait_until("streaming hata sonrası slot serbest kalmalı", || {
            engine.queue_snapshot().active == 0 && engine.queue_snapshot().queued == 0
        })
        .await;

        // 3b) Worker paniği (panic!)
        engine.set_test_step_hook(Some(Arc::new(|_c| panic!("sentetik worker paniği"))));
        let panic_err = engine
            .complete(make_synthetic_req("synthetic/qwen3-err", 1))
            .await
            .expect_err("Worker paniği hataya dönüştürülmeli");
        assert!(
            panic_err.to_string().contains("panikledi"),
            "panic_err: {panic_err}"
        );
        assert!(
            panic_err.to_string().contains("sentetik worker paniği"),
            "panic_err: {panic_err}"
        );
        assert_eq!(engine.queue_snapshot().active, 0);
        assert_eq!(engine.queue_snapshot().queued, 0);

        let mut rx2 = engine
            .stream_complete(make_synthetic_req("synthetic/qwen3-err", 1))
            .await
            .unwrap();
        let mut saw_stream_panic = false;
        while let Some(ev) = rx2.recv().await {
            if let StreamEvent::Error(msg) = ev {
                assert!(msg.contains("panikledi"), "stream panic: {msg}");
                saw_stream_panic = true;
            }
        }
        assert!(
            saw_stream_panic,
            "Streaming panik StreamEvent::Error üretmeli"
        );
        wait_until("streaming panik sonrası slot serbest kalmalı", || {
            engine.queue_snapshot().active == 0 && engine.queue_snapshot().queued == 0
        })
        .await;

        // 3c) Arka uç sonraki sağlıklı istek için kullanılabilir kalmalı.
        engine.set_test_step_hook(None);
        let ok = engine
            .complete(make_synthetic_req("synthetic/qwen3-err", 2))
            .await
            .expect("Hata/panik sonrası sonraki istek başarılı olmalı");
        assert_eq!(ok.usage.output_tokens, 2);
        assert_eq!(engine.queue_snapshot().active, 0);
        assert_eq!(engine.queue_snapshot().queued, 0);
    }

    #[tokio::test]
    async fn candle_cancelled_queued_and_inflight_requests_release_slots_cleanly() {
        let model_dir = create_synthetic_dense_model("cancel");
        let cfg = CandleEmbeddedConfig {
            model_path: model_dir.0.clone(),
            model_id: "synthetic/qwen3-cancel".into(),
            nvme_quota_bytes: 1024 * 1024,
            chunk_size_override: None,
            prefer_cuda: false,
            evict_cold_layers: false,
            split_moe_to_cpu: true,
        };

        let engine = Arc::new(
            CandleEmbeddedBackend::load(cfg)
                .unwrap()
                .with_concurrency_limits(1, 1),
        );

        // Bölüm A: Kuyrukta bekleyen isteğin iptali slotu hemen serbest bırakmalı.
        let call_num = Arc::new(AtomicUsize::new(0));
        let (entered_tx, entered_rx) = tokio::sync::oneshot::channel::<()>();
        let entered_tx = Arc::new(Mutex::new(Some(entered_tx)));
        let (release_tx, release_rx) = std::sync::mpsc::sync_channel::<()>(1);
        let release_rx = Arc::new(Mutex::new(release_rx));
        engine.set_test_step_hook(Some(Arc::new(move |_c| {
            if call_num.fetch_add(1, Ordering::AcqRel) == 0 {
                if let Some(tx) = entered_tx.lock().unwrap().take() {
                    let _ = tx.send(());
                }
                let _ = release_rx
                    .lock()
                    .unwrap()
                    .recv_timeout(std::time::Duration::from_secs(10));
            }
            Ok(())
        })));

        let e1 = Arc::clone(&engine);
        let req1 = tokio::spawn(async move {
            e1.complete(make_synthetic_req("synthetic/qwen3-cancel", 1))
                .await
        });
        tokio::time::timeout(std::time::Duration::from_secs(5), entered_rx)
            .await
            .unwrap()
            .unwrap();

        let e2 = Arc::clone(&engine);
        let req2 = tokio::spawn(async move {
            e2.complete(make_synthetic_req("synthetic/qwen3-cancel", 1))
                .await
        });
        wait_until("req2 kuyruğa girmeli", || {
            engine.queue_snapshot().queued == 1
        })
        .await;

        req2.abort();
        let _ = req2.await;
        wait_until("iptal edilen req2 kuyruk slotunu boşaltmalı", || {
            engine.queue_snapshot().queued == 0
        })
        .await;

        // Boşalan kuyruk slotu artık req3'ü kabul etmeli (503/overloaded olmamalı).
        let e3 = Arc::clone(&engine);
        let req3 = tokio::spawn(async move {
            e3.complete(make_synthetic_req("synthetic/qwen3-cancel", 1))
                .await
        });
        wait_until("req3 boşalan kuyruk slotuna girmeli", || {
            engine.queue_snapshot().queued == 1
        })
        .await;

        let _ = release_tx.send(());
        assert!(req1.await.unwrap().is_ok());
        assert!(req3.await.unwrap().is_ok());
        assert_eq!(engine.queue_snapshot().active, 0);
        assert_eq!(engine.queue_snapshot().queued, 0);

        // Bölüm B: Çalışmakta olan streaming olmayan isteğin iptali (task abort).
        let saw_cancel_b = Arc::new(AtomicBool::new(false));
        let (entered_b_tx, entered_b_rx) = tokio::sync::oneshot::channel::<()>();
        let entered_b_tx = Arc::new(Mutex::new(Some(entered_b_tx)));
        let saw_cancel_b_hook = Arc::clone(&saw_cancel_b);
        engine.set_test_step_hook(Some(Arc::new(move |is_cancelled| {
            if let Some(tx) = entered_b_tx.lock().unwrap().take() {
                let _ = tx.send(());
            }
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while std::time::Instant::now() < deadline {
                if is_cancelled() {
                    saw_cancel_b_hook.store(true, Ordering::Release);
                    return Ok(());
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            Ok(())
        })));

        let eb = Arc::clone(&engine);
        let inflight = tokio::spawn(async move {
            eb.complete(make_synthetic_req("synthetic/qwen3-cancel", 1))
                .await
        });
        tokio::time::timeout(std::time::Duration::from_secs(5), entered_b_rx)
            .await
            .unwrap()
            .unwrap();
        inflight.abort();
        let _ = inflight.await;

        wait_until("çalışan complete isteği iptali algılamalı", || {
            saw_cancel_b.load(Ordering::Acquire)
        })
        .await;
        wait_until("iptal sonrası active slot serbest kalmalı", || {
            engine.queue_snapshot().active == 0
        })
        .await;

        // Bölüm C: Çalışmakta olan streaming isteğin iptali (receiver drop).
        let saw_cancel_c = Arc::new(AtomicBool::new(false));
        let (entered_c_tx, entered_c_rx) = tokio::sync::oneshot::channel::<()>();
        let entered_c_tx = Arc::new(Mutex::new(Some(entered_c_tx)));
        let saw_cancel_c_hook = Arc::clone(&saw_cancel_c);
        engine.set_test_step_hook(Some(Arc::new(move |is_cancelled| {
            if let Some(tx) = entered_c_tx.lock().unwrap().take() {
                let _ = tx.send(());
            }
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while std::time::Instant::now() < deadline {
                if is_cancelled() {
                    saw_cancel_c_hook.store(true, Ordering::Release);
                    return Ok(());
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            Ok(())
        })));

        let rx = engine
            .stream_complete(make_synthetic_req("synthetic/qwen3-cancel", 1))
            .await
            .unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(5), entered_c_rx)
            .await
            .unwrap()
            .unwrap();
        drop(rx);

        wait_until("çalışan stream isteği iptali algılamalı", || {
            saw_cancel_c.load(Ordering::Acquire)
        })
        .await;
        wait_until(
            "stream iptali sonrası active slot serbest kalmalı",
            || engine.queue_snapshot().active == 0,
        )
        .await;

        // Takip isteği sağlıklı tamamlanmalı.
        engine.set_test_step_hook(None);
        let follow_up = engine
            .complete(make_synthetic_req("synthetic/qwen3-cancel", 1))
            .await
            .expect("İptaller sonrası takip isteği başarılı olmalı");
        assert_eq!(follow_up.usage.output_tokens, 1);
    }

    #[tokio::test]
    async fn candle_zero_and_positive_nvme_quota_semantics() {
        let model_dir = create_synthetic_dense_model("zero_quota");

        // 1. nvme_quota_bytes = 0 ve fiziksel bütçe yetersiz -> açık hata (genel havuz hatası değil)
        let cfg_too_small = CandleEmbeddedConfig {
            model_path: model_dir.0.clone(),
            model_id: "synthetic/qwen3-zero".into(),
            nvme_quota_bytes: 0,
            chunk_size_override: None,
            prefer_cuda: false,
            evict_cold_layers: false,
            split_moe_to_cpu: true,
        };
        let err = CandleEmbeddedBackend::load_with_physical_budget(cfg_too_small, Some(1))
            .err()
            .expect("Yetersiz fiziksel bütçede --nvme-gb 0 reddedilmeli");
        assert!(
            err.to_string().contains("NVMe bütçesi olmadan"),
            "Beklenmeyen hata mesajı: {err}"
        );

        // 2. nvme_quota_bytes = 0 ve fiziksel bütçe yeterli -> tahliyesiz çalışmalı
        let cfg_fit = CandleEmbeddedConfig {
            model_path: model_dir.0.clone(),
            model_id: "synthetic/qwen3-zero".into(),
            nvme_quota_bytes: 0,
            chunk_size_override: None,
            prefer_cuda: false,
            evict_cold_layers: false,
            split_moe_to_cpu: true,
        };
        let backend_zero =
            CandleEmbeddedBackend::load_with_physical_budget(cfg_fit, Some(64 * 1024 * 1024))
                .expect("Model RAM'e sığıyorsa --nvme-gb 0 ile yüklenmeli");
        let resp = backend_zero
            .complete(make_synthetic_req("synthetic/qwen3-zero", 1))
            .await
            .unwrap();
        assert_eq!(resp.usage.output_tokens, 1);
        let tel_zero = backend_zero.pool_telemetry().expect("telemetri olmalı");
        assert_eq!(tel_zero.working_set_budget_bytes, 0);
        assert_eq!(tel_zero.evictions, 0);

        // 3. Pozitif kota normal biçimde uygulanmalı
        let cfg_pos = CandleEmbeddedConfig {
            model_path: model_dir.0.clone(),
            model_id: "synthetic/qwen3-pos".into(),
            nvme_quota_bytes: 1024 * 1024,
            chunk_size_override: None,
            prefer_cuda: false,
            evict_cold_layers: false,
            split_moe_to_cpu: true,
        };
        let backend_pos =
            CandleEmbeddedBackend::load(cfg_pos).expect("Pozitif kota ile yüklenmeli");
        let tel_pos = backend_pos.pool_telemetry().expect("telemetri olmalı");
        assert_eq!(tel_pos.working_set_budget_bytes, 1024 * 1024);
    }

    #[test]
    fn candle_model_config_validation_rejects_invalid_and_overflow_values() {
        let valid = CandleModelConfig {
            model_type: Some("qwen3".into()),
            hidden_size: 4096,
            num_hidden_layers: 32,
            num_attention_heads: 32,
            num_key_value_heads: Some(8),
            head_dim: Some(128),
            rms_norm_eps: Some(1e-5),
            rope_theta: Some(1_000_000.0),
            max_position_embeddings: Some(131_072),
            tie_word_embeddings: Some(false),
            eos_token_id: None,
            num_local_experts: Some(128),
            num_experts_per_tok: Some(8),
            norm_topk_prob: Some(true),
        };
        assert!(valid.validate().is_ok());

        type Mutator = fn(&mut CandleModelConfig);
        let cases: Vec<(&str, Mutator)> = vec![
            ("zero layers", |c| c.num_hidden_layers = 0),
            ("huge layers", |c| c.num_hidden_layers = 1000),
            ("zero hidden", |c| c.hidden_size = 0),
            ("zero heads", |c| c.num_attention_heads = 0),
            ("zero kv heads", |c| c.num_key_value_heads = Some(0)),
            ("non-divisible kv heads", |c| {
                c.num_key_value_heads = Some(7)
            }),
            ("kv heads > heads", |c| c.num_key_value_heads = Some(64)),
            ("odd head_dim", |c| c.head_dim = Some(127)),
            ("zero head_dim", |c| c.head_dim = Some(0)),
            ("hidden not divisible by heads when head_dim omitted", |c| {
                c.head_dim = None;
                c.hidden_size = 4097;
            }),
            ("zero context", |c| c.max_position_embeddings = Some(0)),
            ("excessive context", |c| {
                c.max_position_embeddings = Some(100_000_000)
            }),
            ("usize max context", |c| {
                c.max_position_embeddings = Some(usize::MAX)
            }),
            ("nan eps", |c| c.rms_norm_eps = Some(f64::NAN)),
            ("zero theta", |c| c.rope_theta = Some(0.0)),
            ("experts_per_tok > experts", |c| {
                c.num_local_experts = Some(8);
                c.num_experts_per_tok = Some(16);
            }),
            ("zero experts_per_tok", |c| c.num_experts_per_tok = Some(0)),
        ];

        for (name, mutate) in cases {
            let mut cfg = valid.clone();
            mutate(&mut cfg);
            assert!(
                cfg.validate().is_err(),
                "config case '{name}' should fail validation"
            );
        }
    }

    #[test]
    fn candle_gguf_load_returns_error_instead_of_panic_when_config_and_gguf_metadata_invalid() {
        let dir = TempDirGuard(std::env::temp_dir().join(format!(
            "velocers_bad_gguf_cfg_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        )));
        let _ = std::fs::remove_dir_all(&dir.0);
        std::fs::create_dir_all(&dir.0).unwrap();

        // Bozuk config.json + eksik zorunlu metadata alanlarına sahip minimal GGUF
        std::fs::write(dir.0.join("config.json"), b"{ invalid json").unwrap();
        let mut gguf = Vec::new();
        gguf.extend_from_slice(b"GGUF");
        gguf.extend_from_slice(&3u32.to_le_bytes());
        gguf.extend_from_slice(&0u64.to_le_bytes()); // tensor_count = 0
        gguf.extend_from_slice(&0u64.to_le_bytes()); // metadata_kv_count = 0
        gguf.resize(gguf.len().next_multiple_of(32), 0);
        std::fs::write(dir.0.join("model.gguf"), gguf).unwrap();

        let cfg = CandleEmbeddedConfig {
            model_path: dir.0.join("model.gguf"),
            model_id: "bad-gguf".into(),
            nvme_quota_bytes: 1024 * 1024,
            chunk_size_override: None,
            prefer_cuda: false,
            evict_cold_layers: false,
            split_moe_to_cpu: true,
        };
        let err = CandleEmbeddedBackend::load(cfg)
            .err()
            .expect("Bozuk config.json ve eksik GGUF metadata hata döndürmeli, panic etmemeli");
        assert!(
            err.to_string().contains("config.json ayrıştırılamadı"),
            "Açıklayıcı hata bekleniyordu: {err}"
        );
    }

    #[tokio::test]
    async fn candle_prompt_length_boundary_and_overflow_handling() {
        let model_dir = create_synthetic_dense_model("prompt_limit");
        let cfg_path = model_dir.0.join("config.json");
        let mut cfg_json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&cfg_path).unwrap()).unwrap();
        let max_len = 16usize;
        cfg_json["max_position_embeddings"] = serde_json::json!(max_len);
        std::fs::write(&cfg_path, serde_json::to_string_pretty(&cfg_json).unwrap()).unwrap();

        let tok = Tokenizer::from_file(model_dir.0.join("tokenizer.json")).unwrap();
        let token_len = |text: &str| -> usize {
            let req = CanonicalRequest {
                model: "synthetic/qwen3-limit".into(),
                messages: vec![CanonicalMessage {
                    role: CanonicalRole::User,
                    content: vec![CanonicalContentBlock::Text(text.into())],
                }],
                tools: Vec::new(),
                max_tokens: Some(4),
                temperature: Some(0.0),
                stream: false,
            };
            tok.encode(format_chat_prompt(&req), true)
                .unwrap()
                .get_ids()
                .len()
        };

        let mut boundary_text = "hi".to_string();
        while token_len(&boundary_text) < max_len {
            boundary_text.push_str(" hi");
        }
        let boundary_tokens = token_len(&boundary_text);
        let mut overflow_text = boundary_text.clone();
        while token_len(&overflow_text) <= max_len {
            overflow_text.push_str(" hi");
        }
        assert!(boundary_tokens >= max_len);

        // Eğer boundary_text tek adımda max_len'i aştıysa tek karakterlik geri adım yapmadan önce kontrol et.
        let (exact_ok_text, too_long_text) = if boundary_tokens == max_len {
            (boundary_text, overflow_text)
        } else {
            // max_len'den bir eksik güvenli metin seç
            let mut safe = "hi".to_string();
            while token_len(&format!("{safe} a")) < max_len {
                safe.push_str(" a");
            }
            (safe, boundary_text)
        };

        let backend = Arc::new(
            CandleEmbeddedBackend::load(CandleEmbeddedConfig {
                model_path: model_dir.0.clone(),
                model_id: "synthetic/qwen3-limit".into(),
                nvme_quota_bytes: 1024 * 1024,
                chunk_size_override: None,
                prefer_cuda: false,
                evict_cold_layers: false,
                split_moe_to_cpu: true,
            })
            .unwrap(),
        );

        // 1. Sınır içi / tam sınır prompt'u panic veya RoPE narrow hatası vermeden tamamlanmalı.
        let ok_req = CanonicalRequest {
            model: "synthetic/qwen3-limit".into(),
            messages: vec![CanonicalMessage {
                role: CanonicalRole::User,
                content: vec![CanonicalContentBlock::Text(exact_ok_text)],
            }],
            tools: Vec::new(),
            max_tokens: Some(4),
            temperature: Some(0.0),
            stream: false,
        };
        let ok_resp = backend.complete(ok_req).await.unwrap();
        assert!(ok_resp.usage.output_tokens >= 1);

        // 2. Sınırı aşan prompt PromptTooLongError döndürmeli.
        let bad_req = CanonicalRequest {
            model: "synthetic/qwen3-limit".into(),
            messages: vec![CanonicalMessage {
                role: CanonicalRole::User,
                content: vec![CanonicalContentBlock::Text(too_long_text.clone())],
            }],
            tools: Vec::new(),
            max_tokens: Some(2),
            temperature: Some(0.0),
            stream: false,
        };
        let err = backend.complete(bad_req).await.unwrap_err();
        assert!(
            err.downcast_ref::<PromptTooLongError>().is_some(),
            "Beklenen PromptTooLongError, gelen: {err}"
        );

        // 3. HTTP /v1/chat/completions üzerinden 400 Bad Request (context_length_exceeded) dönmeli.
        let state = Arc::new(AppState::with_backend_for_test(
            "synthetic/qwen3-limit",
            backend,
            "candle-embedded",
        ));
        let app = build_router(state);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let payload = serde_json::json!({
            "model": "synthetic/qwen3-limit",
            "messages": [{"role": "user", "content": too_long_text}],
            "max_tokens": 2
        })
        .to_string();
        let raw_http = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            addr.port(),
            payload.len()
        );
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        stream.write_all(raw_http.as_bytes()).await.unwrap();
        let mut resp_bytes = Vec::new();
        stream.read_to_end(&mut resp_bytes).await.unwrap();
        let resp_str = String::from_utf8_lossy(&resp_bytes);
        assert!(
            resp_str.starts_with("HTTP/1.1 400"),
            "Beklenen HTTP 400, gelen: {resp_str}"
        );
        assert!(resp_str.contains("context_length_exceeded"));
    }
}
