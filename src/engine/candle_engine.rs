use std::collections::{BTreeMap, HashSet};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::ops::{rms_norm, silu, softmax_last_dim};
use serde::Deserialize;
use tokio::sync::mpsc;
use tokenizers::Tokenizer;

use crate::bridge::{
    CanonicalContentBlock, CanonicalRequest, CanonicalResponse, CanonicalRole, CanonicalToolCall,
    InferenceBackend, StopReason, StreamEvent, Usage,
};
use crate::profiler::system::{detect_cpu_and_memory, detect_gpus};

use super::nvme_pool::{PoolTelemetry, ShardedNvmePool, SpilloverSummary};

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
        self.max_position_embeddings.unwrap_or(8192).min(32_768)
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
}

/// Katman 3 (GPU VRAM veya sabit CPU belleği) üzerinde sabitlenen kritik ağırlıklar.
struct PinnedTier3 {
    embed_tokens: Tensor,
    final_norm: Tensor,
    lm_head: Tensor,
    rope_cos: Tensor,
    rope_sin: Tensor,
}

/// Harici alt süreç gerektirmeden `candle-core` + `candle-nn` + `ShardedNvmePool` (sıfır kopyalı
/// `memmap2` + `madvise` + LRU) ile katman akışlı (layer-streaming) ve seyrek MoE uzman yüklemeli
/// çıkarım yapan gerçek tek-binary VeloceRS motoru.
pub struct CandleEmbeddedBackend {
    model_id: String,
    model_config: CandleModelConfig,
    tokenizer: Arc<Tokenizer>,
    device: Device,
    dtype: DType,
    pinned: Arc<PinnedTier3>,
    pool: Arc<Mutex<ShardedNvmePool>>,
    spillover: SpilloverSummary,
    evict_cold_layers: bool,
    eos_ids: HashSet<u32>,
    req_counter: AtomicU64,
}

impl CandleEmbeddedBackend {
    /// Bir HuggingFace model dizinini (`config.json`, `tokenizer.json`, `*.safetensors`)
    /// açar, Katman 3 (Embedding / Norm / LM Head) ağırlıklarını sabitler ve tüm çözücü
    /// katmanlarını `ShardedNvmePool` üzerinde sıfır kopyalı eşlenmiş halde hazır tutar.
    pub fn load(config: CandleEmbeddedConfig) -> Result<Self> {
        let model_dir = if config.model_path.is_file() {
            config
                .model_path
                .parent()
                .context("Ağırlık dosyasının üst dizini bulunamadı")?
                .to_path_buf()
        } else {
            config.model_path.clone()
        };

        let cfg_path = model_dir.join("config.json");
        let cfg_raw = std::fs::read_to_string(&cfg_path)
            .with_context(|| format!("Model yapılandırması okunamadı: {}", cfg_path.display()))?;
        let model_config: CandleModelConfig = serde_json::from_str(&cfg_raw)
            .with_context(|| format!("config.json ayrıştırılamadı: {}", cfg_path.display()))?;

        let tok_path = model_dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tok_path).map_err(|err| {
            anyhow::anyhow!(
                "tokenizer.json yüklenemedi ({}): {err}",
                tok_path.display()
            )
        })?;

        let (device, dtype) = select_compute_device(config.prefer_cuda);

        let mut pool = ShardedNvmePool::open(
            &config.model_path,
            config.nvme_quota_bytes,
            config.chunk_size_override,
        )?;

        let physical_bytes = detect_physical_vram_plus_ram_bytes();
        let spillover = pool.compute_spillover(physical_bytes);

        // Katman 3 (Sabitlenen kritik tensörler): Embedding, Final Norm ve LM Head.
        let embed_tokens = pool
            .read_tensor("model.embed_tokens.weight", Some(dtype), &device)
            .context("model.embed_tokens.weight yüklenemedi")?;
        let final_norm = pool
            .read_tensor("model.norm.weight", Some(dtype), &device)
            .context("model.norm.weight yüklenemedi")?;
        let lm_head = if model_config.tie_word_embeddings.unwrap_or(false)
            || !pool.contains_tensor("lm_head.weight")
        {
            embed_tokens.clone()
        } else {
            pool.read_tensor("lm_head.weight", Some(dtype), &device)
                .context("lm_head.weight yüklenemedi")?
        };

        let (rope_cos, rope_sin) = build_rope_tables(
            model_config.head_dim(),
            model_config.max_seq_len(),
            model_config.rope_theta(),
            dtype,
            &device,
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

        Ok(Self {
            model_id: config.model_id,
            model_config,
            tokenizer: Arc::new(tokenizer),
            device,
            dtype,
            pinned,
            pool: Arc::new(Mutex::new(pool)),
            spillover,
            evict_cold_layers: config.evict_cold_layers,
            eos_ids,
            req_counter: AtomicU64::new(1),
        })
    }

    pub fn device_label(&self) -> &'static str {
        match self.device {
            Device::Cpu => "CPU (Candle pure-Rust SIMD)",
            Device::Cuda(_) => "CUDA GPU (Candle native)",
            Device::Metal(_) => "Metal GPU (Candle native)",
        }
    }

    pub fn spillover_summary(&self) -> &SpilloverSummary {
        &self.spillover
    }

    pub fn pool_telemetry(&self) -> Option<PoolTelemetry> {
        self.pool.lock().ok().map(|p| p.telemetry())
    }

    pub fn shard_count(&self) -> usize {
        self.pool.lock().map(|p| p.shard_count()).unwrap_or(0)
    }

    pub fn is_moe(&self) -> bool {
        self.model_config.is_moe()
    }

    pub fn model_type_label(&self) -> &str {
        self.model_config
            .model_type
            .as_deref()
            .unwrap_or("transformer")
    }

    fn next_id(&self) -> String {
        let n = self.req_counter.fetch_add(1, Ordering::Relaxed);
        format!("msg_candle_{n:06}")
    }

    /// Tek bir ileri yayılım (prefill veya tek-token decode) adımını tüm katmanları
    /// `ShardedNvmePool` üzerinden akıtarak çalıştırır.
    fn forward_step(
        &self,
        input_ids: &[u32],
        seqlen_offset: usize,
        kv_caches: &mut [Option<(Tensor, Tensor)>],
    ) -> Result<Tensor> {
        let seq_len = input_ids.len();
        let ids_tensor = Tensor::new(input_ids, &self.device)?;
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
            let prefix = format!("model.layers.{layer_idx}");

            // 1. Öngörülü NVMe ön-getirme (Lookahead Prefetch):
            //    MoE modellerinde soğuk uzmanları gereksiz yere okumamak için yalnızca
            //    sonraki katmanın attention + router tensörleri ön-getirilir.
            if layer_idx + 1 < n_layers
                && let Ok(mut pool) = self.pool.lock()
            {
                let next_idx = layer_idx + 1;
                if is_moe_model {
                    let _ = pool.prefetch_prefix(&format!("model.layers.{next_idx}.self_attn."));
                    let _ = pool.prefetch_prefix(&format!("model.layers.{next_idx}.mlp.gate"));
                } else {
                    let _ = pool.prefetch_prefix(&format!("model.layers.{next_idx}."));
                }
            }

            // 2. Input RMSNorm + Self-Attention ağırlıklarını NVMe havuzundan sıfır kopyayla oku.
            let (in_norm_w, q_w, q_b, k_w, k_b, v_w, v_b, o_w, o_b, q_norm_w, k_norm_w) = {
                let mut pool = self
                    .pool
                    .lock()
                    .map_err(|_| anyhow::anyhow!("ShardedNvmePool kilidi zehirlendi"))?;
                let in_norm =
                    pool.read_tensor(&format!("{prefix}.input_layernorm.weight"), Some(self.dtype), &self.device)?;
                let q_w =
                    pool.read_tensor(&format!("{prefix}.self_attn.q_proj.weight"), Some(self.dtype), &self.device)?;
                let q_b = read_optional_tensor(
                    &mut pool,
                    &format!("{prefix}.self_attn.q_proj.bias"),
                    self.dtype,
                    &self.device,
                )?;
                let k_w =
                    pool.read_tensor(&format!("{prefix}.self_attn.k_proj.weight"), Some(self.dtype), &self.device)?;
                let k_b = read_optional_tensor(
                    &mut pool,
                    &format!("{prefix}.self_attn.k_proj.bias"),
                    self.dtype,
                    &self.device,
                )?;
                let v_w =
                    pool.read_tensor(&format!("{prefix}.self_attn.v_proj.weight"), Some(self.dtype), &self.device)?;
                let v_b = read_optional_tensor(
                    &mut pool,
                    &format!("{prefix}.self_attn.v_proj.bias"),
                    self.dtype,
                    &self.device,
                )?;
                let o_w =
                    pool.read_tensor(&format!("{prefix}.self_attn.o_proj.weight"), Some(self.dtype), &self.device)?;
                let o_b = read_optional_tensor(
                    &mut pool,
                    &format!("{prefix}.self_attn.o_proj.bias"),
                    self.dtype,
                    &self.device,
                )?;
                let q_norm = read_optional_tensor(
                    &mut pool,
                    &format!("{prefix}.self_attn.q_norm.weight"),
                    self.dtype,
                    &self.device,
                )?;
                let k_norm = read_optional_tensor(
                    &mut pool,
                    &format!("{prefix}.self_attn.k_norm.weight"),
                    self.dtype,
                    &self.device,
                )?;
                (in_norm, q_w, q_b, k_w, k_b, v_w, v_b, o_w, o_b, q_norm, k_norm)
            };

            let normed = rms_norm(&hidden, &in_norm_w, eps)?;
            let mut q = linear_3d(&normed, &q_w, q_b.as_ref())?
                .reshape((1, seq_len, n_heads, head_dim))?
                .transpose(1, 2)?;
            let mut k = linear_3d(&normed, &k_w, k_b.as_ref())?
                .reshape((1, seq_len, n_kv_heads, head_dim))?
                .transpose(1, 2)?;
            let v = linear_3d(&normed, &v_w, v_b.as_ref())?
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
                let mask = build_causal_mask(seq_len, total_seq_len, seqlen_offset, self.dtype, &self.device)?;
                att = att.broadcast_add(&mask)?;
            }

            let probs = softmax_last_dim(&att)?;
            let ctx = probs
                .matmul(&v_rep.contiguous()?)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((1, seq_len, n_heads * head_dim))?;
            let attn_out = linear_3d(&ctx, &o_w, o_b.as_ref())?;
            hidden = (&hidden + &attn_out)?;

            // 3. Post-Attention RMSNorm + Dense SwiGLU veya Seyrek MoE NVMe Akışlı MLP.
            let post_norm_w = {
                let mut pool = self
                    .pool
                    .lock()
                    .map_err(|_| anyhow::anyhow!("ShardedNvmePool kilidi zehirlendi"))?;
                pool.read_tensor(
                    &format!("{prefix}.post_attention_layernorm.weight"),
                    Some(self.dtype),
                    &self.device,
                )?
            };
            let mlp_in = rms_norm(&hidden, &post_norm_w, eps)?;
            let mlp_out = self.forward_mlp(&prefix, &mlp_in)?;
            hidden = (&hidden + &mlp_out)?;

            // 4. Sıkı bellek modunda tamamlanan katmanın sayfalarını MADV_DONTNEED ile boşalt.
            if self.evict_cold_layers
                && let Ok(mut pool) = self.pool.lock()
            {
                pool.evict_prefix(&format!("{prefix}."));
            }
        }

        // Katman 3 (Sabit): Son RMSNorm ve yalnızca son token üzerinde LM Head.
        let last_hidden = hidden.narrow(1, seq_len - 1, 1)?;
        let normed_out = rms_norm(&last_hidden, &self.pinned.final_norm, eps)?;
        let logits = linear_3d(&normed_out, &self.pinned.lm_head, None)?
            .squeeze(0)?
            .squeeze(0)?;
        Ok(logits)
    }

    /// Dense SwiGLU veya seyrek MoE (yalnızca aktif top-k uzmanları NVMe'den okuyan) MLP bloğu.
    fn forward_mlp(&self, layer_prefix: &str, x: &Tensor) -> Result<Tensor> {
        let moe_gate_name = {
            let pool = self
                .pool
                .lock()
                .map_err(|_| anyhow::anyhow!("ShardedNvmePool kilidi zehirlendi"))?;
            let qwen_gate = format!("{layer_prefix}.mlp.gate.weight");
            let mixtral_gate = format!("{layer_prefix}.block_sparse_moe.gate.weight");
            if pool.contains_tensor(&qwen_gate) {
                Some((qwen_gate, format!("{layer_prefix}.mlp.experts"), false))
            } else if pool.contains_tensor(&mixtral_gate) {
                Some((
                    mixtral_gate,
                    format!("{layer_prefix}.block_sparse_moe.experts"),
                    true,
                ))
            } else {
                None
            }
        };

        if let Some((gate_name, experts_prefix, is_mixtral_naming)) = moe_gate_name {
            return self.forward_sparse_moe(x, &gate_name, &experts_prefix, is_mixtral_naming);
        }

        // Standart Dense SwiGLU MLP
        let (gate_w, up_w, down_w) = {
            let mut pool = self
                .pool
                .lock()
                .map_err(|_| anyhow::anyhow!("ShardedNvmePool kilidi zehirlendi"))?;
            let g = pool.read_tensor(
                &format!("{layer_prefix}.mlp.gate_proj.weight"),
                Some(self.dtype),
                &self.device,
            )?;
            let u = pool.read_tensor(
                &format!("{layer_prefix}.mlp.up_proj.weight"),
                Some(self.dtype),
                &self.device,
            )?;
            let d = pool.read_tensor(
                &format!("{layer_prefix}.mlp.down_proj.weight"),
                Some(self.dtype),
                &self.device,
            )?;
            (g, u, d)
        };

        let gate = silu(&linear_3d(x, &gate_w, None)?)?;
        let up = linear_3d(x, &up_w, None)?;
        linear_3d(&(&gate * &up)?, &down_w, None)
    }

    /// Gerçek seyrek MoE akışı: Router yalnızca top-k uzmanları seçer ve `ShardedNvmePool`
    /// üzerinden YALNIZCA bu aktif uzmanların tensörlerini okur; soğuk uzmanlar NVMe'de kalır.
    fn forward_sparse_moe(
        &self,
        x: &Tensor,
        gate_name: &str,
        experts_prefix: &str,
        is_mixtral_naming: bool,
    ) -> Result<Tensor> {
        let (_b, seq_len, hidden_size) = x.dims3()?;
        let top_k = self.model_config.num_experts_per_tok.unwrap_or(2).max(1);
        let norm_topk = self.model_config.norm_topk_prob.unwrap_or(true);

        let router_w = {
            let mut pool = self
                .pool
                .lock()
                .map_err(|_| anyhow::anyhow!("ShardedNvmePool kilidi zehirlendi"))?;
            pool.read_tensor(gate_name, Some(self.dtype), &self.device)?
        };

        let router_logits = linear_3d(x, &router_w, None)?.squeeze(0)?; // (seq_len, n_experts)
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

        let x_2d = x.squeeze(0)?; // (seq_len, hidden_size)
        let mut token_outputs: Vec<Option<Tensor>> = vec![None; seq_len];

        // YALNIZCA yönlendirilen aktif uzmanları NVMe havuzundan sıfır kopyayla oku.
        for (expert_id, assignments) in expert_assignments {
            let (gate_w, up_w, down_w) = {
                let mut pool = self
                    .pool
                    .lock()
                    .map_err(|_| anyhow::anyhow!("ShardedNvmePool kilidi zehirlendi"))?;
                let (g_key, u_key, d_key) = if is_mixtral_naming {
                    (
                        format!("{experts_prefix}.{expert_id}.w1.weight"),
                        format!("{experts_prefix}.{expert_id}.w3.weight"),
                        format!("{experts_prefix}.{expert_id}.w2.weight"),
                    )
                } else {
                    (
                        format!("{experts_prefix}.{expert_id}.gate_proj.weight"),
                        format!("{experts_prefix}.{expert_id}.up_proj.weight"),
                        format!("{experts_prefix}.{expert_id}.down_proj.weight"),
                    )
                };
                let g = pool.read_tensor(&g_key, Some(self.dtype), &self.device)?;
                let u = pool.read_tensor(&u_key, Some(self.dtype), &self.device)?;
                let d = pool.read_tensor(&d_key, Some(self.dtype), &self.device)?;
                (g, u, d)
            };

            for (tok_idx, weight) in assignments {
                let tok_x = x_2d.i(tok_idx)?.unsqueeze(0)?; // (1, hidden)
                let g = silu(&tok_x.matmul(&gate_w.t()?)?)?;
                let u = tok_x.matmul(&up_w.t()?)?;
                let expert_out = (&g * &u)?.matmul(&down_w.t()?)?;
                let scaled = (expert_out * (weight as f64))?;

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
                None => Tensor::zeros((1, hidden_size), self.dtype, &self.device),
            })
            .collect::<candle_core::Result<Vec<_>>>()?;

        let stacked = Tensor::cat(&rows, 0)?.unsqueeze(0)?;
        Ok(stacked)
    }

    fn run_generation(
        &self,
        req: &CanonicalRequest,
        stream_tx: Option<mpsc::Sender<StreamEvent>>,
    ) -> Result<CanonicalResponse> {
        let id = self.next_id();
        let model = if req.model.trim().is_empty() {
            self.model_id.clone()
        } else {
            req.model.clone()
        };

        if let Some(ref tx) = stream_tx {
            let _ = tx.blocking_send(StreamEvent::Start {
                id: id.clone(),
                model: model.clone(),
            });
        }

        let prompt = format_chat_prompt(req);
        let encoding = self
            .tokenizer
            .encode(prompt, true)
            .map_err(|err| anyhow::anyhow!("Tokenize hatası: {err}"))?;
        let prompt_ids: Vec<u32> = encoding.get_ids().to_vec();
        if prompt_ids.is_empty() {
            bail!("Boş prompt token dizisi üretildi");
        }

        let max_new_tokens = req.max_tokens.unwrap_or(256).min(4096) as usize;
        let temperature = req.temperature.unwrap_or(0.0);
        let mut rng_state = 0x9E37_79B9_7F4A_7C15u64 ^ (prompt_ids.len() as u64);

        let mut kv_caches: Vec<Option<(Tensor, Tensor)>> =
            vec![None; self.model_config.num_hidden_layers];

        // Prefill
        let mut logits = self.forward_step(&prompt_ids, 0, &mut kv_caches)?;

        let mut generated_ids: Vec<u32> = Vec::with_capacity(max_new_tokens);
        let mut emitted_text = String::new();
        let mut stop_reason = StopReason::MaxTokens;

        for seqlen_offset in (prompt_ids.len()..).take(max_new_tokens) {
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
                if let Some(ref tx) = stream_tx
                    && !delta.is_empty()
                    && tx.blocking_send(StreamEvent::TextDelta(delta)).is_err()
                {
                    break;
                }
            }

            if generated_ids.len() >= max_new_tokens {
                break;
            }
            if seqlen_offset + 1 >= self.model_config.max_seq_len() {
                break;
            }

            logits = self.forward_step(&[next_token], seqlen_offset, &mut kv_caches)?;
        }

        let final_text = if emitted_text.is_empty() && !generated_ids.is_empty() {
            self.tokenizer
                .decode(&generated_ids, true)
                .unwrap_or_default()
        } else {
            emitted_text
        };

        let (content, final_stop) = parse_optional_tool_calls(&final_text, stop_reason);
        let usage = Usage {
            input_tokens: prompt_ids.len() as u32,
            output_tokens: generated_ids.len() as u32,
        };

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

impl InferenceBackend for CandleEmbeddedBackend {
    fn list_models(&self) -> Vec<String> {
        vec![self.model_id.clone()]
    }

    fn complete<'a>(
        &'a self,
        req: CanonicalRequest,
    ) -> Pin<Box<dyn Future<Output = Result<CanonicalResponse>> + Send + 'a>> {
        Box::pin(async move { self.run_generation(&req, None) })
    }

    fn stream_complete<'a>(
        &'a self,
        req: CanonicalRequest,
    ) -> Pin<Box<dyn Future<Output = Result<mpsc::Receiver<StreamEvent>>> + Send + 'a>> {
        // Arc klonlanabilen alt alanları arka plan üretim iş parçacığına taşı.
        let model_id = self.model_id.clone();
        let model_config = self.model_config.clone();
        let tokenizer = self.tokenizer.clone();
        let device = self.device.clone();
        let dtype = self.dtype;
        let pinned = self.pinned.clone();
        let pool = self.pool.clone();
        let spillover = self.spillover.clone();
        let evict_cold_layers = self.evict_cold_layers;
        let eos_ids = self.eos_ids.clone();
        let next_num = self.req_counter.fetch_add(1, Ordering::Relaxed);

        Box::pin(async move {
            let (tx, rx) = mpsc::channel::<StreamEvent>(64);
            let runner = CandleEmbeddedBackend {
                model_id,
                model_config,
                tokenizer,
                device,
                dtype,
                pinned,
                pool,
                spillover,
                evict_cold_layers,
                eos_ids,
                req_counter: AtomicU64::new(next_num),
            };

            tokio::task::spawn_blocking(move || {
                if let Err(err) = runner.run_generation(&req, Some(tx.clone())) {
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
        Some(self.spillover.clone())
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

fn linear_3d(x: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    let (b, s, in_dim) = x.dims3()?;
    let out_dim = weight.dim(0)?;
    let flat = x.reshape((b * s, in_dim))?;
    let mut y = flat.matmul(&weight.t()?)?.reshape((b, s, out_dim))?;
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

/// Model metni içinde `<tool_call>{...}</tool_call>` etiketi varsa `CanonicalContentBlock::ToolUse`
/// olarak ayrıştırır.
fn parse_optional_tool_calls(
    text: &str,
    default_stop: StopReason,
) -> (Vec<CanonicalContentBlock>, StopReason) {
    if let Some(start) = text.find("<tool_call>")
        && let Some(end) = text[start + 11..].find("</tool_call>")
    {
        let json_str = text[start + 11..start + 11 + end].trim();
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(json_str)
            && let Some(name) = val.get("name").and_then(|v| v.as_str())
        {
            let args = val
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| serde_json::json!({}));
            let mut blocks = Vec::new();
            let prefix = text[..start].trim();
            if !prefix.is_empty() {
                blocks.push(CanonicalContentBlock::Text(prefix.to_string()));
            }
            blocks.push(CanonicalContentBlock::ToolUse(CanonicalToolCall {
                id: "call_candle_0".to_string(),
                name: name.to_string(),
                arguments: args,
            }));
            return (blocks, StopReason::ToolUse);
        }
    }

    (
        vec![CanonicalContentBlock::Text(text.to_string())],
        default_stop,
    )
}

/// Verilen yolun gömülü Candle motoruyla yüklenebilir bir HuggingFace safetensors dizini/dosyası
/// olup olmadığını denetler (`config.json` ve `tokenizer.json` varlığı).
pub fn is_candle_model_path(path: &Path) -> bool {
    let dir = if path.is_file() {
        match path.parent() {
            Some(p) => p,
            None => return false,
        }
    } else {
        path
    };
    dir.join("config.json").exists() && dir.join("tokenizer.json").exists()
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
            let vals: Vec<f32> = (0..count)
                .map(|i| val + ((i % 7) as f32) * 0.01)
                .collect();
            bufs.insert(name, (shape, f32_bytes(&vals)));
        };

        insert_f32(&mut raw_bufs, "model.embed_tokens.weight".into(), vec![vocab, hidden], 0.05);
        insert_f32(&mut raw_bufs, "model.norm.weight".into(), vec![hidden], 1.0);
        // Token 8 ("rust") için yüksek logit verecek şekilde lm_head ağırlığı
        let mut lm = vec![0.01f32; vocab * hidden];
        for j in 0..hidden {
            lm[8 * hidden + j] = 0.5;
        }
        raw_bufs.insert("lm_head.weight".into(), (vec![vocab, hidden], f32_bytes(&lm)));

        for i in 0..n_layers {
            let p = format!("model.layers.{i}");
            insert_f32(&mut raw_bufs, format!("{p}.input_layernorm.weight"), vec![hidden], 1.0);
            insert_f32(&mut raw_bufs, format!("{p}.post_attention_layernorm.weight"), vec![hidden], 1.0);
            insert_f32(&mut raw_bufs, format!("{p}.self_attn.q_proj.weight"), vec![n_heads * head_dim, hidden], 0.02);
            insert_f32(&mut raw_bufs, format!("{p}.self_attn.k_proj.weight"), vec![n_kv * head_dim, hidden], 0.02);
            insert_f32(&mut raw_bufs, format!("{p}.self_attn.v_proj.weight"), vec![n_kv * head_dim, hidden], 0.02);
            insert_f32(&mut raw_bufs, format!("{p}.self_attn.o_proj.weight"), vec![hidden, n_heads * head_dim], 0.02);
            insert_f32(&mut raw_bufs, format!("{p}.self_attn.q_norm.weight"), vec![head_dim], 1.0);
            insert_f32(&mut raw_bufs, format!("{p}.self_attn.k_norm.weight"), vec![head_dim], 1.0);
            insert_f32(&mut raw_bufs, format!("{p}.mlp.gate_proj.weight"), vec![inter, hidden], 0.02);
            insert_f32(&mut raw_bufs, format!("{p}.mlp.up_proj.weight"), vec![inter, hidden], 0.02);
            insert_f32(&mut raw_bufs, format!("{p}.mlp.down_proj.weight"), vec![hidden, inter], 0.02);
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

        insert_const(&mut raw_bufs, "model.embed_tokens.weight".into(), vec![vocab, hidden], 0.25);
        insert_const(&mut raw_bufs, "model.norm.weight".into(), vec![hidden], 1.0);
        insert_const(&mut raw_bufs, "model.layers.0.input_layernorm.weight".into(), vec![hidden], 1.0);
        insert_const(&mut raw_bufs, "model.layers.0.post_attention_layernorm.weight".into(), vec![hidden], 1.0);
        insert_const(&mut raw_bufs, "model.layers.0.self_attn.q_proj.weight".into(), vec![hidden, hidden], 0.05);
        insert_const(&mut raw_bufs, "model.layers.0.self_attn.k_proj.weight".into(), vec![hidden, hidden], 0.05);
        insert_const(&mut raw_bufs, "model.layers.0.self_attn.v_proj.weight".into(), vec![hidden, hidden], 0.05);
        insert_const(&mut raw_bufs, "model.layers.0.self_attn.o_proj.weight".into(), vec![hidden, hidden], 0.05);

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

        let resp = backend.complete(req).await.expect("Çıkarım başarılı olmalı");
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
        assert!(tel.evictions > 0, "Sıkı kota + evict_cold_layers tahliye üretmeli");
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

        let resp = backend.complete(req).await.expect("MoE çıkarımı başarılı olmalı");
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
        };

        let engine = Arc::new(CandleEmbeddedBackend::load(cfg).unwrap());
        let state = Arc::new(AppState::with_backend(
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
}
