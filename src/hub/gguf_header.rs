use std::collections::HashMap;

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

use crate::engine::nvme_pool::{TensorRole, classify_tensor_role};
use crate::planner::PreferredBackend;
use crate::profiler::{DiskTier, HardwareProfile};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: u64 = 32;
const BYTES_PER_GIB: f64 = 1024.0 * 1024.0 * 1024.0;
const BYTES_PER_GB_DECIMAL: f64 = 1_000_000_000.0;

// Güvenlik sınırları: kötü niyetli/bozuk uzak başlıklardan kaynaklı aşırı bellek ayırmayı önler.
const MAX_TENSOR_COUNT: u64 = 250_000;
const MAX_METADATA_COUNT: u64 = 100_000;
const MAX_STRING_LEN: u64 = 16 * 1024 * 1024;
const MAX_ARRAY_LEN: u64 = 5_000_000;

/// GGML tensör niceleme tipi açıklaması (blok eleman sayısı ve blok bayt boyutu).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgmlTypeSpec {
    pub name: &'static str,
    pub block_size: u64,
    pub type_size: u64,
}

/// Bilinen GGML tensör tür kimlikleri (`0..=39`, `MXFP4 = 39` dahil) için boyut bilgisi döndürür.
pub fn ggml_type_spec(type_id: u32) -> Option<GgmlTypeSpec> {
    let spec = match type_id {
        0 => GgmlTypeSpec {
            name: "F32",
            block_size: 1,
            type_size: 4,
        },
        1 => GgmlTypeSpec {
            name: "F16",
            block_size: 1,
            type_size: 2,
        },
        2 => GgmlTypeSpec {
            name: "Q4_0",
            block_size: 32,
            type_size: 18,
        },
        3 => GgmlTypeSpec {
            name: "Q4_1",
            block_size: 32,
            type_size: 20,
        },
        6 => GgmlTypeSpec {
            name: "Q5_0",
            block_size: 32,
            type_size: 22,
        },
        7 => GgmlTypeSpec {
            name: "Q5_1",
            block_size: 32,
            type_size: 24,
        },
        8 => GgmlTypeSpec {
            name: "Q8_0",
            block_size: 32,
            type_size: 34,
        },
        9 => GgmlTypeSpec {
            name: "Q8_1",
            block_size: 32,
            type_size: 36,
        },
        10 => GgmlTypeSpec {
            name: "Q2_K",
            block_size: 256,
            type_size: 84,
        },
        11 => GgmlTypeSpec {
            name: "Q3_K",
            block_size: 256,
            type_size: 110,
        },
        12 => GgmlTypeSpec {
            name: "Q4_K",
            block_size: 256,
            type_size: 144,
        },
        13 => GgmlTypeSpec {
            name: "Q5_K",
            block_size: 256,
            type_size: 176,
        },
        14 => GgmlTypeSpec {
            name: "Q6_K",
            block_size: 256,
            type_size: 210,
        },
        15 => GgmlTypeSpec {
            name: "Q8_K",
            block_size: 256,
            type_size: 292,
        },
        16 => GgmlTypeSpec {
            name: "IQ2_XXS",
            block_size: 256,
            type_size: 66,
        },
        17 => GgmlTypeSpec {
            name: "IQ2_XS",
            block_size: 256,
            type_size: 74,
        },
        18 => GgmlTypeSpec {
            name: "IQ3_XXS",
            block_size: 256,
            type_size: 98,
        },
        19 => GgmlTypeSpec {
            name: "IQ1_S",
            block_size: 256,
            type_size: 50,
        },
        20 => GgmlTypeSpec {
            name: "IQ4_NL",
            block_size: 32,
            type_size: 18,
        },
        21 => GgmlTypeSpec {
            name: "IQ3_S",
            block_size: 256,
            type_size: 110,
        },
        22 => GgmlTypeSpec {
            name: "IQ2_S",
            block_size: 256,
            type_size: 82,
        },
        23 => GgmlTypeSpec {
            name: "IQ4_XS",
            block_size: 256,
            type_size: 136,
        },
        24 => GgmlTypeSpec {
            name: "I8",
            block_size: 1,
            type_size: 1,
        },
        25 => GgmlTypeSpec {
            name: "I16",
            block_size: 1,
            type_size: 2,
        },
        26 => GgmlTypeSpec {
            name: "I32",
            block_size: 1,
            type_size: 4,
        },
        27 => GgmlTypeSpec {
            name: "I64",
            block_size: 1,
            type_size: 8,
        },
        28 => GgmlTypeSpec {
            name: "F64",
            block_size: 1,
            type_size: 8,
        },
        29 => GgmlTypeSpec {
            name: "IQ1_M",
            block_size: 256,
            type_size: 56,
        },
        30 => GgmlTypeSpec {
            name: "BF16",
            block_size: 1,
            type_size: 2,
        },
        34 => GgmlTypeSpec {
            name: "TQ1_0",
            block_size: 256,
            type_size: 54,
        },
        35 => GgmlTypeSpec {
            name: "TQ2_0",
            block_size: 256,
            type_size: 66,
        },
        39 => GgmlTypeSpec {
            name: "MXFP4",
            block_size: 32,
            type_size: 17,
        },
        _ => return None,
    };
    Some(spec)
}

/// Bilinen bir GGML tensör şekli ve niceleme türü için bayt uzunluğunu hesaplar.
pub fn compute_tensor_byte_len(dims: &[u64], type_id: u32) -> Option<u64> {
    let spec = ggml_type_spec(type_id)?;
    let mut num_elems: u64 = 1;
    for &d in dims {
        num_elems = num_elems.checked_mul(d)?;
    }
    if spec.block_size == 0 || !num_elems.is_multiple_of(spec.block_size) {
        return None;
    }
    let num_blocks = num_elems / spec.block_size;
    num_blocks.checked_mul(spec.type_size)
}

/// Uzak GGUF dosyasındaki tek bir tensörün HTTP-Range ile çekilebilir bayt aralığı.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemoteTensorSlice {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type_id: u32,
    pub dtype_name: String,
    pub relative_offset: u64,
    pub absolute_offset: u64,
    pub byte_len: u64,
    pub role: TensorRole,
}

/// Katman bazlı tensör bayt dağılımı özeti.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GgufTierBytes {
    pub embedding_and_lm_head_bytes: u64,
    pub attention_bytes: u64,
    pub norm_and_router_bytes: u64,
    pub moe_expert_bytes: u64,
    pub dense_mlp_bytes: u64,
    pub other_bytes: u64,
    pub total_tensor_bytes: u64,
}

/// Uzak veya yerel GGUF başlığından tam dosya indirmeden çıkarılan mimari özeti.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GgufHeaderSummary {
    pub version: u32,
    pub alignment: u64,
    pub tensor_count: u64,
    pub metadata_kv_count: u64,
    pub header_bytes_consumed: usize,
    pub tensor_data_offset: u64,
    pub total_file_size_bytes: Option<u64>,
    pub architecture: String,
    pub model_name: Option<String>,
    pub context_length: Option<u64>,
    pub block_count: Option<u64>,
    pub embedding_length: Option<u64>,
    pub head_count: Option<u64>,
    pub head_count_kv: Option<u64>,
    pub key_length: Option<u64>,
    pub value_length: Option<u64>,
    pub expert_count: Option<u64>,
    pub expert_used_count: Option<u64>,
    pub is_moe: bool,
    pub supports_tool_calling: bool,
    pub supports_vision: bool,
    pub supports_audio: bool,
    pub dominant_quantization: String,
    pub tiers: GgufTierBytes,
    pub active_bytes_per_token: u64,
    pub kv_cache_per_1k_tokens_gib: f64,
    pub tensors: Vec<RemoteTensorSlice>,
}

/// Aşamalı HTTP-Range başlık çözümleme sonucu.
#[derive(Debug, Clone)]
pub enum HeaderParseOutcome {
    Parsed(Box<GgufHeaderSummary>),
    NeedMoreBytes { current_bytes: usize },
}

/// Donanım uyum değerlendirme kararı.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FitVerdict {
    Ideal,
    RunsWithOffload,
    TightRamOrNvme,
    InsufficientMemory,
    UncertainHardware,
    DoesNotFitDisk,
    NeedsFasterDisk,
}

impl FitVerdict {
    pub fn label(self) -> &'static str {
        match self {
            Self::Ideal => "İdeal (Tam VRAM/RAM Hızlı Çalışma)",
            Self::RunsWithOffload => "Uygun (Hibrit VRAM + RAM/MoE Offload)",
            Self::TightRamOrNvme => "Sınırda (NVMe Katman Akışı Aktif)",
            Self::InsufficientMemory => "Yetersiz RAM / VRAM",
            Self::UncertainHardware => "Belirsiz (Eksik Donanım Ölçümü)",
            Self::DoesNotFitDisk => "Disk Kotasına / Boş Alana Sığmıyor",
            Self::NeedsFasterDisk => "Daha Hızlı NVMe Gerekli",
        }
    }
}

/// Belirli bir donanım profili ve disk kotası için dinamik model yerleşim değerlendirmesi.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DynamicModelAssessment {
    pub verdict: FitVerdict,
    pub fits_disk_quota: bool,
    #[serde(default)]
    pub fits_available_disk: bool,
    #[serde(default)]
    pub available_disk_bytes: Option<u64>,
    pub fits_memory: bool,
    pub disk_size_bytes: u64,
    pub nvme_quota_bytes: u64,
    pub ctx_size: usize,
    pub kv_cache_bytes: u64,
    pub vram_allocated_bytes: u64,
    pub ram_allocated_bytes: u64,
    pub nvme_spillover_bytes: u64,
    pub recommended_backend: PreferredBackend,
    pub recommended_gpu_layers: u32,
    pub moe_cpu_offload: bool,
    pub estimated_decode_tps: f64,
    pub notes: Vec<String>,
    #[serde(default)]
    pub missing_hardware_data: Vec<String>,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

enum ReadErr {
    NeedMore,
    Invalid(anyhow::Error),
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> std::result::Result<&'a [u8], ReadErr> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| ReadErr::Invalid(anyhow::anyhow!("GGUF ofset taşması")))?;
        if end > self.buf.len() {
            return Err(ReadErr::NeedMore);
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn skip(&mut self, n: u64) -> std::result::Result<(), ReadErr> {
        let n_usize = usize::try_from(n)
            .map_err(|_| ReadErr::Invalid(anyhow::anyhow!("GGUF atlama boyutu geçersiz")))?;
        let end = self
            .pos
            .checked_add(n_usize)
            .ok_or_else(|| ReadErr::Invalid(anyhow::anyhow!("GGUF ofset taşması")))?;
        if end > self.buf.len() {
            return Err(ReadErr::NeedMore);
        }
        self.pos = end;
        Ok(())
    }

    fn read_u32(&mut self) -> std::result::Result<u32, ReadErr> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> std::result::Result<u64, ReadErr> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_string(&mut self) -> std::result::Result<String, ReadErr> {
        let len = self.read_u64()?;
        if len > MAX_STRING_LEN {
            return Err(ReadErr::Invalid(anyhow::anyhow!(
                "GGUF metin uzunluğu sınırı aşıyor: {len}"
            )));
        }
        let b = self.take(len as usize)?;
        Ok(String::from_utf8_lossy(b).into_owned())
    }

    fn skip_string(&mut self) -> std::result::Result<(), ReadErr> {
        let len = self.read_u64()?;
        if len > MAX_STRING_LEN {
            return Err(ReadErr::Invalid(anyhow::anyhow!(
                "GGUF metin uzunluğu sınırı aşıyor: {len}"
            )));
        }
        self.skip(len)
    }

    fn read_uint_as_u64(&mut self, vtype: u32) -> std::result::Result<Option<u64>, ReadErr> {
        let val = match vtype {
            0 => Some(u64::from(self.take(1)?[0])),
            1 => {
                let v = self.take(1)?[0] as i8;
                u64::try_from(v).ok()
            }
            2 => {
                let b = self.take(2)?;
                Some(u64::from(u16::from_le_bytes([b[0], b[1]])))
            }
            3 => {
                let b = self.take(2)?;
                u64::try_from(i16::from_le_bytes([b[0], b[1]])).ok()
            }
            4 => Some(u64::from(self.read_u32()?)),
            5 => {
                let v = self.read_u32()? as i32;
                u64::try_from(v).ok()
            }
            10 => Some(self.read_u64()?),
            11 => {
                let v = self.read_u64()? as i64;
                u64::try_from(v).ok()
            }
            _ => {
                self.skip_value(vtype)?;
                return Ok(None);
            }
        };
        Ok(val)
    }

    fn skip_value(&mut self, vtype: u32) -> std::result::Result<(), ReadErr> {
        match vtype {
            0 | 1 | 7 => self.skip(1),
            2 | 3 => self.skip(2),
            4..=6 => self.skip(4),
            10..=12 => self.skip(8),
            8 => self.skip_string(),
            9 => {
                let elem_type = self.read_u32()?;
                let count = self.read_u64()?;
                if count > MAX_ARRAY_LEN {
                    return Err(ReadErr::Invalid(anyhow::anyhow!(
                        "GGUF dizi uzunluğu sınırı aşıyor: {count}"
                    )));
                }
                match elem_type {
                    0 | 1 | 7 => self.skip(count),
                    2 | 3 => self.skip(count.checked_mul(2).ok_or_else(|| {
                        ReadErr::Invalid(anyhow::anyhow!("GGUF dizi boyutu taşması"))
                    })?),
                    4..=6 => self.skip(count.checked_mul(4).ok_or_else(|| {
                        ReadErr::Invalid(anyhow::anyhow!("GGUF dizi boyutu taşması"))
                    })?),
                    10..=12 => self.skip(count.checked_mul(8).ok_or_else(|| {
                        ReadErr::Invalid(anyhow::anyhow!("GGUF dizi boyutu taşması"))
                    })?),
                    8 => {
                        for _ in 0..count {
                            self.skip_string()?;
                        }
                        Ok(())
                    }
                    9 => {
                        for _ in 0..count {
                            self.skip_value(9)?;
                        }
                        Ok(())
                    }
                    other => Err(ReadErr::Invalid(anyhow::anyhow!(
                        "Bilinmeyen GGUF dizi eleman tipi: {other}"
                    ))),
                }
            }
            other => Err(ReadErr::Invalid(anyhow::anyhow!(
                "Bilinmeyen GGUF üst veri tipi: {other}"
            ))),
        }
    }
}

fn align_up(value: u64, alignment: u64) -> u64 {
    if alignment <= 1 {
        return value;
    }
    let rem = value % alignment;
    if rem == 0 {
        value
    } else {
        value.saturating_add(alignment - rem)
    }
}

fn detect_tool_calling_in_template(template: &str) -> bool {
    let lower = template.to_ascii_lowercase();
    lower.contains("tool_call")
        || lower.contains("tools")
        || lower.contains("function_call")
        || lower.contains("functions")
        || lower.contains("tool_response")
}

/// Ham GGUF başlık ön-ekinden (`bytes`) model mimarisi, MoE parametreleri ve tensör
/// dilim ofsetlerini çıkarır. Büyük metadata dizilerini (ör. tokenizer sözlüğü) belleğe
/// kopyalamadan atlar; ön-ek yetersizse `HeaderParseOutcome::NeedMoreBytes` döndürür.
pub fn parse_gguf_header_prefix(
    bytes: &[u8],
    total_file_size_bytes: Option<u64>,
) -> Result<HeaderParseOutcome> {
    let mut cur = Cursor::new(bytes);

    let magic = match cur.take(4) {
        Ok(m) => m,
        Err(ReadErr::NeedMore) => {
            return Ok(HeaderParseOutcome::NeedMoreBytes {
                current_bytes: bytes.len(),
            });
        }
        Err(ReadErr::Invalid(e)) => return Err(e),
    };
    if magic != GGUF_MAGIC {
        bail!("Geçersiz GGUF imzası (beklenen 'GGUF')");
    }

    let version = match cur.read_u32() {
        Ok(v) => v,
        Err(ReadErr::NeedMore) => {
            return Ok(HeaderParseOutcome::NeedMoreBytes {
                current_bytes: bytes.len(),
            });
        }
        Err(ReadErr::Invalid(e)) => return Err(e),
    };
    if version != 2 && version != 3 {
        bail!("Desteklenmeyen GGUF sürümü: {version} (yalnızca v2 ve v3 desteklenir)");
    }

    let (tensor_count, metadata_kv_count) = match (cur.read_u64(), cur.read_u64()) {
        (Ok(t), Ok(m)) => (t, m),
        (Err(ReadErr::NeedMore), _) | (_, Err(ReadErr::NeedMore)) => {
            return Ok(HeaderParseOutcome::NeedMoreBytes {
                current_bytes: bytes.len(),
            });
        }
        (Err(ReadErr::Invalid(e)), _) | (_, Err(ReadErr::Invalid(e))) => return Err(e),
    };
    if tensor_count > MAX_TENSOR_COUNT {
        bail!("GGUF tensör sayısı güvenli sınırı aşıyor: {tensor_count}");
    }
    if metadata_kv_count > MAX_METADATA_COUNT {
        bail!("GGUF üst veri sayısı güvenli sınırı aşıyor: {metadata_kv_count}");
    }

    let mut alignment = DEFAULT_ALIGNMENT;
    let mut architecture: Option<String> = None;
    let mut model_name: Option<String> = None;
    let mut context_length: Option<u64> = None;
    let mut block_count: Option<u64> = None;
    let mut embedding_length: Option<u64> = None;
    let mut head_count: Option<u64> = None;
    let mut head_count_kv: Option<u64> = None;
    let mut key_length: Option<u64> = None;
    let mut value_length: Option<u64> = None;
    let mut expert_count: Option<u64> = None;
    let mut expert_used_count: Option<u64> = None;
    let mut supports_tool_calling = false;
    let mut supports_vision = false;
    let mut supports_audio = false;

    for _ in 0..metadata_kv_count {
        let key = match cur.read_string() {
            Ok(k) => k,
            Err(ReadErr::NeedMore) => {
                return Ok(HeaderParseOutcome::NeedMoreBytes {
                    current_bytes: bytes.len(),
                });
            }
            Err(ReadErr::Invalid(e)) => return Err(e),
        };
        let vtype = match cur.read_u32() {
            Ok(t) => t,
            Err(ReadErr::NeedMore) => {
                return Ok(HeaderParseOutcome::NeedMoreBytes {
                    current_bytes: bytes.len(),
                });
            }
            Err(ReadErr::Invalid(e)) => return Err(e),
        };

        let lower = key.to_ascii_lowercase();
        if lower.contains("vision") || lower.starts_with("clip.") || lower.contains("mmproj") {
            supports_vision = true;
        }
        if lower.contains("audio") || lower.contains("whisper") {
            supports_audio = true;
        }

        let res = (|| -> std::result::Result<(), ReadErr> {
            match key.as_str() {
                "general.architecture" if vtype == 8 => {
                    architecture = Some(cur.read_string()?);
                }
                "general.name" if vtype == 8 => {
                    model_name = Some(cur.read_string()?);
                }
                "general.alignment" => {
                    if let Some(a) = cur.read_uint_as_u64(vtype)?
                        && a > 0
                        && a.is_power_of_two()
                    {
                        alignment = a;
                    }
                }
                "tokenizer.chat_template" if vtype == 8 => {
                    let tpl = cur.read_string()?;
                    if detect_tool_calling_in_template(&tpl) {
                        supports_tool_calling = true;
                    }
                }
                _ if key.ends_with(".context_length") => {
                    if let Some(v) = cur.read_uint_as_u64(vtype)? {
                        context_length = Some(v);
                    }
                }
                _ if key.ends_with(".block_count") => {
                    if let Some(v) = cur.read_uint_as_u64(vtype)? {
                        block_count = Some(v);
                    }
                }
                _ if key.ends_with(".embedding_length") => {
                    if let Some(v) = cur.read_uint_as_u64(vtype)? {
                        embedding_length = Some(v);
                    }
                }
                _ if key.ends_with(".attention.head_count") => {
                    if let Some(v) = cur.read_uint_as_u64(vtype)? {
                        head_count = Some(v);
                    }
                }
                _ if key.ends_with(".attention.head_count_kv") => {
                    if let Some(v) = cur.read_uint_as_u64(vtype)? {
                        head_count_kv = Some(v);
                    }
                }
                _ if key.ends_with(".attention.key_length") => {
                    if let Some(v) = cur.read_uint_as_u64(vtype)? {
                        key_length = Some(v);
                    }
                }
                _ if key.ends_with(".attention.value_length") => {
                    if let Some(v) = cur.read_uint_as_u64(vtype)? {
                        value_length = Some(v);
                    }
                }
                _ if key.ends_with(".expert_count") => {
                    if let Some(v) = cur.read_uint_as_u64(vtype)? {
                        expert_count = Some(v);
                    }
                }
                _ if key.ends_with(".expert_used_count") => {
                    if let Some(v) = cur.read_uint_as_u64(vtype)? {
                        expert_used_count = Some(v);
                    }
                }
                _ => {
                    cur.skip_value(vtype)?;
                }
            }
            Ok(())
        })();

        match res {
            Ok(()) => {}
            Err(ReadErr::NeedMore) => {
                return Ok(HeaderParseOutcome::NeedMoreBytes {
                    current_bytes: bytes.len(),
                });
            }
            Err(ReadErr::Invalid(e)) => return Err(e),
        }
    }

    struct RawTensor {
        name: String,
        dims: Vec<u64>,
        type_id: u32,
        relative_offset: u64,
        known_byte_len: Option<u64>,
    }

    let mut raw_tensors = Vec::with_capacity(tensor_count.min(4096) as usize);
    for _ in 0..tensor_count {
        let res = (|| -> std::result::Result<RawTensor, ReadErr> {
            let name = cur.read_string()?;
            let n_dims = cur.read_u32()?;
            if n_dims > 8 {
                return Err(ReadErr::Invalid(anyhow::anyhow!(
                    "GGUF tensör boyut sayısı geçersiz ({name}): {n_dims}"
                )));
            }
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dims.push(cur.read_u64()?);
            }
            let type_id = cur.read_u32()?;
            let relative_offset = cur.read_u64()?;
            let known_byte_len = compute_tensor_byte_len(&dims, type_id);
            Ok(RawTensor {
                name,
                dims,
                type_id,
                relative_offset,
                known_byte_len,
            })
        })();

        match res {
            Ok(t) => raw_tensors.push(t),
            Err(ReadErr::NeedMore) => {
                return Ok(HeaderParseOutcome::NeedMoreBytes {
                    current_bytes: bytes.len(),
                });
            }
            Err(ReadErr::Invalid(e)) => return Err(e),
        }
    }

    let header_bytes_consumed = cur.pos;
    let tensor_data_offset = align_up(header_bytes_consumed as u64, alignment);

    // Bilinmeyen dtype'lar için ofset farkından boyut tahmin edebilmek adına sırala.
    let mut order: Vec<usize> = (0..raw_tensors.len()).collect();
    order.sort_by_key(|&i| raw_tensors[i].relative_offset);
    let mut inferred_lens = vec![0u64; raw_tensors.len()];
    for pos in 0..order.len() {
        let idx = order[pos];
        let rt = &raw_tensors[idx];
        let len = if let Some(exact) = rt.known_byte_len {
            exact
        } else if pos + 1 < order.len() {
            raw_tensors[order[pos + 1]]
                .relative_offset
                .saturating_sub(rt.relative_offset)
        } else if let Some(total) = total_file_size_bytes {
            total
                .saturating_sub(tensor_data_offset)
                .saturating_sub(rt.relative_offset)
        } else {
            0
        };
        inferred_lens[idx] = len;
    }

    let mut tiers = GgufTierBytes::default();
    let mut quant_bytes: HashMap<String, u64> = HashMap::new();
    let mut has_moe_tensor = false;
    let mut tensors = Vec::with_capacity(raw_tensors.len());

    for (idx, rt) in raw_tensors.into_iter().enumerate() {
        let byte_len = inferred_lens[idx];
        let role = classify_tensor_role(&rt.name);
        match role {
            TensorRole::Embedding | TensorRole::LmHead => {
                tiers.embedding_and_lm_head_bytes =
                    tiers.embedding_and_lm_head_bytes.saturating_add(byte_len);
            }
            TensorRole::Attention { .. } => {
                tiers.attention_bytes = tiers.attention_bytes.saturating_add(byte_len);
            }
            TensorRole::Norm { .. }
            | TensorRole::MoeRouter { .. }
            | TensorRole::QuantMetadata { .. } => {
                tiers.norm_and_router_bytes = tiers.norm_and_router_bytes.saturating_add(byte_len);
            }
            TensorRole::MoeExpert { .. } => {
                has_moe_tensor = true;
                tiers.moe_expert_bytes = tiers.moe_expert_bytes.saturating_add(byte_len);
            }
            TensorRole::MlpDense { .. } => {
                tiers.dense_mlp_bytes = tiers.dense_mlp_bytes.saturating_add(byte_len);
            }
            TensorRole::Other | TensorRole::RawChunk => {
                tiers.other_bytes = tiers.other_bytes.saturating_add(byte_len);
            }
        }
        tiers.total_tensor_bytes = tiers.total_tensor_bytes.saturating_add(byte_len);

        let dtype_name = ggml_type_spec(rt.type_id)
            .map(|s| s.name.to_string())
            .unwrap_or_else(|| format!("DTYPE_{}", rt.type_id));
        *quant_bytes.entry(dtype_name.clone()).or_insert(0) += byte_len;

        tensors.push(RemoteTensorSlice {
            name: rt.name,
            dims: rt.dims,
            ggml_type_id: rt.type_id,
            dtype_name,
            relative_offset: rt.relative_offset,
            absolute_offset: tensor_data_offset.saturating_add(rt.relative_offset),
            byte_len,
            role,
        });
    }

    let dominant_quantization = quant_bytes
        .into_iter()
        .max_by_key(|(_, b)| *b)
        .map(|(name, _)| name)
        .unwrap_or_else(|| "UNKNOWN".to_string());

    let is_moe = expert_count.unwrap_or(0) > 1 || has_moe_tensor;
    let non_expert_bytes = tiers
        .total_tensor_bytes
        .saturating_sub(tiers.moe_expert_bytes);
    let active_bytes_per_token = if is_moe {
        let ratio = match (expert_used_count, expert_count) {
            (Some(used), Some(total)) if total > 0 => (used as f64 / total as f64).clamp(0.01, 1.0),
            _ => 0.125,
        };
        non_expert_bytes.saturating_add((tiers.moe_expert_bytes as f64 * ratio) as u64)
    } else {
        tiers.total_tensor_bytes
    };

    // KV-Cache tahmini (Q8_0 nicelemeli: ~1.0625 bayt/eleman, VeloceRS llamacpp varsayılanı).
    let kv_cache_per_1k_tokens_gib = estimate_kv_per_1k_gib(
        block_count,
        head_count,
        head_count_kv,
        embedding_length,
        key_length,
        value_length,
    );

    Ok(HeaderParseOutcome::Parsed(Box::new(GgufHeaderSummary {
        version,
        alignment,
        tensor_count,
        metadata_kv_count,
        header_bytes_consumed,
        tensor_data_offset,
        total_file_size_bytes,
        architecture: architecture.unwrap_or_else(|| "unknown".to_string()),
        model_name,
        context_length,
        block_count,
        embedding_length,
        head_count,
        head_count_kv,
        key_length,
        value_length,
        expert_count,
        expert_used_count,
        is_moe,
        supports_tool_calling,
        supports_vision,
        supports_audio,
        dominant_quantization,
        tiers,
        active_bytes_per_token,
        kv_cache_per_1k_tokens_gib,
        tensors,
    })))
}

fn estimate_kv_per_1k_gib(
    block_count: Option<u64>,
    head_count: Option<u64>,
    head_count_kv: Option<u64>,
    embedding_length: Option<u64>,
    key_length: Option<u64>,
    value_length: Option<u64>,
) -> f64 {
    let Some(layers) = block_count else {
        return 0.08;
    };
    let n_heads = head_count.unwrap_or(32).max(1);
    let n_kv = head_count_kv.unwrap_or(n_heads).max(1);
    let default_head_dim = embedding_length
        .map(|e| (e / n_heads).max(1))
        .unwrap_or(128);
    let k_dim = key_length.unwrap_or(default_head_dim);
    let v_dim = value_length.unwrap_or(k_dim);
    let elems_per_token = layers
        .saturating_mul(n_kv)
        .saturating_mul(k_dim.saturating_add(v_dim));
    // Q8_0: 34 bayt / 32 eleman = 1.0625 bayt/eleman
    let bytes_per_1k = (elems_per_token as f64) * 1024.0 * (34.0 / 32.0);
    (bytes_per_1k / BYTES_PER_GIB).max(0.01)
}

/// Ayrıştırılmış GGUF başlığını kullanıcının gerçek donanım profili ve NVMe disk kotası
/// ile karşılaştırıp VRAM/RAM/NVMe katman yerleşimi ve tahmini hız raporu üretir.
pub fn analyze_fit_for_hardware(
    summary: &GgufHeaderSummary,
    file_size_bytes: u64,
    profile: &HardwareProfile,
    nvme_quota_gb: u64,
    ctx_size: usize,
) -> DynamicModelAssessment {
    let mut notes = Vec::new();
    let mut missing_hardware_data = Vec::new();

    let disk_size_bytes = file_size_bytes.max(summary.tiers.total_tensor_bytes);
    let nvme_tier_disabled = nvme_quota_gb == 0;
    let nvme_quota_bytes = nvme_quota_gb.saturating_mul(BYTES_PER_GB_DECIMAL as u64);
    let fits_disk_quota = if nvme_tier_disabled {
        true
    } else {
        disk_size_bytes <= nvme_quota_bytes
    };

    let available_disk_bytes = profile.disk.available_space_bytes;
    let safe_available_disk = available_disk_bytes.map(|avail| (avail as f64 * 0.90) as u64);
    let fits_available_disk = match safe_available_disk {
        Some(safe) => disk_size_bytes <= safe,
        None => false,
    };
    if available_disk_bytes.is_none() {
        missing_hardware_data.push("disk_available_space".to_string());
        notes.push(
            "Hedef diskin kullanılabilir boş alanı ölçülemedi; indirme öncesi disk uygunluğu kesinleştirilemedi."
                .to_string(),
        );
    }
    let effective_nvme_budget = if nvme_tier_disabled {
        0
    } else {
        match safe_available_disk {
            Some(safe) => nvme_quota_bytes.min(safe),
            None => nvme_quota_bytes,
        }
    };

    let disk_speed_measured = profile.disk.sequential_read_mb_s > 0.0;
    let disk_tier = DiskTier::from_bandwidth_mb_s(profile.disk.sequential_read_mb_s);

    // Statik planlayıcıyla aynı tek-GPU seçim kuralını kullan; desteklenmeyen GPU'ları birleştirme.
    let gpu_sel = profile.select_usable_gpu();
    let total_vram = gpu_sel.total_vram_bytes;
    let effective_vram = if gpu_sel.eligible_gpu_count > 0 {
        match gpu_sel.free_vram_bytes {
            Some(free) => {
                if free == 0 {
                    notes.push(
                        "Seçilen GPU'da boş VRAM 0 bayt olarak ölçüldü (VRAM dolu); GPU katman yerleşimi devre dışı bırakıldı."
                            .to_string(),
                    );
                }
                free
            }
            None => {
                missing_hardware_data.push("gpu_free_vram".to_string());
                notes.push(
                    "GPU boş VRAM ölçümü eksik; güvenlik nedeniyle toplam VRAM yerine 0 bayt boş VRAM kabul edildi."
                        .to_string(),
                );
                0
            }
        }
    } else {
        if profile.gpu_fallback_reason.is_some() {
            missing_hardware_data.push("gpu_info".to_string());
            notes.push(
                "GPU bilgisi kullanılamadı; değerlendirme yalnızca CPU + RAM üzerinden yapıldı."
                    .to_string(),
            );
        }
        0
    };
    if gpu_sel.ignored_gpu_count > 0 {
        notes.push(format!(
            "{} desteklenmeyen GPU (CUDA sürücüsü veya VRAM eksik) bellek hesabından hariç tutuldu.",
            gpu_sel.ignored_gpu_count
        ));
    }
    if let Some(multi_note) = gpu_sel.multi_gpu_note {
        notes.push(multi_note);
    }

    let kv_cache_gib = summary.kv_cache_per_1k_tokens_gib * (ctx_size as f64 / 1024.0);
    let kv_cache_bytes = (kv_cache_gib * BYTES_PER_GIB) as u64;

    // 6 GiB ve altı GPU'larda CUDA runtime + compute buffer için en az 1.2 GiB güvenli pay bırak.
    let vram_overhead_bytes = if effective_vram == 0 {
        0
    } else if total_vram <= (6.5 * BYTES_PER_GIB) as u64 {
        (1.2 * BYTES_PER_GIB) as u64
    } else {
        (1.5 * BYTES_PER_GIB) as u64
    };
    let usable_vram = effective_vram.saturating_sub(vram_overhead_bytes);

    // Sistem RAM hesabında `total_bytes` yerine mevcut `available_bytes` ve açık güvenlik payı kullan.
    let ram_unmeasured = profile.memory.total_bytes == 0
        || (profile.memory.available_bytes == 0 && profile.memory.used_bytes == 0);
    let usable_ram = if ram_unmeasured {
        missing_hardware_data.push("system_ram".to_string());
        notes.push("Sistem kullanılabilir RAM miktarı ölçülemedi.".to_string());
        0
    } else {
        let avail_ram = profile.memory.available_bytes;
        let ram_safety_margin =
            ((avail_ram as f64 * 0.20) as u64).max((2.0 * BYTES_PER_GIB) as u64);
        avail_ram.saturating_sub(ram_safety_margin)
    };

    let total_layers = summary.block_count.unwrap_or(32).max(1) as u32;

    // Öncelik 1: Embedding/LM Head + Norm/Router + KV-Cache VRAM'de yer alır (sığıyorsa).
    let mut vram_left = usable_vram;
    let mut vram_used = 0u64;
    let mut ram_left = usable_ram;
    let mut ram_used = 0u64;
    let mut nvme_used = 0u64;

    let mut place = |bytes: u64, allow_vram: bool| -> (u64, u64) {
        let mut rem = bytes;
        let mut placed_vram = 0u64;
        let mut placed_nvme = 0u64;
        if allow_vram && vram_left > 0 {
            let take = rem.min(vram_left);
            vram_left -= take;
            vram_used += take;
            placed_vram = take;
            rem -= take;
        }
        if rem > 0 && ram_left > 0 {
            let take = rem.min(ram_left);
            ram_left -= take;
            ram_used += take;
            rem -= take;
        }
        if rem > 0 {
            nvme_used += rem;
            placed_nvme = rem;
        }
        (placed_vram, placed_nvme)
    };

    let (_, kv_nvme) = place(kv_cache_bytes, true);
    let (_, norm_nvme) = place(summary.tiers.norm_and_router_bytes, true);
    let (_, emb_nvme) = place(summary.tiers.embedding_and_lm_head_bytes, true);
    let core_spilled_to_nvme = kv_nvme.saturating_add(norm_nvme).saturating_add(emb_nvme);

    // Attention katmanlarını VRAM'e yerleştir, taşanlar RAM/NVMe'ye gider.
    let (attn_in_vram, _) = place(summary.tiers.attention_bytes, true);

    // MoE uzmanlarını düşük VRAM'de doğrudan CPU/RAM havuzuna yönlendir (llama.cpp -ot kuralı).
    let low_vram = total_vram > 0 && total_vram <= (6.5 * BYTES_PER_GIB) as u64;
    let moe_cpu_offload =
        summary.is_moe && (low_vram || summary.tiers.total_tensor_bytes > usable_vram);
    place(summary.tiers.dense_mlp_bytes, !summary.is_moe || !low_vram);
    place(summary.tiers.moe_expert_bytes, !moe_cpu_offload);
    place(summary.tiers.other_bytes, !moe_cpu_offload);

    let full_vram = nvme_used == 0 && ram_used == 0 && usable_vram > 0;
    let recommended_gpu_layers = if usable_vram == 0 {
        0
    } else if full_vram {
        total_layers
    } else if summary.tiers.attention_bytes > 0 {
        let ratio = (attn_in_vram as f64 / summary.tiers.attention_bytes as f64).clamp(0.0, 1.0);
        (ratio * total_layers as f64).floor() as u32
    } else {
        (total_layers / 4).max(1)
    };

    // Aktif bayt başına token üretim hızı tahmini (bellek bant genişliği sınırı).
    let active_bytes = summary.active_bytes_per_token.max(1) as f64;
    let total_weight = summary.tiers.total_tensor_bytes.max(1) as f64;
    let vram_frac = (vram_used as f64 / total_weight).clamp(0.0, 1.0);
    let ram_frac = (ram_used as f64 / total_weight).clamp(0.0, 1.0);
    let nvme_frac = (nvme_used as f64 / total_weight).clamp(0.0, 1.0);

    let vram_bw_gb_s = if total_vram <= (6.5 * BYTES_PER_GIB) as u64 {
        160.0
    } else {
        380.0
    };
    let ram_bw_gb_s = if profile.cpu.has_avx512f {
        42.0
    } else if profile.cpu.has_avx2 {
        30.0
    } else {
        18.0
    };
    let nvme_bw_gb_s = if disk_speed_measured {
        (profile.disk.sequential_read_mb_s / 1000.0).max(0.2)
    } else {
        0.5
    };

    // Efektif okuma süresi = katman oranlarına göre ağırlıklı bellek erişim süresi.
    let time_per_token_sec = (active_bytes * vram_frac / (vram_bw_gb_s * 1e9))
        + (active_bytes * ram_frac / (ram_bw_gb_s * 1e9))
        + (active_bytes * nvme_frac / (nvme_bw_gb_s * 1e9));
    // Çekirdek/overhead çarpanı (gerçekçi laptop tahmini).
    let estimated_decode_tps = if time_per_token_sec > 0.0 {
        ((1.0 / time_per_token_sec) * 0.65).clamp(0.1, 250.0)
    } else {
        0.0
    };

    if moe_cpu_offload {
        notes.push(
            "MoE uzmanları düşük VRAM nedeniyle CPU/RAM havuzuna yönlendirilecek (`-ot \"\\.ffn_.*_exps\\.=CPU\"`)."
                .to_string(),
        );
    }
    if nvme_tier_disabled {
        if nvme_used > 0 {
            notes.push(format!(
                "NVMe çalışma-seti katmanı devre dışı (--nvme-gb 0), ancak model kullanılabilir VRAM+RAM sınırını {:.2} GiB aşıyor; bu model NVMe bütçesi olmadan yüklenemez.",
                nvme_used as f64 / BYTES_PER_GIB
            ));
        } else {
            notes.push(
                "NVMe çalışma-seti katmanı devre dışı (--nvme-gb 0); model fiziksel VRAM+RAM sınırına sığıyor."
                    .to_string(),
            );
        }
    } else if nvme_used > 0 {
        notes.push(format!(
            "{:.2} GiB ağırlık kullanılabilir RAM+VRAM sınırını aştığı için NVMe mmap çalışma setinden akacak.",
            nvme_used as f64 / BYTES_PER_GIB
        ));
        if !disk_speed_measured {
            missing_hardware_data.push("disk_bandwidth".to_string());
            notes.push(
                "NVMe akışı gerekiyor ancak disk okuma hızı ölçülmedi (`velocers scan` çalıştırın)."
                    .to_string(),
            );
        }
    }
    if core_spilled_to_nvme > 0 {
        notes.push(format!(
            "Kritik çekirdek katmanlar (KV-Cache/norm/embedding) {:.2} GiB oranında RAM+VRAM dışına taşıyor.",
            core_spilled_to_nvme as f64 / BYTES_PER_GIB
        ));
    }
    if !nvme_tier_disabled && !fits_disk_quota {
        notes.push(format!(
            "Dosya boyutu ({:.2} GiB) ayrılan {} GB disk kotasını aşıyor.",
            disk_size_bytes as f64 / BYTES_PER_GIB,
            nvme_quota_gb
        ));
    }
    if let Some(avail) = available_disk_bytes
        && !fits_available_disk
    {
        notes.push(format!(
            "Dosya boyutu ({:.2} GiB) hedef diskin güvenli boş alanını ({:.2} GiB; toplam boş {:.2} GiB) aşıyor.",
            disk_size_bytes as f64 / BYTES_PER_GIB,
            safe_available_disk.unwrap_or(0) as f64 / BYTES_PER_GIB,
            avail as f64 / BYTES_PER_GIB
        ));
    }
    if !summary.supports_tool_calling {
        notes.push(
            "Uyarı: `tokenizer.chat_template` içinde tool-calling işareti tespit edilemedi."
                .to_string(),
        );
    }
    if summary.supports_vision || summary.supports_audio {
        notes.push(
            "Not: Model çok modlu ipuçları taşıyor; mevcut VeloceRS köprüsü yalnızca metin ve araç çağrılarını destekler."
                .to_string(),
        );
    }

    let core_resident_bytes = kv_cache_bytes
        .saturating_add(summary.tiers.norm_and_router_bytes)
        .saturating_add(summary.tiers.embedding_and_lm_head_bytes);
    let active_working_set = core_resident_bytes
        .saturating_add(summary.active_bytes_per_token)
        .min(kv_cache_bytes.saturating_add(summary.tiers.total_tensor_bytes));
    let total_mem_budget = usable_vram.saturating_add(usable_ram);

    let slow_disk_spillover =
        nvme_used > 0 && disk_speed_measured && matches!(disk_tier, DiskTier::SataOrHdd);
    let fits_memory = !ram_unmeasured
        && total_mem_budget > 0
        && core_spilled_to_nvme == 0
        && !slow_disk_spillover
        && (nvme_used == 0 || total_mem_budget >= active_working_set)
        && nvme_used <= effective_nvme_budget;

    let verdict = if !fits_disk_quota || (available_disk_bytes.is_some() && !fits_available_disk) {
        FitVerdict::DoesNotFitDisk
    } else if !ram_unmeasured && !fits_memory {
        FitVerdict::InsufficientMemory
    } else if nvme_used > 0 && disk_speed_measured && matches!(disk_tier, DiskTier::SataOrHdd) {
        FitVerdict::NeedsFasterDisk
    } else if !missing_hardware_data.is_empty() {
        FitVerdict::UncertainHardware
    } else if full_vram || (nvme_used == 0 && !summary.is_moe && ram_used < usable_ram / 2) {
        FitVerdict::Ideal
    } else if nvme_used == 0 {
        FitVerdict::RunsWithOffload
    } else {
        FitVerdict::TightRamOrNvme
    };

    DynamicModelAssessment {
        verdict,
        fits_disk_quota,
        fits_available_disk,
        available_disk_bytes,
        fits_memory,
        disk_size_bytes,
        nvme_quota_bytes,
        ctx_size,
        kv_cache_bytes,
        vram_allocated_bytes: vram_used,
        ram_allocated_bytes: ram_used,
        nvme_spillover_bytes: nvme_used,
        recommended_backend: PreferredBackend::Llamacpp,
        recommended_gpu_layers,
        moe_cpu_offload,
        estimated_decode_tps,
        notes,
        missing_hardware_data,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profiler::{CpuInfo, DiskBenchmark, GpuInfo, MemoryInfo};
    use std::path::PathBuf;

    fn push_u32(buf: &mut Vec<u8>, v: u32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn push_u64(buf: &mut Vec<u8>, v: u64) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn push_str(buf: &mut Vec<u8>, s: &str) {
        push_u64(buf, s.len() as u64);
        buf.extend_from_slice(s.as_bytes());
    }
    fn push_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
        push_str(buf, k);
        push_u32(buf, 8);
        push_str(buf, v);
    }
    fn push_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
        push_str(buf, k);
        push_u32(buf, 4);
        push_u32(buf, v);
    }
    fn push_kv_str_array(buf: &mut Vec<u8>, k: &str, items: &[&str]) {
        push_str(buf, k);
        push_u32(buf, 9);
        push_u32(buf, 8);
        push_u64(buf, items.len() as u64);
        for item in items {
            push_str(buf, item);
        }
    }
    fn push_tensor(buf: &mut Vec<u8>, name: &str, dims: &[u64], type_id: u32, rel_off: u64) {
        push_str(buf, name);
        push_u32(buf, dims.len() as u32);
        for &d in dims {
            push_u64(buf, d);
        }
        push_u32(buf, type_id);
        push_u64(buf, rel_off);
    }

    fn build_synthetic_moe_mxfp4_gguf_header() -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        push_u32(&mut buf, 3); // v3
        push_u64(&mut buf, 4); // 4 tensors
        push_u64(&mut buf, 10); // 10 kv

        push_kv_str(&mut buf, "general.architecture", "gptoss");
        push_kv_str(&mut buf, "general.name", "gpt-oss-20b");
        push_kv_u32(&mut buf, "gptoss.context_length", 131_072);
        push_kv_u32(&mut buf, "gptoss.block_count", 24);
        push_kv_u32(&mut buf, "gptoss.embedding_length", 2880);
        push_kv_u32(&mut buf, "gptoss.attention.head_count", 64);
        push_kv_u32(&mut buf, "gptoss.attention.head_count_kv", 8);
        push_kv_u32(&mut buf, "gptoss.expert_count", 32);
        push_kv_u32(&mut buf, "gptoss.expert_used_count", 4);
        push_kv_str(
            &mut buf,
            "tokenizer.chat_template",
            "{% if tools %}<tool_call>{{ tools }}</tool_call>{% endif %}",
        );

        let mut offset = 0u64;
        // token_embd.weight Q8_0: [256, 256] -> 65536 elems -> 2048*34 = 69632
        push_tensor(&mut buf, "token_embd.weight", &[256, 256], 8, offset);
        offset += 69_632;
        // blk.0.attn_q.weight Q4_K: [256, 256] -> 256*144 = 36864
        push_tensor(&mut buf, "blk.0.attn_q.weight", &[256, 256], 12, offset);
        offset += 36_864;
        // blk.0.ffn_gate_inp.weight F32: [32, 32] -> 1024*4 = 4096
        push_tensor(&mut buf, "blk.0.ffn_gate_inp.weight", &[32, 32], 0, offset);
        offset += 4_096;
        // blk.0.ffn_gate_exps.weight MXFP4 (dtype 39): [1024, 1024] -> 1048576 elems / 32 * 17 = 557056
        push_tensor(
            &mut buf,
            "blk.0.ffn_gate_exps.weight",
            &[1024, 1024],
            39,
            offset,
        );
        buf
    }

    fn laptop_profile() -> HardwareProfile {
        HardwareProfile {
            timestamp_unix_secs: 1_700_000_000,
            cpu: CpuInfo {
                brand: "Intel Core i7".into(),
                arch: "x86_64".into(),
                physical_cores: 8,
                logical_cores: 16,
                base_frequency_mhz: 2600,
                has_avx2: true,
                has_avx512f: false,
                has_neon: false,
            },
            memory: MemoryInfo {
                total_bytes: 32 * 1024 * 1024 * 1024,
                available_bytes: 24 * 1024 * 1024 * 1024,
                used_bytes: 8 * 1024 * 1024 * 1024,
                total_swap_bytes: 0,
                free_swap_bytes: 0,
            },
            gpus: vec![GpuInfo {
                index: 0,
                name: "RTX 3050 Laptop GPU".into(),
                total_vram_bytes: 4 * 1024 * 1024 * 1024,
                free_vram_bytes: 3800 * 1024 * 1024,
                used_vram_bytes: 296 * 1024 * 1024,
                cuda_driver_version: Some("12.4".into()),
                free_vram_measured: Some(true),
            }],
            gpu_fallback_reason: None,
            disk: DiskBenchmark {
                target_path: PathBuf::from("/media/ugur/D"),
                mount_point: Some(PathBuf::from("/media/ugur/D")),
                file_system: Some("fuseblk".into()),
                disk_kind: Some("SSD".into()),
                total_space_bytes: Some(256 * 1024 * 1024 * 1024),
                available_space_bytes: Some(64 * 1024 * 1024 * 1024),
                test_file_size_bytes: 512 * 1024 * 1024,
                sequential_block_size_bytes: 256 * 1024,
                random_block_size_bytes: 4096,
                direct_io_used: true,
                fallback_note: None,
                sequential_write_mb_s: None,
                sequential_read_mb_s: 5500.0,
                random_read_mb_s: 350.0,
                tier: DiskTier::Gen4PlusNvme,
            },
        }
    }

    #[test]
    fn parses_moe_mxfp4_gguf_header_and_detects_tools_and_slices() {
        let header = build_synthetic_moe_mxfp4_gguf_header();
        let outcome = parse_gguf_header_prefix(&header, None).expect("header must parse");
        let HeaderParseOutcome::Parsed(summary) = outcome else {
            panic!("expected Parsed outcome");
        };

        assert_eq!(summary.version, 3);
        assert_eq!(summary.architecture, "gptoss");
        assert_eq!(summary.model_name.as_deref(), Some("gpt-oss-20b"));
        assert!(summary.is_moe);
        assert_eq!(summary.expert_count, Some(32));
        assert_eq!(summary.expert_used_count, Some(4));
        assert!(summary.supports_tool_calling);
        assert!(!summary.supports_vision);
        assert_eq!(summary.dominant_quantization, "MXFP4");
        assert_eq!(summary.tiers.moe_expert_bytes, 557_056);
        assert_eq!(summary.tiers.embedding_and_lm_head_bytes, 69_632);
        assert_eq!(summary.tiers.attention_bytes, 36_864);
        assert_eq!(summary.tiers.norm_and_router_bytes, 4_096);
        assert_eq!(summary.tensors.len(), 4);
        assert_eq!(summary.tensors[3].dtype_name, "MXFP4");
        assert_eq!(
            summary.tensors[3].absolute_offset,
            summary.tensor_data_offset + 69_632 + 36_864 + 4_096
        );
        // Active bytes = non-expert + 4/32 * expert
        assert_eq!(
            summary.active_bytes_per_token,
            69_632 + 36_864 + 4_096 + (557_056 / 8)
        );
    }

    #[test]
    fn truncated_header_and_skipped_arrays_work_safely() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        push_u32(&mut buf, 2);
        push_u64(&mut buf, 0);
        push_u64(&mut buf, 2);
        push_kv_str(&mut buf, "general.architecture", "llama");
        push_kv_str_array(&mut buf, "tokenizer.ggml.tokens", &["a", "bb", "ccc"]);

        // Kesilmiş ön-ek NeedMoreBytes döndürmeli.
        let half = &buf[..buf.len() / 2];
        assert!(matches!(
            parse_gguf_header_prefix(half, None).unwrap(),
            HeaderParseOutcome::NeedMoreBytes { .. }
        ));

        let HeaderParseOutcome::Parsed(summary) = parse_gguf_header_prefix(&buf, None).unwrap()
        else {
            panic!("expected Parsed");
        };
        assert_eq!(summary.architecture, "llama");
        assert!(!summary.is_moe);
    }

    #[test]
    fn analyze_fit_handles_moe_offload_and_disk_quota_rejection() {
        let header = build_synthetic_moe_mxfp4_gguf_header();
        let HeaderParseOutcome::Parsed(mut summary) =
            parse_gguf_header_prefix(&header, None).unwrap()
        else {
            panic!("expected Parsed");
        };
        // Gerçekçi 12 GiB gpt-oss-20b ölçeğini simüle et.
        summary.tiers.embedding_and_lm_head_bytes = 500 * 1024 * 1024;
        summary.tiers.attention_bytes = 1200 * 1024 * 1024;
        summary.tiers.norm_and_router_bytes = 100 * 1024 * 1024;
        summary.tiers.moe_expert_bytes = 10 * 1024 * 1024 * 1024;
        summary.tiers.total_tensor_bytes = 11_800 * 1024 * 1024;
        summary.active_bytes_per_token = 3 * 1024 * 1024 * 1024;

        let profile = laptop_profile();
        let fit = analyze_fit_for_hardware(&summary, 12 * 1024 * 1024 * 1024, &profile, 30, 16_384);
        assert!(fit.fits_disk_quota);
        assert!(fit.moe_cpu_offload);
        assert_eq!(fit.verdict, FitVerdict::RunsWithOffload);
        assert!(fit.vram_allocated_bytes > 0);
        assert!(fit.ram_allocated_bytes > 0);
        assert_eq!(fit.nvme_spillover_bytes, 0);
        assert!(fit.estimated_decode_tps > 1.0);

        let too_big =
            analyze_fit_for_hardware(&summary, 35 * 1024 * 1024 * 1024, &profile, 30, 16_384);
        assert!(!too_big.fits_disk_quota);
        assert_eq!(too_big.verdict, FitVerdict::DoesNotFitDisk);
    }

    fn synthetic_12g_moe_summary() -> GgufHeaderSummary {
        let header = build_synthetic_moe_mxfp4_gguf_header();
        let HeaderParseOutcome::Parsed(mut summary) =
            parse_gguf_header_prefix(&header, None).unwrap()
        else {
            panic!("expected Parsed");
        };
        summary.tiers.embedding_and_lm_head_bytes = 500 * 1024 * 1024;
        summary.tiers.attention_bytes = 1200 * 1024 * 1024;
        summary.tiers.norm_and_router_bytes = 100 * 1024 * 1024;
        summary.tiers.moe_expert_bytes = 10 * 1024 * 1024 * 1024;
        summary.tiers.total_tensor_bytes = 11_800 * 1024 * 1024;
        summary.active_bytes_per_token = 3 * 1024 * 1024 * 1024;
        *summary
    }

    #[test]
    fn analyze_fit_distinguishes_zero_measured_vram_from_unmeasured_vram() {
        let summary = synthetic_12g_moe_summary();

        // 1. Ölçülmüş 0 boş VRAM: toplam VRAM'e geri düşmemeli.
        let mut full_vram_profile = laptop_profile();
        full_vram_profile.gpus[0].free_vram_bytes = 0;
        full_vram_profile.gpus[0].used_vram_bytes = full_vram_profile.gpus[0].total_vram_bytes;
        full_vram_profile.gpus[0].free_vram_measured = Some(true);
        let fit_zero = analyze_fit_for_hardware(
            &summary,
            12 * 1024 * 1024 * 1024,
            &full_vram_profile,
            30,
            8_192,
        );
        assert_eq!(fit_zero.vram_allocated_bytes, 0);
        assert_eq!(fit_zero.recommended_gpu_layers, 0);
        assert!(
            !fit_zero
                .missing_hardware_data
                .iter()
                .any(|s| s == "gpu_free_vram")
        );

        // 2. Ölçülmemiş boş VRAM: belirsiz/eksik ölçüm olarak raporlanmalı.
        let mut unmeasured_profile = laptop_profile();
        unmeasured_profile.gpus[0].free_vram_bytes = 0;
        unmeasured_profile.gpus[0].used_vram_bytes = 0;
        unmeasured_profile.gpus[0].free_vram_measured = Some(false);
        let fit_unmeasured = analyze_fit_for_hardware(
            &summary,
            12 * 1024 * 1024 * 1024,
            &unmeasured_profile,
            30,
            8_192,
        );
        assert_eq!(fit_unmeasured.vram_allocated_bytes, 0);
        assert_eq!(fit_unmeasured.recommended_gpu_layers, 0);
        assert!(
            fit_unmeasured
                .missing_hardware_data
                .iter()
                .any(|s| s == "gpu_free_vram")
        );
        assert_eq!(fit_unmeasured.verdict, FitVerdict::UncertainHardware);
    }

    #[test]
    fn analyze_fit_uses_available_ram_and_flags_insufficient_memory_despite_high_quota() {
        let summary = synthetic_12g_moe_summary();
        let mut profile = laptop_profile();
        // Toplam RAM 32 GiB ama yalnızca 3 GiB boş; kullanıcı 200 GB NVMe kotası vermiş.
        profile.memory.total_bytes = 32 * 1024 * 1024 * 1024;
        profile.memory.available_bytes = 3 * 1024 * 1024 * 1024;
        profile.memory.used_bytes = 29 * 1024 * 1024 * 1024;
        profile.gpus[0].free_vram_bytes = 0;
        profile.gpus[0].used_vram_bytes = profile.gpus[0].total_vram_bytes;
        profile.gpus[0].free_vram_measured = Some(true);

        let fit =
            analyze_fit_for_hardware(&summary, 12 * 1024 * 1024 * 1024, &profile, 200, 16_384);
        assert!(fit.fits_disk_quota);
        assert!(!fit.fits_memory);
        assert_eq!(fit.verdict, FitVerdict::InsufficientMemory);
    }

    #[test]
    fn analyze_fit_rejects_full_disk_even_when_user_quota_is_large() {
        let summary = synthetic_12g_moe_summary();
        let mut profile = laptop_profile();
        profile.disk.available_space_bytes = Some(4 * 1024 * 1024 * 1024);

        let fit = analyze_fit_for_hardware(&summary, 12 * 1024 * 1024 * 1024, &profile, 100, 8_192);
        assert!(fit.fits_disk_quota);
        assert!(!fit.fits_available_disk);
        assert_eq!(fit.verdict, FitVerdict::DoesNotFitDisk);
    }

    #[test]
    fn analyze_fit_reports_uncertain_when_gpu_or_disk_space_missing() {
        let summary = synthetic_12g_moe_summary();
        let mut profile = laptop_profile();
        profile.gpus.clear();
        profile.gpu_fallback_reason = Some("NVML unavailable".into());
        profile.disk.available_space_bytes = None;

        let fit = analyze_fit_for_hardware(&summary, 12 * 1024 * 1024 * 1024, &profile, 30, 8_192);
        assert_eq!(fit.verdict, FitVerdict::UncertainHardware);
        assert!(fit.missing_hardware_data.iter().any(|s| s == "gpu_info"));
        assert!(
            fit.missing_hardware_data
                .iter()
                .any(|s| s == "disk_available_space")
        );
    }

    #[test]
    fn multi_gpu_and_unsupported_gpu_never_merge_vram() {
        let summary = synthetic_12g_moe_summary();
        let mut profile = laptop_profile();
        profile.gpus = vec![
            GpuInfo {
                index: 0,
                name: "CUDA GPU 0".into(),
                total_vram_bytes: 4 * 1024 * 1024 * 1024,
                free_vram_bytes: 4 * 1024 * 1024 * 1024,
                used_vram_bytes: 0,
                cuda_driver_version: Some("12.4".into()),
                free_vram_measured: Some(true),
            },
            GpuInfo {
                index: 1,
                name: "CUDA GPU 1".into(),
                total_vram_bytes: 8 * 1024 * 1024 * 1024,
                free_vram_bytes: 8 * 1024 * 1024 * 1024,
                used_vram_bytes: 0,
                cuda_driver_version: Some("12.4".into()),
                free_vram_measured: Some(true),
            },
            GpuInfo {
                index: 2,
                name: "Unsupported iGPU".into(),
                total_vram_bytes: 24 * 1024 * 1024 * 1024,
                free_vram_bytes: 24 * 1024 * 1024 * 1024,
                used_vram_bytes: 0,
                cuda_driver_version: None,
                free_vram_measured: Some(true),
            },
        ];

        let sel = profile.select_usable_gpu();
        assert_eq!(sel.eligible_gpu_count, 2);
        assert_eq!(sel.ignored_gpu_count, 1);
        assert_eq!(sel.selected_gpu_index, Some(1));
        assert_eq!(sel.free_vram_bytes, Some(8 * 1024 * 1024 * 1024));
        assert!(sel.multi_gpu_note.is_some());

        let fit = analyze_fit_for_hardware(&summary, 12 * 1024 * 1024 * 1024, &profile, 30, 8_192);
        // Sadece GPU #1 (8 GiB - 1.5 GiB overhead = 6.5 GiB) kullanılabilmeli;
        // 4+8+24 = 36 GiB olarak birleştirilmemeli.
        let max_single_gpu_usable = (6.5 * BYTES_PER_GIB) as u64;
        assert!(fit.vram_allocated_bytes <= max_single_gpu_usable);
        assert!(fit.notes.iter().any(|n| n.contains("desteklenmeyen GPU")));
        assert!(fit.notes.iter().any(|n| n.contains("VRAM birleştirilmedi")));
    }

    #[test]
    fn analyze_fit_zero_nvme_quota_fits_small_model_and_rejects_oversized_as_memory() {
        let header = build_synthetic_moe_mxfp4_gguf_header();
        let HeaderParseOutcome::Parsed(mut small) =
            parse_gguf_header_prefix(&header, None).unwrap()
        else {
            panic!("expected Parsed");
        };
        small.tiers.embedding_and_lm_head_bytes = 500 * 1024 * 1024;
        small.tiers.attention_bytes = 1200 * 1024 * 1024;
        small.tiers.norm_and_router_bytes = 100 * 1024 * 1024;
        small.tiers.moe_expert_bytes = 10 * 1024 * 1024 * 1024;
        small.tiers.total_tensor_bytes = 11_800 * 1024 * 1024;
        small.active_bytes_per_token = 3 * 1024 * 1024 * 1024;

        let profile = laptop_profile();
        let fit_small =
            analyze_fit_for_hardware(&small, 12 * 1024 * 1024 * 1024, &profile, 0, 16_384);
        assert_eq!(fit_small.nvme_quota_bytes, 0);
        assert!(fit_small.fits_disk_quota);
        assert!(fit_small.fits_memory);
        assert_eq!(fit_small.nvme_spillover_bytes, 0);
        assert!(matches!(
            fit_small.verdict,
            FitVerdict::Ideal | FitVerdict::RunsWithOffload
        ));
        assert!(fit_small.notes.iter().any(|n| n.contains("--nvme-gb 0")));

        // RAM+VRAM sınırını aşan model --nvme-gb 0 ile disk kotası hatası değil bellek yetersizliği vermeli.
        let mut oversized = small.clone();
        oversized.tiers.moe_expert_bytes = 40 * 1024 * 1024 * 1024;
        oversized.tiers.total_tensor_bytes = 42 * 1024 * 1024 * 1024;
        let fit_big =
            analyze_fit_for_hardware(&oversized, 42 * 1024 * 1024 * 1024, &profile, 0, 16_384);
        assert_eq!(fit_big.nvme_quota_bytes, 0);
        assert!(fit_big.fits_disk_quota);
        assert!(!fit_big.fits_memory);
        assert!(fit_big.nvme_spillover_bytes > 0);
        assert_eq!(fit_big.verdict, FitVerdict::InsufficientMemory);
        assert!(
            fit_big
                .notes
                .iter()
                .any(|n| n.contains("NVMe bütçesi olmadan yüklenemez"))
        );
    }
}
