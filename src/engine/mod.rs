pub mod backend;
pub mod bench;
pub mod candle_engine;
pub mod llamacpp;
pub mod nvme_pool;

pub use backend::{EngineConfig, VeloceEngineBackend};
pub use candle_engine::{
    CandleEmbeddedBackend, CandleEmbeddedConfig, CandleQueueSnapshot,
    DEFAULT_CANDLE_MAX_CONCURRENT, DEFAULT_CANDLE_MAX_QUEUED, is_candle_model_path,
};
pub use llamacpp::{LlamaCppConfig, LlamaCppManagedBackend};
