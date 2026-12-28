pub mod backend;
pub mod bench;
pub mod candle_engine;
pub mod nvme_pool;

pub use backend::{EngineConfig, VeloceEngineBackend};
pub use candle_engine::{CandleEmbeddedBackend, CandleEmbeddedConfig, is_candle_model_path};
