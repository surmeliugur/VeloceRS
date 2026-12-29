export interface TelemetryPoint {
  time_label: string;
  gpu_pct: number;
  ram_pct: number;
  nvme_pct: number;
  tokens_per_sec: number;
}

export interface CachedMountProfile {
  mount_point: string;
  file_system?: string | null;
  optimal_mmap_chunk_bytes?: number | null;
  optimal_mmap_mb_s?: number | null;
  optimal_direct_chunk_bytes?: number | null;
  optimal_direct_mb_s?: number | null;
  updated_unix_secs: number;
}

export interface PoolTelemetrySemantics {
  budget_enforcement: string;
  madvise_behavior: string;
  physical_io_scope: string;
  logical_bytes_scope: string;
}

export interface PoolTelemetry {
  cache_hits: number;
  cache_misses: number;
  evictions: number;
  logical_bytes_accessed: number;
  physical_nvme_read_bytes: number;
  process_physical_read_bytes?: number;
  proc_io_verified: boolean;
  page_cache_hit_ratio: number | null;
  active_resident_bytes: number;
  tracked_working_set_bytes?: number;
  quota_bytes: number;
  working_set_budget_bytes?: number;
  last_logical_mb_s: number;
  last_physical_mb_s: number | null;
  total_layers: number;
  resident_layers: number;
  slab_bytes: number;
  semantics?: PoolTelemetrySemantics;
}

export interface SpilloverSummary {
  total_model_bytes: number;
  physical_vram_plus_ram_bytes: number;
  nvme_spillover_bytes: number;
  spillover_layer_count: number;
  total_layer_count: number;
  slab_bytes: number;
}

export interface BridgeCapabilities {
  text: boolean;
  tool_calling: boolean;
  image_input: boolean;
  audio_input: boolean;
  video_input: boolean;
}

export interface TelemetryResponse {
  service: string;
  version: string;
  backend: string;
  active_model: string;
  active_served_model?: string;
  preview_model?: string;
  selected_model: string;
  /** Backwards-compatible alias for `preview_nvme_quota_gb` (plan preview only; NOT the active pool budget). */
  nvme_quota_gb: number;
  /** Plan preview NVMe budget in GB (does not modify the running backend's `working_set_budget_bytes`). */
  preview_nvme_quota_gb?: number;
  /** Plan preview NVMe budget converted to bytes (`preview_nvme_quota_gb * 1_000_000_000`). */
  preview_nvme_budget_bytes?: number;
  /** Running backend pool's actual `working_set_budget_bytes`, or `null` when no pool telemetry is active. */
  active_pool_working_set_budget_bytes?: number | null;
  preview_model_differs_from_active?: boolean;
  preview_budget_differs_from_active?: boolean;
  /** True when either the preview model OR the preview budget differs from the running backend. */
  preview_differs_from_active?: boolean;
  cpu: {
    brand: string;
    arch: string;
    physical_cores: number;
    logical_cores: number;
    simd: string;
  };
  gpu: {
    available: boolean;
    name: string;
    used_gib: number;
    total_gib: number;
    free_gib: number;
    usage_pct: number;
    cuda_driver: string | null;
    fallback_reason: string | null;
  };
  ram: {
    used_gib: number;
    available_gib: number;
    total_gib: number;
    usage_pct: number;
  };
  nvme: {
    mount_point: string | null;
    file_system: string | null;
    disk_kind: string | null;
    used_gib: number;
    available_gib: number;
    total_gib: number;
    usage_pct: number;
    seq_read_mb_s: number | null;
    rand_read_mb_s: number | null;
    seq_measured: boolean;
    rand_measured: boolean;
    direct_io: boolean;
    tier: string;
    recommendation: string;
    cached_profile: CachedMountProfile | null;
  };
  inference: {
    tokens_per_sec: number;
    last_latency_ms: number;
    total_tokens: number;
    total_requests: number;
  };
  pool_telemetry: PoolTelemetry | null;
  spillover: SpilloverSummary | null;
  bridge_capabilities?: BridgeCapabilities;
  history: TelemetryPoint[];
}

export type MemoryTier = "Vram" | "Ram" | "Nvme" | "Cloud";
export type FitStatus = "Optimal" | "Tight" | "CpuOnlyFallback";

export interface LayerAssignment {
  layer_name: string;
  tier: MemoryTier;
  size_gib: number;
  notes: string;
}

export interface TierSummary {
  vram_used_gib: number;
  vram_budget_gib: number;
  ram_used_gib: number;
  ram_budget_gib: number;
  nvme_used_gib: number;
  nvme_budget_gib: number;
  cloud_on_demand_gib: number;
}

export interface RuntimeMemoryModel {
  engine_runtime_overhead_gib: number;
  activations_and_scratch_gib: number;
  kv_cache_base_gib: number;
  kv_cache_fragmentation_gib: number;
  concurrent_seqs: number;
}

export interface ModelSpec {
  id: string;
  name: string;
  repo_id: string;
  uqff_file: string | null;
  modality: string;
  native_modality?: string;
  native_multimodal?: boolean;
  bridge_supported_modalities?: string[];
  bridge_multimodal_supported?: boolean;
  effective_modality?: string;
  multimodal_gap_note?: string | null;
  architecture: string;
  total_params_b: number;
  active_params_b: number;
  quantization: string;
  description: string;
  supports_tool_calling: boolean;
}

export interface AllocationPlan {
  model: ModelSpec;
  context_tokens: number;
  runtime_overhead: RuntimeMemoryModel;
  summary: TierSummary;
  layers: LayerAssignment[];
  warnings: string[];
  fit_status: FitStatus;
  score: number;
}

export interface LayerStripCell {
  index: number;
  label: string;
  tier: "vram" | "ram" | "nvme";
  role: string;
}

export interface MemoryArchitectureResponse {
  preview_model?: string;
  selected_model: string;
  active_served_model?: string;
  /** Backwards-compatible alias for `preview_nvme_quota_gb` (plan preview only; NOT the active pool budget). */
  nvme_quota_gb?: number;
  /** Plan preview NVMe budget in GB (does not modify the running backend's `working_set_budget_bytes`). */
  preview_nvme_quota_gb?: number;
  /** Plan preview NVMe budget converted to bytes (`preview_nvme_quota_gb * 1_000_000_000`). */
  preview_nvme_budget_bytes?: number;
  /** Running backend pool's actual `working_set_budget_bytes`, or `null` when no pool telemetry is active. */
  active_pool_working_set_budget_bytes?: number | null;
  preview_model_differs_from_active?: boolean;
  preview_budget_differs_from_active?: boolean;
  /** True when either the preview model OR the preview budget differs from the running backend. */
  preview_differs_from_active?: boolean;
  selection_mode?: string;
  active_backend: string;
  bridge_capabilities?: BridgeCapabilities;
  plan: AllocationPlan | null;
  layer_strip: LayerStripCell[];
  pool_telemetry: PoolTelemetry | null;
  spillover: SpilloverSummary | null;
}

export interface CatalogModelItem {
  id: string;
  name: string;
  repo_id: string;
  uqff_file: string | null;
  modality: string;
  native_modality?: string;
  native_multimodal?: boolean;
  bridge_supported_modalities?: string[];
  bridge_multimodal_supported?: boolean;
  effective_modality?: string;
  multimodal_gap_note?: string | null;
  architecture: string;
  total_params_b: number;
  active_params_b: number;
  quantization: string;
  total_weight_gib: number;
  supports_tool_calling: boolean;
  requirements: string;
  status: string;
  fit_status: string;
  is_active_served?: boolean;
  is_preview?: boolean;
  is_selected: boolean;
  description: string;
}

export interface ModelsResponse {
  preview_model?: string;
  selected_model: string;
  active_served_model: string;
  preview_model_differs_from_active?: boolean;
  preview_budget_differs_from_active?: boolean;
  /** True when either the preview model OR the preview budget differs from the running backend. */
  preview_differs_from_active?: boolean;
  selection_mode?: string;
  active_backend?: string;
  bridge_capabilities?: BridgeCapabilities;
  /** Backwards-compatible alias for `preview_nvme_quota_gb` (plan preview only; NOT the active pool budget). */
  nvme_quota_gb: number;
  /** Plan preview NVMe budget in GB (does not modify the running backend's `working_set_budget_bytes`). */
  preview_nvme_quota_gb?: number;
  /** Plan preview NVMe budget converted to bytes (`preview_nvme_quota_gb * 1_000_000_000`). */
  preview_nvme_budget_bytes?: number;
  /** Running backend pool's actual `working_set_budget_bytes`, or `null` when no pool telemetry is active. */
  active_pool_working_set_budget_bytes?: number | null;
  models: CatalogModelItem[];
}

export interface AgentConfigsResponse {
  base_url: string;
  model_id: string;
  active_served_model?: string;
  preview_model?: string;
  agents: {
    claude_code: string;
    jcode: string;
    opencode: string;
    hermes: string;
  };
}

export interface ChunkBenchRow {
  mode: string;
  chunk_size_bytes: number;
  chunk_label: string;
  bytes_read: number;
  elapsed_ms: number;
  logical_mb_s: number;
  physical_read_bytes: number | null;
  physical_mb_s: number | null;
  page_cache_hit_ratio: number | null;
  direct_io_active: boolean;
}

export interface BenchReport {
  target_path: string;
  used_existing_file: boolean;
  test_bytes: number;
  proc_io_available: boolean;
  rows: ChunkBenchRow[];
  optimal_chunk_bytes: number;
  optimal_chunk_label: string;
  optimal_mode: string;
  optimal_throughput_mb_s: number;
  notes: string[];
}

export interface BenchRunResponse {
  report: BenchReport;
  cache_path: string | null;
}

export interface BenchLatestResponse {
  report: BenchReport | null;
  profile_cache: {
    schema_version: number;
    mounts: CachedMountProfile[];
  };
}
