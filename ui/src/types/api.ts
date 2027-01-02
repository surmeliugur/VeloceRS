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
  active_weights_path?: string | null;
  last_model_load_ms?: number | null;
  model_load_status?: ModelLoadState;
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
  plan: AllocationPlan;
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
  inference_report?: InferenceBenchReport | null;
  model_load_report?: ModelLoadBenchReport | null;
  profile_cache: {
    schema_version: number;
    mounts: CachedMountProfile[];
  };
}

// ── Phase 2B: Live Model Load, HF Hub, Local Models, Benchmarks, Traffic ──

export type ModelLoadState =
  | { status: "idle" }
  | {
      status: "loading";
      load_id: string;
      target_model: string;
      target_backend: string;
      phase: string;
      started_at_unix_secs: number;
    }
  | {
      status: "ready";
      load_id: string;
      model_id: string;
      backend_label: string;
      weights_path?: string | null;
      load_duration_ms: number;
      completed_at_unix_secs: number;
    }
  | {
      status: "failed";
      load_id: string;
      target_model: string;
      target_backend: string;
      error: string;
      failed_at_unix_secs: number;
      rollback_succeeded?: boolean;
    };

export interface AvailableBackends {
  llamacpp: boolean;
  mistralrs: boolean;
  candle: boolean;
  mock: boolean;
}

export interface ModelLoadStatusResponse {
  state: ModelLoadState;
  active_model: string;
  active_backend: string;
  active_weights_path: string | null;
  load_duration_ms: number | null;
  available_backends: AvailableBackends;
}

export interface LoadModelRequest {
  model_id?: string;
  weights_path?: string;
  backend?: "auto" | "llamacpp" | "candle" | "mistralrs" | "mock";
  nvme_quota_gb?: number;
  ctx_size?: number;
  gpu_layers?: number;
  save_active_plan?: boolean;
  sync_agent_config?: boolean;
}

export interface LoadModelAcceptedResponse {
  load_id: string;
  status: string;
  target_model: string;
  target_backend: string;
}

export interface HubModelEntry {
  id: string;
  downloads: number;
  likes: number;
  pipeline_tag?: string | null;
  tags: string[];
  library_name?: string | null;
  private: boolean;
}

export interface HubRepoFile {
  rfilename: string;
  size_bytes: number | null;
}

export interface HubSearchResponse {
  query: string;
  gguf_only: boolean;
  results: HubModelEntry[];
}

export interface HubFilesResponse {
  repo_id: string;
  recommended_file: string | null;
  files: HubRepoFile[];
}

export interface GgufTierBytes {
  embedding_and_lm_head_bytes: number;
  attention_bytes: number;
  norm_and_router_bytes: number;
  moe_expert_bytes: number;
  dense_mlp_bytes: number;
  other_bytes: number;
  total_tensor_bytes: number;
}

export interface CompactGgufHeader {
  version: number;
  alignment: number;
  tensor_count: number;
  metadata_kv_count: number;
  header_bytes_consumed: number;
  tensor_data_offset: number;
  total_file_size_bytes: number | null;
  architecture: string;
  model_name: string | null;
  context_length: number | null;
  block_count: number | null;
  embedding_length: number | null;
  head_count: number | null;
  head_count_kv: number | null;
  expert_count: number | null;
  expert_used_count: number | null;
  is_moe: boolean;
  supports_tool_calling: boolean;
  supports_vision: boolean;
  supports_audio: boolean;
  dominant_quantization: string;
  tiers: GgufTierBytes;
  active_bytes_per_token: number;
  kv_cache_per_1k_tokens_gib: number;
}

export interface DynamicModelAssessment {
  verdict: string;
  fits_disk_quota: boolean;
  fits_memory: boolean;
  disk_size_bytes: number;
  nvme_quota_bytes: number;
  ctx_size: number;
  kv_cache_bytes: number;
  vram_allocated_bytes: number;
  ram_allocated_bytes: number;
  nvme_spillover_bytes: number;
  recommended_backend: string;
  recommended_gpu_layers: number;
  moe_cpu_offload: boolean;
  estimated_decode_tps: number;
  notes: string[];
}

export interface HubInspectResponse {
  repo_id: string;
  filename: string;
  total_file_size_bytes: number;
  bytes_fetched_for_header: number;
  header: CompactGgufHeader;
  assessment: DynamicModelAssessment;
  verdict_label: string;
  recommended_backend: string;
  files: HubRepoFile[];
}

export interface HubDownloadJob {
  job_id: string;
  repo_id: string;
  filename: string;
  dest_dir: string;
  dest_path: string | null;
  status: "queued" | "downloading" | "completed" | "cancelled" | "failed";
  downloaded_bytes: number;
  total_bytes: number | null;
  resumed_from_bytes: number;
  progress_pct: number;
  speed_mb_s: number;
  started_at_unix_secs: number;
  finished_at_unix_secs: number | null;
  error: string | null;
}

export interface HubDownloadsResponse {
  default_models_dir: string;
  downloads: HubDownloadJob[];
}

export interface LocalModelFile {
  name: string;
  path: string;
  format: string;
  size_bytes: number;
  modified_unix_secs: number;
  is_active: boolean;
}

export interface LocalModelsResponse {
  default_models_dir: string;
  scanned_dirs: string[];
  files: LocalModelFile[];
}

export interface InferenceBenchRun {
  run_index: number;
  ttft_ms: number;
  total_ms: number;
  decode_ms: number;
  input_tokens: number;
  output_tokens: number;
  prefill_tps: number;
  decode_tps: number;
  overall_tps: number;
}

export interface InferenceBenchReport {
  model_id: string;
  backend_label: string;
  prompt: string;
  max_tokens: number;
  runs: InferenceBenchRun[];
  avg_ttft_ms: number;
  avg_prefill_tps: number;
  avg_decode_tps: number;
  avg_overall_tps: number;
  avg_total_ms: number;
  total_input_tokens: number;
  total_output_tokens: number;
  physical_read_delta_bytes: number | null;
  logical_read_delta_bytes: number | null;
  cache_hits_delta: number | null;
  cache_misses_delta: number | null;
  evictions_delta: number | null;
  completed_at_unix_secs: number;
}

export interface ModelLoadBenchReport {
  active_model: string;
  active_backend: string;
  last_model_load_ms: number | null;
  readiness_probe_ms: number;
  probed_path: string | null;
  format: string | null;
  file_size_bytes: number | null;
  sampled_bytes: number | null;
  header_parse_ms: number | null;
  cold_read_ms: number | null;
  cold_mb_s: number | null;
  cold_physical_read_bytes: number | null;
  warm_read_ms: number | null;
  warm_mb_s: number | null;
  pool_telemetry: PoolTelemetry | null;
  spillover: SpilloverSummary | null;
  completed_at_unix_secs: number;
}

export interface TrafficToolCall {
  id: string;
  name: string;
  arguments_preview: string;
}

export interface AgentTrafficEntry {
  id: number;
  timestamp_unix_secs: number;
  agent: string;
  protocol: string;
  endpoint: string;
  model: string;
  stream: boolean;
  status: string;
  http_status: number | null;
  message_count: number;
  tool_defs_count: number;
  prompt_preview: string;
  response_preview: string;
  tool_calls: TrafficToolCall[];
  input_tokens: number | null;
  output_tokens: number | null;
  ttft_ms: number | null;
  latency_ms: number | null;
  tokens_per_sec: number | null;
  error: string | null;
}

export interface TrafficResponse {
  total: number;
  entries: AgentTrafficEntry[];
}
