import assert from "node:assert/strict";
import test from "node:test";
import { renderToStaticMarkup } from "react-dom/server";
import { ModelManager } from "../src/components/ModelManager";
import { MemoryArchitecture } from "../src/components/MemoryArchitecture";
import { derivePreviewState, formatPoolBudgetBytes } from "../src/lib/preview";
import type {
  MemoryArchitectureResponse,
  ModelsResponse,
  PoolTelemetry,
} from "../src/types/api";

const MODEL_REPO = "Qwen/Qwen2.5-Coder-3B-Instruct";

function makePoolTelemetry(budgetBytes: number): PoolTelemetry {
  return {
    cache_hits: 10,
    cache_misses: 2,
    evictions: 0,
    logical_bytes_accessed: 1024,
    physical_nvme_read_bytes: 512,
    process_physical_read_bytes: 512,
    proc_io_verified: true,
    page_cache_hit_ratio: 0.5,
    active_resident_bytes: 512,
    tracked_working_set_bytes: 512,
    quota_bytes: budgetBytes,
    working_set_budget_bytes: budgetBytes,
    last_logical_mb_s: 1200,
    last_physical_mb_s: 800,
    total_layers: 32,
    resident_layers: 4,
    slab_bytes: 4 * 1024 * 1024,
  };
}

function makeModelsResponse(
  overrides: Partial<ModelsResponse> = {}
): ModelsResponse {
  return {
    active_served_model: MODEL_REPO,
    preview_model: MODEL_REPO,
    selected_model: MODEL_REPO,
    active_backend: "candle-embedded",
    nvme_quota_gb: 200,
    preview_nvme_quota_gb: 200,
    preview_nvme_budget_bytes: 200_000_000_000,
    active_pool_working_set_budget_bytes: 50_000_000_000,
    preview_model_differs_from_active: false,
    preview_budget_differs_from_active: true,
    preview_differs_from_active: true,
    models: [
      {
        id: "qwen2.5-coder-3b",
        name: "Qwen2.5-Coder-3B",
        repo_id: MODEL_REPO,
        uqff_file: null,
        modality: "Text & Code",
        architecture: "Dense",
        total_params_b: 3.1,
        active_params_b: 3.1,
        quantization: "Q4_K_M",
        total_weight_gib: 2.0,
        supports_tool_calling: true,
        requirements: "VRAM + RAM",
        status: "Serving",
        fit_status: "Optimal",
        is_active_served: true,
        is_preview: true,
        is_selected: true,
        description: "Test model",
      },
    ],
    ...overrides,
  };
}

function makeMemoryArch(
  overrides: Partial<MemoryArchitectureResponse> = {}
): MemoryArchitectureResponse {
  return {
    active_served_model: MODEL_REPO,
    preview_model: MODEL_REPO,
    selected_model: MODEL_REPO,
    active_backend: "candle-embedded",
    nvme_quota_gb: 200,
    preview_nvme_quota_gb: 200,
    preview_nvme_budget_bytes: 200_000_000_000,
    active_pool_working_set_budget_bytes: 50_000_000_000,
    preview_model_differs_from_active: false,
    preview_budget_differs_from_active: true,
    preview_differs_from_active: true,
    pool_telemetry: makePoolTelemetry(50_000_000_000),
    spillover: null,
    layer_strip: [
      { index: 0, label: "L0", tier: "vram", role: "Embedding & Router" },
      { index: 1, label: "L1", tier: "ram", role: "Hot Decoder Layer (RAM)" },
      { index: 2, label: "L2", tier: "nvme", role: "Streamed Cold Layer (NVMe)" },
    ],
    plan: {
      model: {
        id: "qwen2.5-coder-3b",
        name: "Qwen2.5-Coder-3B",
        repo_id: MODEL_REPO,
        uqff_file: null,
        modality: "Text & Code",
        architecture: "Dense",
        total_params_b: 3.1,
        active_params_b: 3.1,
        quantization: "Q4_K_M",
        description: "Test model",
        supports_tool_calling: true,
      },
      context_tokens: 8192,
      runtime_overhead: {
        engine_runtime_overhead_gib: 0.5,
        activations_and_scratch_gib: 0.3,
        kv_cache_base_gib: 0.4,
        kv_cache_fragmentation_gib: 0.1,
        concurrent_seqs: 1,
      },
      summary: {
        vram_used_gib: 1.5,
        vram_budget_gib: 4.0,
        ram_used_gib: 1.2,
        ram_budget_gib: 30.0,
        nvme_used_gib: 0.0,
        nvme_budget_gib: 186.3,
        cloud_on_demand_gib: 0.0,
      },
      layers: [],
      warnings: [],
      fit_status: "Optimal",
      score: 90,
    },
    ...overrides,
  };
}

test("quota selector is labeled Plan Preview Budget and not plain NVMe Quota", () => {
  const html = renderToStaticMarkup(
    <ModelManager
      data={makeModelsResponse()}
      poolTelemetry={makePoolTelemetry(50_000_000_000)}
      selecting={false}
      onSelectModel={() => {}}
    />
  );

  assert.match(html, /Plan Preview Budget:/);
  assert.doesNotMatch(html, /NVMe Quota:/);
});

test("same model with changed preview budget keeps warning visible and separates active pool budget", () => {
  const modelsData = makeModelsResponse();
  const pool = makePoolTelemetry(50_000_000_000);
  const state = derivePreviewState(modelsData, pool);

  assert.equal(state.previewBudgetGb, 200);
  assert.equal(state.previewBudgetBytes, 200_000_000_000);
  assert.equal(state.activePoolBudgetBytes, 50_000_000_000);
  assert.equal(state.modelDiffers, false);
  assert.equal(state.budgetDiffers, true);
  assert.equal(state.previewDiffers, true);
  assert.match(
    state.diffBannerText ?? "",
    /Preview budget differs.*running backend working-set budget unchanged/
  );

  const modelHtml = renderToStaticMarkup(
    <ModelManager
      data={modelsData}
      poolTelemetry={pool}
      selecting={false}
      onSelectModel={() => {}}
    />
  );
  assert.match(modelHtml, /Active Pool Budget:/);
  assert.ok(modelHtml.includes(formatPoolBudgetBytes(50_000_000_000)));
  assert.match(modelHtml, /Preview Budget:.*200 GB/);
  assert.match(
    modelHtml,
    /Preview budget differs — running backend working-set budget unchanged/
  );

  const archHtml = renderToStaticMarkup(
    <MemoryArchitecture data={makeMemoryArch()} telemetry={null} />
  );
  assert.match(archHtml, /Preview Budget \(200 GB\): Qwen2\.5-Coder-3B/);
  assert.ok(archHtml.includes("Active pool: 50 GB"));
  assert.ok(archHtml.includes("Active pool budget: 50 GB"));
  assert.match(archHtml, /GiB preview/);
});

test("no active pool never falls back to preview quota and preserves preview warning", () => {
  const modelsData = makeModelsResponse({
    active_pool_working_set_budget_bytes: null,
    preview_model_differs_from_active: false,
    preview_budget_differs_from_active: true,
    preview_differs_from_active: true,
  });
  const state = derivePreviewState(modelsData, null);

  assert.equal(state.activePoolBudgetBytes, null);
  assert.equal(state.previewBudgetGb, 200);
  assert.equal(state.budgetDiffers, true);
  assert.equal(state.previewDiffers, true);

  const html = renderToStaticMarkup(
    <ModelManager
      data={modelsData}
      poolTelemetry={null}
      selecting={false}
      onSelectModel={() => {}}
    />
  );
  assert.match(html, /N\/A \(no active pool\)/);
  assert.match(html, /Preview Budget:.*200 GB/);
  assert.match(
    html,
    /Preview budget differs — running backend working-set budget unchanged/
  );
});

test("matching model and matching active pool budget clears mismatch warning while keeping labels separate", () => {
  const modelsData = makeModelsResponse({
    nvme_quota_gb: 50,
    preview_nvme_quota_gb: 50,
    preview_nvme_budget_bytes: 50_000_000_000,
    active_pool_working_set_budget_bytes: 50_000_000_000,
    preview_model_differs_from_active: false,
    preview_budget_differs_from_active: false,
    preview_differs_from_active: false,
  });
  const pool = makePoolTelemetry(50_000_000_000);
  const state = derivePreviewState(modelsData, pool);

  assert.equal(state.previewDiffers, false);
  assert.equal(state.diffBannerText, null);
  assert.equal(state.activePoolBudgetBytes, 50_000_000_000);

  const html = renderToStaticMarkup(
    <ModelManager
      data={modelsData}
      poolTelemetry={pool}
      selecting={false}
      onSelectModel={() => {}}
    />
  );
  assert.ok(html.includes(formatPoolBudgetBytes(50_000_000_000)));
  assert.match(html, /Preview Budget:.*50 GB/);
  assert.doesNotMatch(html, /Preview budget differs/);
  assert.doesNotMatch(html, /Preview model differs/);
});
