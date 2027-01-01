import assert from "node:assert/strict";
import test from "node:test";
import { renderToStaticMarkup } from "react-dom/server";
import { I18nProvider } from "../src/lib/i18n";
import { Sidebar } from "../src/components/Sidebar";
import { TopHardwareBar } from "../src/components/TopHardwareBar";
import { ModelManager } from "../src/components/ModelManager";
import { LoadModelModal } from "../src/components/LoadModelModal";
import { BenchmarkLab } from "../src/components/BenchmarkLab";
import { InferenceConsole } from "../src/components/InferenceConsole";
import type {
  AgentTrafficEntry,
  BenchLatestResponse,
  HubInspectResponse,
  ModelsResponse,
} from "../src/types/api";

const SAMPLE_MODELS: ModelsResponse = {
  active_served_model: "Qwen/Qwen2.5-Coder-3B-Instruct",
  preview_model: "Qwen/Qwen2.5-Coder-3B-Instruct",
  selected_model: "Qwen/Qwen2.5-Coder-3B-Instruct",
  active_backend: "llamacpp-moe",
  nvme_quota_gb: 50,
  models: [
    {
      id: "qwen2.5-coder-3b",
      name: "Qwen2.5-Coder-3B",
      repo_id: "Qwen/Qwen2.5-Coder-3B-Instruct",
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
};

const SAMPLE_INSPECTION: HubInspectResponse = {
  repo_id: "ggml-org/gpt-oss-20b-GGUF",
  filename: "gpt-oss-20b-MXFP4.gguf",
  total_file_size_bytes: 12_100_000_000,
  bytes_fetched_for_header: 16 * 1024 * 1024,
  header: {
    version: 3,
    alignment: 32,
    tensor_count: 300,
    metadata_kv_count: 30,
    header_bytes_consumed: 2048,
    tensor_data_offset: 4096,
    total_file_size_bytes: 12_100_000_000,
    architecture: "gpt-oss",
    model_name: "gpt-oss-20B",
    context_length: 131072,
    block_count: 24,
    embedding_length: 2880,
    head_count: 64,
    head_count_kv: 8,
    expert_count: 32,
    expert_used_count: 4,
    is_moe: true,
    supports_tool_calling: true,
    supports_vision: false,
    supports_audio: false,
    dominant_quantization: "MXFP4",
    tiers: {
      embedding_and_lm_head_bytes: 1_200_000_000,
      attention_bytes: 650_000_000,
      norm_and_router_bytes: 12_000_000,
      moe_expert_bytes: 10_000_000_000,
      dense_mlp_bytes: 0,
      other_bytes: 0,
      total_tensor_bytes: 11_862_000_000,
    },
    active_bytes_per_token: 2_000_000_000,
    kv_cache_per_1k_tokens_gib: 0.025,
  },
  assessment: {
    verdict: "RunsWithOffload",
    fits_disk_quota: true,
    fits_memory: true,
    disk_size_bytes: 12_100_000_000,
    nvme_quota_bytes: 50_000_000_000,
    ctx_size: 16384,
    kv_cache_bytes: 400_000_000,
    vram_allocated_bytes: 2_300_000_000,
    ram_allocated_bytes: 9_800_000_000,
    nvme_spillover_bytes: 0,
    recommended_backend: "llamacpp",
    recommended_gpu_layers: 24,
    moe_cpu_offload: true,
    estimated_decode_tps: 19.5,
    notes: [],
  },
  verdict_label: "Uygun (Hibrit VRAM + RAM/MoE Offload)",
  recommended_backend: "llamacpp",
  files: [
    { rfilename: "gpt-oss-20b-MXFP4.gguf", size_bytes: 12_100_000_000 },
  ],
};

test("Sidebar and TopHardwareBar render EN and TR translations with EN/TR switcher", () => {
  const enHtml = renderToStaticMarkup(
    <I18nProvider initialLocale="en">
      <Sidebar active="dashboard" onSelect={() => {}} version="0.1.0" />
      <TopHardwareBar telemetry={null} />
    </I18nProvider>
  );
  assert.match(enHtml, /VeloceRS Control Center/);
  assert.match(enHtml, /Model Manager/);
  assert.match(enHtml, /Inference Console/);
  assert.match(enHtml, />en</i);
  assert.match(enHtml, />tr</i);

  const trHtml = renderToStaticMarkup(
    <I18nProvider initialLocale="tr">
      <Sidebar active="dashboard" onSelect={() => {}} version="0.1.0" />
      <TopHardwareBar telemetry={null} />
    </I18nProvider>
  );
  assert.match(trHtml, /VeloceRS Kontrol Merkezi/);
  assert.match(trHtml, /Model Yöneticisi/);
  assert.match(trHtml, /Çıkarım Konsolu/);
  assert.match(trHtml, /Genel Bakış/);
});

test("ModelManager renders Hub inspection card, Local tab, and Load Model button in TR/EN", () => {
  const trHtml = renderToStaticMarkup(
    <I18nProvider initialLocale="tr">
      <ModelManager
        data={SAMPLE_MODELS}
        selecting={false}
        onSelectModel={() => {}}
        onOpenLoadModal={() => {}}
        initialTab="hub"
        initialInspection={SAMPLE_INSPECTION}
      />
    </I18nProvider>
  );
  assert.match(trHtml, /Model Yükle/);
  assert.match(trHtml, /HTTP-Range GGUF Başlık Analizi/);
  assert.match(trHtml, /gpt-oss-20b-MXFP4\.gguf/);
  assert.match(trHtml, /MXFP4/);
  assert.match(trHtml, /İndir \(\.part\)/);
  assert.match(trHtml, /Canlı Yükle/);
});

test("LoadModelModal displays available backends and localized controls", () => {
  const html = renderToStaticMarkup(
    <I18nProvider initialLocale="en">
      <LoadModelModal
        open
        localModels={[
          {
            name: "gpt-oss-20b-MXFP4.gguf",
            path: "/models/gpt-oss-20b-MXFP4.gguf",
            format: "gguf",
            size_bytes: 12_100_000_000,
            modified_unix_secs: 1000,
            is_active: false,
          },
        ]}
        availableBackends={{
          llamacpp: true,
          mistralrs: false,
          candle: true,
          mock: true,
        }}
        onClose={() => {}}
        onLoaded={() => {}}
      />
    </I18nProvider>
  );
  assert.match(html, /Load Live Model/);
  assert.match(html, /llama\.cpp \(MoE Offload\)/);
  assert.match(html, /Installed/);
  assert.match(html, /Not found/);
  assert.match(html, /Start Live Load/);
});

test("BenchmarkLab renders live Inference and Model Load reports", () => {
  const latest: BenchLatestResponse = {
    report: null,
    profile_cache: { schema_version: 1, mounts: [] },
    inference_report: {
      model_id: "gpt-oss-20B",
      backend_label: "llamacpp-moe",
      prompt: "test",
      max_tokens: 64,
      runs: [],
      avg_ttft_ms: 142.5,
      avg_prefill_tps: 210.3,
      avg_decode_tps: 19.8,
      avg_overall_tps: 18.2,
      avg_total_ms: 3400,
      total_input_tokens: 30,
      total_output_tokens: 64,
      physical_read_delta_bytes: 1024 * 1024,
      logical_read_delta_bytes: 2 * 1024 * 1024,
      cache_hits_delta: 40,
      cache_misses_delta: 2,
      evictions_delta: 0,
      completed_at_unix_secs: 1000,
    },
    model_load_report: {
      active_model: "gpt-oss-20B",
      active_backend: "llamacpp-moe",
      last_model_load_ms: 4200,
      readiness_probe_ms: 1.2,
      probed_path: "/models/gpt-oss-20b-MXFP4.gguf",
      format: "gguf",
      file_size_bytes: 12_100_000_000,
      sampled_bytes: 64 * 1024 * 1024,
      header_parse_ms: 12.34,
      cold_read_ms: 30,
      cold_mb_s: 2100,
      cold_physical_read_bytes: 64 * 1024 * 1024,
      warm_read_ms: 10,
      warm_mb_s: 6400,
      pool_telemetry: null,
      spillover: null,
      completed_at_unix_secs: 1000,
    },
  };

  const infHtml = renderToStaticMarkup(
    <I18nProvider initialLocale="en">
      <BenchmarkLab
        telemetry={null}
        latestBench={latest}
        running={false}
        benchError={null}
        onRunBench={() => {}}
        onRunInferenceBench={() => {}}
        initialTab="inference"
      />
    </I18nProvider>
  );
  assert.match(infHtml, /Run Inference Bench/);
  assert.match(infHtml, /142\.5 ms/);
  assert.match(infHtml, /210\.3 t\/s/);
  assert.match(infHtml, /19\.8 t\/s/);

  const loadHtml = renderToStaticMarkup(
    <I18nProvider initialLocale="tr">
      <BenchmarkLab
        telemetry={null}
        latestBench={latest}
        running={false}
        benchError={null}
        onRunBench={() => {}}
        onRunModelLoadBench={() => {}}
        initialTab="model_load"
      />
    </I18nProvider>
  );
  assert.match(loadHtml, /Yükleme Testi/);
  assert.match(loadHtml, /4200 ms/);
  assert.match(loadHtml, /12\.34 ms/);
  assert.match(loadHtml, /2\.10 GB\/s/);
});

test("InferenceConsole renders live agent traffic and tool_call badges in EN/TR", () => {
  const traffic: AgentTrafficEntry[] = [
    {
      id: 1,
      timestamp_unix_secs: 1735700000,
      agent: "jcode",
      protocol: "openai",
      endpoint: "/v1/chat/completions",
      model: "gpt-oss-20B",
      stream: true,
      status: "completed",
      http_status: 200,
      message_count: 2,
      tool_defs_count: 5,
      prompt_preview: "Inspect Cargo.toml",
      response_preview: "Calling read_file...",
      tool_calls: [
        {
          id: "call_1",
          name: "read_file",
          arguments_preview: '{"path":"Cargo.toml"}',
        },
      ],
      input_tokens: 120,
      output_tokens: 24,
      ttft_ms: 85,
      latency_ms: 1200,
      tokens_per_sec: 20.0,
      error: null,
    },
  ];

  const html = renderToStaticMarkup(
    <I18nProvider initialLocale="tr">
      <InferenceConsole
        activeModel="gpt-oss-20B"
        backendLabel="llamacpp-moe"
        agentConfigs={null}
        initialTab="traffic"
        initialTraffic={traffic}
      />
    </I18nProvider>
  );
  assert.match(html, /Trafik/);
  assert.match(html, /JCode/);
  assert.match(html, /read_file/);
  assert.match(html, /Inspect Cargo\.toml/);
  assert.match(html, /Araç çağrıları \(1\)/);
});
