import { useCallback, useEffect, useState } from "react";
import { Cpu, HardDrive, Layers, RefreshCw, Server, ShieldCheck } from "lucide-react";
import type {
  AgentConfigsResponse,
  BenchLatestResponse,
  MemoryArchitectureResponse,
  ModelsResponse,
  TelemetryResponse,
} from "./types/api";
import { velocersApi, formatBandwidth } from "./lib/api";
import { Sidebar, type NavSection, VeloceLogo } from "./components/Sidebar";
import { TopHardwareBar } from "./components/TopHardwareBar";
import { RealTimeGauges } from "./components/RealTimeGauges";
import { MemoryArchitecture } from "./components/MemoryArchitecture";
import { ModelManager } from "./components/ModelManager";
import { InferenceConsole } from "./components/InferenceConsole";
import { PerformanceMonitor } from "./components/PerformanceMonitor";
import { BenchmarkLab } from "./components/BenchmarkLab";

export function App() {
  const [section, setSection] = useState<NavSection>("dashboard");
  const [pollIntervalMs, setPollIntervalMs] = useState<number>(2000);
  const [connected, setConnected] = useState<boolean>(false);

  const [telemetry, setTelemetry] = useState<TelemetryResponse | null>(null);
  const [memoryArch, setMemoryArch] =
    useState<MemoryArchitectureResponse | null>(null);
  const [modelsData, setModelsData] = useState<ModelsResponse | null>(null);
  const [agentConfigs, setAgentConfigs] =
    useState<AgentConfigsResponse | null>(null);
  const [latestBench, setLatestBench] = useState<BenchLatestResponse | null>(
    null
  );

  const [selectingModel, setSelectingModel] = useState(false);
  const [benchRunning, setBenchRunning] = useState(false);
  const [benchError, setBenchError] = useState<string | null>(null);

  const fetchTelemetry = useCallback(async () => {
    try {
      const tel = await velocersApi.getTelemetry();
      setTelemetry(tel);
      setConnected(true);
    } catch {
      setConnected(false);
    }
  }, []);

  const fetchStaticCatalogs = useCallback(async () => {
    const [archRes, modelsRes, agentsRes, benchRes] = await Promise.allSettled([
      velocersApi.getMemoryArchitecture(),
      velocersApi.getModels(),
      velocersApi.getAgentConfigs(),
      velocersApi.getLatestBench(),
    ]);
    setMemoryArch(archRes.status === "fulfilled" ? archRes.value : null);
    if (modelsRes.status === "fulfilled") setModelsData(modelsRes.value);
    if (agentsRes.status === "fulfilled") setAgentConfigs(agentsRes.value);
    if (benchRes.status === "fulfilled") setLatestBench(benchRes.value);
  }, []);

  useEffect(() => {
    void fetchTelemetry();
    void fetchStaticCatalogs();
  }, [fetchTelemetry, fetchStaticCatalogs]);

  useEffect(() => {
    const id = window.setInterval(() => {
      void fetchTelemetry();
    }, pollIntervalMs);
    return () => window.clearInterval(id);
  }, [fetchTelemetry, pollIntervalMs]);

  async function handleSelectModel(modelId: string, nvmeQuotaGb?: number) {
    setSelectingModel(true);
    try {
      const updatedArch = await velocersApi.selectModel(modelId, nvmeQuotaGb);
      setMemoryArch(updatedArch);
      const [models, agents] = await Promise.all([
        velocersApi.getModels(),
        velocersApi.getAgentConfigs(),
      ]);
      setModelsData(models);
      setAgentConfigs(agents);
    } catch {
      // Keep the last valid preview plan when the backend rejects with 422.
    } finally {
      setSelectingModel(false);
    }
  }

  async function handleRunBenchmark(sizeMb: number) {
    setBenchRunning(true);
    setBenchError(null);
    try {
      const res = await velocersApi.runBenchmark({
        size_mb: sizeMb,
        chunk_sizes: "4K,64K,256K,1M,4M",
        mode: "both",
      });
      setLatestBench((prev) => ({
        report: res.report,
        profile_cache: prev?.profile_cache ?? { schema_version: 1, mounts: [] },
      }));
      await Promise.all([fetchTelemetry(), fetchStaticCatalogs()]);
    } catch (err) {
      setBenchError(err instanceof Error ? err.message : String(err));
    } finally {
      setBenchRunning(false);
    }
  }

  const version = telemetry?.version ?? "0.1.0";
  const activeModel =
    telemetry?.active_served_model ??
    telemetry?.active_model ??
    modelsData?.active_served_model ??
    "Qwen/Qwen3-30B-A3B";
  const backendLabel = telemetry?.backend ?? "velocers";

  return (
    <div className="veloce-canvas-bg flex min-h-screen text-slate-100">
      <Sidebar active={section} onSelect={setSection} version={version} />

      <main className="flex-1 overflow-y-auto px-5 py-5 lg:px-7">
        <div className="mx-auto max-w-[1460px] space-y-4">
          <TopHardwareBar telemetry={telemetry} />

          {/* HYBRID CONTROL CENTER (All 6 Sections Matching Design Mockup) */}
          {section === "dashboard" && (
            <div className="space-y-4">
              {/* Row 1: Real-Time Dashboard | Memory Architecture */}
              <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
                <div className="xl:col-span-7">
                  <RealTimeGauges telemetry={telemetry} connected={connected} />
                </div>
                <div className="xl:col-span-5">
                  <MemoryArchitecture
                    data={memoryArch}
                    telemetry={telemetry}
                    onExpand={() => setSection("memory")}
                  />
                </div>
              </div>

              {/* Row 2: Model Manager | Inference Console */}
              <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
                <div className="xl:col-span-6">
                  <ModelManager
                    data={modelsData}
                    poolTelemetry={telemetry?.pool_telemetry ?? memoryArch?.pool_telemetry ?? null}
                    selecting={selectingModel}
                    onSelectModel={(id, quota) => void handleSelectModel(id, quota)}
                  />
                </div>
                <div className="xl:col-span-6">
                  <InferenceConsole
                    activeModel={activeModel}
                    backendLabel={backendLabel}
                    agentConfigs={agentConfigs}
                    onCompletionDone={() => void fetchTelemetry()}
                  />
                </div>
              </div>

              {/* Row 3: Performance Monitor | Benchmark Lab */}
              <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
                <div className="xl:col-span-7">
                  <PerformanceMonitor history={telemetry?.history ?? []} />
                </div>
                <div className="xl:col-span-5">
                  <BenchmarkLab
                    telemetry={telemetry}
                    latestBench={latestBench}
                    running={benchRunning}
                    benchError={benchError}
                    onRunBench={(mb) => void handleRunBenchmark(mb)}
                  />
                </div>
              </div>
            </div>
          )}

          {/* DEDICATED SIGNATURE PAGE: Memory Architecture */}
          {section === "memory" && (
            <div className="space-y-4">
              <MemoryArchitecture
                data={memoryArch}
                telemetry={telemetry}
                expanded
              />
              <ModelManager
                data={modelsData}
                poolTelemetry={telemetry?.pool_telemetry ?? memoryArch?.pool_telemetry ?? null}
                selecting={selectingModel}
                onSelectModel={(id, quota) => void handleSelectModel(id, quota)}
              />
            </div>
          )}

          {/* DEDICATED PAGE: Model Manager */}
          {section === "models" && (
            <div className="space-y-4">
              <ModelManager
                data={modelsData}
                poolTelemetry={telemetry?.pool_telemetry ?? memoryArch?.pool_telemetry ?? null}
                selecting={selectingModel}
                onSelectModel={(id, quota) => void handleSelectModel(id, quota)}
                expanded
              />
              <MemoryArchitecture data={memoryArch} telemetry={telemetry} />
            </div>
          )}

          {/* DEDICATED PAGE: Inference Console */}
          {section === "console" && (
            <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
              <div className="xl:col-span-8">
                <InferenceConsole
                  activeModel={activeModel}
                  backendLabel={backendLabel}
                  agentConfigs={agentConfigs}
                  onCompletionDone={() => void fetchTelemetry()}
                  expanded
                />
              </div>
              <div className="space-y-4 xl:col-span-4">
                <RealTimeGauges telemetry={telemetry} connected={connected} />
                <PerformanceMonitor history={telemetry?.history ?? []} />
              </div>
            </div>
          )}

          {/* DEDICATED PAGE: Benchmark Lab */}
          {section === "benchmark" && (
            <div className="space-y-4">
              <BenchmarkLab
                telemetry={telemetry}
                latestBench={latestBench}
                running={benchRunning}
                benchError={benchError}
                onRunBench={(mb) => void handleRunBenchmark(mb)}
                expanded
              />
              <PerformanceMonitor history={telemetry?.history ?? []} />
            </div>
          )}

          {/* SETTINGS PAGE */}
          {section === "settings" && (
            <section className="veloce-panel space-y-5 rounded-2xl p-6">
              <div className="flex items-center justify-between">
                <div>
                  <h3 className="text-lg font-semibold text-white">
                    Control Center Settings
                  </h3>
                  <p className="text-xs text-slate-400">
                    Live polling cadence, API bridge endpoints, and Tauri desktop packaging readiness
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => {
                    void fetchTelemetry();
                    void fetchStaticCatalogs();
                  }}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-sky-400/30 bg-sky-500/15 px-3 py-1.5 text-xs font-medium text-sky-200 hover:bg-sky-500/25"
                >
                  <RefreshCw className="h-3.5 w-3.5" />
                  Refresh Now
                </button>
              </div>

              <div className="grid gap-4 md:grid-cols-2">
                <div className="rounded-xl border border-slate-700/50 bg-slate-950/60 p-4">
                  <p className="text-xs font-semibold text-slate-200">
                    Telemetry Polling Interval
                  </p>
                  <p className="mt-0.5 text-[11px] text-slate-400">
                    Lower frequency keeps idle CPU overhead near zero during large model inference.
                  </p>
                  <div className="mt-3 flex gap-2">
                    {[1000, 2000, 5000].map((ms) => (
                      <button
                        key={ms}
                        type="button"
                        onClick={() => setPollIntervalMs(ms)}
                        className={`rounded-lg px-3 py-1.5 text-xs font-medium ${
                          pollIntervalMs === ms
                            ? "bg-sky-500/25 text-sky-200 shadow-[inset_0_0_0_1px_rgba(56,189,248,0.45)]"
                            : "bg-slate-900 text-slate-400 hover:text-slate-200"
                        }`}
                      >
                        {ms / 1000}s
                      </button>
                    ))}
                  </div>
                </div>

                <div className="rounded-xl border border-slate-700/50 bg-slate-950/60 p-4">
                  <p className="flex items-center gap-2 text-xs font-semibold text-slate-200">
                    <Server className="h-4 w-4 text-sky-400" />
                    Active Local Bridge Endpoints
                  </p>
                  <div className="mt-2 space-y-1 font-mono text-[11px] text-slate-300">
                    <p>
                      Base URL:{" "}
                      <span className="text-sky-300">
                        {agentConfigs?.base_url ?? window.location.origin}
                      </span>
                    </p>
                    <p>OpenAI: /v1/chat/completions · /v1/models</p>
                    <p>Anthropic: /v1/messages</p>
                    <p>Dashboard API: /api/telemetry · /api/memory/architecture</p>
                    <p className="pt-1 text-amber-300/90">
                      Bridge Inputs:{" "}
                      {telemetry?.bridge_capabilities?.image_input ||
                      telemetry?.bridge_capabilities?.audio_input
                        ? "Text + Tools + Multimodal"
                        : "Text + Tools (Image/Audio unsupported · HTTP 400)"}
                    </p>
                  </div>
                </div>
              </div>
            </section>
          )}

          {/* ABOUT PAGE */}
          {section === "about" && (
            <section className="veloce-panel space-y-5 rounded-2xl p-6">
              <div className="flex items-center gap-4">
                <div className="flex h-14 w-14 items-center justify-center rounded-2xl border border-sky-400/30 bg-sky-500/10">
                  <VeloceLogo className="h-9 w-9" />
                </div>
                <div>
                  <h3 className="text-xl font-bold text-white">
                    VeloceRS v{version}
                  </h3>
                  <p className="text-sm text-slate-400">
                    Pure-Rust Multi-Tier Memory Orchestrator (GPU VRAM + System RAM + NVMe mmap)
                  </p>
                </div>
              </div>

              <div className="grid gap-4 sm:grid-cols-3">
                <div className="rounded-xl border border-slate-700/50 bg-slate-950/60 p-4">
                  <p className="flex items-center gap-2 text-xs font-semibold text-sky-300">
                    <Cpu className="h-4 w-4" />
                    Detected Processor & GPU
                  </p>
                  <p className="mt-2 text-xs font-medium text-slate-100">
                    {telemetry?.cpu.brand ?? "—"}
                  </p>
                  <p className="mt-1 text-[11px] text-slate-400">
                    {telemetry?.cpu.physical_cores ?? 0} physical /{" "}
                    {telemetry?.cpu.logical_cores ?? 0} logical cores ·{" "}
                    {telemetry?.cpu.simd ?? "—"}
                  </p>
                  <p className="mt-2 text-xs font-medium text-sky-200">
                    {telemetry?.gpu.name ?? "CPU Mode"}
                  </p>
                </div>

                <div className="rounded-xl border border-slate-700/50 bg-slate-950/60 p-4">
                  <p className="flex items-center gap-2 text-xs font-semibold text-emerald-300">
                    <Layers className="h-4 w-4" />
                    Architecture & Engine
                  </p>
                  <p className="mt-2 text-xs text-slate-300">
                    Backend: <strong className="text-white">{backendLabel}</strong>
                  </p>
                  <p className="mt-1 text-[11px] text-amber-300/90">
                    Bridge Inputs:{" "}
                    {telemetry?.bridge_capabilities?.image_input ||
                    telemetry?.bridge_capabilities?.audio_input
                      ? "Text + Tools + Multimodal"
                      : "Text + Tools (Image/Audio unsupported)"}
                  </p>
                  <p className="mt-1 text-[11px] text-slate-400">
                    Supports single-binary Candle + zero-copy memmap2 sparse MoE streaming and
                    managed mistral.rs with self-healing OOM fallback.
                  </p>
                </div>

                <div className="rounded-xl border border-slate-700/50 bg-slate-950/60 p-4">
                  <p className="flex items-center gap-2 text-xs font-semibold text-orange-300">
                    <HardDrive className="h-4 w-4" />
                    NVMe Storage Profile
                  </p>
                  <p className="mt-2 text-xs text-slate-200">
                    {telemetry?.nvme.tier ?? "—"}
                  </p>
                  <p className="mt-1 text-[11px] text-slate-400">
                    Measured Seq: {formatBandwidth(telemetry?.nvme.seq_read_mb_s)} · FS:{" "}
                    {telemetry?.nvme.file_system ?? "—"}
                  </p>
                  <p className="mt-1.5 flex items-center gap-1 text-[11px] text-emerald-300">
                    <ShieldCheck className="h-3.5 w-3.5" />
                    Tauri 2 Ready (src/lib.rs core crate)
                  </p>
                </div>
              </div>
            </section>
          )}
        </div>
      </main>
    </div>
  );
}
export default App;
