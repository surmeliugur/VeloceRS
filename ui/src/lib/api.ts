import type {
  AgentConfigsResponse,
  BenchLatestResponse,
  BenchRunResponse,
  HubDownloadJob,
  HubDownloadsResponse,
  HubFilesResponse,
  HubInspectResponse,
  HubSearchResponse,
  InferenceBenchReport,
  LoadModelAcceptedResponse,
  LoadModelRequest,
  LocalModelsResponse,
  MemoryArchitectureResponse,
  ModelLoadBenchReport,
  ModelLoadStatusResponse,
  ModelsResponse,
  TelemetryResponse,
  TrafficResponse,
} from "../types/api";

/**
 * Tauri-ready transport layer.
 * In WebUI mode (served by `velocers serve` or Vite dev proxy), calls relative `/api/*` and `/v1/*`.
 * When wrapped inside Tauri 2 later, `API_BASE` can point to the embedded sidecar or Tauri IPC `invoke()`.
 */
const API_BASE =
  (import.meta as unknown as { env?: Record<string, string> }).env
    ?.VITE_VELOCERS_API_BASE ?? "";

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    credentials: "same-origin",
    headers: {
      "Content-Type": "application/json",
      "X-VeloceRS-UI": "1",
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    const text = await res.text().catch(() => "");
    throw new Error(text || `HTTP ${res.status}`);
  }
  return (await res.json()) as T;
}

export const velocersApi = {
  getTelemetry(): Promise<TelemetryResponse> {
    return requestJson<TelemetryResponse>("/api/telemetry");
  },

  getMemoryArchitecture(): Promise<MemoryArchitectureResponse> {
    return requestJson<MemoryArchitectureResponse>("/api/memory/architecture");
  },

  getModels(): Promise<ModelsResponse> {
    return requestJson<ModelsResponse>("/api/models");
  },

  selectModel(
    model_id: string,
    nvme_quota_gb?: number
  ): Promise<MemoryArchitectureResponse> {
    return requestJson<MemoryArchitectureResponse>("/api/models/select", {
      method: "POST",
      body: JSON.stringify({ model_id, nvme_quota_gb }),
    });
  },

  getAgentConfigs(): Promise<AgentConfigsResponse> {
    return requestJson<AgentConfigsResponse>("/api/agents/config");
  },

  getLatestBench(): Promise<BenchLatestResponse> {
    return requestJson<BenchLatestResponse>("/api/bench/latest");
  },

  runBenchmark(opts?: {
    path?: string;
    size_mb?: number;
    chunk_sizes?: string;
    mode?: "both" | "direct" | "mmap";
  }): Promise<BenchRunResponse> {
    return requestJson<BenchRunResponse>("/api/bench", {
      method: "POST",
      body: JSON.stringify(opts ?? {}),
    });
  },

  runInferenceBench(opts?: {
    prompt?: string;
    max_tokens?: number;
    runs?: number;
  }): Promise<{ report: InferenceBenchReport }> {
    return requestJson<{ report: InferenceBenchReport }>(
      "/api/bench/inference",
      {
        method: "POST",
        body: JSON.stringify(opts ?? {}),
      }
    );
  },

  runModelLoadBench(opts?: {
    path?: string;
  }): Promise<{ report: ModelLoadBenchReport }> {
    return requestJson<{ report: ModelLoadBenchReport }>(
      "/api/bench/model-load",
      {
        method: "POST",
        body: JSON.stringify(opts ?? {}),
      }
    );
  },

  searchHub(
    q: string,
    opts?: { limit?: number; gguf_only?: boolean }
  ): Promise<HubSearchResponse> {
    const params = new URLSearchParams({ q });
    if (opts?.limit != null) params.set("limit", String(opts.limit));
    if (opts?.gguf_only != null) params.set("gguf_only", String(opts.gguf_only));
    return requestJson<HubSearchResponse>(`/api/hub/search?${params.toString()}`);
  },

  listHubFiles(repoId: string): Promise<HubFilesResponse> {
    const params = new URLSearchParams({ repo_id: repoId });
    return requestJson<HubFilesResponse>(`/api/hub/files?${params.toString()}`);
  },

  inspectHubModel(opts: {
    repo_id: string;
    filename?: string;
    nvme_quota_gb?: number;
    ctx_size?: number;
  }): Promise<HubInspectResponse> {
    return requestJson<HubInspectResponse>("/api/hub/inspect", {
      method: "POST",
      body: JSON.stringify(opts),
    });
  },

  pullHubModel(opts: {
    repo_id: string;
    filename?: string;
    dest_dir?: string;
  }): Promise<{ job: HubDownloadJob }> {
    return requestJson<{ job: HubDownloadJob }>("/api/hub/pull", {
      method: "POST",
      body: JSON.stringify(opts),
    });
  },

  getHubDownloads(): Promise<HubDownloadsResponse> {
    return requestJson<HubDownloadsResponse>("/api/hub/downloads");
  },

  cancelHubDownload(jobId: string): Promise<{ job_id: string; cancelling: boolean }> {
    return requestJson<{ job_id: string; cancelling: boolean }>(
      `/api/hub/downloads/${encodeURIComponent(jobId)}/cancel`,
      { method: "POST" }
    );
  },

  getLocalModels(): Promise<LocalModelsResponse> {
    return requestJson<LocalModelsResponse>("/api/models/local");
  },

  loadModel(req: LoadModelRequest): Promise<LoadModelAcceptedResponse> {
    return requestJson<LoadModelAcceptedResponse>("/api/models/load", {
      method: "POST",
      body: JSON.stringify(req),
    });
  },

  getModelLoadStatus(): Promise<ModelLoadStatusResponse> {
    return requestJson<ModelLoadStatusResponse>("/api/models/load/status");
  },

  getTraffic(opts?: { agent?: string; limit?: number }): Promise<TrafficResponse> {
    const params = new URLSearchParams();
    if (opts?.agent) params.set("agent", opts.agent);
    if (opts?.limit != null) params.set("limit", String(opts.limit));
    const qs = params.toString();
    return requestJson<TrafficResponse>(qs ? `/api/traffic?${qs}` : "/api/traffic");
  },

  clearTraffic(): Promise<{ cleared: boolean }> {
    return requestJson<{ cleared: boolean }>("/api/traffic/clear", {
      method: "POST",
    });
  },

  async streamChat(
    messages: Array<{ role: "system" | "user" | "assistant"; content: string }>,
    model: string,
    onDelta: (chunk: string) => void,
    signal?: AbortSignal
  ): Promise<void> {
    const res = await fetch(`${API_BASE}/v1/chat/completions`, {
      method: "POST",
      credentials: "same-origin",
      headers: {
        "Content-Type": "application/json",
        "X-VeloceRS-UI": "1",
      },
      signal,
      body: JSON.stringify({
        model,
        stream: true,
        messages,
      }),
    });

    if (!res.ok) {
      const errText = await res.text().catch(() => "");
      throw new Error(errText || `HTTP ${res.status}`);
    }

    const contentType = res.headers.get("content-type") ?? "";
    if (!contentType.includes("text/event-stream") || !res.body) {
      const data = await res.json();
      const text = data?.choices?.[0]?.message?.content ?? "";
      if (text) onDelta(text);
      return;
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const frames = buffer.split("\n\n");
      buffer = frames.pop() ?? "";

      for (const frame of frames) {
        for (const line of frame.split("\n")) {
          const trimmed = line.trim();
          if (!trimmed.startsWith("data:")) continue;
          const payload = trimmed.slice(5).trim();
          if (!payload || payload === "[DONE]") continue;
          try {
            const parsed = JSON.parse(payload);
            const delta = parsed?.choices?.[0]?.delta?.content;
            if (typeof delta === "string" && delta.length > 0) {
              onDelta(delta);
            }
            if (parsed?.error?.message) {
              throw new Error(parsed.error.message);
            }
          } catch (e) {
            if (e instanceof SyntaxError) continue;
            throw e;
          }
        }
      }
    }
  },
};

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  const units = ["B", "KiB", "MiB", "GiB", "TiB"];
  let idx = 0;
  let val = bytes;
  while (val >= 1024 && idx < units.length - 1) {
    val /= 1024;
    idx++;
  }
  return `${val >= 100 ? val.toFixed(0) : val >= 10 ? val.toFixed(1) : val.toFixed(2)} ${units[idx]}`;
}

export function formatBandwidth(mbPerSec: number | null | undefined): string {
  if (mbPerSec == null || !Number.isFinite(mbPerSec) || mbPerSec <= 0) {
    return "—";
  }
  if (mbPerSec >= 1000) {
    return `${(mbPerSec / 1000).toFixed(2)} GB/s`;
  }
  return `${mbPerSec.toFixed(0)} MB/s`;
}
