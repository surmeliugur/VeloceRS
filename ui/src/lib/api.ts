import type {
  AgentConfigsResponse,
  BenchLatestResponse,
  BenchRunResponse,
  MemoryArchitectureResponse,
  ModelsResponse,
  TelemetryResponse,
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
