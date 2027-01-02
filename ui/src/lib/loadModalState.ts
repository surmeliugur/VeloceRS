import type {
  LoadModelRequest,
  ModelLoadState,
  ModelLoadStatusResponse,
} from "../types/api";

export const DEFAULT_LOAD_PERSISTENCE = {
  savePlan: false,
  syncAgent: false,
} as const;

export type PersistenceWarningKey =
  | "modal.persistenceWarningBoth"
  | "modal.persistenceWarningPlan"
  | "modal.persistenceWarningAgent"
  | null;

export interface LoadModelFormFields {
  modelId: string;
  weightsPath: string;
  backend: NonNullable<LoadModelRequest["backend"]>;
  nvmeQuotaGb: number;
  ctxSize: number;
  gpuLayers: string;
  savePlan?: boolean;
  syncAgent?: boolean;
}

export function normalizeServerLoadState(
  state: ModelLoadState | null | undefined
): ModelLoadState | null {
  if (!state || state.status === "idle") {
    return null;
  }
  return state;
}

export function shouldPollLoadState(state: ModelLoadState | null): boolean {
  return state?.status === "loading";
}

export async function rehydrateLoadState(
  fetchStatus: () => Promise<ModelLoadStatusResponse>
): Promise<ModelLoadState | null> {
  try {
    const res = await fetchStatus();
    return normalizeServerLoadState(res.state);
  } catch {
    return null;
  }
}

export function computePersistenceWarningKey(
  savePlan: boolean,
  syncAgent: boolean
): PersistenceWarningKey {
  if (savePlan && syncAgent) {
    return "modal.persistenceWarningBoth";
  }
  if (savePlan) {
    return "modal.persistenceWarningPlan";
  }
  if (syncAgent) {
    return "modal.persistenceWarningAgent";
  }
  return null;
}

export function buildLoadModelRequest(
  fields: LoadModelFormFields
): LoadModelRequest {
  const parsedGpuLayers =
    fields.gpuLayers.trim() !== "" && Number.isFinite(Number(fields.gpuLayers))
      ? Math.max(0, Math.floor(Number(fields.gpuLayers)))
      : undefined;

  return {
    model_id: fields.modelId.trim() || undefined,
    weights_path: fields.weightsPath.trim() || undefined,
    backend: fields.backend,
    nvme_quota_gb: fields.nvmeQuotaGb,
    ctx_size: fields.ctxSize,
    gpu_layers: parsedGpuLayers,
    save_active_plan: fields.savePlan ?? DEFAULT_LOAD_PERSISTENCE.savePlan,
    sync_agent_config: fields.syncAgent ?? DEFAULT_LOAD_PERSISTENCE.syncAgent,
  };
}
