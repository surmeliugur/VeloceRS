import type { PoolTelemetry } from "../types/api";
import { formatBytes } from "./api";

export const BYTES_PER_GB = 1_000_000_000;

export interface PreviewBudgetSource {
  active_served_model?: string;
  preview_model?: string;
  selected_model?: string;
  nvme_quota_gb?: number;
  preview_nvme_quota_gb?: number;
  preview_nvme_budget_bytes?: number;
  active_pool_working_set_budget_bytes?: number | null;
  preview_model_differs_from_active?: boolean;
  preview_budget_differs_from_active?: boolean;
  preview_differs_from_active?: boolean;
}

export interface DerivedPreviewState {
  activeServedModel: string;
  previewModel: string;
  previewBudgetGb: number;
  previewBudgetBytes: number;
  activePoolBudgetBytes: number | null;
  modelDiffers: boolean;
  budgetDiffers: boolean;
  previewDiffers: boolean;
  diffBannerText: string | null;
}

/**
 * Formats an active pool `working_set_budget_bytes` value clearly without
 * confusing decimal GB (configured quota) and binary GiB.
 */
export function formatPoolBudgetBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  if (bytes >= BYTES_PER_GB && bytes % BYTES_PER_GB === 0) {
    return `${bytes / BYTES_PER_GB} GB (${formatBytes(bytes)})`;
  }
  return formatBytes(bytes);
}

/**
 * Returns the running backend's active pool working-set budget in bytes, or `null`
 * when no live pool is reporting telemetry. Never falls back to plan preview quota.
 */
export function resolveActivePoolBudgetBytes(
  activeBudgetBytes?: number | null,
  poolTelemetry?: PoolTelemetry | null
): number | null {
  if (
    typeof activeBudgetBytes === "number" &&
    Number.isFinite(activeBudgetBytes) &&
    activeBudgetBytes >= 0
  ) {
    return activeBudgetBytes;
  }
  if (poolTelemetry) {
    const candidate =
      poolTelemetry.working_set_budget_bytes != null &&
      poolTelemetry.working_set_budget_bytes > 0
        ? poolTelemetry.working_set_budget_bytes
        : poolTelemetry.quota_bytes;
    if (typeof candidate === "number" && Number.isFinite(candidate) && candidate >= 0) {
      return candidate;
    }
  }
  return null;
}

export function derivePreviewState(
  data: PreviewBudgetSource | null | undefined,
  poolTelemetry?: PoolTelemetry | null,
  fallbackPreviewBudgetGb = 200
): DerivedPreviewState {
  const activeServedModel = data?.active_served_model ?? "—";
  const previewModel =
    data?.preview_model ?? data?.selected_model ?? activeServedModel;
  const previewBudgetGb =
    data?.preview_nvme_quota_gb ?? data?.nvme_quota_gb ?? fallbackPreviewBudgetGb;
  const previewBudgetBytes =
    typeof data?.preview_nvme_budget_bytes === "number" &&
    Number.isFinite(data.preview_nvme_budget_bytes)
      ? data.preview_nvme_budget_bytes
      : previewBudgetGb * BYTES_PER_GB;

  const activePoolBudgetBytes = resolveActivePoolBudgetBytes(
    data?.active_pool_working_set_budget_bytes,
    poolTelemetry
  );

  const inferredModelDiff =
    data?.active_served_model != null &&
    previewModel !== "—" &&
    activeServedModel !== "—"
      ? previewModel.toLowerCase() !== activeServedModel.toLowerCase()
      : false;

  const modelDiffers = Boolean(
    data?.preview_model_differs_from_active ?? inferredModelDiff
  );

  const inferredBudgetDiff =
    activePoolBudgetBytes !== null
      ? previewBudgetBytes !== activePoolBudgetBytes
      : false;

  const budgetDiffers = Boolean(
    data?.preview_budget_differs_from_active ?? inferredBudgetDiff
  );

  const previewDiffers = Boolean(
    data?.preview_differs_from_active || modelDiffers || budgetDiffers
  );

  let diffBannerText: string | null = null;
  if (modelDiffers && budgetDiffers) {
    diffBannerText = "Preview model & budget differ — running backend unchanged";
  } else if (budgetDiffers) {
    diffBannerText =
      "Preview budget differs — running backend working-set budget unchanged";
  } else if (modelDiffers) {
    diffBannerText = "Preview model differs — running backend unchanged";
  } else if (previewDiffers) {
    diffBannerText = "Preview only — running backend unchanged";
  }

  return {
    activeServedModel,
    previewModel,
    previewBudgetGb,
    previewBudgetBytes,
    activePoolBudgetBytes,
    modelDiffers,
    budgetDiffers,
    previewDiffers,
    diffBannerText,
  };
}
