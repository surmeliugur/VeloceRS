import { Box, Check, Cpu, HardDrive, Wrench } from "lucide-react";
import type {
  CatalogModelItem,
  ModelsResponse,
  PoolTelemetry,
} from "../types/api";
import { derivePreviewState, formatPoolBudgetBytes } from "../lib/preview";

interface ModelManagerProps {
  data: ModelsResponse | null;
  poolTelemetry?: PoolTelemetry | null;
  selecting: boolean;
  onSelectModel: (modelId: string, nvmeQuotaGb?: number) => void;
  expanded?: boolean;
}

const QUOTA_PRESETS = [50, 100, 200, 400];

export function ModelManager({
  data,
  poolTelemetry = null,
  selecting,
  onSelectModel,
  expanded = false,
}: ModelManagerProps) {
  const models: CatalogModelItem[] = data?.models ?? [];
  const visibleModels = expanded ? models : models.slice(0, 6);
  const previewState = derivePreviewState(data, poolTelemetry);
  const currentQuota = previewState.previewBudgetGb;
  const previewModelId =
    models.find((m) => m.is_preview ?? m.is_selected)?.id ??
    data?.preview_model ??
    data?.selected_model ??
    "";
  const activeServedModel = previewState.activeServedModel;
  const previewModelLabel = previewState.previewModel;
  const activePoolBudgetLabel =
    previewState.activePoolBudgetBytes !== null
      ? formatPoolBudgetBytes(previewState.activePoolBudgetBytes)
      : "N/A (no active pool)";
  const bridgeCaps = data?.bridge_capabilities;
  const bridgeMultimodal = Boolean(
    bridgeCaps?.image_input || bridgeCaps?.audio_input || bridgeCaps?.video_input
  );

  return (
    <section className="veloce-panel flex flex-col rounded-2xl p-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Box className="h-4.5 w-4.5 text-sky-400" />
          <h3 className="text-[15px] font-semibold text-slate-100">
            Model Manager
          </h3>
          <span className="text-xs text-slate-500">({models.length})</span>
        </div>

        {/* Plan Preview NVMe Budget Selector (does not change active backend pool) */}
        <div
          className="flex items-center gap-1.5"
          title="Adjusts only the memory plan preview budget; does not modify the running backend's working_set_budget_bytes."
        >
          <span className="inline-flex items-center gap-1 text-[11px] text-slate-400">
            <HardDrive className="h-3 w-3 text-orange-400" />
            Plan Preview Budget:
          </span>
          <div className="flex rounded-lg border border-sky-400/20 bg-slate-900/90 p-0.5">
            {QUOTA_PRESETS.map((gb) => {
              const active = currentQuota === gb;
              return (
                <button
                  key={gb}
                  type="button"
                  disabled={selecting}
                  onClick={() =>
                    onSelectModel(
                      previewModelId ||
                        (activeServedModel !== "—"
                          ? activeServedModel
                          : "qwen3-30b-a3b"),
                      gb
                    )
                  }
                  className={`rounded-md px-2 py-0.5 text-[11px] font-medium transition-colors ${
                    active
                      ? "bg-sky-500/25 text-sky-200"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {gb}G
                </button>
              );
            })}
          </div>
        </div>
      </div>

      {/* Active Served vs Preview-Only Model & Budget Banner */}
      <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-sky-400/20 bg-slate-900/70 px-3 py-2 text-[11px]">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
          <span className="text-slate-400">
            Active (Serving):{" "}
            <strong className="text-emerald-300">{activeServedModel}</strong>
          </span>
          <span className="text-slate-400">
            Plan Preview:{" "}
            <strong className="text-sky-300">{previewModelLabel}</strong>
          </span>
          <span className="text-slate-400">
            Active Pool Budget:{" "}
            <strong
              className={
                previewState.activePoolBudgetBytes !== null
                  ? "text-emerald-300 tabular-nums"
                  : "text-slate-300"
              }
            >
              {activePoolBudgetLabel}
            </strong>
          </span>
          <span className="text-slate-400">
            Preview Budget:{" "}
            <strong className="text-sky-300 tabular-nums">
              {currentQuota} GB
            </strong>
          </span>
        </div>
        {previewState.previewDiffers && previewState.diffBannerText && (
          <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] font-medium text-amber-300">
            {previewState.diffBannerText}
          </span>
        )}
      </div>

      {/* Active Bridge vs Native Model Capability Banner */}
      <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-amber-400/20 bg-amber-500/5 px-3 py-1.5 text-[11px]">
        <span className="text-slate-300">
          Bridge ({data?.active_backend ?? "velocers"}):{" "}
          <strong className="text-emerald-300">
            {bridgeCaps?.text === false ? "—" : "Text"}
            {bridgeCaps?.tool_calling === false ? "" : " + Tool Calling"}
          </strong>
        </span>
        <span className={bridgeMultimodal ? "text-emerald-300" : "text-amber-300"}>
          {bridgeMultimodal
            ? "Image/Audio input enabled"
            : "Image/Audio input unsupported (HTTP 400)"}
        </span>
      </div>

      {/* Table */}
      <div className="mt-3.5 overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead>
            <tr className="border-b border-slate-800/80 text-[11px] text-slate-400">
              <th className="pb-2.5 pl-2 font-medium">Model</th>
              <th className="pb-2.5 font-medium">Size (Q4)</th>
              <th className="pb-2.5 font-medium">Requirements</th>
              <th className="pb-2.5 pr-2 text-right font-medium">Status</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/50">
            {visibleModels.map((model) => {
              const isServing = Boolean(model.is_active_served);
              const isPreview = Boolean(model.is_preview ?? model.is_selected);
              const isReady = model.status === "Ready" || isServing || isPreview;
              return (
                <tr
                  key={model.id}
                  onClick={() => onSelectModel(model.id, currentQuota)}
                  className={`cursor-pointer transition-all ${
                    isPreview
                      ? "bg-sky-500/12 shadow-[inset_0_0_0_1px_rgba(56,189,248,0.45)]"
                      : isServing
                        ? "bg-emerald-500/8 shadow-[inset_0_0_0_1px_rgba(52,211,153,0.3)]"
                        : "hover:bg-slate-800/45"
                  }`}
                >
                  <td className="rounded-l-lg py-2.5 pl-2.5 pr-2">
                    <div className="flex items-center gap-2">
                      <span
                        className={`flex h-5 w-5 shrink-0 items-center justify-center rounded border ${
                          isServing
                            ? "border-emerald-400 bg-emerald-500/20 text-emerald-300"
                            : isPreview
                              ? "border-sky-400 bg-sky-500/25 text-sky-300"
                              : "border-slate-700 bg-slate-900 text-slate-500"
                        }`}
                      >
                        {isServing || isPreview ? (
                          <Check className="h-3 w-3" />
                        ) : (
                          <Cpu className="h-3 w-3" />
                        )}
                      </span>
                      <div className="min-w-0">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span
                            className={`truncate font-semibold ${
                              isPreview || isServing ? "text-white" : "text-slate-200"
                            }`}
                          >
                            {model.name}
                          </span>
                          {isServing && (
                            <span
                              title="Currently served by the running VeloceRS backend"
                              className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] font-medium text-emerald-300"
                            >
                              Serving
                            </span>
                          )}
                          {isPreview && (
                            <span
                              title="Memory plan preview only (does not hot-swap the running backend)"
                              className="rounded bg-sky-500/15 px-1.5 py-0.5 text-[10px] font-medium text-sky-300"
                            >
                              Preview
                            </span>
                          )}
                          {model.supports_tool_calling && (
                            <span
                              title="Tool / Function Calling Supported"
                              className="text-sky-400/75"
                            >
                              <Wrench className="h-3 w-3" />
                            </span>
                          )}
                          {model.native_multimodal && (
                            <>
                              <span
                                title={`Model native modality: ${model.native_modality ?? model.modality}`}
                                className="rounded bg-violet-500/15 px-1.5 py-0.5 text-[10px] font-medium text-violet-300"
                              >
                                Native: Vision/Audio
                              </span>
                              {!model.bridge_multimodal_supported && (
                                <span
                                  title={model.multimodal_gap_note ?? undefined}
                                  className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] font-medium text-amber-300"
                                >
                                  Bridge: Text only
                                </span>
                              )}
                            </>
                          )}
                        </div>
                        {expanded && (
                          <>
                            <p className="mt-0.5 text-[11px] text-slate-400">
                              {model.repo_id} · {model.architecture} ({model.active_params_b}B active / {model.total_params_b}B total)
                            </p>
                            {model.multimodal_gap_note && (
                              <p className="mt-0.5 text-[11px] text-amber-300/90">
                                {model.multimodal_gap_note}
                              </p>
                            )}
                          </>
                        )}
                      </div>
                    </div>
                  </td>
                  <td className="py-2.5 pr-2 font-medium text-slate-300 tabular-nums">
                    ~{model.total_weight_gib.toFixed(1)} GB
                  </td>
                  <td className="py-2.5 pr-2 text-slate-300">
                    <span className="rounded bg-slate-800/70 px-1.5 py-0.5 text-[11px]">
                      {model.requirements}
                    </span>
                  </td>
                  <td className="rounded-r-lg py-2.5 pr-2.5 text-right">
                    <span
                      className={`inline-flex items-center gap-1.5 text-[11px] font-semibold ${
                        isServing
                          ? "text-emerald-300"
                          : isPreview
                            ? "text-sky-300"
                            : isReady
                              ? "text-emerald-300"
                              : "text-slate-400"
                      }`}
                    >
                      <span
                        className={`h-2 w-2 rounded-full ${
                          isServing
                            ? "bg-emerald-400 shadow-[0_0_8px_#34D399]"
                            : isPreview
                              ? "bg-sky-400 shadow-[0_0_8px_#38BDF8]"
                              : isReady
                                ? "bg-emerald-400"
                                : "bg-slate-500"
                        }`}
                      />
                      {model.status}
                    </span>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {!expanded && models.length > visibleModels.length && (
        <p className="mt-2.5 text-center text-[11px] text-slate-500">
          Click any model row or change Plan Preview Budget to preview VRAM / RAM / NVMe allocation only (does not change or reload the running backend)
        </p>
      )}
    </section>
  );
}
