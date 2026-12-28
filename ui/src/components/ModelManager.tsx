import { Box, Check, Cpu, HardDrive, Wrench } from "lucide-react";
import type { CatalogModelItem, ModelsResponse } from "../types/api";

interface ModelManagerProps {
  data: ModelsResponse | null;
  selecting: boolean;
  onSelectModel: (modelId: string, nvmeQuotaGb?: number) => void;
  expanded?: boolean;
}

const QUOTA_PRESETS = [50, 100, 200, 400];

export function ModelManager({
  data,
  selecting,
  onSelectModel,
  expanded = false,
}: ModelManagerProps) {
  const models: CatalogModelItem[] = data?.models ?? [];
  const visibleModels = expanded ? models : models.slice(0, 6);
  const currentQuota = data?.nvme_quota_gb ?? 200;
  const activeSelectedId =
    models.find((m) => m.is_selected)?.id ?? data?.selected_model ?? "";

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

        {/* NVMe Virtual RAM Quota Selector */}
        <div className="flex items-center gap-1.5">
          <span className="hidden items-center gap-1 text-[11px] text-slate-400 sm:inline-flex">
            <HardDrive className="h-3 w-3 text-orange-400" />
            NVMe Quota:
          </span>
          <div className="flex rounded-lg border border-sky-400/20 bg-slate-900/90 p-0.5">
            {QUOTA_PRESETS.map((gb) => {
              const active = currentQuota === gb;
              return (
                <button
                  key={gb}
                  type="button"
                  disabled={selecting}
                  onClick={() => onSelectModel(activeSelectedId || "qwen3-30b-a3b", gb)}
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
              const selected = model.is_selected;
              const isReady = model.status === "Ready" || selected;
              return (
                <tr
                  key={model.id}
                  onClick={() => onSelectModel(model.id, currentQuota)}
                  className={`cursor-pointer transition-all ${
                    selected
                      ? "bg-sky-500/12 shadow-[inset_0_0_0_1px_rgba(56,189,248,0.45)]"
                      : "hover:bg-slate-800/45"
                  }`}
                >
                  <td className="rounded-l-lg py-2.5 pl-2.5 pr-2">
                    <div className="flex items-center gap-2">
                      <span
                        className={`flex h-5 w-5 shrink-0 items-center justify-center rounded border ${
                          selected
                            ? "border-sky-400 bg-sky-500/25 text-sky-300"
                            : "border-slate-700 bg-slate-900 text-slate-500"
                        }`}
                      >
                        {selected ? (
                          <Check className="h-3 w-3" />
                        ) : (
                          <Cpu className="h-3 w-3" />
                        )}
                      </span>
                      <div className="min-w-0">
                        <div className="flex items-center gap-1.5">
                          <span
                            className={`truncate font-semibold ${
                              selected ? "text-white" : "text-slate-200"
                            }`}
                          >
                            {model.name}
                          </span>
                          {model.supports_tool_calling && (
                            <span
                              title="Tool / Function Calling Supported"
                              className="text-sky-400/75"
                            >
                              <Wrench className="h-3 w-3" />
                            </span>
                          )}
                        </div>
                        {expanded && (
                          <p className="mt-0.5 text-[11px] text-slate-400">
                            {model.repo_id} · {model.architecture} ({model.active_params_b}B active / {model.total_params_b}B total)
                          </p>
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
                        selected
                          ? "text-sky-300"
                          : isReady
                            ? "text-emerald-300"
                            : "text-slate-400"
                      }`}
                    >
                      <span
                        className={`h-2 w-2 rounded-full ${
                          selected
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
          Click any model row to inspect its live VRAM / RAM / NVMe layer plan above
        </p>
      )}
    </section>
  );
}
