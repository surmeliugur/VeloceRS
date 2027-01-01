import { useState } from "react";
import {
  ArrowUpDown,
  CheckCircle2,
  Cpu,
  HardDrive,
  Layers,
  MemoryStick,
  ShieldCheck,
  AlertTriangle,
} from "lucide-react";
import type {
  LayerStripCell,
  MemoryArchitectureResponse,
  TelemetryResponse,
} from "../types/api";
import { formatBytes } from "../lib/api";
import { useI18n } from "../lib/i18n";
import { derivePreviewState, formatPoolBudgetBytes } from "../lib/preview";

interface MemoryArchitectureProps {
  data: MemoryArchitectureResponse | null;
  telemetry: TelemetryResponse | null;
  expanded?: boolean;
  onExpand?: () => void;
}

const TIER_STYLES = {
  vram: {
    cell: "bg-sky-400/90 hover:bg-sky-300 shadow-[0_0_8px_rgba(56,189,248,0.45)]",
    badge: "border-sky-400/35 bg-sky-500/15 text-sky-300",
    label: "GPU VRAM",
  },
  ram: {
    cell: "bg-emerald-400/90 hover:bg-emerald-300 shadow-[0_0_8px_rgba(52,211,153,0.4)]",
    badge: "border-emerald-400/35 bg-emerald-500/15 text-emerald-300",
    label: "System RAM",
  },
  nvme: {
    cell: "bg-orange-400/90 hover:bg-orange-300 shadow-[0_0_8px_rgba(251,146,60,0.4)]",
    badge: "border-orange-400/35 bg-orange-500/15 text-orange-300",
    label: "NVMe mmap",
  },
};

export function MemoryArchitecture({
  data,
  telemetry,
  expanded = false,
  onExpand,
}: MemoryArchitectureProps) {
  const { locale, t } = useI18n();
  const [hoveredCell, setHoveredCell] = useState<LayerStripCell | null>(null);

  const plan = data?.plan ?? null;
  const strip = data?.layer_strip ?? [];
  const pool = data?.pool_telemetry ?? telemetry?.pool_telemetry ?? null;
  const spillover = data?.spillover ?? telemetry?.spillover ?? null;
  const previewState = derivePreviewState(
    data,
    pool,
    telemetry?.nvme_quota_gb ?? 200,
    locale
  );

  const vramUsed = plan?.summary.vram_used_gib ?? 0;
  const vramBudget = plan?.summary.vram_budget_gib ?? telemetry?.gpu.total_gib ?? 0;
  const vramTotalHw = telemetry?.gpu.total_gib ?? vramBudget;

  const ramUsed = plan?.summary.ram_used_gib ?? 0;
  const ramBudget = plan?.summary.ram_budget_gib ?? telemetry?.ram.total_gib ?? 0;
  const ramTotalHw = telemetry?.ram.total_gib ?? ramBudget;

  const nvmeUsed = plan?.summary.nvme_used_gib ?? 0;
  const nvmeBudget = plan?.summary.nvme_budget_gib ?? previewState.previewBudgetGb;
  const nvmeTotalHw = telemetry?.nvme.total_gib ?? nvmeBudget;

  const previewBadgeLabel = plan
    ? previewState.previewDiffers
      ? previewState.budgetDiffers && !previewState.modelDiffers
        ? t("mem.previewBudgetBadge", {
            gb: previewState.previewBudgetGb,
            model: plan.model.name,
          })
        : t("mem.previewBadge", { model: plan.model.name })
      : t("mem.activePreviewBadge", { model: plan.model.name })
    : null;

  const vramCount = strip.filter((c) => c.tier === "vram").length;
  const ramCount = strip.filter((c) => c.tier === "ram").length;
  const nvmeCount = strip.filter((c) => c.tier === "nvme").length;

  const isOptimal = plan?.fit_status === "Optimal";
  const isTight = plan?.fit_status === "Tight";
  const orchestrationTitle = isOptimal
    ? t("mem.smartOrch")
    : isTight
      ? t("mem.tightOrch")
      : t("mem.cpuFallbackOrch");

  const rt = plan?.runtime_overhead;
  const kvTotal = rt ? rt.kv_cache_base_gib + rt.kv_cache_fragmentation_gib : 0;

  return (
    <section className="veloce-panel flex flex-col justify-between rounded-2xl p-5">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Layers className="h-4.5 w-4.5 text-sky-400" />
          <h3 className="text-[15px] font-semibold text-slate-100">
            {t("mem.title")}
          </h3>
          {previewBadgeLabel && (
            <span className="rounded-md border border-sky-400/25 bg-sky-500/10 px-2 py-0.5 text-[11px] font-medium text-sky-300">
              {previewBadgeLabel}
            </span>
          )}
          {previewState.previewDiffers && data?.active_served_model && (
            <span
              title="Running backend model (unaffected by plan preview)"
              className="rounded-md border border-emerald-400/25 bg-emerald-500/10 px-2 py-0.5 text-[11px] font-medium text-emerald-300"
            >
              {t("mem.servingBadge", { model: data.active_served_model })}
            </span>
          )}
          {previewState.activePoolBudgetBytes !== null && (
            <span
              title="Running backend pool working_set_budget_bytes (unaffected by Plan Preview Budget)"
              className="rounded-md border border-emerald-400/25 bg-emerald-500/10 px-2 py-0.5 text-[11px] font-medium text-emerald-300 tabular-nums"
            >
              {t("mem.activePoolBadge", {
                budget: formatPoolBudgetBytes(previewState.activePoolBudgetBytes),
              })}
            </span>
          )}
        </div>
        {!expanded && onExpand && (
          <button
            type="button"
            onClick={onExpand}
            className="text-xs font-medium text-sky-400 transition-colors hover:text-sky-300"
          >
            {t("mem.layerInspector")}
          </button>
        )}
      </div>

      {/* 3-Tier Visual Stack + Smart Orchestration */}
      <div className="mt-3.5 flex items-center gap-3">
        <div className="flex flex-1 flex-col items-stretch">
          {/* Tier 3: GPU VRAM */}
          <div className="relative overflow-hidden rounded-xl border border-sky-400/45 bg-gradient-to-r from-sky-950/80 via-sky-900/40 to-slate-900/75 px-3.5 py-2.5 shadow-[0_0_20px_-8px_rgba(56,189,248,0.55)]">
            <div className="flex items-center gap-3">
              <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-sky-400/35 bg-sky-500/15 text-sky-300">
                <Cpu className="h-4 w-4" />
              </div>
              <div className="min-w-0 flex-1">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-white">
                    GPU VRAM
                  </span>
                  <span className="text-[11px] font-semibold text-sky-300 tabular-nums">
                    {vramUsed.toFixed(2)} / {vramBudget.toFixed(1)} GiB
                  </span>
                </div>
                <p className="text-[11px] text-sky-200/75">
                  {t("mem.fastTier", { gb: vramTotalHw.toFixed(1) })}
                </p>
              </div>
            </div>
          </div>

          <div className="flex justify-center py-0.5 text-sky-400/80">
            <ArrowUpDown className="h-3.5 w-3.5" />
          </div>

          {/* Tier 2: System RAM */}
          <div className="relative overflow-hidden rounded-xl border border-emerald-400/45 bg-gradient-to-r from-emerald-950/75 via-emerald-900/35 to-slate-900/75 px-3.5 py-2.5 shadow-[0_0_20px_-8px_rgba(52,211,153,0.45)]">
            <div className="flex items-center gap-3">
              <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-emerald-400/35 bg-emerald-500/15 text-emerald-300">
                <MemoryStick className="h-4 w-4" />
              </div>
              <div className="min-w-0 flex-1">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-white">
                    System RAM
                  </span>
                  <span className="text-[11px] font-semibold text-emerald-300 tabular-nums">
                    {ramUsed.toFixed(2)} / {ramBudget.toFixed(1)} GiB
                  </span>
                </div>
                <p className="text-[11px] text-emerald-200/75">
                  {t("mem.balancedTier", { gb: ramTotalHw.toFixed(0) })}
                </p>
              </div>
            </div>
          </div>

          <div className="flex justify-center py-0.5 text-orange-400/80">
            <ArrowUpDown className="h-3.5 w-3.5" />
          </div>

          {/* Tier 1: NVMe SSD */}
          <div className="relative overflow-hidden rounded-xl border border-orange-400/45 bg-gradient-to-r from-orange-950/70 via-orange-900/30 to-slate-900/75 px-3.5 py-2.5 shadow-[0_0_20px_-8px_rgba(251,146,60,0.45)]">
            <div className="flex items-center gap-3">
              <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-orange-400/35 bg-orange-500/15 text-orange-300">
                <HardDrive className="h-4 w-4" />
              </div>
              <div className="min-w-0 flex-1">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-white">
                    NVMe SSD
                  </span>
                  <span className="text-[11px] font-semibold text-orange-300 tabular-nums">
                    {t("mem.gibPreview", {
                      used: nvmeUsed.toFixed(2),
                      budget: nvmeBudget.toFixed(0),
                    })}
                  </span>
                </div>
                <p className="text-[11px] text-orange-200/75">
                  {t("mem.highCapTier", { gb: nvmeTotalHw.toFixed(0) })}
                  {previewState.activePoolBudgetBytes !== null
                    ? ` · ${t("mem.activePoolInline", {
                        budget: formatPoolBudgetBytes(
                          previewState.activePoolBudgetBytes
                        ),
                      })}`
                    : ""}
                </p>
              </div>
            </div>
          </div>
        </div>

        {/* Curly brace SVG + Smart Orchestration Callout */}
        <div className="hidden items-center gap-2 sm:flex">
          <svg
            viewBox="0 0 24 148"
            className="h-36 w-5 shrink-0 text-slate-500/70"
            fill="none"
            aria-hidden="true"
          >
            <path
              d="M3 4 C14 4 12 20 12 42 L12 58 C12 68 18 74 22 74 C18 74 12 80 12 90 L12 106 C12 128 14 144 3 144"
              stroke="currentColor"
              strokeWidth="1.6"
              strokeLinecap="round"
            />
          </svg>
          <div className="flex w-28 flex-col items-center text-center">
            <div
              className={`flex h-10 w-10 items-center justify-center rounded-full border ${
                isOptimal
                  ? "border-emerald-400/50 bg-emerald-500/15 text-emerald-400 shadow-[0_0_16px_rgba(52,211,153,0.35)]"
                  : isTight
                    ? "border-amber-400/50 bg-amber-500/15 text-amber-400"
                    : "border-sky-400/50 bg-sky-500/15 text-sky-400"
              }`}
            >
              {isTight ? (
                <AlertTriangle className="h-5 w-5" />
              ) : (
                <CheckCircle2 className="h-5 w-5" />
              )}
            </div>
            <p
              className={`mt-2 text-xs font-bold leading-tight ${
                isOptimal
                  ? "text-emerald-300"
                  : isTight
                    ? "text-amber-300"
                    : "text-sky-300"
              }`}
            >
              {orchestrationTitle}
            </p>
            <p className="mt-1 text-[10px] leading-snug text-slate-400">
              {t("mem.orchSubtitle")}
            </p>
          </div>
        </div>
      </div>

      {/* SIGNATURE FEATURE: Interactive Layer Tier Strip (L0..LN) */}
      <div className="mt-4 rounded-xl border border-slate-700/50 bg-slate-950/60 p-3">
        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
          <span className="font-semibold text-slate-200">
            {t("mem.layerMap", { count: strip.length })}
          </span>
          <div className="flex items-center gap-3 text-slate-400 tabular-nums">
            <span className="flex items-center gap-1">
              <span className="h-2 w-2 rounded-xs bg-sky-400" />
              VRAM: {vramCount}
            </span>
            <span className="flex items-center gap-1">
              <span className="h-2 w-2 rounded-xs bg-emerald-400" />
              RAM: {ramCount}
            </span>
            <span className="flex items-center gap-1">
              <span className="h-2 w-2 rounded-xs bg-orange-400" />
              NVMe: {nvmeCount}
            </span>
          </div>
        </div>

        <div
          className="mt-2 grid gap-1"
          style={{
            gridTemplateColumns: `repeat(${Math.min(strip.length || 1, expanded ? 20 : 16)}, minmax(0, 1fr))`,
          }}
        >
          {strip.map((cell) => (
            <button
              key={cell.index}
              type="button"
              onMouseEnter={() => setHoveredCell(cell)}
              onFocus={() => setHoveredCell(cell)}
              onMouseLeave={() => setHoveredCell(null)}
              title={`${cell.label} · ${TIER_STYLES[cell.tier].label} · ${cell.role}`}
              className={`h-4 rounded-[3px] transition-transform hover:scale-110 focus:outline-none ${TIER_STYLES[cell.tier].cell}`}
              aria-label={`${cell.label} in ${cell.tier}: ${cell.role}`}
            />
          ))}
        </div>

        <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400">
          {hoveredCell ? (
            <span className="flex items-center gap-1.5 text-slate-200">
              <span
                className={`rounded border px-1.5 py-0.5 text-[10px] font-semibold ${TIER_STYLES[hoveredCell.tier].badge}`}
              >
                {hoveredCell.label} · {TIER_STYLES[hoveredCell.tier].label}
              </span>
              <span>{hoveredCell.role}</span>
            </span>
          ) : (
            <span>
              {t("mem.hoverHint")}
              {rt
                ? ` · ${t("mem.nonWeightOverhead", {
                    gib: (
                      rt.engine_runtime_overhead_gib +
                      rt.activations_and_scratch_gib +
                      kvTotal
                    ).toFixed(2),
                  })}`
                : ""}
            </span>
          )}
          {pool && (
            <span
              title="Process-wide Linux /proc/self/io read_bytes (includes readahead & concurrent process I/O); LRU quota is an application-level mmap working-set budget, not a hard physical RAM/disk cap."
              className="flex items-center gap-1 text-emerald-300"
            >
              <ShieldCheck className="h-3.5 w-3.5" />
              /proc/self/io: {formatBytes(pool.process_physical_read_bytes ?? pool.physical_nvme_read_bytes)} proc
            </span>
          )}
        </div>
      </div>

      {/* Full Inspector View (when navigated to Memory Arch page) */}
      {expanded && plan && (
        <div className="mt-5 space-y-4">
          {/* Runtime Memory Model cards */}
          {rt && (
            <div className="grid gap-3 sm:grid-cols-4">
              <div className="rounded-xl border border-slate-700/50 bg-slate-900/60 p-3">
                <p className="text-[11px] text-slate-400">{t("mem.engineRuntime")}</p>
                <p className="mt-1 text-base font-bold text-sky-300 tabular-nums">
                  {rt.engine_runtime_overhead_gib.toFixed(2)} GiB
                </p>
              </div>
              <div className="rounded-xl border border-slate-700/50 bg-slate-900/60 p-3">
                <p className="text-[11px] text-slate-400">{t("mem.activationsScratch")}</p>
                <p className="mt-1 text-base font-bold text-sky-300 tabular-nums">
                  {rt.activations_and_scratch_gib.toFixed(2)} GiB
                </p>
              </div>
              <div className="rounded-xl border border-slate-700/50 bg-slate-900/60 p-3">
                <p className="text-[11px] text-slate-400">
                  {t("mem.kvCache", {
                    ctx: plan.context_tokens.toLocaleString(),
                    seqs: rt.concurrent_seqs,
                  })}
                </p>
                <p className="mt-1 text-base font-bold text-emerald-300 tabular-nums">
                  {kvTotal.toFixed(2)} GiB
                </p>
                <p className="text-[10px] text-slate-500">
                  {t("mem.pagedAttnFrag", {
                    gib: rt.kv_cache_fragmentation_gib.toFixed(2),
                  })}
                </p>
              </div>
              <div className="rounded-xl border border-slate-700/50 bg-slate-900/60 p-3">
                <p className="text-[11px] text-slate-400">{t("mem.activeSpillover")}</p>
                <p className="mt-1 text-base font-bold text-orange-300 tabular-nums">
                  {spillover
                    ? formatBytes(spillover.nvme_spillover_bytes)
                    : `${plan.summary.nvme_used_gib.toFixed(2)} GiB (${t("mem.plannedSuffix")})`}
                </p>
                {spillover && (
                  <p className="text-[10px] text-slate-500">
                    {t("mem.layersStreamed", {
                      spill: spillover.spillover_layer_count,
                      total: spillover.total_layer_count,
                    })}
                  </p>
                )}
              </div>
            </div>
          )}

          {/* Detailed Layer Allocation Table */}
          <div className="overflow-hidden rounded-xl border border-slate-700/50 bg-slate-950/60">
            <div className="border-b border-slate-800 px-4 py-2.5 text-xs font-semibold text-slate-200">
              {t("mem.exactPlanTitle")}
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-900/80 text-[11px] text-slate-400">
                  <tr>
                    <th className="px-4 py-2.5 font-medium">{t("mem.colComponent")}</th>
                    <th className="px-4 py-2.5 font-medium">{t("mem.colTier")}</th>
                    <th className="px-4 py-2.5 font-medium text-right">{t("mem.colSize")}</th>
                    <th className="px-4 py-2.5 font-medium">{t("mem.colNotes")}</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {plan.layers.map((layer, idx) => {
                    const tierKey =
                      layer.tier === "Vram"
                        ? "vram"
                        : layer.tier === "Ram"
                          ? "ram"
                          : "nvme";
                    return (
                      <tr key={`${layer.layer_name}-${idx}`} className="hover:bg-slate-800/35">
                        <td className="px-4 py-2.5 font-medium text-slate-100">
                          {layer.layer_name}
                        </td>
                        <td className="px-4 py-2.5">
                          <span
                            className={`inline-flex rounded-md border px-2 py-0.5 text-[11px] font-semibold ${TIER_STYLES[tierKey].badge}`}
                          >
                            {TIER_STYLES[tierKey].label}
                          </span>
                        </td>
                        <td className="px-4 py-2.5 text-right font-semibold text-slate-200 tabular-nums">
                          {layer.size_gib.toFixed(2)}
                        </td>
                        <td className="px-4 py-2.5 text-slate-400">{layer.notes}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {plan.warnings.length > 0 && (
            <div className="space-y-1.5 rounded-xl border border-amber-500/25 bg-amber-500/8 p-3 text-xs text-amber-200">
              {plan.warnings.map((w, i) => (
                <p key={i} className="flex items-start gap-2">
                  <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-400" />
                  <span>{w}</span>
                </p>
              ))}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
