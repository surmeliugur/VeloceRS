import { Cpu, Globe, HardDrive, Loader2, MemoryStick } from "lucide-react";
import type { TelemetryResponse } from "../types/api";
import { useI18n } from "../lib/i18n";

interface TopHardwareBarProps {
  telemetry: TelemetryResponse | null;
}

function shortGpuName(raw: string): string {
  return raw
    .replace(/^NVIDIA\s+GeForce\s+/i, "")
    .replace(/\s+Laptop\s+GPU$/i, "")
    .trim();
}

export function TopHardwareBar({ telemetry }: TopHardwareBarProps) {
  const { locale, setLocale, t } = useI18n();
  const gpuPct = telemetry?.gpu.usage_pct ?? 0;
  const gpuTotal = telemetry?.gpu.total_gib ?? 0;
  const gpuTitle = telemetry?.gpu.available
    ? `GPU (${shortGpuName(telemetry.gpu.name)})`
    : t("header.gpuCpuMode");

  const ramPct = telemetry?.ram.usage_pct ?? 0;
  const ramTotal = telemetry?.ram.total_gib ?? 0;

  const nvmePct = telemetry?.nvme.usage_pct ?? 0;
  const nvmeTotal = telemetry?.nvme.total_gib ?? 0;

  const backendLabel = telemetry?.backend ?? "connecting";
  const servedModel = telemetry?.active_served_model ?? telemetry?.active_model;
  const loadState = telemetry?.model_load_status;

  return (
    <header className="flex flex-wrap items-center justify-between gap-4 pb-1">
      <div>
        <div className="flex flex-wrap items-center gap-2.5">
          <h2 className="text-2xl font-bold tracking-tight text-white">
            {t("header.title")}
          </h2>
          <span className="rounded-full border border-sky-400/30 bg-sky-500/10 px-2.5 py-0.5 text-[11px] font-semibold tracking-wide text-sky-300 uppercase">
            {backendLabel}
          </span>
          {servedModel && (
            <span
              title={t("header.servingTooltip")}
              className="rounded-full border border-emerald-400/30 bg-emerald-500/10 px-2.5 py-0.5 text-[11px] font-medium text-emerald-300"
            >
              {t("header.serving", { model: servedModel })}
            </span>
          )}
          {loadState?.status === "loading" && (
            <span className="inline-flex items-center gap-1 rounded-full border border-amber-400/35 bg-amber-500/15 px-2.5 py-0.5 text-[11px] font-medium text-amber-200">
              <Loader2 className="h-3 w-3 animate-spin" />
              {t("header.loadingModel", { model: loadState.target_model })}
            </span>
          )}
          {/* EN | TR instant toggle */}
          <div
            className="inline-flex items-center gap-0.5 rounded-full border border-sky-400/25 bg-slate-900/90 p-0.5 text-[10px] font-semibold"
            role="group"
            aria-label={t("header.langLabel")}
          >
            <Globe className="ml-1.5 mr-0.5 h-3 w-3 text-slate-400" />
            {(["en", "tr"] as const).map((code) => (
              <button
                key={code}
                type="button"
                onClick={() => setLocale(code)}
                className={`rounded-full px-2 py-0.5 uppercase transition-colors ${
                  locale === code
                    ? "bg-sky-500/30 text-sky-100"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {code}
              </button>
            ))}
          </div>
        </div>
        <p className="mt-0.5 text-sm text-slate-400">
          {t("header.subtitle")}
        </p>
      </div>

      {/* 3 Compact Hardware Pills */}
      <div className="flex flex-wrap items-center gap-3">
        {/* GPU Pill */}
        <div className="veloce-pill flex min-w-[186px] items-center gap-3 rounded-xl px-3.5 py-2.5">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-sky-400/25 bg-sky-500/10 text-sky-400">
            <Cpu className="h-4.5 w-4.5" />
          </div>
          <div className="min-w-0 flex-1">
            <p className="truncate text-[11px] font-medium text-slate-400">
              {gpuTitle}
            </p>
            <p className="text-xs font-semibold text-slate-100">
              {telemetry?.gpu.available
                ? `${gpuTotal.toFixed(1)} GB VRAM`
                : t("header.noCudaGpu")}
            </p>
            <div className="mt-1.5 flex items-center gap-2">
              <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-slate-800">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-sky-500 to-emerald-400 transition-all duration-500"
                  style={{ width: `${Math.min(100, Math.max(0, gpuPct))}%` }}
                />
              </div>
              <span className="text-[11px] font-semibold text-slate-300 tabular-nums">
                {Math.round(gpuPct)}%
              </span>
            </div>
          </div>
        </div>

        {/* System RAM Pill */}
        <div className="veloce-pill flex min-w-[172px] items-center gap-3 rounded-xl px-3.5 py-2.5">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-emerald-400/25 bg-emerald-500/10 text-emerald-400">
            <MemoryStick className="h-4.5 w-4.5" />
          </div>
          <div className="min-w-0 flex-1">
            <p className="truncate text-[11px] font-medium text-slate-400">
              {t("header.systemRam")}
            </p>
            <p className="text-xs font-semibold text-slate-100">
              {ramTotal > 0 ? `${ramTotal.toFixed(1)} GB` : "—"}
            </p>
            <div className="mt-1.5 flex items-center gap-2">
              <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-slate-800">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-emerald-500 to-teal-300 transition-all duration-500"
                  style={{ width: `${Math.min(100, Math.max(0, ramPct))}%` }}
                />
              </div>
              <span className="text-[11px] font-semibold text-slate-300 tabular-nums">
                {Math.round(ramPct)}%
              </span>
            </div>
          </div>
        </div>

        {/* NVMe SSD Pill */}
        <div className="veloce-pill flex min-w-[172px] items-center gap-3 rounded-xl px-3.5 py-2.5">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-orange-400/25 bg-orange-500/10 text-orange-400">
            <HardDrive className="h-4.5 w-4.5" />
          </div>
          <div className="min-w-0 flex-1">
            <p className="truncate text-[11px] font-medium text-slate-400">
              {t("header.nvmeSsd")}
            </p>
            <p className="text-xs font-semibold text-slate-100">
              {nvmeTotal > 0 ? `${nvmeTotal.toFixed(0)} GB` : "—"}
            </p>
            <div className="mt-1.5 flex items-center gap-2">
              <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-slate-800">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-sky-500 to-orange-400 transition-all duration-500"
                  style={{ width: `${Math.min(100, Math.max(0, nvmePct))}%` }}
                />
              </div>
              <span className="text-[11px] font-semibold text-slate-300 tabular-nums">
                {Math.round(nvmePct)}%
              </span>
            </div>
          </div>
        </div>
      </div>
    </header>
  );
}
