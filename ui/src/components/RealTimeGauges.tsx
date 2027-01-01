import { Activity, Clock, Zap } from "lucide-react";
import type { TelemetryResponse } from "../types/api";
import { useI18n } from "../lib/i18n";

interface RealTimeGaugesProps {
  telemetry: TelemetryResponse | null;
  connected: boolean;
}

interface ArcGaugeProps {
  label: string;
  sublabel: string;
  percent: number;
  strokeStart: string;
  strokeEnd: string;
  glowColor: string;
  idSuffix: string;
}

function ArcGauge({
  label,
  sublabel,
  percent,
  strokeStart,
  strokeEnd,
  glowColor,
  idSuffix,
}: ArcGaugeProps) {
  const clamped = Math.max(0, Math.min(100, percent));
  // 235-degree horseshoe arc matching the mockup gauges
  const radius = 44;
  const cx = 56;
  const cy = 56;
  const startAngle = 152;
  const sweepAngle = 236;
  const endAngle = startAngle + sweepAngle;

  const toRad = (deg: number) => (deg * Math.PI) / 180;
  const pointOnCircle = (deg: number) => ({
    x: cx + radius * Math.cos(toRad(deg)),
    y: cy + radius * Math.sin(toRad(deg)),
  });

  const describeArc = (fromDeg: number, toDeg: number) => {
    const start = pointOnCircle(fromDeg);
    const end = pointOnCircle(toDeg);
    const largeArc = toDeg - fromDeg > 180 ? 1 : 0;
    return `M ${start.x.toFixed(2)} ${start.y.toFixed(2)} A ${radius} ${radius} 0 ${largeArc} 1 ${end.x.toFixed(2)} ${end.y.toFixed(2)}`;
  };

  const trackPath = describeArc(startAngle, endAngle);
  const activeSweep = (sweepAngle * clamped) / 100;
  const valuePath =
    activeSweep > 0.5 ? describeArc(startAngle, startAngle + activeSweep) : "";

  return (
    <div className="flex flex-col items-center">
      <div className="relative h-28 w-28">
        <svg viewBox="0 0 112 112" className="h-full w-full overflow-visible">
          <defs>
            <linearGradient
              id={`gaugeGrad_${idSuffix}`}
              x1="0%"
              y1="100%"
              x2="100%"
              y2="0%"
            >
              <stop offset="0%" stopColor={strokeStart} />
              <stop offset="100%" stopColor={strokeEnd} />
            </linearGradient>
          </defs>
          {/* Track */}
          <path
            d={trackPath}
            fill="none"
            stroke="rgba(51, 65, 85, 0.55)"
            strokeWidth="9.5"
            strokeLinecap="round"
          />
          {/* Value arc */}
          {valuePath && (
            <path
              d={valuePath}
              fill="none"
              stroke={`url(#gaugeGrad_${idSuffix})`}
              strokeWidth="9.5"
              strokeLinecap="round"
              style={{
                filter: `drop-shadow(0 0 6px ${glowColor})`,
                transition: "all 450ms ease",
              }}
            />
          )}
        </svg>
        <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center pt-1">
          <span className="text-xl font-bold tracking-tight text-white tabular-nums">
            {Math.round(clamped)}%
          </span>
        </div>
      </div>
      <span className="-mt-2 text-xs font-semibold text-slate-200">{label}</span>
      <span className="mt-0.5 text-[11px] text-slate-400 tabular-nums">
        {sublabel}
      </span>
    </div>
  );
}

export function RealTimeGauges({ telemetry, connected }: RealTimeGaugesProps) {
  const { t } = useI18n();
  const gpuPct = telemetry?.gpu.usage_pct ?? 0;
  const gpuSub = telemetry?.gpu.available
    ? `(${telemetry.gpu.used_gib.toFixed(1)} / ${telemetry.gpu.total_gib.toFixed(1)} GB)`
    : t("gauges.cpuFallback");

  const ramPct = telemetry?.ram.usage_pct ?? 0;
  const ramSub = telemetry
    ? `(${telemetry.ram.used_gib.toFixed(1)} / ${telemetry.ram.total_gib.toFixed(1)} GB)`
    : "(—)";

  const nvmePct = telemetry?.nvme.usage_pct ?? 0;
  const nvmeSub = telemetry
    ? `(${telemetry.nvme.used_gib.toFixed(0)} / ${telemetry.nvme.total_gib.toFixed(0)} GB)`
    : "(—)";

  const tps = telemetry?.inference.tokens_per_sec ?? 0;
  const totalTokens = telemetry?.inference.total_tokens ?? 0;
  const totalRequests = telemetry?.inference.total_requests ?? 0;

  return (
    <section className="veloce-panel flex flex-col justify-between rounded-2xl p-5">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Activity className="h-4.5 w-4.5 text-sky-400" />
          <h3 className="text-[15px] font-semibold text-slate-100">
            {t("gauges.title")}
          </h3>
        </div>
        <div className="flex items-center gap-1.5 rounded-full border border-emerald-400/20 bg-emerald-500/10 px-2.5 py-0.5 text-xs font-medium">
          <span
            className={`h-2 w-2 rounded-full ${
              connected
                ? "animate-pulse-soft bg-emerald-400 shadow-[0_0_8px_#34D399]"
                : "bg-amber-400"
            }`}
          />
          <span className={connected ? "text-emerald-300" : "text-amber-300"}>
            {connected ? t("gauges.live") : t("gauges.reconnecting")}
          </span>
        </div>
      </div>

      <div className="mt-4 flex flex-wrap items-center justify-between gap-4">
        {/* 3 Semi-circular Gauges */}
        <div className="grid flex-1 grid-cols-3 gap-2">
          <ArcGauge
            label={t("gauges.gpuVram")}
            sublabel={gpuSub}
            percent={gpuPct}
            strokeStart="#0284C7"
            strokeEnd="#38BDF8"
            glowColor="rgba(56, 189, 248, 0.45)"
            idSuffix="gpu"
          />
          <ArcGauge
            label={t("gauges.ram")}
            sublabel={ramSub}
            percent={ramPct}
            strokeStart="#059669"
            strokeEnd="#34D399"
            glowColor="rgba(52, 211, 153, 0.45)"
            idSuffix="ram"
          />
          <ArcGauge
            label={t("gauges.nvme")}
            sublabel={nvmeSub}
            percent={nvmePct}
            strokeStart="#EA580C"
            strokeEnd="#FB923C"
            glowColor="rgba(251, 146, 60, 0.45)"
            idSuffix="nvme"
          />
        </div>

        {/* Vertical divider */}
        <div className="hidden h-24 w-px bg-slate-700/60 sm:block" />

        {/* Live Inference Metrics */}
        <div className="flex min-w-[140px] flex-row justify-around gap-5 sm:flex-col sm:justify-center">
          <div>
            <div className="flex items-center gap-1.5 text-xs text-slate-400">
              <Zap className="h-3.5 w-3.5 text-amber-400" />
              <span>{t("gauges.tokensPerSec")}</span>
            </div>
            <p className="mt-1 text-xl font-bold tracking-tight text-white tabular-nums">
              {tps > 0 ? `${tps.toFixed(1)} t/s` : "0.0 t/s"}
            </p>
          </div>

          <div>
            <div className="flex items-center gap-1.5 text-xs text-slate-400">
              <Clock className="h-3.5 w-3.5 text-sky-400" />
              <span>{t("gauges.totalTokens")}</span>
            </div>
            <p className="mt-1 text-xl font-bold tracking-tight text-white tabular-nums">
              {totalTokens.toLocaleString()}
            </p>
            <p className="text-[11px] text-slate-500 tabular-nums">
              {totalRequests}{" "}
              {totalRequests === 1
                ? t("gauges.requestSingular")
                : t("gauges.requestPlural")}
            </p>
          </div>
        </div>
      </div>
    </section>
  );
}
