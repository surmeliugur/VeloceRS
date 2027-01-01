import { useState } from "react";
import { BarChart3 } from "lucide-react";
import type { TelemetryPoint } from "../types/api";
import { useI18n } from "../lib/i18n";

interface PerformanceMonitorProps {
  history: TelemetryPoint[];
}

function buildPolyline(
  points: Array<{ x: number; y: number }>
): string {
  if (points.length === 0) return "";
  if (points.length === 1) {
    return `M ${points[0].x.toFixed(1)} ${points[0].y.toFixed(1)}`;
  }
  let d = `M ${points[0].x.toFixed(1)} ${points[0].y.toFixed(1)}`;
  for (let i = 0; i < points.length - 1; i++) {
    const p0 = points[i];
    const p1 = points[i + 1];
    const cx = ((p0.x + p1.x) / 2).toFixed(1);
    d += ` C ${cx} ${p0.y.toFixed(1)}, ${cx} ${p1.y.toFixed(1)}, ${p1.x.toFixed(1)} ${p1.y.toFixed(1)}`;
  }
  return d;
}

export function PerformanceMonitor({ history }: PerformanceMonitorProps) {
  const { t } = useI18n();
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const width = 560;
  const height = 172;
  const padLeft = 36;
  const padRight = 14;
  const padTop = 14;
  const padBottom = 24;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  const samples: TelemetryPoint[] =
    history.length > 0
      ? history
      : [
          {
            time_label: "--:--:--",
            gpu_pct: 0,
            ram_pct: 0,
            nvme_pct: 0,
            tokens_per_sec: 0,
          },
        ];

  const maxTps = Math.max(
    40,
    ...samples.map((s) => s.tokens_per_sec)
  );

  const xAt = (idx: number) =>
    samples.length <= 1
      ? padLeft + plotW / 2
      : padLeft + (idx / (samples.length - 1)) * plotW;

  const yPct = (pct: number) =>
    padTop + plotH - (Math.max(0, Math.min(100, pct)) / 100) * plotH;

  const yTps = (tps: number) =>
    padTop + plotH - (Math.max(0, Math.min(maxTps, tps)) / maxTps) * plotH;

  const gpuPts = samples.map((s, i) => ({ x: xAt(i), y: yPct(s.gpu_pct) }));
  const ramPts = samples.map((s, i) => ({ x: xAt(i), y: yPct(s.ram_pct) }));
  const nvmePts = samples.map((s, i) => ({ x: xAt(i), y: yPct(s.nvme_pct) }));
  const tpsPts = samples.map((s, i) => ({
    x: xAt(i),
    y: yTps(s.tokens_per_sec),
  }));

  const gpuPath = buildPolyline(gpuPts);
  const ramPath = buildPolyline(ramPts);
  const nvmePath = buildPolyline(nvmePts);
  const tpsPath = buildPolyline(tpsPts);

  const areaPath =
    gpuPts.length > 1
      ? `${gpuPath} L ${gpuPts[gpuPts.length - 1].x.toFixed(1)} ${(padTop + plotH).toFixed(1)} L ${gpuPts[0].x.toFixed(1)} ${(padTop + plotH).toFixed(1)} Z`
      : "";

  const xLabelIndices =
    samples.length <= 5
      ? samples.map((_, i) => i)
      : [
          0,
          Math.floor(samples.length * 0.25),
          Math.floor(samples.length * 0.5),
          Math.floor(samples.length * 0.75),
          samples.length - 1,
        ];

  const hovered =
    hoverIdx != null && hoverIdx < samples.length ? samples[hoverIdx] : null;

  return (
    <section className="veloce-panel flex flex-col justify-between rounded-2xl p-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <BarChart3 className="h-4.5 w-4.5 text-sky-400" />
          <h3 className="text-[15px] font-semibold text-slate-100">
            {t("perf.title")}
          </h3>
        </div>

        {/* Series Legend */}
        <div className="flex flex-wrap items-center gap-3 text-[11px] text-slate-300">
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-sky-400" />
            {t("perf.gpuUsage")}
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-emerald-400" />
            {t("perf.ramUsage")}
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-orange-400" />
            {t("perf.nvme")}
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-violet-400" />
            {t("perf.tokensPerSec")}
          </span>
          <span className="rounded-md border border-slate-700/70 bg-slate-900/90 px-2 py-0.5 text-[10px] text-slate-400">
            {t("perf.livePts", { count: samples.length })}
          </span>
        </div>
      </div>

      <div className="relative mt-3 w-full">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="h-44 w-full select-none"
          onMouseLeave={() => setHoverIdx(null)}
        >
          <defs>
            <linearGradient id="perfGpuArea" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#38BDF8" stopOpacity="0.18" />
              <stop offset="100%" stopColor="#38BDF8" stopOpacity="0.0" />
            </linearGradient>
          </defs>

          {/* Horizontal gridlines + Y labels */}
          {[0, 25, 50, 75, 100].map((tick) => {
            const y = yPct(tick);
            return (
              <g key={tick}>
                <line
                  x1={padLeft}
                  y1={y}
                  x2={width - padRight}
                  y2={y}
                  stroke="rgba(148, 163, 184, 0.12)"
                  strokeDasharray={tick === 0 ? undefined : "3 3"}
                />
                <text
                  x={padLeft - 6}
                  y={y + 3}
                  textAnchor="end"
                  className="fill-slate-500 text-[9px]"
                >
                  {tick}%
                </text>
              </g>
            );
          })}

          {areaPath && <path d={areaPath} fill="url(#perfGpuArea)" />}

          {/* Series Lines */}
          <path
            d={gpuPath}
            fill="none"
            stroke="#38BDF8"
            strokeWidth="2.2"
            style={{ filter: "drop-shadow(0 0 4px rgba(56,189,248,0.5))" }}
          />
          <path
            d={ramPath}
            fill="none"
            stroke="#34D399"
            strokeWidth="2"
            style={{ filter: "drop-shadow(0 0 4px rgba(52,211,153,0.45))" }}
          />
          <path
            d={nvmePath}
            fill="none"
            stroke="#FB923C"
            strokeWidth="1.9"
            style={{ filter: "drop-shadow(0 0 4px rgba(251,146,60,0.45))" }}
          />
          <path
            d={tpsPath}
            fill="none"
            stroke="#A78BFA"
            strokeWidth="1.8"
            strokeDasharray="4 2"
          />

          {/* Hover vertical line & dots */}
          {hoverIdx != null && hoverIdx < samples.length && (
            <g>
              <line
                x1={xAt(hoverIdx)}
                y1={padTop}
                x2={xAt(hoverIdx)}
                y2={padTop + plotH}
                stroke="rgba(148,163,184,0.35)"
                strokeDasharray="2 2"
              />
              <circle cx={gpuPts[hoverIdx].x} cy={gpuPts[hoverIdx].y} r="3.5" fill="#38BDF8" />
              <circle cx={ramPts[hoverIdx].x} cy={ramPts[hoverIdx].y} r="3.5" fill="#34D399" />
              <circle cx={nvmePts[hoverIdx].x} cy={nvmePts[hoverIdx].y} r="3.5" fill="#FB923C" />
              <circle cx={tpsPts[hoverIdx].x} cy={tpsPts[hoverIdx].y} r="3.5" fill="#A78BFA" />
            </g>
          )}

          {/* Invisible hit zones for hover */}
          {samples.map((_, idx) => {
            const sliceW = plotW / Math.max(1, samples.length);
            return (
              <rect
                key={idx}
                x={Math.max(padLeft, xAt(idx) - sliceW / 2)}
                y={padTop}
                width={Math.max(8, sliceW)}
                height={plotH}
                fill="transparent"
                onMouseEnter={() => setHoverIdx(idx)}
              />
            );
          })}

          {/* X-axis labels */}
          {xLabelIndices.map((idx) => (
            <text
              key={`${idx}-${samples[idx].time_label}`}
              x={xAt(idx)}
              y={height - 6}
              textAnchor="middle"
              className="fill-slate-500 text-[9px] tabular-nums"
            >
              {samples[idx].time_label.slice(0, 5)}
            </text>
          ))}
        </svg>

        {hovered && (
          <div className="pointer-events-none absolute top-2 right-2 rounded-lg border border-sky-400/30 bg-slate-950/95 px-2.5 py-1.5 text-[11px] shadow-lg backdrop-blur">
            <p className="font-semibold text-slate-300 tabular-nums">
              {hovered.time_label}
            </p>
            <div className="mt-0.5 grid grid-cols-2 gap-x-3 gap-y-0.5 tabular-nums">
              <span className="text-sky-300">GPU: {hovered.gpu_pct.toFixed(1)}%</span>
              <span className="text-emerald-300">RAM: {hovered.ram_pct.toFixed(1)}%</span>
              <span className="text-orange-300">NVMe: {hovered.nvme_pct.toFixed(1)}%</span>
              <span className="text-violet-300">
                {hovered.tokens_per_sec.toFixed(1)} t/s
              </span>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
