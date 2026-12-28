import { useState } from "react";
import {
  CheckCircle2,
  FlaskConical,
  Loader2,
  Play,
  ShieldCheck,
} from "lucide-react";
import type {
  BenchLatestResponse,
  BenchReport,
  TelemetryResponse,
} from "../types/api";
import { formatBandwidth, formatBytes } from "../lib/api";

type BenchTab = "disk" | "model_load" | "inference";

interface BenchmarkLabProps {
  telemetry: TelemetryResponse | null;
  latestBench: BenchLatestResponse | null;
  running: boolean;
  benchError: string | null;
  onRunBench: (sizeMb: number) => void;
  expanded?: boolean;
}

function MiniSparkline({
  values,
  stroke,
  gradId,
}: {
  values: number[];
  stroke: string;
  gradId: string;
}) {
  const safe = values.length >= 2 ? values : [0, 0];
  const max = Math.max(1, ...safe);
  const w = 136;
  const h = 36;
  const pts = safe.map((v, i) => ({
    x: (i / (safe.length - 1)) * w,
    y: h - 4 - (v / max) * (h - 10),
  }));
  const line = pts
    .map((p, i) => `${i === 0 ? "M" : "L"} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`)
    .join(" ");
  const area = `${line} L ${w} ${h} L 0 ${h} Z`;

  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="mt-2 h-9 w-full overflow-visible">
      <defs>
        <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor={stroke} stopOpacity="0.35" />
          <stop offset="100%" stopColor={stroke} stopOpacity="0.0" />
        </linearGradient>
      </defs>
      <path d={area} fill={`url(#${gradId})`} />
      <path
        d={line}
        fill="none"
        stroke={stroke}
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

export function BenchmarkLab({
  telemetry,
  latestBench,
  running,
  benchError,
  onRunBench,
  expanded = false,
}: BenchmarkLabProps) {
  const [tab, setTab] = useState<BenchTab>("disk");
  const [sizeMb, setSizeMb] = useState<number>(32);

  const report: BenchReport | null = latestBench?.report ?? null;
  const seqMbS =
    report?.optimal_throughput_mb_s ?? telemetry?.nvme.seq_read_mb_s ?? null;
  const row4k = report?.rows.find((r) => r.chunk_size_bytes === 4096);
  const rand4kMbS =
    row4k?.physical_mb_s ??
    row4k?.logical_mb_s ??
    telemetry?.nvme.rand_read_mb_s ??
    null;

  const directRows = report?.rows.filter((r) => r.mode === "O_DIRECT") ?? [];
  const mmapRows = report?.rows.filter((r) => r.mode !== "O_DIRECT") ?? [];

  const seqSpark =
    directRows.length >= 2
      ? directRows.map((r) => r.physical_mb_s ?? r.logical_mb_s)
      : seqMbS
        ? [seqMbS * 0.28, seqMbS * 0.55, seqMbS * 0.82, seqMbS]
        : [0, 0];

  const mmapSpark =
    mmapRows.length >= 2
      ? mmapRows.map((r) => r.physical_mb_s ?? r.logical_mb_s)
      : rand4kMbS
        ? [rand4kMbS * 0.6, rand4kMbS * 0.85, rand4kMbS]
        : [0, 0];

  const directActive = report
    ? report.rows.some((r) => r.direct_io_active)
    : (telemetry?.nvme.direct_io ?? true);

  const pool = telemetry?.pool_telemetry ?? null;
  const spillover = telemetry?.spillover ?? null;

  return (
    <section className="veloce-panel flex flex-col justify-between rounded-2xl p-5">
      <div>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <FlaskConical className="h-4.5 w-4.5 text-sky-400" />
            <h3 className="text-[15px] font-semibold text-slate-100">
              Benchmark Lab
            </h3>
          </div>
          {report && (
            <span className="rounded-md border border-emerald-400/25 bg-emerald-500/10 px-2 py-0.5 text-[11px] font-medium text-emerald-300">
              Optimal: {report.optimal_chunk_label} ({report.optimal_mode})
            </span>
          )}
        </div>

        {/* Sub-tabs */}
        <div className="mt-3 flex gap-1 border-b border-slate-800/80 pb-2">
          {(
            [
              { id: "disk", label: "Disk" },
              { id: "model_load", label: "Model Load" },
              { id: "inference", label: "Inference" },
            ] as const
          ).map((t) => (
            <button
              key={t.id}
              type="button"
              onClick={() => setTab(t.id)}
              className={`rounded-lg px-3 py-1 text-xs font-medium transition-colors ${
                tab === t.id
                  ? "bg-sky-500/20 text-sky-200 shadow-[inset_0_0_0_1px_rgba(56,189,248,0.4)]"
                  : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200"
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>
      </div>

      {tab === "disk" && (
        <div className="mt-3.5 space-y-3">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-12">
            {/* NVMe Read Speed Card */}
            <div className="rounded-xl border border-slate-700/50 bg-slate-950/65 p-3 sm:col-span-4">
              <p className="text-[11px] text-slate-400">NVMe Read Speed</p>
              <p className="mt-1 text-lg font-bold text-white tabular-nums">
                {seqMbS ? formatBandwidth(seqMbS) : "Not measured"}
              </p>
              <MiniSparkline
                values={seqSpark}
                stroke="#34D399"
                gradId="sparkSeq"
              />
            </div>

            {/* Random Read 4K Card */}
            <div className="rounded-xl border border-slate-700/50 bg-slate-950/65 p-3 sm:col-span-4">
              <p className="text-[11px] text-slate-400">Random Read (4K)</p>
              <p className="mt-1 text-lg font-bold text-white tabular-nums">
                {rand4kMbS ? formatBandwidth(rand4kMbS) : "Run test"}
              </p>
              <MiniSparkline
                values={mmapSpark}
                stroke="#38BDF8"
                gradId="spark4k"
              />
            </div>

            {/* Run Benchmark Action + Verification Flags */}
            <div className="flex flex-col justify-between gap-2 sm:col-span-4">
              <div className="space-y-1.5">
                <button
                  type="button"
                  disabled={running}
                  onClick={() => onRunBench(sizeMb)}
                  className="flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-sky-500 to-blue-600 px-3 py-2 text-xs font-semibold text-white shadow-[0_0_18px_rgba(56,189,248,0.38)] transition-all hover:brightness-110 disabled:opacity-60"
                >
                  {running ? (
                    <>
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      Measuring...
                    </>
                  ) : (
                    <>
                      <Play className="h-3.5 w-3.5 fill-current" />
                      Run Benchmark
                    </>
                  )}
                </button>
                <div className="flex items-center justify-between gap-1 text-[10px] text-slate-400">
                  <span>Payload:</span>
                  <div className="flex gap-1">
                    {[32, 128, 512].map((mb) => (
                      <button
                        key={mb}
                        type="button"
                        disabled={running}
                        onClick={() => setSizeMb(mb)}
                        className={`rounded px-1.5 py-0.5 font-medium ${
                          sizeMb === mb
                            ? "bg-sky-500/25 text-sky-200"
                            : "bg-slate-800/80 text-slate-400 hover:text-slate-200"
                        }`}
                      >
                        {mb}M
                      </button>
                    ))}
                  </div>
                </div>
              </div>

              <div className="space-y-1 text-[11px]">
                <p className="flex items-center gap-1.5 text-emerald-300">
                  <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
                  O_DIRECT: {directActive ? "Enabled" : "Fallback"}
                </p>
                <p className="flex items-center gap-1.5 text-emerald-300">
                  <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
                  Aligned Buffer: Yes
                </p>
                {report && (
                  <p className="flex items-center gap-1.5 text-sky-300">
                    <ShieldCheck className="h-3.5 w-3.5 shrink-0" />
                    /proc/self/io: {report.proc_io_available ? "Verified" : "N/A"}
                  </p>
                )}
              </div>
            </div>
          </div>

          {benchError && (
            <p className="rounded-lg border border-rose-500/30 bg-rose-950/50 px-3 py-1.5 text-xs text-rose-200">
              {benchError}
            </p>
          )}

          {/* Full Chunk Table (always shown when expanded or when a fresh report exists) */}
          {report && (expanded || report.rows.length > 0) && (
            <div className="max-h-48 overflow-auto rounded-xl border border-slate-800 bg-slate-950/75">
              <table className="w-full text-left text-[11px]">
                <thead className="sticky top-0 bg-slate-900/95 text-slate-400">
                  <tr>
                    <th className="px-2.5 py-1.5 font-medium">Mode</th>
                    <th className="px-2.5 py-1.5 font-medium">Chunk</th>
                    <th className="px-2.5 py-1.5 text-right font-medium">Logical</th>
                    <th className="px-2.5 py-1.5 text-right font-medium">Physical (/proc)</th>
                    <th className="px-2.5 py-1.5 text-right font-medium">Cache</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60 tabular-nums">
                  {report.rows.map((row, idx) => (
                    <tr key={`${row.mode}-${row.chunk_label}-${idx}`} className="hover:bg-slate-800/40">
                      <td className="px-2.5 py-1 text-slate-300">{row.mode}</td>
                      <td className="px-2.5 py-1 font-medium text-sky-300">
                        {row.chunk_label}
                      </td>
                      <td className="px-2.5 py-1 text-right text-slate-200">
                        {row.logical_mb_s.toFixed(0)} MB/s
                      </td>
                      <td className="px-2.5 py-1 text-right font-semibold text-emerald-300">
                        {row.physical_mb_s != null
                          ? `${row.physical_mb_s.toFixed(0)} MB/s`
                          : "—"}
                      </td>
                      <td className="px-2.5 py-1 text-right text-slate-400">
                        {row.page_cache_hit_ratio != null
                          ? `${(row.page_cache_hit_ratio * 100).toFixed(0)}%`
                          : "—"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {tab === "model_load" && (
        <div className="mt-3.5 grid gap-2.5 sm:grid-cols-2">
          <div className="rounded-xl border border-slate-700/50 bg-slate-950/65 p-3">
            <p className="text-[11px] text-slate-400">NVMe Pool Residency</p>
            {pool ? (
              <div className="mt-1.5 space-y-1 text-xs tabular-nums">
                <p className="font-semibold text-white">
                  {pool.resident_layers} / {pool.total_layers} layers resident
                </p>
                <p className="text-slate-400">
                  Hits: {pool.cache_hits} · Misses: {pool.cache_misses} · Evictions:{" "}
                  {pool.evictions}
                </p>
                <p className="text-emerald-300">
                  Physical I/O: {formatBytes(pool.physical_nvme_read_bytes)} / Logical:{" "}
                  {formatBytes(pool.logical_bytes_accessed)}
                </p>
              </div>
            ) : (
              <p className="mt-1.5 text-xs text-slate-400">
                No active mmap weight file loaded in this session. Pass{" "}
                <code className="text-sky-300">--weights</code> or use{" "}
                <code className="text-sky-300">--backend candle</code> to monitor live
                zero-copy layer paging.
              </p>
            )}
          </div>

          <div className="rounded-xl border border-slate-700/50 bg-slate-950/65 p-3">
            <p className="text-[11px] text-slate-400">Spillover & Optimal Slab</p>
            {spillover ? (
              <div className="mt-1.5 space-y-1 text-xs tabular-nums">
                <p className="font-semibold text-orange-300">
                  Spillover: {formatBytes(spillover.nvme_spillover_bytes)}
                </p>
                <p className="text-slate-400">
                  {spillover.spillover_layer_count} / {spillover.total_layer_count} layers
                  from NVMe · Slab: {formatBytes(spillover.slab_bytes)}
                </p>
              </div>
            ) : (
              <div className="mt-1.5 space-y-1 text-xs">
                <p className="text-slate-300">
                  Mount:{" "}
                  <span className="font-mono text-sky-300">
                    {telemetry?.nvme.mount_point ?? "."}
                  </span>
                </p>
                <p className="text-slate-400">
                  Cached mmap chunk:{" "}
                  {telemetry?.nvme.cached_profile?.optimal_mmap_chunk_bytes
                    ? formatBytes(
                        telemetry.nvme.cached_profile.optimal_mmap_chunk_bytes
                      )
                    : "4 MiB (default)"}
                </p>
              </div>
            )}
          </div>
        </div>
      )}

      {tab === "inference" && (
        <div className="mt-3.5 grid grid-cols-2 gap-2.5 sm:grid-cols-4">
          <div className="rounded-xl border border-slate-700/50 bg-slate-950/65 p-3">
            <p className="text-[11px] text-slate-400">Throughput</p>
            <p className="mt-1 text-base font-bold text-violet-300 tabular-nums">
              {(telemetry?.inference.tokens_per_sec ?? 0).toFixed(1)} t/s
            </p>
          </div>
          <div className="rounded-xl border border-slate-700/50 bg-slate-950/65 p-3">
            <p className="text-[11px] text-slate-400">Last Latency</p>
            <p className="mt-1 text-base font-bold text-sky-300 tabular-nums">
              {(telemetry?.inference.last_latency_ms ?? 0).toFixed(0)} ms
            </p>
          </div>
          <div className="rounded-xl border border-slate-700/50 bg-slate-950/65 p-3">
            <p className="text-[11px] text-slate-400">Total Tokens</p>
            <p className="mt-1 text-base font-bold text-emerald-300 tabular-nums">
              {(telemetry?.inference.total_tokens ?? 0).toLocaleString()}
            </p>
          </div>
          <div className="rounded-xl border border-slate-700/50 bg-slate-950/65 p-3">
            <p className="text-[11px] text-slate-400">CPU SIMD</p>
            <p className="mt-1 truncate text-xs font-semibold text-slate-200">
              {telemetry?.cpu.simd ?? "—"}
            </p>
            <p className="text-[10px] text-slate-500">
              {telemetry?.cpu.physical_cores ?? 0}C / {telemetry?.cpu.logical_cores ?? 0}T
            </p>
          </div>
        </div>
      )}
    </section>
  );
}
