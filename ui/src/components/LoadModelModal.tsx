import { useEffect, useState } from "react";
import { AlertTriangle, CheckCircle2, Loader2, Rocket, X } from "lucide-react";
import type {
  AvailableBackends,
  LoadModelRequest,
  LocalModelFile,
  ModelLoadState,
  ModelLoadStatusResponse,
} from "../types/api";
import { velocersApi, formatBytes } from "../lib/api";
import { useI18n } from "../lib/i18n";
import {
  DEFAULT_LOAD_PERSISTENCE,
  buildLoadModelRequest,
  computePersistenceWarningKey,
  normalizeServerLoadState,
  rehydrateLoadState,
  shouldPollLoadState,
} from "../lib/loadModalState";

export interface LoadModelPrefill {
  modelId?: string;
  weightsPath?: string;
  backend?: "auto" | "llamacpp" | "candle" | "mistralrs" | "mock";
  nvmeQuotaGb?: number;
}

interface LoadModelModalProps {
  open: boolean;
  prefill?: LoadModelPrefill | null;
  localModels: LocalModelFile[];
  availableBackends: AvailableBackends | null;
  onClose: () => void;
  onLoaded: () => void;
  initialLoadState?: ModelLoadState | null;
  initialSavePlan?: boolean;
  initialSyncAgent?: boolean;
  fetchLoadStatus?: () => Promise<ModelLoadStatusResponse>;
}

export function LoadModelModal({
  open,
  prefill,
  localModels,
  availableBackends,
  onClose,
  onLoaded,
  initialLoadState = null,
  initialSavePlan = DEFAULT_LOAD_PERSISTENCE.savePlan,
  initialSyncAgent = DEFAULT_LOAD_PERSISTENCE.syncAgent,
  fetchLoadStatus,
}: LoadModelModalProps) {
  const { t } = useI18n();
  const statusFetcher = fetchLoadStatus ?? velocersApi.getModelLoadStatus;
  const [modelId, setModelId] = useState("");
  const [weightsPath, setWeightsPath] = useState("");
  const [backend, setBackend] =
    useState<NonNullable<LoadModelRequest["backend"]>>("auto");
  const [nvmeQuotaGb, setNvmeQuotaGb] = useState(50);
  const [ctxSize, setCtxSize] = useState(32768);
  const [gpuLayers, setGpuLayers] = useState("");
  const [savePlan, setSavePlan] = useState(initialSavePlan);
  const [syncAgent, setSyncAgent] = useState(initialSyncAgent);

  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [loadState, setLoadState] = useState<ModelLoadState | null>(() =>
    normalizeServerLoadState(initialLoadState)
  );

  useEffect(() => {
    if (!open) {
      setError(null);
      setSubmitting(false);
      return;
    }
    setModelId(prefill?.modelId ?? "");
    setWeightsPath(prefill?.weightsPath ?? "");
    setBackend(prefill?.backend ?? "auto");
    setNvmeQuotaGb(prefill?.nvmeQuotaGb ?? 50);
    setSavePlan(initialSavePlan);
    setSyncAgent(initialSyncAgent);
    setError(null);

    let cancelled = false;
    void rehydrateLoadState(statusFetcher).then((state) => {
      if (!cancelled) {
        setLoadState(state);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [open, prefill, initialSavePlan, initialSyncAgent, statusFetcher]);

  useEffect(() => {
    if (!open || !shouldPollLoadState(loadState)) return;
    const id = window.setInterval(async () => {
      try {
        const res = await statusFetcher();
        const nextState = normalizeServerLoadState(res.state);
        setLoadState(nextState);
        if (nextState?.status === "ready") {
          onLoaded();
        }
      } catch {
        // Retry on next tick
      }
    }, 1000);
    return () => window.clearInterval(id);
  }, [open, loadState, onLoaded, statusFetcher]);

  if (!open) return null;

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!modelId.trim() && !weightsPath.trim()) return;
    setSubmitting(true);
    setError(null);
    try {
      const accepted = await velocersApi.loadModel(
        buildLoadModelRequest({
          modelId,
          weightsPath,
          backend,
          nvmeQuotaGb,
          ctxSize,
          gpuLayers,
          savePlan,
          syncAgent,
        })
      );

      setLoadState({
        status: "loading",
        load_id: accepted.load_id,
        target_model: accepted.target_model,
        target_backend: accepted.target_backend,
        phase: "starting",
        started_at_unix_secs: Math.floor(Date.now() / 1000),
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  }

  const isLoading = submitting || shouldPollLoadState(loadState);
  const persistenceWarningKey = computePersistenceWarningKey(
    savePlan,
    syncAgent
  );

  const backendOptions: Array<{
    id: NonNullable<LoadModelRequest["backend"]>;
    label: string;
    installed: boolean | null;
  }> = [
    { id: "auto", label: t("modal.backendAuto"), installed: null },
    {
      id: "llamacpp",
      label: t("modal.backendLlamacpp"),
      installed: availableBackends ? availableBackends.llamacpp : null,
    },
    {
      id: "candle",
      label: t("modal.backendCandle"),
      installed: availableBackends ? availableBackends.candle : true,
    },
    {
      id: "mistralrs",
      label: t("modal.backendMistralrs"),
      installed: availableBackends ? availableBackends.mistralrs : null,
    },
    { id: "mock", label: t("modal.backendMock"), installed: true },
  ];

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/75 p-4 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-label={t("modal.title")}
    >
      <div className="veloce-panel w-full max-w-xl rounded-2xl border border-sky-400/30 p-6 shadow-2xl">
        <div className="flex items-start justify-between gap-3">
          <div>
            <h3 className="flex items-center gap-2 text-base font-bold text-white">
              <Rocket className="h-4.5 w-4.5 text-sky-400" />
              {t("modal.title")}
            </h3>
            <p className="mt-1 text-xs text-slate-400">{t("modal.subtitle")}</p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label={t("modal.close")}
            className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-slate-200"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <form onSubmit={(e) => void handleSubmit(e)} className="mt-4 space-y-3.5 text-xs">
          <div>
            <label className="mb-1 block font-medium text-slate-300">
              {t("modal.modelIdLabel")}
            </label>
            <input
              type="text"
              value={modelId}
              onChange={(e) => setModelId(e.target.value)}
              placeholder="ggml-org/gpt-oss-20b-GGUF"
              className="w-full rounded-xl border border-slate-700/70 bg-slate-950/85 px-3 py-2 text-xs text-slate-100 placeholder-slate-500 focus:border-sky-400/60 focus:outline-none"
            />
          </div>

          <div>
            <div className="mb-1 flex items-center justify-between gap-2">
              <label className="font-medium text-slate-300">
                {t("modal.weightsLabel")}
              </label>
              {localModels.length > 0 && (
                <select
                  value=""
                  onChange={(e) => {
                    const chosen = localModels.find((m) => m.path === e.target.value);
                    if (chosen) {
                      setWeightsPath(chosen.path);
                      if (!modelId.trim()) setModelId(chosen.name);
                    }
                  }}
                  className="max-w-[230px] rounded-lg border border-slate-700/70 bg-slate-900 px-2 py-0.5 text-[11px] text-sky-200"
                >
                  <option value="">{t("modal.quickPickLocal")}</option>
                  {localModels.map((m) => (
                    <option key={m.path} value={m.path}>
                      {m.name} ({formatBytes(m.size_bytes)})
                    </option>
                  ))}
                </select>
              )}
            </div>
            <input
              type="text"
              value={weightsPath}
              onChange={(e) => setWeightsPath(e.target.value)}
              placeholder={t("modal.weightsPlaceholder")}
              className="w-full rounded-xl border border-slate-700/70 bg-slate-950/85 px-3 py-2 font-mono text-[11px] text-slate-100 placeholder-slate-500 focus:border-sky-400/60 focus:outline-none"
            />
          </div>

          <div>
            <label className="mb-1.5 block font-medium text-slate-300">
              {t("modal.backendLabel")}
            </label>
            <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2">
              {backendOptions.map((opt) => {
                const active = backend === opt.id;
                return (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => setBackend(opt.id)}
                    className={`flex items-center justify-between rounded-xl border px-3 py-2 text-left transition-colors ${
                      active
                        ? "border-sky-400/60 bg-sky-500/20 text-white"
                        : "border-slate-700/60 bg-slate-900/70 text-slate-300 hover:bg-slate-800/70"
                    }`}
                  >
                    <span className="truncate text-[11px] font-medium">
                      {opt.label}
                    </span>
                    {opt.installed !== null && (
                      <span
                        className={`ml-2 shrink-0 rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                          opt.installed
                            ? "bg-emerald-500/15 text-emerald-300"
                            : "bg-rose-500/15 text-rose-300"
                        }`}
                      >
                        {opt.installed ? t("modal.installed") : t("modal.missing")}
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="grid grid-cols-3 gap-2.5">
            <div>
              <label className="mb-1 block text-[11px] font-medium text-slate-400">
                {t("modal.nvmeBudgetLabel")}
              </label>
              <select
                value={nvmeQuotaGb}
                onChange={(e) => setNvmeQuotaGb(Number(e.target.value))}
                className="w-full rounded-lg border border-slate-700/70 bg-slate-950/85 px-2.5 py-1.5 text-xs text-slate-100"
              >
                {[30, 50, 100, 200, 400].map((gb) => (
                  <option key={gb} value={gb}>
                    {gb} GB
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="mb-1 block text-[11px] font-medium text-slate-400">
                {t("modal.ctxSizeLabel")}
              </label>
              <select
                value={ctxSize}
                onChange={(e) => setCtxSize(Number(e.target.value))}
                className="w-full rounded-lg border border-slate-700/70 bg-slate-950/85 px-2.5 py-1.5 text-xs text-slate-100"
              >
                <option value={8192}>8K (8192)</option>
                <option value={16384}>16K (16384)</option>
                <option value={32768}>32K (32768)</option>
              </select>
            </div>
            <div>
              <label className="mb-1 block text-[11px] font-medium text-slate-400">
                {t("modal.gpuLayersLabel")}
              </label>
              <input
                type="number"
                min={0}
                value={gpuLayers}
                onChange={(e) => setGpuLayers(e.target.value)}
                placeholder={t("modal.gpuLayersPlaceholder")}
                className="w-full rounded-lg border border-slate-700/70 bg-slate-950/85 px-2.5 py-1.5 text-xs text-slate-100 placeholder-slate-500"
              />
            </div>
          </div>

          <div className="space-y-2 pt-1">
            <div className="flex flex-wrap gap-4 text-[11px] text-slate-300">
              <label className="inline-flex items-center gap-1.5 cursor-pointer">
                <input
                  type="checkbox"
                  checked={savePlan}
                  onChange={(e) => setSavePlan(e.target.checked)}
                  className="rounded border-slate-600 bg-slate-900 accent-sky-500"
                />
                {t("modal.saveActivePlan")}
              </label>
              <label className="inline-flex items-center gap-1.5 cursor-pointer">
                <input
                  type="checkbox"
                  checked={syncAgent}
                  onChange={(e) => setSyncAgent(e.target.checked)}
                  className="rounded border-slate-600 bg-slate-900 accent-sky-500"
                />
                {t("modal.syncAgent")}
              </label>
            </div>
            {persistenceWarningKey ? (
              <div className="flex items-start gap-2 rounded-xl border border-amber-400/35 bg-amber-500/15 px-3 py-2 text-[11px] text-amber-200">
                <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                <span>{t(persistenceWarningKey)}</span>
              </div>
            ) : (
              <p className="text-[11px] text-slate-400">
                {t("modal.persistenceHint")}
              </p>
            )}
          </div>

          {error && (
            <div className="flex items-start gap-2 rounded-xl border border-rose-500/35 bg-rose-950/50 px-3 py-2 text-xs text-rose-200">
              <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          {loadState?.status === "loading" && (
            <div className="flex items-center gap-2 rounded-xl border border-sky-400/35 bg-sky-500/15 px-3 py-2 text-xs text-sky-200">
              <Loader2 className="h-3.5 w-3.5 animate-spin shrink-0" />
              <span>
                {t("modal.statusLoading", {
                  model: loadState.target_model,
                  backend: loadState.target_backend,
                  phase: loadState.phase,
                })}
              </span>
            </div>
          )}

          {loadState?.status === "ready" && (
            <div className="flex items-center gap-2 rounded-xl border border-emerald-400/35 bg-emerald-500/15 px-3 py-2 text-xs text-emerald-200">
              <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
              <span>
                {t("modal.statusReady", {
                  model: loadState.model_id,
                  backend: loadState.backend_label,
                  ms: loadState.load_duration_ms.toFixed(0),
                })}
              </span>
            </div>
          )}

          {loadState?.status === "failed" && (
            <div className="flex items-start gap-2 rounded-xl border border-rose-500/35 bg-rose-950/50 px-3 py-2 text-xs text-rose-200">
              <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
              <div className="space-y-1">
                <span>{t("modal.statusFailed", { error: loadState.error })}</span>
                {loadState.rollback_succeeded && (
                  <p className="text-[11px] text-amber-200">
                    {t("modal.rollbackRestored")}
                  </p>
                )}
              </div>
            </div>
          )}

          <div className="flex justify-end gap-2 pt-2">
            <button
              type="button"
              onClick={onClose}
              className="rounded-xl border border-slate-700 bg-slate-900 px-4 py-2 text-xs font-medium text-slate-300 hover:bg-slate-800"
            >
              {t("modal.close")}
            </button>
            <button
              type="submit"
              disabled={isLoading || (!modelId.trim() && !weightsPath.trim())}
              className="inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-sky-500 to-blue-600 px-4 py-2 text-xs font-semibold text-white shadow-[0_0_16px_rgba(56,189,248,0.35)] hover:brightness-110 disabled:opacity-50"
            >
              {isLoading ? (
                <>
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  {t("modal.loadingBtn")}
                </>
              ) : (
                <>
                  <Rocket className="h-3.5 w-3.5" />
                  {t("modal.submitBtn")}
                </>
              )}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
