import { useCallback, useEffect, useState } from "react";
import {
  AlertTriangle,
  Box,
  Check,
  Cpu,
  Download,
  FolderOpen,
  HardDrive,
  Loader2,
  Plus,
  RefreshCw,
  Rocket,
  Search,
  Sparkles,
  Wrench,
  X,
} from "lucide-react";
import type {
  CatalogModelItem,
  HubDownloadJob,
  HubInspectResponse,
  HubModelEntry,
  LocalModelFile,
  ModelsResponse,
  PoolTelemetry,
} from "../types/api";
import { formatBytes, velocersApi } from "../lib/api";
import { useI18n } from "../lib/i18n";
import { derivePreviewState, formatPoolBudgetBytes } from "../lib/preview";
import type { LoadModelPrefill } from "./LoadModelModal";

type ManagerTab = "catalog" | "hub" | "local";

interface ModelManagerProps {
  data: ModelsResponse | null;
  poolTelemetry?: PoolTelemetry | null;
  selecting: boolean;
  onSelectModel: (modelId: string, nvmeQuotaGb?: number) => void;
  onOpenLoadModal?: (prefill?: LoadModelPrefill) => void;
  localModels?: LocalModelFile[];
  onRefreshLocalModels?: () => void;
  expanded?: boolean;
  initialTab?: ManagerTab;
  initialInspection?: HubInspectResponse | null;
}

const QUOTA_PRESETS = [50, 100, 200, 400];

export function ModelManager({
  data,
  poolTelemetry = null,
  selecting,
  onSelectModel,
  onOpenLoadModal,
  localModels = [],
  onRefreshLocalModels,
  expanded = false,
  initialTab = "catalog",
  initialInspection = null,
}: ModelManagerProps) {
  const { locale, t } = useI18n();
  const [tab, setTab] = useState<ManagerTab>(initialTab);

  // HF Hub state
  const [searchQuery, setSearchQuery] = useState("");
  const [ggufOnly, setGgufOnly] = useState(true);
  const [searching, setSearching] = useState(false);
  const [hubResults, setHubResults] = useState<HubModelEntry[]>([]);
  const [hubSearched, setHubSearched] = useState(false);
  const [hubError, setHubError] = useState<string | null>(null);
  const [inspectingRepo, setInspectingRepo] = useState<string | null>(null);
  const [inspection, setInspection] = useState<HubInspectResponse | null>(
    initialInspection
  );

  // Downloads state
  const [downloads, setDownloads] = useState<HubDownloadJob[]>([]);
  const [defaultModelsDir, setDefaultModelsDir] = useState("");
  const [pulling, setPulling] = useState(false);

  const models: CatalogModelItem[] = data?.models ?? [];
  const visibleModels = expanded ? models : models.slice(0, 6);
  const previewState = derivePreviewState(data, poolTelemetry, 200, locale);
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
      : t("models.noActivePool");
  const bridgeCaps = data?.bridge_capabilities;
  const bridgeMultimodal = Boolean(
    bridgeCaps?.image_input || bridgeCaps?.audio_input || bridgeCaps?.video_input
  );

  const fetchDownloads = useCallback(async () => {
    try {
      const res = await velocersApi.getHubDownloads();
      setDownloads(res.downloads);
      setDefaultModelsDir(res.default_models_dir);
    } catch {
      // Ignore polling failures when offline
    }
  }, []);

  useEffect(() => {
    if (tab !== "hub") return;
    void fetchDownloads();
  }, [tab, fetchDownloads]);

  useEffect(() => {
    if (tab === "local" && onRefreshLocalModels) {
      onRefreshLocalModels();
    }
  }, [tab, onRefreshLocalModels]);

  const hasActiveDownload = downloads.some(
    (d) => d.status === "downloading" || d.status === "queued"
  );

  useEffect(() => {
    if (tab !== "hub" && !hasActiveDownload) return;
    if (!hasActiveDownload) return;
    const id = window.setInterval(() => {
      void fetchDownloads();
    }, 1500);
    return () => window.clearInterval(id);
  }, [tab, hasActiveDownload, fetchDownloads]);

  async function handleHubSearch(e?: React.FormEvent) {
    e?.preventDefault();
    const q = searchQuery.trim();
    if (!q || searching) return;
    setSearching(true);
    setHubError(null);
    try {
      const res = await velocersApi.searchHub(q, {
        limit: 12,
        gguf_only: ggufOnly,
      });
      setHubResults(res.results);
      setHubSearched(true);
    } catch (err) {
      setHubError(err instanceof Error ? err.message : String(err));
    } finally {
      setSearching(false);
    }
  }

  async function handleInspect(repoId: string, filename?: string) {
    setInspectingRepo(repoId);
    setHubError(null);
    try {
      const res = await velocersApi.inspectHubModel({
        repo_id: repoId,
        filename,
        nvme_quota_gb: currentQuota,
        ctx_size: 16384,
      });
      setInspection(res);
    } catch (err) {
      setHubError(err instanceof Error ? err.message : String(err));
    } finally {
      setInspectingRepo(null);
    }
  }

  async function handlePull(repoId: string, filename?: string) {
    setPulling(true);
    setHubError(null);
    try {
      await velocersApi.pullHubModel({
        repo_id: repoId,
        filename,
        dest_dir: defaultModelsDir || undefined,
      });
      await fetchDownloads();
    } catch (err) {
      setHubError(err instanceof Error ? err.message : String(err));
    } finally {
      setPulling(false);
    }
  }

  async function handleCancelDownload(jobId: string) {
    try {
      await velocersApi.cancelHubDownload(jobId);
      await fetchDownloads();
    } catch {
      // ignore
    }
  }

  const formatDownloadStatus = (status: HubDownloadJob["status"]) => {
    switch (status) {
      case "downloading":
        return t("hub.status.downloading");
      case "completed":
        return t("hub.status.completed");
      case "cancelled":
        return t("hub.status.cancelled");
      case "failed":
        return t("hub.status.failed");
      default:
        return t("hub.status.queued");
    }
  };

  return (
    <section className="veloce-panel flex flex-col rounded-2xl p-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Box className="h-4.5 w-4.5 text-sky-400" />
          <h3 className="text-[15px] font-semibold text-slate-100">
            {t("models.title")}
          </h3>
          <span className="text-xs text-slate-500">({models.length})</span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {/* Plan Preview NVMe Budget Selector (does not change active backend pool) */}
          <div
            className="flex items-center gap-1.5"
            title={t("models.planPreviewTooltip")}
          >
            <span className="inline-flex items-center gap-1 text-[11px] text-slate-400">
              <HardDrive className="h-3 w-3 text-orange-400" />
              {t("models.planPreviewBudget")}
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

          {onOpenLoadModal && (
            <button
              type="button"
              onClick={() => onOpenLoadModal({ nvmeQuotaGb: currentQuota })}
              className="inline-flex items-center gap-1 rounded-lg bg-gradient-to-r from-sky-500 to-blue-600 px-2.5 py-1 text-[11px] font-semibold text-white shadow-[0_0_12px_rgba(56,189,248,0.35)] hover:brightness-110"
            >
              <Plus className="h-3.5 w-3.5" />
              {t("models.loadModelBtn").replace(/^\+\s*/, "")}
            </button>
          )}
        </div>
      </div>

      {/* Inner Tabs: Catalog | HF Hub | Local */}
      <div className="mt-3 flex flex-wrap items-center gap-1 border-b border-slate-800/80 pb-2">
        {(
          [
            { id: "catalog", label: t("models.tabCatalog") },
            { id: "hub", label: t("models.tabHub") },
            {
              id: "local",
              label:
                localModels.length > 0
                  ? `${t("models.tabLocal")} (${localModels.length})`
                  : t("models.tabLocal"),
            },
          ] as const
        ).map((item) => (
          <button
            key={item.id}
            type="button"
            onClick={() => setTab(item.id)}
            className={`rounded-lg px-3 py-1 text-xs font-medium transition-colors ${
              tab === item.id
                ? "bg-sky-500/20 text-sky-200 shadow-[inset_0_0_0_1px_rgba(56,189,248,0.4)]"
                : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200"
            }`}
          >
            {item.label}
          </button>
        ))}
        {hasActiveDownload && (
          <span className="ml-auto inline-flex items-center gap-1 rounded-full border border-sky-400/30 bg-sky-500/15 px-2 py-0.5 text-[10px] font-medium text-sky-200">
            <Loader2 className="h-3 w-3 animate-spin" />
            {downloads.filter((d) => d.status === "downloading").length}{" "}
            {t("hub.downloadsQueue")}
          </span>
        )}
      </div>

      {/* ── CATALOG TAB ── */}
      {tab === "catalog" && (
        <>
          {/* Active Served vs Preview-Only Model & Budget Banner */}
          <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-sky-400/20 bg-slate-900/70 px-3 py-2 text-[11px]">
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
              <span className="text-slate-400">
                {t("models.activeServing")}{" "}
                <strong className="text-emerald-300">{activeServedModel}</strong>
              </span>
              <span className="text-slate-400">
                {t("models.planPreview")}{" "}
                <strong className="text-sky-300">{previewModelLabel}</strong>
              </span>
              <span className="text-slate-400">
                {t("models.activePoolBudget")}{" "}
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
                {t("models.previewBudget")}{" "}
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
              {t("models.bridgePrefix", {
                backend: data?.active_backend ?? "velocers",
              })}{" "}
              <strong className="text-emerald-300">
                {bridgeCaps?.text === false ? "—" : t("models.bridgeText")}
                {bridgeCaps?.tool_calling === false ? "" : t("models.bridgeTools")}
              </strong>
            </span>
            <span
              className={bridgeMultimodal ? "text-emerald-300" : "text-amber-300"}
            >
              {bridgeMultimodal
                ? t("models.bridgeMultimodalOn")
                : t("models.bridgeMultimodalOff")}
            </span>
          </div>

          {/* Table */}
          <div className="mt-3.5 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800/80 text-[11px] text-slate-400">
                  <th className="pb-2.5 pl-2 font-medium">{t("models.colModel")}</th>
                  <th className="pb-2.5 font-medium">{t("models.colSize")}</th>
                  <th className="pb-2.5 font-medium">{t("models.colRequirements")}</th>
                  <th className="pb-2.5 pr-2 text-right font-medium">{t("models.colStatus")}</th>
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
                                  isPreview || isServing
                                    ? "text-white"
                                    : "text-slate-200"
                                }`}
                              >
                                {model.name}
                              </span>
                              {isServing && (
                                <span
                                  title="Currently served by the running VeloceRS backend"
                                  className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] font-medium text-emerald-300"
                                >
                                  {t("models.badgeServing")}
                                </span>
                              )}
                              {isPreview && (
                                <span
                                  title="Memory plan preview only (does not hot-swap the running backend)"
                                  className="rounded bg-sky-500/15 px-1.5 py-0.5 text-[10px] font-medium text-sky-300"
                                >
                                  {t("models.badgePreview")}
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
                                    {t("models.badgeNativeMm")}
                                  </span>
                                  {!model.bridge_multimodal_supported && (
                                    <span
                                      title={model.multimodal_gap_note ?? undefined}
                                      className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] font-medium text-amber-300"
                                    >
                                      {t("models.badgeBridgeTextOnly")}
                                    </span>
                                  )}
                                </>
                              )}
                            </div>
                            {expanded && (
                              <>
                                <p className="mt-0.5 text-[11px] text-slate-400">
                                  {model.repo_id} · {model.architecture} (
                                  {model.active_params_b}B active /{" "}
                                  {model.total_params_b}B total)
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
                        <div className="inline-flex items-center justify-end gap-2">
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
                          {onOpenLoadModal && (
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                onOpenLoadModal({
                                  modelId: model.repo_id,
                                  backend: model.uqff_file ? "mistralrs" : "auto",
                                  nvmeQuotaGb: currentQuota,
                                });
                              }}
                              className="rounded-md border border-sky-400/30 bg-sky-500/10 px-2 py-0.5 text-[10px] font-semibold text-sky-200 hover:bg-sky-500/25"
                            >
                              {t("models.loadRowBtn")}
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {!expanded && models.length > visibleModels.length && (
            <p className="mt-2.5 text-center text-[11px] text-slate-500">
              {t("models.catalogHint")}
            </p>
          )}
        </>
      )}

      {/* ── HF HUB TAB ── */}
      {tab === "hub" && (
        <div className="mt-3 space-y-3 text-xs">
          <form onSubmit={(e) => void handleHubSearch(e)} className="flex flex-wrap gap-2">
            <div className="relative flex-1 min-w-[200px]">
              <Search className="pointer-events-none absolute top-2.5 left-3 h-3.5 w-3.5 text-slate-500" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder={t("hub.searchPlaceholder")}
                className="w-full rounded-xl border border-slate-700/70 bg-slate-950/85 py-2 pr-3 pl-8 text-xs text-slate-100 placeholder-slate-500 focus:border-sky-400/60 focus:outline-none"
              />
            </div>
            <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-slate-700/60 bg-slate-900/70 px-2.5 py-1.5 text-[11px] text-slate-300">
              <input
                type="checkbox"
                checked={ggufOnly}
                onChange={(e) => setGgufOnly(e.target.checked)}
                className="accent-sky-500"
              />
              {t("hub.ggufOnly")}
            </label>
            <button
              type="submit"
              disabled={searching || !searchQuery.trim()}
              className="inline-flex items-center gap-1.5 rounded-xl bg-sky-500/25 px-3 py-1.5 text-xs font-semibold text-sky-100 shadow-[inset_0_0_0_1px_rgba(56,189,248,0.4)] hover:bg-sky-500/35 disabled:opacity-50"
            >
              {searching ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Search className="h-3.5 w-3.5" />
              )}
              {searching ? t("hub.searching") : t("hub.searchBtn")}
            </button>
          </form>

          {hubError && (
            <div className="flex items-start gap-2 rounded-xl border border-rose-500/30 bg-rose-950/50 px-3 py-2 text-[11px] text-rose-200">
              <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
              <span>{hubError}</span>
            </div>
          )}

          {/* HTTP-Range Inspection Card */}
          {inspection && (
            <div className="space-y-2.5 rounded-xl border border-sky-400/35 bg-sky-950/25 p-3.5">
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div>
                  <p className="flex items-center gap-1.5 text-xs font-bold text-sky-200">
                    <Sparkles className="h-3.5 w-3.5 text-sky-400" />
                    {t("hub.inspectionTitle")}
                  </p>
                  <p className="mt-0.5 font-mono text-[11px] text-slate-200">
                    {inspection.repo_id} /{" "}
                    <span className="text-sky-300">{inspection.filename}</span>
                  </p>
                </div>
                <span className="rounded-md border border-emerald-400/30 bg-emerald-500/15 px-2 py-0.5 text-[10px] font-semibold text-emerald-200">
                  {t("hub.fetchedInfo", {
                    fetched: formatBytes(inspection.bytes_fetched_for_header),
                    total: formatBytes(inspection.total_file_size_bytes),
                  })}
                </span>
              </div>

              {inspection.files.length > 1 && (
                <div className="flex flex-wrap items-center gap-2 text-[11px]">
                  <span className="text-slate-400">{t("hub.quantFile")}</span>
                  <select
                    value={inspection.filename}
                    disabled={inspectingRepo !== null}
                    onChange={(e) =>
                      void handleInspect(inspection.repo_id, e.target.value)
                    }
                    className="max-w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-[11px] text-sky-200"
                  >
                    {inspection.files
                      .filter((f) => f.rfilename.toLowerCase().endsWith(".gguf"))
                      .map((f) => (
                        <option key={f.rfilename} value={f.rfilename}>
                          {f.rfilename}
                          {f.size_bytes ? ` (${formatBytes(f.size_bytes)})` : ""}
                        </option>
                      ))}
                  </select>
                </div>
              )}

              <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 text-[11px]">
                <div className="rounded-lg bg-slate-950/70 px-2.5 py-1.5">
                  <p className="text-slate-400">{t("hub.architecture")}</p>
                  <p className="font-semibold text-white">
                    {inspection.header.architecture}
                    {inspection.header.is_moe
                      ? ` MoE (${inspection.header.expert_used_count ?? "?"}/${inspection.header.expert_count ?? "?"})`
                      : ""}
                  </p>
                </div>
                <div className="rounded-lg bg-slate-950/70 px-2.5 py-1.5">
                  <p className="text-slate-400">{t("hub.quant")}</p>
                  <p className="font-semibold text-sky-300">
                    {inspection.header.dominant_quantization}
                  </p>
                </div>
                <div className="rounded-lg bg-slate-950/70 px-2.5 py-1.5">
                  <p className="text-slate-400">{t("hub.layersCtx")}</p>
                  <p className="font-semibold text-slate-100 tabular-nums">
                    {inspection.header.block_count ?? "?"} /{" "}
                    {inspection.header.context_length?.toLocaleString() ?? "?"}
                  </p>
                </div>
                <div className="rounded-lg bg-slate-950/70 px-2.5 py-1.5">
                  <p className="text-slate-400">{t("hub.estSpeed")}</p>
                  <p className="font-semibold text-emerald-300 tabular-nums">
                    ~{inspection.assessment.estimated_decode_tps.toFixed(1)} T/s
                  </p>
                </div>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-700/60 bg-slate-950/70 px-3 py-2 text-[11px]">
                <div className="flex flex-wrap gap-x-3 gap-y-1 tabular-nums">
                  <span className="font-semibold text-emerald-300">
                    {inspection.verdict_label}
                  </span>
                  <span className="text-sky-300">
                    {t("hub.vram")}:{" "}
                    {formatBytes(inspection.assessment.vram_allocated_bytes)}
                  </span>
                  <span className="text-emerald-300">
                    {t("hub.ram")}:{" "}
                    {formatBytes(inspection.assessment.ram_allocated_bytes)}
                  </span>
                  <span className="text-orange-300">
                    {t("hub.nvmeSpill")}:{" "}
                    {formatBytes(inspection.assessment.nvme_spillover_bytes)}
                  </span>
                  <span className="text-slate-300">
                    {t("hub.kvCache")}:{" "}
                    {formatBytes(inspection.assessment.kv_cache_bytes)}
                  </span>
                </div>
                <span className="text-slate-400">
                  {t("hub.toolCalling")}:{" "}
                  <strong className="text-slate-200">
                    {inspection.header.supports_tool_calling
                      ? t("hub.yes")
                      : t("hub.unclear")}
                  </strong>
                </span>
              </div>

              <div className="flex flex-wrap justify-end gap-2">
                <button
                  type="button"
                  disabled={pulling}
                  onClick={() =>
                    void handlePull(inspection.repo_id, inspection.filename)
                  }
                  className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-400/35 bg-emerald-500/15 px-3 py-1.5 text-[11px] font-semibold text-emerald-200 hover:bg-emerald-500/25 disabled:opacity-50"
                >
                  <Download className="h-3.5 w-3.5" />
                  {t("hub.downloadBtn")}
                </button>
                {onOpenLoadModal && (
                  <button
                    type="button"
                    onClick={() =>
                      onOpenLoadModal({
                        modelId: `${inspection.repo_id}:${inspection.header.dominant_quantization}`,
                        backend:
                          inspection.recommended_backend === "llamacpp" ||
                          inspection.recommended_backend === "candle" ||
                          inspection.recommended_backend === "mistralrs"
                            ? inspection.recommended_backend
                            : "auto",
                        nvmeQuotaGb: currentQuota,
                      })
                    }
                    className="inline-flex items-center gap-1.5 rounded-lg bg-gradient-to-r from-sky-500 to-blue-600 px-3 py-1.5 text-[11px] font-semibold text-white hover:brightness-110"
                  >
                    <Rocket className="h-3.5 w-3.5" />
                    {t("hub.loadLiveBtn")}
                  </button>
                )}
              </div>
            </div>
          )}

          {/* Search Results List */}
          {hubResults.length > 0 ? (
            <div className="max-h-48 space-y-1.5 overflow-y-auto pr-1">
              {hubResults.map((entry) => (
                <div
                  key={entry.id}
                  className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800/80 bg-slate-950/60 px-3 py-2 hover:border-sky-400/30"
                >
                  <div className="min-w-0 flex-1">
                    <p className="truncate font-mono text-[11px] font-semibold text-slate-100">
                      {entry.id}
                    </p>
                    <p className="text-[10px] text-slate-400 tabular-nums">
                      {entry.downloads.toLocaleString()} {t("hub.downloads")} · ♥{" "}
                      {entry.likes.toLocaleString()}
                      {entry.pipeline_tag ? ` · ${entry.pipeline_tag}` : ""}
                    </p>
                  </div>
                  <button
                    type="button"
                    disabled={inspectingRepo === entry.id}
                    onClick={() => void handleInspect(entry.id)}
                    className="inline-flex items-center gap-1 rounded-lg border border-sky-400/30 bg-sky-500/15 px-2.5 py-1 text-[11px] font-medium text-sky-200 hover:bg-sky-500/25 disabled:opacity-50"
                  >
                    {inspectingRepo === entry.id ? (
                      <>
                        <Loader2 className="h-3 w-3 animate-spin" />
                        {t("hub.inspecting")}
                      </>
                    ) : (
                      t("hub.inspectBtn")
                    )}
                  </button>
                </div>
              ))}
            </div>
          ) : (
            <p className="rounded-xl border border-slate-800/70 bg-slate-950/45 px-3 py-3 text-center text-[11px] text-slate-400">
              {hubSearched ? t("hub.noResults") : t("hub.searchHint")}
            </p>
          )}

          {/* Downloads Queue */}
          <div className="rounded-xl border border-slate-800/80 bg-slate-950/60 p-3">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-[11px]">
              <span className="font-semibold text-slate-200">
                {t("hub.downloadsQueue")} ({downloads.length})
              </span>
              {defaultModelsDir && (
                <span className="truncate font-mono text-[10px] text-slate-500">
                  {t("hub.destDirLabel")} {defaultModelsDir}
                </span>
              )}
            </div>
            {downloads.length === 0 ? (
              <p className="text-[11px] text-slate-500">{t("hub.noDownloads")}</p>
            ) : (
              <div className="space-y-2">
                {downloads.map((job) => (
                  <div
                    key={job.job_id}
                    className="rounded-lg border border-slate-800 bg-slate-900/70 px-2.5 py-2 text-[11px]"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="truncate font-mono font-medium text-slate-200">
                        {job.filename}
                      </span>
                      <div className="flex items-center gap-2">
                        <span
                          className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                            job.status === "completed"
                              ? "bg-emerald-500/15 text-emerald-300"
                              : job.status === "failed"
                                ? "bg-rose-500/15 text-rose-300"
                                : job.status === "cancelled"
                                  ? "bg-amber-500/15 text-amber-300"
                                  : "bg-sky-500/15 text-sky-300"
                          }`}
                        >
                          {formatDownloadStatus(job.status)}
                        </span>
                        {job.status === "downloading" && (
                          <button
                            type="button"
                            onClick={() => void handleCancelDownload(job.job_id)}
                            className="inline-flex items-center gap-0.5 rounded border border-rose-400/30 bg-rose-500/15 px-1.5 py-0.5 text-[10px] text-rose-200 hover:bg-rose-500/25"
                          >
                            <X className="h-3 w-3" />
                            {t("hub.cancelBtn")}
                          </button>
                        )}
                        {job.status === "completed" &&
                          job.dest_path &&
                          onOpenLoadModal && (
                            <button
                              type="button"
                              onClick={() =>
                                onOpenLoadModal({
                                  modelId: job.repo_id,
                                  weightsPath: job.dest_path ?? undefined,
                                  backend: "auto",
                                  nvmeQuotaGb: currentQuota,
                                })
                              }
                              className="inline-flex items-center gap-1 rounded bg-sky-500/25 px-2 py-0.5 text-[10px] font-semibold text-sky-100 hover:bg-sky-500/35"
                            >
                              <Rocket className="h-3 w-3" />
                              {t("hub.loadLiveBtn")}
                            </button>
                          )}
                      </div>
                    </div>
                    <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                      <div
                        className="h-full rounded-full bg-gradient-to-r from-sky-500 to-emerald-400 transition-all duration-300"
                        style={{ width: `${Math.min(100, job.progress_pct)}%` }}
                      />
                    </div>
                    <div className="mt-1 flex justify-between text-[10px] text-slate-400 tabular-nums">
                      <span>
                        {formatBytes(job.downloaded_bytes)}
                        {job.total_bytes ? ` / ${formatBytes(job.total_bytes)}` : ""}
                      </span>
                      <span>
                        {job.progress_pct.toFixed(1)}%
                        {job.status === "downloading" && job.speed_mb_s > 0
                          ? ` · ${job.speed_mb_s.toFixed(1)} MB/s`
                          : ""}
                      </span>
                    </div>
                    {job.error && (
                      <p className="mt-1 text-[10px] text-rose-300">{job.error}</p>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}

      {/* ── LOCAL MODELS TAB ── */}
      {tab === "local" && (
        <div className="mt-3 space-y-2.5 text-xs">
          <div className="flex items-center justify-between gap-2">
            <span className="flex items-center gap-1.5 text-[11px] text-slate-400">
              <FolderOpen className="h-3.5 w-3.5 text-sky-400" />
              {t("local.scannedDirs")} {defaultModelsDir || "models"}
            </span>
            {onRefreshLocalModels && (
              <button
                type="button"
                onClick={onRefreshLocalModels}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] text-slate-300 hover:bg-slate-800"
              >
                <RefreshCw className="h-3 w-3" />
                {t("local.refresh")}
              </button>
            )}
          </div>

          {localModels.length === 0 ? (
            <p className="rounded-xl border border-slate-800/70 bg-slate-950/50 px-4 py-5 text-center text-[11px] text-slate-400">
              {t("local.empty")}
            </p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800/80 text-[11px] text-slate-400">
                    <th className="pb-2 pl-2 font-medium">{t("local.colFile")}</th>
                    <th className="pb-2 font-medium">{t("local.colFormat")}</th>
                    <th className="pb-2 font-medium">{t("local.colSize")}</th>
                    <th className="pb-2 pr-2 text-right font-medium">
                      {t("local.colAction")}
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/50">
                  {localModels.map((file) => (
                    <tr key={file.path} className="hover:bg-slate-800/40">
                      <td className="py-2 pl-2 pr-2">
                        <div className="flex items-center gap-1.5">
                          <span className="font-mono text-[11px] font-medium text-slate-100">
                            {file.name}
                          </span>
                          {file.is_active && (
                            <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-300">
                              {t("local.activeTag")}
                            </span>
                          )}
                        </div>
                        <p className="truncate font-mono text-[10px] text-slate-500">
                          {file.path}
                        </p>
                      </td>
                      <td className="py-2 pr-2">
                        <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] uppercase text-sky-300">
                          {file.format}
                        </span>
                      </td>
                      <td className="py-2 pr-2 text-[11px] text-slate-300 tabular-nums">
                        {formatBytes(file.size_bytes)}
                      </td>
                      <td className="py-2 pr-2 text-right">
                        {onOpenLoadModal && (
                          <button
                            type="button"
                            onClick={() =>
                              onOpenLoadModal({
                                modelId: file.name,
                                weightsPath: file.path,
                                backend:
                                  file.format === "safetensors"
                                    ? "candle"
                                    : file.format === "uqff"
                                      ? "mistralrs"
                                      : "auto",
                                nvmeQuotaGb: currentQuota,
                              })
                            }
                            className="inline-flex items-center gap-1 rounded-lg bg-sky-500/20 px-2.5 py-1 text-[10px] font-semibold text-sky-200 hover:bg-sky-500/35"
                          >
                            <Rocket className="h-3 w-3" />
                            {t("hub.loadLiveBtn")}
                          </button>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </section>
  );
}
