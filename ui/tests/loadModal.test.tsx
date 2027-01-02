import assert from "node:assert/strict";
import test from "node:test";
import { renderToStaticMarkup } from "react-dom/server";
import { I18nProvider } from "../src/lib/i18n";
import { LoadModelModal } from "../src/components/LoadModelModal";
import {
  DEFAULT_LOAD_PERSISTENCE,
  buildLoadModelRequest,
  computePersistenceWarningKey,
  normalizeServerLoadState,
  rehydrateLoadState,
  shouldPollLoadState,
} from "../src/lib/loadModalState";
import type {
  AvailableBackends,
  ModelLoadState,
  ModelLoadStatusResponse,
} from "../src/types/api";

const AVAILABLE_BACKENDS: AvailableBackends = {
  llamacpp: true,
  mistralrs: false,
  candle: true,
  mock: true,
};

function makeStatusResponse(state: ModelLoadState): ModelLoadStatusResponse {
  return {
    state,
    active_model: "prev-model",
    active_backend: "llamacpp-moe",
    active_weights_path: "/models/prev.gguf",
    load_duration_ms: 1200,
    available_backends: AVAILABLE_BACKENDS,
  };
}

function renderModal(
  locale: "en" | "tr",
  extraProps: Partial<React.ComponentProps<typeof LoadModelModal>> = {}
): string {
  return renderToStaticMarkup(
    <I18nProvider initialLocale={locale}>
      <LoadModelModal
        open
        localModels={[]}
        availableBackends={AVAILABLE_BACKENDS}
        onClose={() => {}}
        onLoaded={() => {}}
        {...extraProps}
      />
    </I18nProvider>
  );
}

test("LoadModelModal defaults persistence checkboxes to false without overwrite warning", () => {
  assert.deepEqual(DEFAULT_LOAD_PERSISTENCE, {
    savePlan: false,
    syncAgent: false,
  });
  assert.equal(computePersistenceWarningKey(false, false), null);

  const req = buildLoadModelRequest({
    modelId: "ggml-org/gpt-oss-20b-GGUF",
    weightsPath: "",
    backend: "auto",
    nvmeQuotaGb: 50,
    ctxSize: 32768,
    gpuLayers: "",
  });
  assert.equal(req.save_active_plan, false);
  assert.equal(req.sync_agent_config, false);

  const htmlEn = renderModal("en");
  const checkboxInputs = htmlEn.match(/<input[^>]*type="checkbox"[^>]*>/g) ?? [];
  assert.equal(checkboxInputs.length, 2);
  for (const input of checkboxInputs) {
    assert.doesNotMatch(input, /\bchecked=""/);
  }
  assert.match(htmlEn, /Off by default/);
  assert.doesNotMatch(htmlEn, /Warning: This will overwrite/);

  const htmlTr = renderModal("tr");
  assert.match(htmlTr, /varsayılan olarak kapalıdır/);
  assert.doesNotMatch(htmlTr, /Uyarı: Model yüklendiğinde/);
});

test("LoadModelModal displays explicit opt-in overwrite warnings in EN and TR", () => {
  assert.equal(
    computePersistenceWarningKey(true, false),
    "modal.persistenceWarningPlan"
  );
  assert.equal(
    computePersistenceWarningKey(false, true),
    "modal.persistenceWarningAgent"
  );
  assert.equal(
    computePersistenceWarningKey(true, true),
    "modal.persistenceWarningBoth"
  );

  const optInReq = buildLoadModelRequest({
    modelId: "test-model",
    weightsPath: "/models/test.gguf",
    backend: "llamacpp",
    nvmeQuotaGb: 50,
    ctxSize: 16384,
    gpuLayers: "20",
    savePlan: true,
    syncAgent: true,
  });
  assert.equal(optInReq.save_active_plan, true);
  assert.equal(optInReq.sync_agent_config, true);
  assert.equal(optInReq.gpu_layers, 20);

  const planOnlyEn = renderModal("en", { initialSavePlan: true });
  assert.match(planOnlyEn, /Warning: This will overwrite active_plan\.json/);

  const agentOnlyEn = renderModal("en", { initialSyncAgent: true });
  assert.match(
    agentOnlyEn,
    /Warning: This will overwrite local coding-agent config files/
  );

  const bothTr = renderModal("tr", {
    initialSavePlan: true,
    initialSyncAgent: true,
  });
  assert.match(
    bothTr,
    /Uyarı: Model yüklendiğinde hem active_plan\.json hem de yerel kodlama ajanı/
  );
});

test("LoadModelModal renders loading, ready, and failed (with rollback) states", () => {
  const loadingState: ModelLoadState = {
    status: "loading",
    load_id: "load-1",
    target_model: "Qwen3-30B-A3B",
    target_backend: "llamacpp",
    phase: "spawning",
    started_at_unix_secs: 1735700000,
  };
  const loadingHtml = renderModal("en", { initialLoadState: loadingState });
  assert.match(loadingHtml, /Loading Qwen3-30B-A3B on llamacpp \(spawning\)\.\.\./);
  assert.match(loadingHtml, /Loading model\.\.\./);
  assert.match(loadingHtml, /<button[^>]*type="submit"[^>]*disabled=""/);

  const readyState: ModelLoadState = {
    status: "ready",
    load_id: "load-1",
    model_id: "Qwen3-30B-A3B",
    backend_label: "llamacpp-moe",
    load_duration_ms: 4231.6,
    completed_at_unix_secs: 1735700005,
  };
  const readyHtml = renderModal("en", { initialLoadState: readyState });
  assert.match(readyHtml, /Loaded Qwen3-30B-A3B \(llamacpp-moe\) in 4232 ms/);

  const failedWithRollback: ModelLoadState = {
    status: "failed",
    load_id: "load-2",
    target_model: "Broken-Model",
    target_backend: "llamacpp",
    error: "spawn error: binary exited",
    failed_at_unix_secs: 1735700010,
    rollback_succeeded: true,
  };
  const failedEn = renderModal("en", { initialLoadState: failedWithRollback });
  assert.match(failedEn, /Load failed: spawn error: binary exited/);
  assert.match(failedEn, /Previous backend was restored automatically/);

  const failedTr = renderModal("tr", { initialLoadState: failedWithRollback });
  assert.match(failedTr, /Yükleme başarısız: spawn error: binary exited/);
  assert.match(failedTr, /önceki arka uç otomatik olarak geri yüklendi/);

  const failedNoRollback = renderModal("en", {
    initialLoadState: { ...failedWithRollback, rollback_succeeded: false },
  });
  assert.match(failedNoRollback, /Load failed: spawn error: binary exited/);
  assert.doesNotMatch(
    failedNoRollback,
    /Previous backend was restored automatically/
  );
});

test("Modal close and reopen re-hydrates loading, ready, failed, idle, and error states from server", async () => {
  let fetchCalls = 0;

  // Simulate reopening while server is still loading
  const loadingState: ModelLoadState = {
    status: "loading",
    load_id: "reopen-1",
    target_model: "gpt-oss-20B",
    target_backend: "llamacpp",
    phase: "probing",
    started_at_unix_secs: 1735700100,
  };
  const rehydratedLoading = await rehydrateLoadState(async () => {
    fetchCalls += 1;
    return makeStatusResponse(loadingState);
  });
  assert.equal(fetchCalls, 1);
  assert.deepEqual(rehydratedLoading, loadingState);
  assert.equal(shouldPollLoadState(rehydratedLoading), true);

  const reopenedLoadingHtml = renderModal("en", {
    initialLoadState: rehydratedLoading,
  });
  assert.match(reopenedLoadingHtml, /Loading gpt-oss-20B on llamacpp \(probing\)\.\.\./);
  assert.match(reopenedLoadingHtml, /<button[^>]*type="submit"[^>]*disabled=""/);

  // Simulate reopening after load completed
  const readyState: ModelLoadState = {
    status: "ready",
    load_id: "reopen-1",
    model_id: "gpt-oss-20B",
    backend_label: "llamacpp-moe",
    load_duration_ms: 2100,
    completed_at_unix_secs: 1735700102,
  };
  const rehydratedReady = await rehydrateLoadState(async () => {
    fetchCalls += 1;
    return makeStatusResponse(readyState);
  });
  assert.equal(fetchCalls, 2);
  assert.deepEqual(rehydratedReady, readyState);
  assert.equal(shouldPollLoadState(rehydratedReady), false);

  // Simulate reopening after load failed
  const failedState: ModelLoadState = {
    status: "failed",
    load_id: "reopen-2",
    target_model: "bad-model",
    target_backend: "candle",
    error: "readiness timeout",
    failed_at_unix_secs: 1735700200,
    rollback_succeeded: true,
  };
  const rehydratedFailed = await rehydrateLoadState(async () => {
    fetchCalls += 1;
    return makeStatusResponse(failedState);
  });
  assert.equal(fetchCalls, 3);
  assert.deepEqual(rehydratedFailed, failedState);
  assert.equal(shouldPollLoadState(rehydratedFailed), false);

  // Simulate idle server state and network error
  const rehydratedIdle = await rehydrateLoadState(async () =>
    makeStatusResponse({ status: "idle" })
  );
  assert.equal(rehydratedIdle, null);
  assert.equal(normalizeServerLoadState({ status: "idle" }), null);

  const rehydratedError = await rehydrateLoadState(async () => {
    throw new Error("network unreachable");
  });
  assert.equal(rehydratedError, null);
  assert.equal(shouldPollLoadState(rehydratedError), false);
});
