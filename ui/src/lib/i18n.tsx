import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useState,
  type ReactNode,
} from "react";

export type Locale = "en" | "tr";

const STORAGE_KEY = "velocers_locale";

const EN_MESSAGES = {
  // Brand & Sidebar
  "brand.tagline1": "More Memory Tiers.",
  "brand.tagline2": "More Possibilities.",
  "brand.builtWithRust": "Built with Rust",
  "nav.dashboard": "Dashboard",
  "nav.memory": "Memory Arch",
  "nav.models": "Model Manager",
  "nav.console": "Inference Console",
  "nav.benchmark": "Benchmark Lab",
  "nav.settings": "Settings",
  "nav.about": "About",

  // TopHardwareBar
  "header.title": "VeloceRS Control Center",
  "header.subtitle": "Multi-tier Memory for Large Language Models",
  "header.serving": "Serving: {model}",
  "header.servingTooltip": "Actively served model on the running backend",
  "header.loadingModel": "Loading: {model}",
  "header.gpuCpuMode": "GPU (CPU Mode)",
  "header.noCudaGpu": "No CUDA GPU",
  "header.systemRam": "System RAM",
  "header.nvmeSsd": "NVMe SSD",
  "header.langLabel": "Language",

  // RealTimeGauges
  "gauges.title": "Real-Time Dashboard",
  "gauges.live": "Live",
  "gauges.reconnecting": "Reconnecting",
  "gauges.gpuVram": "GPU VRAM",
  "gauges.cpuFallback": "(CPU fallback)",
  "gauges.ram": "RAM",
  "gauges.nvme": "NVMe",
  "gauges.tokensPerSec": "Token/s",
  "gauges.totalTokens": "Total Tokens",
  "gauges.requestSingular": "request",
  "gauges.requestPlural": "requests",

  // PerformanceMonitor
  "perf.title": "Performance Monitor",
  "perf.gpuUsage": "GPU Usage",
  "perf.ramUsage": "RAM Usage",
  "perf.nvme": "NVMe",
  "perf.tokensPerSec": "Tokens/s",
  "perf.livePts": "Live ({count} pts)",

  // MemoryArchitecture
  "mem.title": "Memory Architecture",
  "mem.layerInspector": "Layer Inspector →",
  "mem.previewBudgetBadge": "Preview Budget ({gb} GB): {model}",
  "mem.previewBadge": "Preview: {model}",
  "mem.activePreviewBadge": "Active + Preview: {model}",
  "mem.servingBadge": "Serving: {model}",
  "mem.activePoolBadge": "Active pool: {budget}",
  "mem.fastTier": "{gb} GB · Fast Tier (Pinned Attn & KV)",
  "mem.balancedTier": "{gb} GB · Balanced Tier (Active Layers)",
  "mem.highCapTier": "{gb} GB · High Capacity (Zero-copy mmap)",
  "mem.activePoolInline": "Active pool budget: {budget}",
  "mem.gibPreview": "{used} / {budget} GiB preview",
  "mem.smartOrch": "Smart Orchestration",
  "mem.tightOrch": "Tight Orchestration",
  "mem.cpuFallbackOrch": "CPU + RAM Fallback",
  "mem.orchSubtitle": "Optimal memory allocation for larger models",
  "mem.layerMap": "Layer Placement Map ({count} blocks)",
  "mem.hoverHint": "Hover any layer block to inspect tier residency",
  "mem.nonWeightOverhead": "Non-weight overhead: {gib} GiB",
  "mem.engineRuntime": "Engine / CUDA Context",
  "mem.activationsScratch": "Activations & Scratch",
  "mem.kvCache": "KV-Cache ({ctx} ctx × {seqs})",
  "mem.pagedAttnFrag": "incl. +{gib} GiB PagedAttn frag",
  "mem.activeSpillover": "Active NVMe Spillover",
  "mem.plannedSuffix": "planned",
  "mem.layersStreamed": "{spill}/{total} layers streamed",
  "mem.exactPlanTitle": "Exact Component-by-Component Allocation Plan",
  "mem.colComponent": "Component / Layer Group",
  "mem.colTier": "Memory Tier",
  "mem.colSize": "Size (GiB)",
  "mem.colNotes": "Orchestration Notes",

  // ModelManager
  "models.title": "Model Manager",
  "models.loadModelBtn": "+ Load Model",
  "models.tabCatalog": "Catalog",
  "models.tabHub": "HF Hub",
  "models.tabLocal": "Local",
  "models.planPreviewBudget": "Plan Preview Budget:",
  "models.planPreviewTooltip":
    "Adjusts only the memory plan preview budget; does not modify the running backend's working_set_budget_bytes.",
  "models.activeServing": "Active (Serving):",
  "models.planPreview": "Plan Preview:",
  "models.activePoolBudget": "Active Pool Budget:",
  "models.noActivePool": "N/A (no active pool)",
  "models.previewBudget": "Preview Budget:",
  "models.bridgePrefix": "Bridge ({backend}):",
  "models.bridgeText": "Text",
  "models.bridgeTools": " + Tool Calling",
  "models.bridgeMultimodalOn": "Image/Audio input enabled",
  "models.bridgeMultimodalOff": "Image/Audio input unsupported (HTTP 400)",
  "models.colModel": "Model",
  "models.colSize": "Size (Q4)",
  "models.colRequirements": "Requirements",
  "models.colStatus": "Status",
  "models.badgeServing": "Serving",
  "models.badgePreview": "Preview",
  "models.badgeNativeMm": "Native: Vision/Audio",
  "models.badgeBridgeTextOnly": "Bridge: Text only",
  "models.loadRowBtn": "Load",
  "models.catalogHint":
    "Click any model row or change Plan Preview Budget to preview VRAM / RAM / NVMe allocation only (does not change or reload the running backend)",
  "models.diffBoth": "Preview model & budget differ — running backend unchanged",
  "models.diffBudget":
    "Preview budget differs — running backend working-set budget unchanged",
  "models.diffModel": "Preview model differs — running backend unchanged",
  "models.diffGeneric": "Preview only — running backend unchanged",

  // HF Hub inside ModelManager
  "hub.searchPlaceholder": "Search HuggingFace GGUF models (e.g. qwen3-coder, gpt-oss)...",
  "hub.ggufOnly": "GGUF only",
  "hub.searchBtn": "Search",
  "hub.searching": "Searching...",
  "hub.noResults": "No matching repositories found.",
  "hub.searchHint":
    "Search HuggingFace above to inspect GGUF headers via HTTP-Range before downloading gigabytes.",
  "hub.downloads": "downloads",
  "hub.inspectBtn": "Inspect",
  "hub.inspecting": "Inspecting...",
  "hub.inspectionTitle": "HTTP-Range GGUF Header Inspection",
  "hub.fetchedInfo": "Fetched {fetched} of {total}",
  "hub.quantFile": "Quantization file:",
  "hub.architecture": "Architecture",
  "hub.quant": "Quantization",
  "hub.layersCtx": "Layers / Ctx",
  "hub.toolCalling": "Tool Calling",
  "hub.yes": "Yes",
  "hub.unclear": "Unclear",
  "hub.estSpeed": "Est. Speed",
  "hub.vram": "VRAM",
  "hub.ram": "RAM",
  "hub.nvmeSpill": "NVMe Spill",
  "hub.kvCache": "KV-Cache",
  "hub.recommended": "Recommended",
  "hub.downloadBtn": "Download (.part)",
  "hub.loadLiveBtn": "Load Live",
  "hub.downloadsQueue": "Downloads",
  "hub.cancelBtn": "Cancel",
  "hub.noDownloads": "No downloads yet.",
  "hub.destDirLabel": "Models dir:",
  "hub.status.downloading": "Downloading",
  "hub.status.completed": "Completed",
  "hub.status.cancelled": "Cancelled",
  "hub.status.failed": "Failed",
  "hub.status.queued": "Queued",

  // Local models inside ModelManager
  "local.refresh": "Refresh",
  "local.empty": "No local .gguf / .uqff / safetensors models found in scanned directories.",
  "local.colFile": "File / Folder",
  "local.colFormat": "Format",
  "local.colSize": "Size",
  "local.colAction": "Action",
  "local.activeTag": "Active",
  "local.scannedDirs": "Scanned:",

  // LoadModelModal
  "modal.title": "Load Live Model",
  "modal.subtitle": "Hot-swap the running VeloceRS inference backend (releases old VRAM/process first).",
  "modal.close": "Close",
  "modal.modelIdLabel": "Model ID or HuggingFace Repo",
  "modal.weightsLabel": "Local Weights Path (optional)",
  "modal.weightsPlaceholder": "/path/to/model.gguf or safetensors dir",
  "modal.quickPickLocal": "Pick a local model...",
  "modal.backendLabel": "Inference Backend",
  "modal.backendAuto": "Auto (Recommended)",
  "modal.backendLlamacpp": "llama.cpp (MoE Offload)",
  "modal.backendCandle": "Candle (Embedded Rust)",
  "modal.backendMistralrs": "mistral.rs (UQFF)",
  "modal.backendMock": "Mock (Test)",
  "modal.installed": "Installed",
  "modal.missing": "Not found",
  "modal.nvmeBudgetLabel": "NVMe Working-Set Budget",
  "modal.ctxSizeLabel": "Context Size",
  "modal.gpuLayersLabel": "GPU Layers (optional)",
  "modal.gpuLayersPlaceholder": "Auto",
  "modal.saveActivePlan": "Save to active_plan.json",
  "modal.syncAgent": "Sync active coding agent config",
  "modal.persistenceHint": "Off by default so active_plan.json and local coding-agent configs are not overwritten silently.",
  "modal.persistenceWarningPlan": "Warning: This will overwrite active_plan.json on disk when the model loads.",
  "modal.persistenceWarningAgent": "Warning: This will overwrite local coding-agent config files (JCode/OpenCode/Hermes) when the model loads.",
  "modal.persistenceWarningBoth": "Warning: This will overwrite both active_plan.json and local coding-agent config files (JCode/OpenCode/Hermes) when the model loads.",
  "modal.rollbackRestored": "Previous backend was restored automatically after the failed load.",
  "modal.submitBtn": "Start Live Load",
  "modal.loadingBtn": "Loading model...",
  "modal.statusLoading": "Loading {model} on {backend} ({phase})...",
  "modal.statusReady": "Loaded {model} ({backend}) in {ms} ms",
  "modal.statusFailed": "Load failed: {error}",

  // InferenceConsole
  "console.title": "Inference Console",
  "console.tabChat": "Chat",
  "console.tabTraffic": "Traffic",
  "console.subConfig": "Config",
  "console.subTraffic": "Live Traffic ({count})",
  "console.welcome": "Hello! I'm VeloceRS.\nYour local AI assistant, ready to help!",
  "console.clearChat": "Clear conversation",
  "console.placeholder": "Type a message (live SSE via /v1/chat/completions)...",
  "console.stop": "Stop generation",
  "console.send": "Send message",
  "console.copyConfig": "Copy Config",
  "console.copied": "Copied",
  "console.waitingConfig": "# Waiting for /api/agents/config from VeloceRS server...",
  "console.trafficAll": "All",
  "console.trafficClear": "Clear",
  "console.trafficRefresh": "Refresh",
  "console.trafficEmpty": "No live agent requests captured yet. Send a request via JCode, Claude Code, OpenCode, Hermes, or Chat.",
  "console.toolCallsLabel": "Tool calls ({count})",
  "console.promptLabel": "Prompt",
  "console.responseLabel": "Response",
  "console.streaming": "Streaming",
  "console.completed": "OK",
  "console.error": "Error",
  "console.tokens": "{in} in / {out} out tok",

  // BenchmarkLab
  "bench.title": "Benchmark Lab",
  "bench.optimal": "Optimal: {chunk} ({mode})",
  "bench.tabDisk": "Disk",
  "bench.tabModelLoad": "Model Load",
  "bench.tabInference": "Inference",
  "bench.nvmeReadSpeed": "NVMe Read Speed",
  "bench.randRead4k": "Random Read (4K)",
  "bench.notMeasured": "Not measured",
  "bench.runTest": "Run test",
  "bench.runBenchmark": "Run Benchmark",
  "bench.measuring": "Measuring...",
  "bench.payload": "Payload:",
  "bench.directIo": "O_DIRECT: {state}",
  "bench.enabled": "Enabled",
  "bench.fallback": "Fallback",
  "bench.alignedBuf": "Aligned Buffer: Yes",
  "bench.procIo": "/proc/self/io: {state}",
  "bench.verified": "Verified",
  "bench.na": "N/A",
  "bench.colMode": "Mode",
  "bench.colChunk": "Chunk",
  "bench.colLogical": "Logical",
  "bench.colPhysical": "Physical (/proc)",
  "bench.colCache": "Cache",
  "bench.runLoadBench": "Run Load Bench",
  "bench.loadPathPlaceholder": "Active weights path (optional override)",
  "bench.activeLoadTime": "Active Load Time",
  "bench.headerParse": "Header Parse",
  "bench.coldRead": "Cold Read (mmap)",
  "bench.warmRead": "Warm Read (cache)",
  "bench.probeLatency": "Backend Probe",
  "bench.poolResidency": "NVMe Pool Residency",
  "bench.spilloverSlab": "Spillover & Optimal Slab",
  "bench.noMmap": "No active mmap weight file loaded in this session. Pass --weights or use --backend candle to monitor live zero-copy layer paging.",
  "bench.runInferenceBench": "Run Inference Bench",
  "bench.maxTokens": "Tokens:",
  "bench.ttft": "TTFT",
  "bench.prefill": "Prefill",
  "bench.decode": "Decode",
  "bench.totalLatency": "Total Latency",
  "bench.throughput": "Throughput",
  "bench.lastLatency": "Last Latency",
  "bench.totalTokens": "Total Tokens",
  "bench.cpuSimd": "CPU SIMD",
  "bench.poolDelta": "Pool Δ: {phys} physical / {log} logical · +{hits} hits / +{misses} misses",

  // Settings & About
  "settings.title": "Control Center Settings",
  "settings.subtitle": "Live polling cadence, language, API bridge endpoints, and Tauri desktop packaging readiness",
  "settings.refreshNow": "Refresh Now",
  "settings.pollingTitle": "Telemetry Polling Interval",
  "settings.pollingDesc": "Lower frequency keeps idle CPU overhead near zero during large model inference.",
  "settings.languageTitle": "Interface Language (EN / TR)",
  "settings.languageDesc": "Switch all Control Center labels between English and Turkish instantly.",
  "settings.endpointsTitle": "Active Local Bridge Endpoints",
  "settings.baseUrl": "Base URL:",
  "settings.bridgeInputs": "Bridge Inputs:",
  "settings.inputsMultimodal": "Text + Tools + Multimodal",
  "settings.inputsTextOnly": "Text + Tools (Image/Audio unsupported · HTTP 400)",
  "about.subtitle": "Pure-Rust Multi-Tier Memory Orchestrator (GPU VRAM + System RAM + NVMe mmap)",
  "about.processorGpu": "Detected Processor & GPU",
  "about.archEngine": "Architecture & Engine",
  "about.backend": "Backend:",
  "about.engineDesc": "Supports single-binary Candle + zero-copy memmap2 sparse MoE streaming, managed llama.cpp tensor-offload MoE, and mistral.rs with self-healing OOM fallback.",
  "about.nvmeProfile": "NVMe Storage Profile",
  "about.measuredSeq": "Measured Seq:",
  "about.tauriReady": "Tauri 2 Ready (src/lib.rs core crate)",
} as const;

export type MessageKey = keyof typeof EN_MESSAGES;

const TR_MESSAGES: Record<MessageKey, string> = {
  // Brand & Sidebar
  "brand.tagline1": "Daha Fazla Bellek Katmanı.",
  "brand.tagline2": "Daha Fazla Olasılık.",
  "brand.builtWithRust": "Rust ile Geliştirildi",
  "nav.dashboard": "Genel Bakış",
  "nav.memory": "Bellek Mimarisi",
  "nav.models": "Model Yöneticisi",
  "nav.console": "Çıkarım Konsolu",
  "nav.benchmark": "Benchmark Lab",
  "nav.settings": "Ayarlar",
  "nav.about": "Hakkında",

  // TopHardwareBar
  "header.title": "VeloceRS Kontrol Merkezi",
  "header.subtitle": "Büyük Dil Modelleri İçin Çok Katmanlı Bellek Orkestratörü",
  "header.serving": "Aktif: {model}",
  "header.servingTooltip": "Çalışan arka uçta aktif sunulan model",
  "header.loadingModel": "Yükleniyor: {model}",
  "header.gpuCpuMode": "GPU (CPU Modu)",
  "header.noCudaGpu": "CUDA GPU Yok",
  "header.systemRam": "Sistem RAM",
  "header.nvmeSsd": "NVMe SSD",
  "header.langLabel": "Dil",

  // RealTimeGauges
  "gauges.title": "Canlı Donanım Paneli",
  "gauges.live": "Canlı",
  "gauges.reconnecting": "Yeniden Bağlanıyor",
  "gauges.gpuVram": "GPU VRAM",
  "gauges.cpuFallback": "(CPU modu)",
  "gauges.ram": "RAM",
  "gauges.nvme": "NVMe",
  "gauges.tokensPerSec": "Token/sn",
  "gauges.totalTokens": "Toplam Token",
  "gauges.requestSingular": "istek",
  "gauges.requestPlural": "istek",

  // PerformanceMonitor
  "perf.title": "Performans İzleyici",
  "perf.gpuUsage": "GPU Kullanımı",
  "perf.ramUsage": "RAM Kullanımı",
  "perf.nvme": "NVMe",
  "perf.tokensPerSec": "Token/sn",
  "perf.livePts": "Canlı ({count} nokta)",

  // MemoryArchitecture
  "mem.title": "Bellek Mimarisi",
  "mem.layerInspector": "Katman İnceleyici →",
  "mem.previewBudgetBadge": "Önizleme Bütçesi ({gb} GB): {model}",
  "mem.previewBadge": "Önizleme: {model}",
  "mem.activePreviewBadge": "Aktif + Önizleme: {model}",
  "mem.servingBadge": "Aktif: {model}",
  "mem.activePoolBadge": "Aktif havuz: {budget}",
  "mem.fastTier": "{gb} GB · Hızlı Katman (Sabit Attn & KV)",
  "mem.balancedTier": "{gb} GB · Dengeli Katman (Aktif Katmanlar)",
  "mem.highCapTier": "{gb} GB · Yüksek Kapasite (Sıfır-kopya mmap)",
  "mem.activePoolInline": "Aktif havuz bütçesi: {budget}",
  "mem.gibPreview": "{used} / {budget} GiB önizleme",
  "mem.smartOrch": "Akıllı Orkestrasyon",
  "mem.tightOrch": "Sıkı Orkestrasyon",
  "mem.cpuFallbackOrch": "CPU + RAM Modu",
  "mem.orchSubtitle": "Büyük modeller için optimum bellek dağılımı",
  "mem.layerMap": "Katman Yerleşim Haritası ({count} blok)",
  "mem.hoverHint": "Katman yerleşimini görmek için blokların üzerine gelin",
  "mem.nonWeightOverhead": "Ağırlık dışı yük: {gib} GiB",
  "mem.engineRuntime": "Motor / CUDA Bağlamı",
  "mem.activationsScratch": "Aktivasyon & Geçici Alan",
  "mem.kvCache": "KV-Cache ({ctx} bağlam × {seqs})",
  "mem.pagedAttnFrag": "+{gib} GiB PagedAttn parçalanma dahil",
  "mem.activeSpillover": "Aktif NVMe Taşması",
  "mem.plannedSuffix": "planlanan",
  "mem.layersStreamed": "{spill}/{total} katman NVMe'den akıyor",
  "mem.exactPlanTitle": "Bileşen Bazlı Detaylı Bellek Yerleşim Planı",
  "mem.colComponent": "Bileşen / Katman Grubu",
  "mem.colTier": "Bellek Katmanı",
  "mem.colSize": "Boyut (GiB)",
  "mem.colNotes": "Orkestrasyon Notları",

  // ModelManager
  "models.title": "Model Yöneticisi",
  "models.loadModelBtn": "+ Model Yükle",
  "models.tabCatalog": "Katalog",
  "models.tabHub": "HF Hub",
  "models.tabLocal": "Yerel",
  "models.planPreviewBudget": "Plan Önizleme Bütçesi:",
  "models.planPreviewTooltip":
    "Yalnızca bellek planı önizleme bütçesini değiştirir; çalışan arka ucun working_set_budget_bytes değerini etkilemez.",
  "models.activeServing": "Aktif (Sunulan):",
  "models.planPreview": "Plan Önizlemesi:",
  "models.activePoolBudget": "Aktif Havuz Bütçesi:",
  "models.noActivePool": "Yok (aktif havuz yok)",
  "models.previewBudget": "Önizleme Bütçesi:",
  "models.bridgePrefix": "Köprü ({backend}):",
  "models.bridgeText": "Metin",
  "models.bridgeTools": " + Araç Çağrısı",
  "models.bridgeMultimodalOn": "Görsel/Ses girişi açık",
  "models.bridgeMultimodalOff": "Görsel/Ses girişi desteklenmiyor (HTTP 400)",
  "models.colModel": "Model",
  "models.colSize": "Boyut (Q4)",
  "models.colRequirements": "Gereksinim",
  "models.colStatus": "Durum",
  "models.badgeServing": "Aktif",
  "models.badgePreview": "Önizleme",
  "models.badgeNativeMm": "Yerel: Görsel/Ses",
  "models.badgeBridgeTextOnly": "Köprü: Yalnızca Metin",
  "models.loadRowBtn": "Yükle",
  "models.catalogHint":
    "VRAM / RAM / NVMe dağılımını önizlemek için bir satıra tıklayın veya bütçe seçin (çalışan arka ucu değiştirmez)",
  "models.diffBoth": "Önizleme modeli ve bütçesi farklı — çalışan arka uç değişmedi",
  "models.diffBudget":
    "Önizleme bütçesi farklı — çalışan arka ucun çalışma-seti bütçesi değişmedi",
  "models.diffModel": "Önizleme modeli farklı — çalışan arka uç değişmedi",
  "models.diffGeneric": "Yalnızca önizleme — çalışan arka uç değişmedi",

  // HF Hub inside ModelManager
  "hub.searchPlaceholder": "HuggingFace GGUF modeli ara (ör. qwen3-coder, gpt-oss)...",
  "hub.ggufOnly": "Yalnızca GGUF",
  "hub.searchBtn": "Ara",
  "hub.searching": "Aranıyor...",
  "hub.noResults": "Eşleşen depo bulunamadı.",
  "hub.searchHint":
    "Gigabaytlar indirmeden önce HTTP-Range ile GGUF başlığını analiz etmek için yukarıdan arama yapın.",
  "hub.downloads": "indirme",
  "hub.inspectBtn": "İncele",
  "hub.inspecting": "İnceleniyor...",
  "hub.inspectionTitle": "HTTP-Range GGUF Başlık Analizi",
  "hub.fetchedInfo": "{total} içinden {fetched} indirildi",
  "hub.quantFile": "Kuantizasyon dosyası:",
  "hub.architecture": "Mimari",
  "hub.quant": "Kuantizasyon",
  "hub.layersCtx": "Katman / Bağlam",
  "hub.toolCalling": "Araç Çağrısı",
  "hub.yes": "Evet",
  "hub.unclear": "Belirsiz",
  "hub.estSpeed": "Tahmini Hız",
  "hub.vram": "VRAM",
  "hub.ram": "RAM",
  "hub.nvmeSpill": "NVMe Taşma",
  "hub.kvCache": "KV-Cache",
  "hub.recommended": "Önerilen",
  "hub.downloadBtn": "İndir (.part)",
  "hub.loadLiveBtn": "Canlı Yükle",
  "hub.downloadsQueue": "İndirmeler",
  "hub.cancelBtn": "İptal",
  "hub.noDownloads": "Henüz indirme yok.",
  "hub.destDirLabel": "Hedef dizin:",
  "hub.status.downloading": "İndiriliyor",
  "hub.status.completed": "Tamamlandı",
  "hub.status.cancelled": "İptal edildi",
  "hub.status.failed": "Hatalı",
  "hub.status.queued": "Sırada",

  // Local models inside ModelManager
  "local.refresh": "Yenile",
  "local.empty": "Taranan dizinlerde yerel .gguf / .uqff / safetensors modeli bulunamadı.",
  "local.colFile": "Dosya / Dizin",
  "local.colFormat": "Biçim",
  "local.colSize": "Boyut",
  "local.colAction": "İşlem",
  "local.activeTag": "Aktif",
  "local.scannedDirs": "Taranan:",

  // LoadModelModal
  "modal.title": "Canlı Model Yükle",
  "modal.subtitle": "Çalışan VeloceRS çıkarım arka ucunda modeli sıcak değiştir (önce eski VRAM/süreç bırakılır).",
  "modal.close": "Kapat",
  "modal.modelIdLabel": "Model Kimliği veya HuggingFace Deposu",
  "modal.weightsLabel": "Yerel Ağırlık Yolu (isteğe bağlı)",
  "modal.weightsPlaceholder": "/yol/model.gguf veya safetensors dizini",
  "modal.quickPickLocal": "Yerel bir model seç...",
  "modal.backendLabel": "Çıkarım Motoru",
  "modal.backendAuto": "Otomatik (Önerilen)",
  "modal.backendLlamacpp": "llama.cpp (MoE Offload)",
  "modal.backendCandle": "Candle (Gömülü Rust)",
  "modal.backendMistralrs": "mistral.rs (UQFF)",
  "modal.backendMock": "Mock (Test)",
  "modal.installed": "Kurulu",
  "modal.missing": "Bulunamadı",
  "modal.nvmeBudgetLabel": "NVMe Çalışma-Seti Bütçesi",
  "modal.ctxSizeLabel": "Bağlam Boyutu",
  "modal.gpuLayersLabel": "GPU Katman (isteğe bağlı)",
  "modal.gpuLayersPlaceholder": "Otomatik",
  "modal.saveActivePlan": "active_plan.json dosyasına kaydet",
  "modal.syncAgent": "Aktif kodlama ajanı ayarlarını eşitle",
  "modal.persistenceHint": "active_plan.json ve yerel kodlama ajanı ayarlarının sessizce değişmemesi için varsayılan olarak kapalıdır.",
  "modal.persistenceWarningPlan": "Uyarı: Model yüklendiğinde diskteki active_plan.json dosyasının üzerine yazılacak.",
  "modal.persistenceWarningAgent": "Uyarı: Model yüklendiğinde yerel kodlama ajanı yapılandırma dosyalarının (JCode/OpenCode/Hermes) üzerine yazılacak.",
  "modal.persistenceWarningBoth": "Uyarı: Model yüklendiğinde hem active_plan.json hem de yerel kodlama ajanı yapılandırma dosyalarının (JCode/OpenCode/Hermes) üzerine yazılacak.",
  "modal.rollbackRestored": "Başarısız yüklemenin ardından önceki arka uç otomatik olarak geri yüklendi.",
  "modal.submitBtn": "Canlı Yüklemeyi Başlat",
  "modal.loadingBtn": "Model yükleniyor...",
  "modal.statusLoading": "{model} ({backend}) yükleniyor ({phase})...",
  "modal.statusReady": "{model} ({backend}) {ms} ms içinde yüklendi",
  "modal.statusFailed": "Yükleme başarısız: {error}",

  // InferenceConsole
  "console.title": "Çıkarım Konsolu",
  "console.tabChat": "Sohbet",
  "console.tabTraffic": "Trafik",
  "console.subConfig": "Yapılandırma",
  "console.subTraffic": "Canlı Trafik ({count})",
  "console.welcome": "Merhaba! Ben VeloceRS.\nYerel yapay zeka asistanınız hazır!",
  "console.clearChat": "Sohbeti temizle",
  "console.placeholder": "Mesaj yazın (/v1/chat/completions canlı SSE akışı)...",
  "console.stop": "Üretimi durdur",
  "console.send": "Mesaj gönder",
  "console.copyConfig": "Ayarları Kopyala",
  "console.copied": "Kopyalandı",
  "console.waitingConfig": "# VeloceRS sunucusundan /api/agents/config bekleniyor...",
  "console.trafficAll": "Tümü",
  "console.trafficClear": "Temizle",
  "console.trafficRefresh": "Yenile",
  "console.trafficEmpty": "Henüz yakalanan canlı ajan isteği yok. JCode, Claude Code, OpenCode, Hermes veya Sohbet üzerinden istek gönderin.",
  "console.toolCallsLabel": "Araç çağrıları ({count})",
  "console.promptLabel": "İstek",
  "console.responseLabel": "Yanıt",
  "console.streaming": "Akıyor",
  "console.completed": "Tamam",
  "console.error": "Hata",
  "console.tokens": "{in} giriş / {out} çıkış tok",

  // BenchmarkLab
  "bench.title": "Benchmark Lab",
  "bench.optimal": "Optimal: {chunk} ({mode})",
  "bench.tabDisk": "Disk",
  "bench.tabModelLoad": "Model Yükleme",
  "bench.tabInference": "Çıkarım",
  "bench.nvmeReadSpeed": "NVMe Okuma Hızı",
  "bench.randRead4k": "Rastgele Okuma (4K)",
  "bench.notMeasured": "Ölçülmedi",
  "bench.runTest": "Testi başlat",
  "bench.runBenchmark": "Benchmark Başlat",
  "bench.measuring": "Ölçülüyor...",
  "bench.payload": "Boyut:",
  "bench.directIo": "O_DIRECT: {state}",
  "bench.enabled": "Açık",
  "bench.fallback": "Yedek",
  "bench.alignedBuf": "Hizalı Tampon: Evet",
  "bench.procIo": "/proc/self/io: {state}",
  "bench.verified": "Doğrulandı",
  "bench.na": "Yok",
  "bench.colMode": "Mod",
  "bench.colChunk": "Blok",
  "bench.colLogical": "Mantıksal",
  "bench.colPhysical": "Fiziksel (/proc)",
  "bench.colCache": "Önbellek",
  "bench.runLoadBench": "Yükleme Testi",
  "bench.loadPathPlaceholder": "Aktif ağırlık yolu (isteğe bağlı)",
  "bench.activeLoadTime": "Aktif Yükleme Süresi",
  "bench.headerParse": "Başlık Ayrıştırma",
  "bench.coldRead": "Soğuk Okuma (mmap)",
  "bench.warmRead": "Sıcak Okuma (önbellek)",
  "bench.probeLatency": "Motor Yoklama",
  "bench.poolResidency": "NVMe Havuz Yerleşimi",
  "bench.spilloverSlab": "Taşma & Optimal Blok",
  "bench.noMmap": "Bu oturumda aktif mmap ağırlık dosyası yüklü değil. Canlı sıfır-kopya katman akışını izlemek için --weights veya --backend candle kullanın.",
  "bench.runInferenceBench": "Çıkarım Testi",
  "bench.maxTokens": "Token:",
  "bench.ttft": "TTFT",
  "bench.prefill": "Prefill",
  "bench.decode": "Decode",
  "bench.totalLatency": "Toplam Süre",
  "bench.throughput": "Üretim Hızı",
  "bench.lastLatency": "Son Gecikme",
  "bench.totalTokens": "Toplam Token",
  "bench.cpuSimd": "CPU SIMD",
  "bench.poolDelta": "Havuz Δ: {phys} fiziksel / {log} mantıksal · +{hits} isabet / +{misses} ıska",

  // Settings & About
  "settings.title": "Kontrol Merkezi Ayarları",
  "settings.subtitle": "Telemetri yenileme sıklığı, dil seçimi, API köprü uçları ve Tauri masaüstü hazırlığı",
  "settings.refreshNow": "Şimdi Yenile",
  "settings.pollingTitle": "Telemetri Yenileme Aralığı",
  "settings.pollingDesc": "Daha uzun aralık büyük model çıkarımı sırasında boşta CPU yükünü sıfıra yakın tutar.",
  "settings.languageTitle": "Arayüz Dili (EN / TR)",
  "settings.languageDesc": "Tüm Kontrol Merkezi metinlerini anında İngilizce ve Türkçe arasında değiştirin.",
  "settings.endpointsTitle": "Aktif Yerel Köprü Uç Noktaları",
  "settings.baseUrl": "Temel URL:",
  "settings.bridgeInputs": "Köprü Girdileri:",
  "settings.inputsMultimodal": "Metin + Araçlar + Multimodal",
  "settings.inputsTextOnly": "Metin + Araçlar (Görsel/Ses kapalı · HTTP 400)",
  "about.subtitle": "Saf Rust Çok Katmanlı Bellek Orkestratörü (GPU VRAM + Sistem RAM + NVMe mmap)",
  "about.processorGpu": "Algılanan İşlemci ve GPU",
  "about.archEngine": "Mimari ve Motor",
  "about.backend": "Arka uç:",
  "about.engineDesc": "Tek-binary Candle + sıfır-kopya memmap2 seyrek MoE akışı, yönetilen llama.cpp tensor-offload MoE ve kendi kendini onaran OOM korumalı mistral.rs destekler.",
  "about.nvmeProfile": "NVMe Depolama Profili",
  "about.measuredSeq": "Ölçülen Sıralı:",
  "about.tauriReady": "Tauri 2 Hazır (src/lib.rs çekirdek crate)",
};

const MESSAGES: Record<Locale, Record<MessageKey, string>> = {
  en: EN_MESSAGES,
  tr: TR_MESSAGES,
};

export function translate(
  locale: Locale,
  key: MessageKey,
  vars?: Record<string, string | number>
): string {
  const dict = MESSAGES[locale] ?? EN_MESSAGES;
  let template: string = dict[key] ?? EN_MESSAGES[key] ?? key;
  if (vars) {
    for (const [k, v] of Object.entries(vars)) {
      template = template.replaceAll(`{${k}}`, String(v));
    }
  }
  return template;
}

interface I18nContextValue {
  locale: Locale;
  setLocale: (next: Locale) => void;
  t: (key: MessageKey, vars?: Record<string, string | number>) => string;
}

const DEFAULT_CONTEXT: I18nContextValue = {
  locale: "en",
  setLocale: () => {},
  t: (key, vars) => translate("en", key, vars),
};

const I18nContext = createContext<I18nContextValue>(DEFAULT_CONTEXT);

export function I18nProvider({
  children,
  initialLocale,
}: {
  children: ReactNode;
  initialLocale?: Locale;
}) {
  const [locale, setLocaleState] = useState<Locale>(initialLocale ?? "en");

  useEffect(() => {
    if (initialLocale) return;
    try {
      const saved = window.localStorage.getItem(STORAGE_KEY);
      if (saved === "tr" || saved === "en") {
        setLocaleState(saved);
      }
    } catch {
      // Storage unavailable (private context / SSR)
    }
  }, [initialLocale]);

  const setLocale = useCallback((next: Locale) => {
    setLocaleState(next);
    try {
      window.localStorage.setItem(STORAGE_KEY, next);
    } catch {
      // Ignore persistence failures
    }
  }, []);

  const t = useCallback(
    (key: MessageKey, vars?: Record<string, string | number>) =>
      translate(locale, key, vars),
    [locale]
  );

  return (
    <I18nContext.Provider value={{ locale, setLocale, t }}>
      {children}
    </I18nContext.Provider>
  );
}

export function useI18n(): I18nContextValue {
  return useContext(I18nContext);
}
