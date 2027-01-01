import { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  Check,
  Copy,
  RefreshCw,
  Send,
  Square,
  SquareTerminal,
  Trash2,
  Wrench,
} from "lucide-react";
import type { AgentConfigsResponse, AgentTrafficEntry } from "../types/api";
import { velocersApi } from "../lib/api";
import { useI18n } from "../lib/i18n";
import { VeloceLogo } from "./Sidebar";

type ConsoleTab =
  | "chat"
  | "traffic"
  | "jcode"
  | "claude_code"
  | "opencode"
  | "hermes";

type AgentSubView = "config" | "traffic";

interface ChatMsg {
  id: string;
  role: "user" | "assistant";
  content: string;
  time: string;
  error?: boolean;
}

interface InferenceConsoleProps {
  activeModel: string;
  backendLabel: string;
  agentConfigs: AgentConfigsResponse | null;
  onCompletionDone?: () => void;
  expanded?: boolean;
  initialTab?: ConsoleTab;
  initialTraffic?: AgentTrafficEntry[];
}

const AGENT_LABELS: Record<string, string> = {
  jcode: "JCode",
  claude_code: "Claude Code",
  opencode: "OpenCode",
  hermes: "Hermes",
  webui: "WebUI",
  openai_client: "OpenAI",
  anthropic_client: "Anthropic",
};

function nowTime(): string {
  const d = new Date();
  return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

function formatUnixTime(secs: number): string {
  if (!secs) return "--:--:--";
  const d = new Date(secs * 1000);
  return d.toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

export function InferenceConsole({
  activeModel,
  backendLabel,
  agentConfigs,
  onCompletionDone,
  expanded = false,
  initialTab = "chat",
  initialTraffic = [],
}: InferenceConsoleProps) {
  const { locale, t } = useI18n();
  const [tab, setTab] = useState<ConsoleTab>(initialTab);
  const [agentSubView, setAgentSubView] = useState<AgentSubView>("config");
  const [trafficFilter, setTrafficFilter] = useState<string>("all");
  const [traffic, setTraffic] = useState<AgentTrafficEntry[]>(initialTraffic);
  const [messages, setMessages] = useState<ChatMsg[]>([
    {
      id: "welcome",
      role: "assistant",
      content: t("console.welcome"),
      time: nowTime(),
    },
  ]);
  const [input, setInput] = useState("");
  const [streaming, setStreaming] = useState(false);
  const [copiedTab, setCopiedTab] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    setMessages((prev) =>
      prev.map((m) =>
        m.id === "welcome" ? { ...m, content: t("console.welcome") } : m
      )
    );
  }, [locale, t]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const fetchTraffic = useCallback(async () => {
    try {
      const res = await velocersApi.getTraffic({ limit: 50 });
      setTraffic(res.entries);
    } catch {
      // ignore polling error
    }
  }, []);

  const isAgentTab =
    tab === "jcode" ||
    tab === "claude_code" ||
    tab === "opencode" ||
    tab === "hermes";
  const showingTraffic = tab === "traffic" || (isAgentTab && agentSubView === "traffic");

  useEffect(() => {
    if (!showingTraffic) return;
    void fetchTraffic();
    const id = window.setInterval(() => {
      void fetchTraffic();
    }, 2000);
    return () => window.clearInterval(id);
  }, [showingTraffic, fetchTraffic]);

  async function handleSend() {
    const prompt = input.trim();
    if (!prompt || streaming) return;

    const userMsg: ChatMsg = {
      id: `u_${Date.now()}`,
      role: "user",
      content: prompt,
      time: nowTime(),
    };
    const assistantId = `a_${Date.now() + 1}`;
    const assistantMsg: ChatMsg = {
      id: assistantId,
      role: "assistant",
      content: "",
      time: nowTime(),
    };

    const historyForApi = [
      ...messages
        .filter((m) => m.id !== "welcome" && !m.error)
        .map((m) => ({ role: m.role, content: m.content })),
      { role: "user" as const, content: prompt },
    ];

    setMessages((prev) => [...prev, userMsg, assistantMsg]);
    setInput("");
    setStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      await velocersApi.streamChat(
        historyForApi,
        activeModel,
        (delta) => {
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantId ? { ...m, content: m.content + delta } : m
            )
          );
        },
        controller.signal
      );
      onCompletionDone?.();
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        const msg = err instanceof Error ? err.message : String(err);
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? {
                  ...m,
                  content: m.content
                    ? `${m.content}\n\n[Error: ${msg}]`
                    : `Error: ${msg}`,
                  error: true,
                }
              : m
          )
        );
      }
    } finally {
      abortRef.current = null;
      setStreaming(false);
    }
  }

  function handleStop() {
    abortRef.current?.abort();
  }

  function handleClearChat() {
    if (streaming) handleStop();
    setMessages([
      {
        id: "welcome",
        role: "assistant",
        content: t("console.welcome"),
        time: nowTime(),
      },
    ]);
  }

  async function handleClearTraffic() {
    try {
      await velocersApi.clearTraffic();
      setTraffic([]);
    } catch {
      // ignore
    }
  }

  async function handleCopy(text: string, key: string) {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedTab(key);
      setTimeout(() => setCopiedTab(null), 1800);
    } catch {
      // Clipboard API unavailable in restricted context
    }
  }

  const tabs: Array<{ id: ConsoleTab; label: string; protocol?: string }> = [
    { id: "chat", label: t("console.tabChat") },
    { id: "traffic", label: t("console.tabTraffic") },
    { id: "jcode", label: "JCode", protocol: "OpenAI /v1/chat/completions" },
    {
      id: "claude_code",
      label: "Claude Code",
      protocol: "Anthropic /v1/messages",
    },
    {
      id: "opencode",
      label: "OpenCode",
      protocol: "OpenAI /v1/chat/completions",
    },
    { id: "hermes", label: "Hermes", protocol: "OpenAI /v1/chat/completions" },
  ];

  const activeConfigText = !isAgentTab
    ? ""
    : (agentConfigs?.agents[tab] ?? t("console.waitingConfig"));

  const activeTabMeta = tabs.find((x) => x.id === tab);

  const visibleTraffic = isAgentTab
    ? traffic.filter((e) => e.agent === tab)
    : trafficFilter === "all"
      ? traffic
      : traffic.filter((e) => e.agent === trafficFilter);

  const agentTrafficCount = isAgentTab
    ? traffic.filter((e) => e.agent === tab).length
    : traffic.length;

  function renderTrafficList() {
    return (
      <div className="mt-2.5 flex flex-1 flex-col gap-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          {tab === "traffic" ? (
            <div className="flex flex-wrap gap-1">
              {[
                { id: "all", label: t("console.trafficAll") },
                { id: "jcode", label: "JCode" },
                { id: "claude_code", label: "Claude" },
                { id: "opencode", label: "OpenCode" },
                { id: "hermes", label: "Hermes" },
                { id: "webui", label: "WebUI" },
              ].map((f) => (
                <button
                  key={f.id}
                  type="button"
                  onClick={() => setTrafficFilter(f.id)}
                  className={`rounded-md px-2 py-0.5 text-[10px] font-medium ${
                    trafficFilter === f.id
                      ? "bg-sky-500/25 text-sky-200"
                      : "bg-slate-900 text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {f.label}
                </button>
              ))}
            </div>
          ) : (
            <span className="text-[11px] text-slate-400">
              {AGENT_LABELS[tab] ?? tab} · {visibleTraffic.length}
            </span>
          )}
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => void fetchTraffic()}
              className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-900 px-2 py-0.5 text-[10px] text-slate-300 hover:bg-slate-800"
            >
              <RefreshCw className="h-3 w-3" />
              {t("console.trafficRefresh")}
            </button>
            <button
              type="button"
              onClick={() => void handleClearTraffic()}
              className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-900 px-2 py-0.5 text-[10px] text-slate-300 hover:bg-slate-800"
            >
              <Trash2 className="h-3 w-3" />
              {t("console.trafficClear")}
            </button>
          </div>
        </div>

        <div
          className={`space-y-2 overflow-y-auto pr-1 ${
            expanded ? "max-h-[430px] min-h-[260px]" : "max-h-[168px] min-h-[120px]"
          }`}
        >
          {visibleTraffic.length === 0 ? (
            <p className="rounded-xl border border-slate-800/70 bg-slate-950/50 px-3 py-5 text-center text-[11px] text-slate-400">
              {t("console.trafficEmpty")}
            </p>
          ) : (
            visibleTraffic.map((entry) => (
              <div
                key={entry.id}
                className="rounded-xl border border-slate-800/90 bg-slate-950/75 p-2.5 text-[11px]"
              >
                <div className="flex flex-wrap items-center justify-between gap-1.5">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="rounded bg-sky-500/20 px-1.5 py-0.5 text-[10px] font-semibold text-sky-200">
                      {AGENT_LABELS[entry.agent] ?? entry.agent}
                    </span>
                    <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-300 uppercase">
                      {entry.protocol}
                    </span>
                    <span
                      className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                        entry.status === "completed"
                          ? "bg-emerald-500/15 text-emerald-300"
                          : entry.status === "error"
                            ? "bg-rose-500/15 text-rose-300"
                            : "bg-amber-500/15 text-amber-200"
                      }`}
                    >
                      {entry.status === "completed"
                        ? t("console.completed")
                        : entry.status === "error"
                          ? t("console.error")
                          : t("console.streaming")}
                      {entry.http_status ? ` ${entry.http_status}` : ""}
                    </span>
                    <span className="text-[10px] text-slate-500 tabular-nums">
                      {formatUnixTime(entry.timestamp_unix_secs)}
                    </span>
                  </div>
                  <div className="flex flex-wrap items-center gap-2 text-[10px] text-slate-400 tabular-nums">
                    {entry.ttft_ms != null && (
                      <span className="text-sky-300">
                        TTFT {entry.ttft_ms.toFixed(0)}ms
                      </span>
                    )}
                    {entry.tokens_per_sec != null && (
                      <span className="text-violet-300">
                        {entry.tokens_per_sec.toFixed(1)} t/s
                      </span>
                    )}
                    {entry.output_tokens != null && (
                      <span>
                        {t("console.tokens", {
                          in: entry.input_tokens ?? 0,
                          out: entry.output_tokens,
                        })}
                      </span>
                    )}
                  </div>
                </div>

                {entry.prompt_preview && (
                  <p className="mt-1.5 truncate text-[11px] text-slate-300">
                    <span className="text-slate-500">
                      {t("console.promptLabel")}:{" "}
                    </span>
                    {entry.prompt_preview}
                  </p>
                )}

                {entry.response_preview && (
                  <p className="mt-0.5 truncate text-[11px] text-emerald-200/85">
                    <span className="text-slate-500">
                      {t("console.responseLabel")}:{" "}
                    </span>
                    {entry.response_preview}
                  </p>
                )}

                {entry.tool_calls.length > 0 && (
                  <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
                    <span className="inline-flex items-center gap-1 text-[10px] font-medium text-amber-300">
                      <Wrench className="h-3 w-3" />
                      {t("console.toolCallsLabel", {
                        count: entry.tool_calls.length,
                      })}
                    </span>
                    {entry.tool_calls.map((tc) => (
                      <span
                        key={tc.id}
                        title={tc.arguments_preview}
                        className="inline-flex max-w-full items-center gap-1 truncate rounded-md border border-amber-400/30 bg-amber-500/10 px-1.5 py-0.5 font-mono text-[10px] text-amber-200"
                      >
                        <strong>{tc.name}</strong>
                        {tc.arguments_preview && (
                          <span className="truncate text-amber-100/75">
                            {tc.arguments_preview}
                          </span>
                        )}
                      </span>
                    ))}
                  </div>
                )}

                {entry.error && (
                  <p className="mt-1 text-[10px] text-rose-300">{entry.error}</p>
                )}
              </div>
            ))
          )}
        </div>
      </div>
    );
  }

  return (
    <section className="veloce-panel flex flex-col justify-between rounded-2xl p-5">
      {/* Header + Tabs */}
      <div>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <SquareTerminal className="h-4.5 w-4.5 text-sky-400" />
            <h3 className="text-[15px] font-semibold text-slate-100">
              {t("console.title")}
            </h3>
          </div>
          <div className="flex items-center gap-2">
            <span className="truncate text-[11px] text-slate-400">
              {activeModel}
            </span>
            {tab === "chat" && messages.length > 1 && (
              <button
                type="button"
                onClick={handleClearChat}
                title={t("console.clearChat")}
                className="rounded p-1 text-slate-500 transition-colors hover:bg-slate-800 hover:text-slate-300"
              >
                <Trash2 className="h-3.5 w-3.5" />
              </button>
            )}
          </div>
        </div>

        <div className="mt-3 flex flex-wrap gap-1 border-b border-slate-800/80 pb-2">
          {tabs.map((item) => {
            const isActive = tab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setTab(item.id)}
                className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-medium transition-all ${
                  isActive
                    ? "bg-sky-500/20 text-sky-200 shadow-[inset_0_0_0_1px_rgba(56,189,248,0.45)]"
                    : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200"
                }`}
              >
                {item.id === "traffic" && <Activity className="h-3 w-3" />}
                {item.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Tab Content */}
      {tab === "chat" ? (
        <div className="mt-3 flex flex-1 flex-col justify-between">
          <div
            className={`space-y-2.5 overflow-y-auto pr-1 ${
              expanded ? "max-h-[460px] min-h-[300px]" : "max-h-[168px] min-h-[120px]"
            }`}
          >
            {messages.map((msg) => (
              <div
                key={msg.id}
                className={`flex items-start gap-2.5 ${
                  msg.role === "user" ? "justify-end" : "justify-start"
                }`}
              >
                {msg.role === "assistant" && (
                  <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-sky-400/25 bg-sky-500/10">
                    <VeloceLogo className="h-4.5 w-4.5" />
                  </div>
                )}
                <div
                  className={`max-w-[85%] rounded-xl px-3.5 py-2 text-xs leading-relaxed ${
                    msg.role === "user"
                      ? "border border-sky-400/35 bg-sky-500/20 text-sky-50"
                      : msg.error
                        ? "border border-rose-400/35 bg-rose-950/50 text-rose-200"
                        : "border border-slate-700/60 bg-slate-900/80 text-slate-200"
                  }`}
                >
                  <p className="whitespace-pre-wrap break-words">
                    {msg.content || (streaming ? "…" : "")}
                  </p>
                  <span className="mt-1 block text-right text-[10px] text-slate-500 tabular-nums">
                    {msg.time}
                    {msg.role === "assistant" ? ` · ${backendLabel}` : ""}
                  </span>
                </div>
              </div>
            ))}
            <div ref={bottomRef} />
          </div>

          <form
            onSubmit={(e) => {
              e.preventDefault();
              void handleSend();
            }}
            className="mt-3 flex items-center gap-2"
          >
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder={t("console.placeholder")}
              disabled={streaming}
              className="flex-1 rounded-xl border border-slate-700/70 bg-slate-950/85 px-3.5 py-2 text-xs text-slate-100 placeholder-slate-500 transition-colors focus:border-sky-400/60 focus:outline-none disabled:opacity-60"
            />
            {streaming ? (
              <button
                type="button"
                onClick={handleStop}
                className="flex h-8.5 w-9 shrink-0 items-center justify-center rounded-xl border border-rose-400/40 bg-rose-500/20 text-rose-300 transition-colors hover:bg-rose-500/30"
                title={t("console.stop")}
              >
                <Square className="h-3.5 w-3.5 fill-current" />
              </button>
            ) : (
              <button
                type="submit"
                disabled={!input.trim()}
                className="flex h-8.5 w-9 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-sky-400 to-blue-600 text-white shadow-[0_0_14px_rgba(56,189,248,0.4)] transition-all hover:brightness-110 disabled:opacity-40 disabled:shadow-none"
                title={t("console.send")}
              >
                <Send className="h-3.5 w-3.5" />
              </button>
            )}
          </form>
        </div>
      ) : tab === "traffic" ? (
        renderTrafficList()
      ) : (
        <div className="mt-3 flex flex-1 flex-col justify-between">
          <div className="flex flex-wrap items-center justify-between gap-2 pb-2">
            <div className="flex items-center gap-1 rounded-lg border border-slate-800 bg-slate-950/70 p-0.5 text-[10px] font-medium">
              <button
                type="button"
                onClick={() => setAgentSubView("config")}
                className={`rounded-md px-2 py-0.5 ${
                  agentSubView === "config"
                    ? "bg-sky-500/25 text-sky-200"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {t("console.subConfig")}
              </button>
              <button
                type="button"
                onClick={() => setAgentSubView("traffic")}
                className={`rounded-md px-2 py-0.5 ${
                  agentSubView === "traffic"
                    ? "bg-sky-500/25 text-sky-200"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {t("console.subTraffic", { count: agentTrafficCount })}
              </button>
            </div>
            <div className="flex items-center gap-2">
              <span className="rounded-md border border-slate-700 bg-slate-900/90 px-2 py-0.5 text-[11px] font-medium text-sky-300">
                {activeTabMeta?.protocol}
              </span>
              {agentSubView === "config" && (
                <button
                  type="button"
                  onClick={() => void handleCopy(activeConfigText, tab)}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-sky-400/30 bg-sky-500/15 px-2.5 py-1 text-[11px] font-medium text-sky-200 transition-colors hover:bg-sky-500/25"
                >
                  {copiedTab === tab ? (
                    <>
                      <Check className="h-3.5 w-3.5 text-emerald-400" />
                      {t("console.copied")}
                    </>
                  ) : (
                    <>
                      <Copy className="h-3.5 w-3.5" />
                      {t("console.copyConfig")}
                    </>
                  )}
                </button>
              )}
            </div>
          </div>
          {agentSubView === "config" ? (
            <pre
              className={`overflow-auto rounded-xl border border-slate-800 bg-[#050811] p-3 font-mono text-[11px] leading-relaxed text-sky-100/90 ${
                expanded ? "max-h-[420px]" : "max-h-[160px]"
              }`}
            >
              <code>{activeConfigText}</code>
            </pre>
          ) : (
            renderTrafficList()
          )}
        </div>
      )}
    </section>
  );
}
