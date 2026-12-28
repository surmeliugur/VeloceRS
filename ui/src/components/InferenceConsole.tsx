import { useEffect, useRef, useState } from "react";
import {
  Check,
  Copy,
  Send,
  Square,
  SquareTerminal,
  Trash2,
} from "lucide-react";
import type { AgentConfigsResponse } from "../types/api";
import { velocersApi } from "../lib/api";
import { VeloceLogo } from "./Sidebar";

type ConsoleTab = "chat" | "jcode" | "claude_code" | "opencode" | "hermes";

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
}

const TABS: Array<{ id: ConsoleTab; label: string; protocol?: string }> = [
  { id: "chat", label: "Chat" },
  { id: "jcode", label: "JCode", protocol: "OpenAI /v1/chat/completions" },
  { id: "claude_code", label: "Claude Code", protocol: "Anthropic /v1/messages" },
  { id: "opencode", label: "OpenCode", protocol: "OpenAI /v1/chat/completions" },
  { id: "hermes", label: "Hermes", protocol: "OpenAI /v1/chat/completions" },
];

function nowTime(): string {
  const d = new Date();
  return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

export function InferenceConsole({
  activeModel,
  backendLabel,
  agentConfigs,
  onCompletionDone,
  expanded = false,
}: InferenceConsoleProps) {
  const [tab, setTab] = useState<ConsoleTab>("chat");
  const [messages, setMessages] = useState<ChatMsg[]>([
    {
      id: "welcome",
      role: "assistant",
      content:
        "Hello! I'm VeloceRS.\nYour local AI assistant, ready to help!",
      time: nowTime(),
    },
  ]);
  const [input, setInput] = useState("");
  const [streaming, setStreaming] = useState(false);
  const [copiedTab, setCopiedTab] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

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

  function handleClear() {
    if (streaming) handleStop();
    setMessages([
      {
        id: "welcome",
        role: "assistant",
        content:
          "Hello! I'm VeloceRS.\nYour local AI assistant, ready to help!",
        time: nowTime(),
      },
    ]);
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

  const activeConfigText =
    tab === "chat"
      ? ""
      : (agentConfigs?.agents[tab] ??
        "# Waiting for /api/agents/config from VeloceRS server...");

  const activeTabMeta = TABS.find((t) => t.id === tab);

  return (
    <section className="veloce-panel flex flex-col justify-between rounded-2xl p-5">
      {/* Header + Tabs */}
      <div>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <SquareTerminal className="h-4.5 w-4.5 text-sky-400" />
            <h3 className="text-[15px] font-semibold text-slate-100">
              Inference Console
            </h3>
          </div>
          <div className="flex items-center gap-2">
            <span className="truncate text-[11px] text-slate-400">
              {activeModel}
            </span>
            {tab === "chat" && messages.length > 1 && (
              <button
                type="button"
                onClick={handleClear}
                title="Clear conversation"
                className="rounded p-1 text-slate-500 transition-colors hover:bg-slate-800 hover:text-slate-300"
              >
                <Trash2 className="h-3.5 w-3.5" />
              </button>
            )}
          </div>
        </div>

        <div className="mt-3 flex flex-wrap gap-1 border-b border-slate-800/80 pb-2">
          {TABS.map((t) => {
            const isActive = tab === t.id;
            return (
              <button
                key={t.id}
                type="button"
                onClick={() => setTab(t.id)}
                className={`rounded-lg px-3 py-1.5 text-xs font-medium transition-all ${
                  isActive
                    ? "bg-sky-500/20 text-sky-200 shadow-[inset_0_0_0_1px_rgba(56,189,248,0.45)]"
                    : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200"
                }`}
              >
                {t.label}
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
              placeholder="Type a message (live SSE via /v1/chat/completions)..."
              disabled={streaming}
              className="flex-1 rounded-xl border border-slate-700/70 bg-slate-950/85 px-3.5 py-2 text-xs text-slate-100 placeholder-slate-500 transition-colors focus:border-sky-400/60 focus:outline-none disabled:opacity-60"
            />
            {streaming ? (
              <button
                type="button"
                onClick={handleStop}
                className="flex h-8.5 w-9 shrink-0 items-center justify-center rounded-xl border border-rose-400/40 bg-rose-500/20 text-rose-300 transition-colors hover:bg-rose-500/30"
                title="Stop generation"
              >
                <Square className="h-3.5 w-3.5 fill-current" />
              </button>
            ) : (
              <button
                type="submit"
                disabled={!input.trim()}
                className="flex h-8.5 w-9 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-sky-400 to-blue-600 text-white shadow-[0_0_14px_rgba(56,189,248,0.4)] transition-all hover:brightness-110 disabled:opacity-40 disabled:shadow-none"
                title="Send message"
              >
                <Send className="h-3.5 w-3.5" />
              </button>
            )}
          </form>
        </div>
      ) : (
        <div className="mt-3 flex flex-1 flex-col justify-between">
          <div className="flex items-center justify-between gap-2 pb-2">
            <span className="rounded-md border border-slate-700 bg-slate-900/90 px-2 py-0.5 text-[11px] font-medium text-sky-300">
              {activeTabMeta?.protocol}
            </span>
            <button
              type="button"
              onClick={() => void handleCopy(activeConfigText, tab)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-sky-400/30 bg-sky-500/15 px-2.5 py-1 text-[11px] font-medium text-sky-200 transition-colors hover:bg-sky-500/25"
            >
              {copiedTab === tab ? (
                <>
                  <Check className="h-3.5 w-3.5 text-emerald-400" />
                  Copied
                </>
              ) : (
                <>
                  <Copy className="h-3.5 w-3.5" />
                  Copy Config
                </>
              )}
            </button>
          </div>
          <pre
            className={`overflow-auto rounded-xl border border-slate-800 bg-[#050811] p-3 font-mono text-[11px] leading-relaxed text-sky-100/90 ${
              expanded ? "max-h-[420px]" : "max-h-[160px]"
            }`}
          >
            <code>{activeConfigText}</code>
          </pre>
        </div>
      )}
    </section>
  );
}
