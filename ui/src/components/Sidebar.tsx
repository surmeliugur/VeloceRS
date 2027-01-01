import {
  Box,
  FlaskConical,
  Home,
  Info,
  Layers,
  Settings,
  SquareTerminal,
} from "lucide-react";
import { useI18n, type MessageKey } from "../lib/i18n";

export type NavSection =
  | "dashboard"
  | "memory"
  | "models"
  | "console"
  | "benchmark"
  | "settings"
  | "about";

interface SidebarProps {
  active: NavSection;
  onSelect: (section: NavSection) => void;
  version: string;
}

const NAV_ITEMS: Array<{
  id: NavSection;
  labelKey: MessageKey;
  icon: typeof Home;
}> = [
  { id: "dashboard", labelKey: "nav.dashboard", icon: Home },
  { id: "memory", labelKey: "nav.memory", icon: Layers },
  { id: "models", labelKey: "nav.models", icon: Box },
  { id: "console", labelKey: "nav.console", icon: SquareTerminal },
  { id: "benchmark", labelKey: "nav.benchmark", icon: FlaskConical },
  { id: "settings", labelKey: "nav.settings", icon: Settings },
  { id: "about", labelKey: "nav.about", icon: Info },
];

export function VeloceLogo({ className = "h-10 w-10" }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 64 64"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-hidden="true"
    >
      <defs>
        <linearGradient id="veloceWingLeft" x1="6" y1="14" x2="32" y2="54" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#7DD3FC" />
          <stop offset="55%" stopColor="#38BDF8" />
          <stop offset="100%" stopColor="#2563EB" />
        </linearGradient>
        <linearGradient id="veloceWingRight" x1="58" y1="14" x2="32" y2="54" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#93C5FD" />
          <stop offset="55%" stopColor="#38BDF8" />
          <stop offset="100%" stopColor="#1D4ED8" />
        </linearGradient>
      </defs>
      <path
        d="M7 16 L24 16 L32 36 L26 48 L7 16 Z"
        fill="url(#veloceWingLeft)"
      />
      <path
        d="M57 16 L40 16 L32 36 L38 48 L57 16 Z"
        fill="url(#veloceWingRight)"
      />
      <path d="M26 48 L32 37 L38 48 L32 54 Z" fill="#38BDF8" />
    </svg>
  );
}

export function Sidebar({ active, onSelect, version }: SidebarProps) {
  const { t } = useI18n();
  return (
    <aside className="relative flex w-56 shrink-0 flex-col justify-between overflow-hidden border-r border-sky-400/12 bg-[#070C18]/95">
      {/* Subtle top blue ambient bloom */}
      <div
        className="pointer-events-none absolute -top-16 left-1/2 h-44 w-44 -translate-x-1/2 rounded-full bg-sky-500/15 blur-3xl"
        aria-hidden="true"
      />

      {/* Brand + Navigation */}
      <div className="relative z-10">
        <div className="flex flex-col items-center px-5 pt-6 pb-5 text-center">
          <div className="drop-shadow-[0_0_16px_rgba(56,189,248,0.55)]">
            <VeloceLogo className="h-11 w-11" />
          </div>
          <h1 className="mt-2 text-lg font-bold tracking-tight text-slate-100">
            Veloce<span className="text-sky-400">RS</span>
          </h1>
          <p className="mt-1 text-[11px] leading-snug text-slate-400">
            {t("brand.tagline1")}
            <br />
            {t("brand.tagline2")}
          </p>
        </div>

        <nav className="mt-1 space-y-1 px-2.5" aria-label="Primary">
          {NAV_ITEMS.map(({ id, labelKey, icon: Icon }) => {
            const isActive = active === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => onSelect(id)}
                className={`group relative flex w-full items-center gap-3 rounded-lg px-3.5 py-2.5 text-left text-[13px] font-medium transition-all ${
                  isActive
                    ? "bg-gradient-to-r from-sky-500/25 via-sky-500/12 to-transparent text-white shadow-[inset_0_1px_0_rgba(125,211,252,0.2)]"
                    : "text-slate-400 hover:bg-slate-800/50 hover:text-slate-200"
                }`}
              >
                {isActive && (
                  <span
                    className="absolute top-1.5 bottom-1.5 left-0 w-1 rounded-r-full bg-sky-400 shadow-[0_0_10px_#38BDF8]"
                    aria-hidden="true"
                  />
                )}
                <Icon
                  className={`h-4 w-4 shrink-0 transition-colors ${
                    isActive
                      ? "text-sky-300"
                      : "text-slate-500 group-hover:text-sky-400/80"
                  }`}
                />
                <span>{t(labelKey)}</span>
              </button>
            );
          })}
        </nav>
      </div>

      {/* Bottom dark geometric mountain silhouette + Rust badge */}
      <div className="relative z-10 mt-6 overflow-hidden pt-10 pb-5 text-center">
        <svg
          viewBox="0 0 224 110"
          className="pointer-events-none absolute right-0 bottom-0 left-0 h-28 w-full opacity-55"
          preserveAspectRatio="none"
          aria-hidden="true"
        >
          <defs>
            <linearGradient id="mountainGlow" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#1E3A8A" stopOpacity="0.45" />
              <stop offset="100%" stopColor="#060A13" stopOpacity="0.95" />
            </linearGradient>
          </defs>
          <path
            d="M0 78 L42 46 L86 68 L142 26 L190 58 L224 40 L224 110 L0 110 Z"
            fill="url(#mountainGlow)"
          />
          <path
            d="M0 78 L42 46 L86 68 L142 26 L190 58 L224 40"
            fill="none"
            stroke="rgba(56,189,248,0.28)"
            strokeWidth="1"
          />
        </svg>

        <div className="relative z-10 flex flex-col items-center">
          <div className="flex h-12 w-12 items-center justify-center rounded-full border border-slate-500/35 bg-slate-900/80 shadow-[0_0_20px_rgba(148,163,184,0.18)]">
            <span className="font-serif text-xl font-black tracking-tight text-slate-200">
              R
            </span>
          </div>
          <p className="mt-2 text-xs font-semibold text-slate-300">
            {t("brand.builtWithRust")}
          </p>
          <p className="text-[11px] text-slate-500">v{version}</p>
        </div>
      </div>
    </aside>
  );
}
