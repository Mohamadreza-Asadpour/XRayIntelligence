import {
  Activity,
  ChevronRight,
  FlaskConical,
  GaugeCircle,
  History as HistoryIcon,
  Scan,
  Settings as SettingsIcon,
  Sparkles,
} from "lucide-react";
import { NavLink, Outlet, useLocation } from "react-router-dom";
import { useApiData } from "../hooks/useApi";
import { api } from "../services/api";

const NAV = [
  { to: "/", label: "Dashboard", icon: GaugeCircle, end: true },
  { to: "/analyze", label: "Image Analysis", icon: Scan, end: false },
  { to: "/models", label: "Model Laboratory", icon: FlaskConical, end: false },
  { to: "/evaluation", label: "Evaluation Center", icon: Activity, end: false },
  { to: "/history", label: "Analysis History", icon: HistoryIcon, end: false },
  { to: "/settings", label: "Settings", icon: SettingsIcon, end: false },
];

export default function Layout() {
  const { data: health } = useApiData(api.health, 15000);
  const location = useLocation();
  const current = NAV.find((n) => (n.end ? n.to === location.pathname : location.pathname.startsWith(n.to)));

  return (
    <div className="flex min-h-screen">
      {/* Sidebar */}
      <aside className="sticky top-0 hidden h-screen w-64 shrink-0 flex-col border-r border-ink-700/60 bg-ink-900/60 backdrop-blur md:flex">
        <div className="flex items-center gap-3 px-5 py-5">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-gradient-to-br from-accent-500 to-accent-600 text-ink-950 shadow-glow">
            <Scan className="h-5 w-5" />
          </div>
          <div>
            <p className="text-sm font-semibold tracking-tight text-white">MedVision AI</p>
            <p className="text-[11px] text-slate-500">Research Console</p>
          </div>
        </div>

        <nav className="mt-2 flex-1 space-y-1 px-3">
          {NAV.map(({ to, label, icon: Icon, end }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              className={({ isActive }) =>
                `group flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition-colors ${
                  isActive
                    ? "bg-accent-500/10 text-accent-300 shadow-[inset_2px_0_0_0_theme(colors.accent.400)]"
                    : "text-slate-400 hover:bg-ink-800/60 hover:text-slate-200"
                }`
              }
            >
              <Icon className="h-4 w-4 shrink-0" />
              {label}
              <ChevronRight className="ml-auto h-3.5 w-3.5 opacity-0 transition-opacity group-hover:opacity-60" />
            </NavLink>
          ))}
        </nav>

        <div className="space-y-3 px-5 py-4">
          <div className="flex items-center justify-between text-xs">
            <span className="text-slate-500">API status</span>
            <span className="flex items-center gap-1.5">
              <span
                className={`h-2 w-2 rounded-full ${
                  health?.status === "ok" ? "bg-signal-ok animate-pulse-soft" : "bg-signal-warn"
                }`}
              />
              <span className="font-mono text-slate-400">{health?.status ?? "..."}</span>
            </span>
          </div>
          <div className="rounded-lg border border-ink-700 bg-ink-850 p-3 text-[11px] leading-relaxed text-slate-500">
            <span className="font-semibold text-signal-warn">RESEARCH USE ONLY.</span> Not a medical
            device. Outputs are model estimates, never diagnoses.
          </div>
        </div>
      </aside>

      {/* Main column */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-10 border-b border-ink-700/60 bg-ink-950/80 px-5 py-3.5 backdrop-blur md:px-8">
          <div className="flex items-center justify-between gap-4">
            <div className="min-w-0">
              <p className="text-[11px] uppercase tracking-widest text-slate-500">
                Explainable Medical Imaging Intelligence
              </p>
              <h1 className="truncate text-base font-semibold text-slate-100">
                {current?.label ?? "MedVision AI"}
              </h1>
            </div>
            <div className="flex items-center gap-3">
              {health && (
                <span className="hidden rounded-md border border-ink-600 bg-ink-850 px-2.5 py-1 font-mono text-xs text-slate-400 sm:block">
                  v{health.version} · {health.environment}
                </span>
              )}
              <span className="chip border-signal-warn/40 bg-signal-warn/10 text-signal-warn">
                <Sparkles className="h-3 w-3" /> Research only
              </span>
            </div>
          </div>
        </header>

        <main className="mx-auto w-full max-w-7xl flex-1 px-5 py-6 md:px-8">
          <Outlet />
        </main>

        <footer className="border-t border-ink-700/60 px-5 py-4 text-center text-[11px] leading-relaxed text-slate-600 md:px-8">
          MedVision AI — experimental research software. Predictions, Grad-CAM maps and metrics are
          model artefacts without clinical validation and must never inform patient care.
        </footer>
      </div>
    </div>
  );
}
