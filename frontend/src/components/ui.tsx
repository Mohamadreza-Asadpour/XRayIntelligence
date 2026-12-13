import { AlertTriangle, Info, RefreshCw } from "lucide-react";
import type { ReactNode } from "react";
import { ApiError } from "../services/api";

export function Spinner({ label }: { label?: string }) {
  return (
    <div className="flex items-center justify-center gap-3 py-12 text-slate-400">
      <span className="h-5 w-5 animate-spin rounded-full border-2 border-accent-500/30 border-t-accent-400" />
      {label && <span className="text-sm">{label}</span>}
    </div>
  );
}

export function ErrorAlert({ error, onRetry }: { error: ApiError | null; onRetry?: () => void }) {
  if (!error) return null;
  const offline = error.code === "network_error";
  return (
    <div className="panel my-4 border-signal-danger/40 p-4" role="alert">
      <div className="flex items-start gap-3">
        <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-signal-danger" />
        <div className="min-w-0 flex-1">
          <p className="text-sm font-medium text-slate-100">{error.message}</p>
          <p className="mt-1 font-mono text-xs text-slate-500">
            code: {error.code} {offline && "· backend unreachable on this origin"}
          </p>
        </div>
        {onRetry && (
          <button className="btn-ghost !px-3 !py-1.5" onClick={onRetry}>
            <RefreshCw className="h-3.5 w-3.5" /> Retry
          </button>
        )}
      </div>
    </div>
  );
}

export function EmptyState({
  icon,
  title,
  description,
  action,
}: {
  icon?: ReactNode;
  title: string;
  description: string;
  action?: ReactNode;
}) {
  return (
    <div className="panel flex flex-col items-center gap-3 px-6 py-14 text-center">
      {icon && <div className="text-accent-400/70">{icon}</div>}
      <h3 className="text-base font-semibold text-slate-200">{title}</h3>
      <p className="max-w-md text-sm leading-relaxed text-slate-400">{description}</p>
      {action}
    </div>
  );
}

const STATUS_STYLES: Record<string, string> = {
  available: "border-signal-ok/40 bg-signal-ok/10 text-signal-ok",
  ok: "border-signal-ok/40 bg-signal-ok/10 text-signal-ok",
  missing_weights: "border-signal-warn/40 bg-signal-warn/10 text-signal-warn",
  degraded: "border-signal-warn/40 bg-signal-warn/10 text-signal-warn",
  invalid: "border-signal-danger/40 bg-signal-danger/10 text-signal-danger",
  failed: "border-signal-danger/40 bg-signal-danger/10 text-signal-danger",
  completed: "border-accent-500/40 bg-accent-500/10 text-accent-300",
  partial_failure: "border-signal-warn/40 bg-signal-warn/10 text-signal-warn",
  high: "border-signal-ok/40 bg-signal-ok/10 text-signal-ok",
  moderate: "border-signal-warn/40 bg-signal-warn/10 text-signal-warn",
  low: "border-signal-info/40 bg-signal-info/10 text-signal-info",
  smoke_test: "border-signal-info/40 bg-signal-info/10 text-signal-info",
  registered: "border-slate-600 bg-slate-800/50 text-slate-400",
};

export function StatusPill({ status, label }: { status: string; label?: string }) {
  const style = STATUS_STYLES[status] ?? "border-slate-600 bg-slate-800/50 text-slate-300";
  const text = label ?? status.replaceAll("_", " ");
  return (
    <span className={`chip ${style}`} title={status}>
      <span className="h-1.5 w-1.5 rounded-full bg-current" />
      {text}
    </span>
  );
}

export function StatCard({
  label,
  value,
  sub,
  icon,
}: {
  label: string;
  value: ReactNode;
  sub?: string;
  icon?: ReactNode;
}) {
  return (
    <div className="panel panel-hover flex items-start justify-between gap-3 p-4">
      <div>
        <p className="text-xs font-medium uppercase tracking-wider text-slate-500">{label}</p>
        <p className="stat-value mt-1">{value}</p>
        {sub && <p className="mt-1 text-xs text-slate-500">{sub}</p>}
      </div>
      {icon && <div className="rounded-lg border border-ink-600 bg-ink-850 p-2 text-accent-400">{icon}</div>}
    </div>
  );
}

export function SectionHeader({
  title,
  subtitle,
  right,
}: {
  title: string;
  subtitle?: string;
  right?: ReactNode;
}) {
  return (
    <div className="mb-4 flex flex-wrap items-end justify-between gap-3">
      <div>
        <h2 className="text-lg font-semibold text-slate-100">{title}</h2>
        {subtitle && <p className="mt-0.5 text-sm text-slate-500">{subtitle}</p>}
      </div>
      {right}
    </div>
  );
}

export function InfoNote({ children }: { children: ReactNode }) {
  return (
    <div className="flex items-start gap-2 rounded-lg border border-ink-600/80 bg-ink-850/60 px-3 py-2.5 text-xs leading-relaxed text-slate-400">
      <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-accent-400/80" />
      <span>{children}</span>
    </div>
  );
}
