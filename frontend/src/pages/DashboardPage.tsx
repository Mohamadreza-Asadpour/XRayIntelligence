import { Activity, Cpu, Database, Scan, Timer, Zap } from "lucide-react";
import { Link } from "react-router-dom";
import { ErrorAlert, InfoNote, SectionHeader, StatCard, StatusPill } from "../components/ui";
import { useApiData } from "../hooks/useApi";
import { api } from "../services/api";

export default function DashboardPage() {
  const stats = useApiData(() => api.stats(), 10000);
  const models = useApiData(api.listModels);
  const health = useApiData(api.health, 20000);
  const history = useApiData(() => api.history(8));

  const available = models.data?.models.filter((m) => m.available) ?? [];

  return (
    <div className="animate-fade-up space-y-8">
      {/* Model availability banner - honest state, never faked */}
      {models.data && !models.data.any_available && (
        <div className="panel border-signal-warn/40 p-4">
          <p className="text-sm font-medium text-signal-warn">No model weights are installed.</p>
          <p className="mt-1 text-sm text-slate-400">
            Inference is unavailable until you train a model or install a checkpoint. Run{" "}
            <code className="rounded bg-ink-850 px-1.5 py-0.5 font-mono text-xs text-accent-300">
              python scripts/create_smoke_checkpoint.py
            </code>{" "}
            for pipeline-verification weights (clearly marked as smoke tests), or see{" "}
            <code className="rounded bg-ink-850 px-1.5 py-0.5 font-mono text-xs">docs/TRAINING.md</code>.
          </p>
        </div>
      )}
      {models.data?.models.some((m) => m.is_smoke_test && m.available) && (
        <div className="panel border-signal-info/40 p-4">
          <p className="text-sm font-medium text-signal-info">
            Smoke-test model active.
          </p>
          <p className="mt-1 text-sm text-slate-400">
            The currently servable checkpoint was trained on <strong>synthetic images</strong> to
            verify the platform pipeline. Its predictions carry <strong>no medical meaning</strong>.
          </p>
        </div>
      )}

      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <StatCard
          label="Total analyses"
          value={stats.data?.total_analyses ?? "—"}
          sub={`${stats.data?.last_24h ?? 0} in the last 24 h`}
          icon={<Scan className="h-5 w-5" />}
        />
        <StatCard
          label="Models available"
          value={`${available.length}/${models.data?.models.length ?? 0}`}
          sub={models.data?.models.length ? "registry entries resolved" : "loading registry"}
          icon={<Zap className="h-5 w-5" />}
        />
        <StatCard
          label="Avg. processing"
          value={stats.data?.avg_duration_ms != null ? `${(stats.data.avg_duration_ms / 1000).toFixed(2)}s` : "—"}
          sub="end-to-end, measured"
          icon={<Timer className="h-5 w-5" />}
        />
        <StatCard
          label="API status"
          value={health.data?.status ?? "—"}
          sub={health.data ? `db: ${health.data.checks.database} · device: ${health.data.checks.device}` : "checking"}
          icon={<Activity className="h-5 w-5" />}
        />
      </div>

      <ErrorAlert error={stats.error} onRetry={stats.refresh} />

      <section>
        <SectionHeader
          title="Registered models"
          subtitle="Availability is computed from the filesystem - nothing is assumed"
          right={
            <Link to="/models" className="btn-ghost !px-3 !py-1.5 text-xs">
              Open Model Laboratory
            </Link>
          }
        />
        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
          {models.loading && <div className="panel p-6 text-sm text-slate-400">Loading registry…</div>}
          {models.data?.models.slice(0, 6).map((model) => (
            <div key={model.model_id} className="panel panel-hover p-4">
              <div className="flex items-start justify-between gap-2">
                <div className="min-w-0">
                  <p className="truncate text-sm font-semibold text-slate-100">{model.display_name}</p>
                  <p className="mt-0.5 font-mono text-xs text-slate-500">{model.model_id}</p>
                </div>
                <StatusPill status={model.status} />
              </div>
              <div className="mt-3 flex flex-wrap gap-2 text-xs text-slate-400">
                <span className="chip border-ink-600 bg-ink-850 text-slate-300">
                  {model.architecture_display_name}
                </span>
                <span className="chip border-ink-600 bg-ink-850 text-slate-300">
                  {model.num_labels} labels · {model.task_type.replace("_", "-")}
                </span>
                {model.is_smoke_test && <StatusPill status="smoke_test" label="smoke test" />}
              </div>
            </div>
          ))}
        </div>
      </section>

      <section className="grid gap-6 lg:grid-cols-5">
        <div className="lg:col-span-3">
          <SectionHeader title="Recent activity" subtitle="Latest analyses from the local database" />
          <div className="panel overflow-hidden">
            {history.data?.items.length ? (
              <table className="w-full">
                <thead className="border-b border-ink-700/70 bg-ink-850/50">
                  <tr>
                    <th className="table-head">File</th>
                    <th className="table-head">Model</th>
                    <th className="table-head">Top prediction</th>
                    <th className="table-head">When</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-ink-700/50">
                  {history.data.items.slice(0, 8).map((item) => (
                    <tr key={item.analysis_id} className="transition-colors hover:bg-ink-800/40">
                      <td className="table-cell max-w-40 truncate font-mono text-xs">{item.filename}</td>
                      <td className="table-cell font-mono text-xs text-slate-400">{item.model_id}</td>
                      <td className="table-cell">
                        {item.top_label ? (
                          <span className="text-slate-200">
                            {item.top_label}
                            {item.top_probability != null && (
                              <span className="ml-2 font-mono text-xs text-accent-300">
                                {(item.top_probability * 100).toFixed(1)}%
                              </span>
                            )}
                          </span>
                        ) : (
                          <span className="text-slate-500">—</span>
                        )}
                      </td>
                      <td className="table-cell font-mono text-xs text-slate-500">
                        {item.created_at.replace("T", " ").slice(0, 16)} UTC
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : (
              <p className="px-4 py-10 text-center text-sm text-slate-500">
                No analyses recorded yet. Upload an image in{" "}
                <Link to="/analyze" className="text-accent-300 underline underline-offset-2">
                  Image Analysis
                </Link>
                .
              </p>
            )}
          </div>
        </div>

        <div className="space-y-4 lg:col-span-2">
          <SectionHeader title="System" />
          <div className="panel space-y-3 p-4 text-sm">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-2 text-slate-400">
                <Cpu className="h-4 w-4 text-accent-400" /> Device
              </span>
              <span className="font-mono text-xs text-slate-300">{health.data?.checks.device ?? "—"}</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-2 text-slate-400">
                <Database className="h-4 w-4 text-accent-400" /> Database
              </span>
              <span className="font-mono text-xs text-slate-300">{health.data?.checks.database ?? "—"}</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-slate-400">Analyses / model</span>
              <span className="font-mono text-xs text-slate-300">
                {Object.entries(stats.data?.per_model_counts ?? {})
                  .map(([k, v]) => `${k.split("-")[0]}:${v}`)
                  .join(" · ") || "—"}
              </span>
            </div>
          </div>
          <InfoNote>
            All numbers on this page are read from the local database and live API. The dashboard
            never simulates metrics or invents activity.
          </InfoNote>
        </div>
      </section>
    </div>
  );
}
