import { Boxes, FlaskConical, GitCompare, LineChart } from "lucide-react";
import { CartesianGrid, Line, LineChart as RechartsLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { InfoNote, SectionHeader, StatusPill } from "../components/ui";
import { useApiData } from "../hooks/useApi";
import { api } from "../services/api";

export default function ModelLabPage() {
  const models = useApiData(api.listModels);
  const system = useApiData(api.systemInfo);
  const runs = useApiData(api.trainingRuns);

  return (
    <div className="animate-fade-up space-y-8">
      <section>
        <SectionHeader
          title="Model registry"
          subtitle="Every registered model with honest, filesystem-derived availability"
          right={
            models.data && (
              <span className="font-mono text-xs text-slate-500">
                {models.data.models.length} registered · default:{" "}
                {models.data.default_model_id ?? "none"}
              </span>
            )
          }
        />
        <div className="grid gap-4 xl:grid-cols-2">
          {models.data?.models.map((m) => (
            <div key={m.model_id} className="panel panel-hover space-y-3 p-5">
              <div className="flex items-start justify-between gap-3">
                <div className="min-w-0">
                  <h3 className="truncate text-base font-semibold text-slate-100">{m.display_name}</h3>
                  <p className="font-mono text-xs text-slate-500">
                    {m.model_id} · v{m.model_version}
                  </p>
                </div>
                <div className="flex shrink-0 flex-col items-end gap-1.5">
                  <StatusPill status={m.status} />
                  {m.is_smoke_test && <StatusPill status="smoke_test" label="smoke test" />}
                </div>
              </div>

              <p className="text-sm leading-relaxed text-slate-400">{m.architecture_description}</p>

              <div className="flex flex-wrap gap-2">
                <span className="chip border-ink-600 bg-ink-850 text-slate-300">
                  {m.architecture_display_name}
                </span>
                {m.parameter_count_millions != null && (
                  <span className="chip border-ink-600 bg-ink-850 font-mono text-slate-400">
                    ~{m.parameter_count_millions}M params
                  </span>
                )}
                <span className="chip border-ink-600 bg-ink-850 text-slate-400">
                  {m.input_size.join("×")} input
                </span>
                <span className="chip border-ink-600 bg-ink-850 text-slate-400">{m.num_labels} labels</span>
                <span className="chip border-ink-600 bg-ink-850 text-slate-400">
                  {m.task_type.replace("_", "-")}
                </span>
                <span className="chip border-ink-600 bg-ink-850 text-slate-400">dataset: {m.dataset}</span>
              </div>

              {m.status !== "available" && m.status_reason && (
                <p className="rounded-md border border-signal-warn/30 bg-signal-warn/5 px-3 py-2 text-xs leading-relaxed text-signal-warn">
                  {m.status_reason}
                </p>
              )}
              {m.notes && <p className="text-xs italic text-slate-500">{m.notes}</p>}

              <details className="group">
                <summary className="cursor-pointer text-xs font-medium text-accent-400 hover:text-accent-300">
                  Label space ({m.num_labels})
                </summary>
                <div className="mt-2 flex flex-wrap gap-1.5">
                  {m.labels.map((label) => (
                    <span key={label} className="chip border-ink-700 bg-ink-850 text-[11px] text-slate-400">
                      {label}
                    </span>
                  ))}
                </div>
              </details>
            </div>
          ))}
        </div>
      </section>

      <section>
        <SectionHeader
          title="Architecture capabilities"
          subtitle="Static descriptions served by the backend (app/models/architectures)"
          right={<Boxes className="h-4 w-4 text-slate-600" />}
        />
        <div className="panel overflow-x-auto">
          <table className="w-full min-w-[560px]">
            <thead className="border-b border-ink-700/70 bg-ink-850/50">
              <tr>
                <th className="table-head">Architecture</th>
                <th className="table-head">Grad-CAM target</th>
                <th className="table-head">Parameters</th>
                <th className="table-head">Training time</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-ink-700/50">
              {system.data?.capabilities.architectures.map((a) => (
                <tr key={a.name}>
                  <td className="table-cell font-medium text-slate-200">{a.display_name}</td>
                  <td className="table-cell font-mono text-xs text-accent-300">{a.gradcam_target_layer}</td>
                  <td className="table-cell font-mono text-xs">~{a.parameter_count_millions}M</td>
                  <td className="table-cell text-xs text-slate-400">
                    {models.data?.models.find((m) => m.architecture === a.name)?.architecture_description
                      ? "see card above"
                      : "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section>
        <SectionHeader
          title="Training history"
          subtitle="Loss/AUC curves recorded by local training runs (never fabricated)"
          right={<LineChart className="h-4 w-4 text-slate-600" />}
        />
        {runs.data?.runs.length ? (
          <div className="space-y-4">
            {runs.data.runs.map((run) => {
              const data = run.epochs.map((epoch, i) => ({
                epoch,
                train_loss: run.train_loss[i],
                val_loss: run.val_loss[i],
                val_auc: run.val_macro_auc[i],
              }));
              return (
                <div key={run.run_name} className="panel p-4">
                  <div className="mb-3 flex items-center justify-between">
                    <span className="font-mono text-sm text-slate-200">{run.run_name}</span>
                    <span className="chip border-ink-600 bg-ink-850 font-mono text-[11px] text-slate-400">
                      {run.epochs.length} epochs
                    </span>
                  </div>
                  <div className="h-52">
                    <ResponsiveContainer width="100%" height="100%">
                      <RechartsLine data={data}>
                        <CartesianGrid stroke="#16263f" strokeDasharray="3 3" />
                        <XAxis dataKey="epoch" stroke="#475569" tick={{ fontSize: 11, fill: "#64748b" }} />
                        <YAxis stroke="#475569" tick={{ fontSize: 11, fill: "#64748b" }} domain={["auto", "auto"]} />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: "#0a1424",
                            border: "1px solid #1f3350",
                            borderRadius: 8,
                            fontSize: 12,
                          }}
                        />
                        <Line type="monotone" dataKey="train_loss" stroke="#22d3ee" dot={false} strokeWidth={2} />
                        <Line type="monotone" dataKey="val_loss" stroke="#a78bfa" dot={false} strokeWidth={2} />
                        <Line type="monotone" dataKey="val_auc" stroke="#34d399" dot={false} strokeWidth={2} />
                      </RechartsLine>
                    </ResponsiveContainer>
                  </div>
                  <p className="mt-2 text-[11px] text-slate-500">
                    cyan: train loss · violet: val loss · green: val macro AUC (checkpoint dir:{" "}
                    <span className="font-mono">{run.checkpoint_dir}</span>)
                  </p>
                </div>
              );
            })}
          </div>
        ) : (
          <InfoNote>
            No training runs recorded on this machine yet. Run{" "}
            <code className="font-mono text-accent-300">
              python -m training.train --config training/experiments/exp_smoke_synthetic.yaml
            </code>{" "}
            to produce one.
          </InfoNote>
        )}
      </section>

      <section>
        <SectionHeader title="Benchmarking methodology" right={<GitCompare className="h-4 w-4 text-slate-600" />} />
        <div className="panel space-y-2 p-4 text-sm leading-relaxed text-slate-400">
          <p>
            <FlaskConical className="mr-1.5 inline h-4 w-4 text-accent-400" />
            Fair model comparison requires <strong>identical</strong> dataset, patient-level splits,
            preprocessing and label space. Generate one evaluation report per model with{" "}
            <code className="rounded bg-ink-850 px-1.5 py-0.5 font-mono text-xs text-accent-300">
              python -m training.evaluate --checkpoint … --dataset chestxray14 …
            </code>{" "}
            then compare them in the <strong>Evaluation Center</strong>, which refuses to rank
            reports produced under different conditions.
          </p>
        </div>
      </section>
    </div>
  );
}
