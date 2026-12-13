import { Activity, BarChart3, FileSearch } from "lucide-react";
import { useState } from "react";
import { ErrorAlert, InfoNote, SectionHeader } from "../components/ui";
import { useApiData } from "../hooks/useApi";
import { api } from "../services/api";
import type { EvaluationReportSummary } from "../types/api";

function MetricRow({ name, value }: { name: string; value: number | null | undefined }) {
  return (
    <div className="flex items-center justify-between border-b border-ink-700/40 py-2 last:border-0">
      <span className="text-sm text-slate-400">{name.replace(/_/g, " ")}</span>
      <span className="font-mono text-sm text-slate-200">
        {value == null ? "undefined" : value.toFixed(4)}
      </span>
    </div>
  );
}

function ReportCard({ report }: { report: EvaluationReportSummary }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="panel panel-hover overflow-hidden">
      <button
        className="flex w-full items-center justify-between gap-3 px-4 py-3.5 text-left"
        onClick={() => setOpen((v) => !v)}
      >
        <div className="min-w-0">
          <p className="truncate font-mono text-sm text-slate-200">{report.report_id}</p>
          <p className="mt-0.5 text-xs text-slate-500">
            {report.model_id} · dataset {report.dataset} · {report.n_samples} samples ·{" "}
            {report.generated_at?.replace("T", " ").slice(0, 16)} UTC
          </p>
        </div>
        <span className="chip border-accent-500/40 bg-accent-500/10 font-mono text-accent-300">
          AUC {report.macro?.roc_auc != null ? report.macro.roc_auc.toFixed(3) : "—"}
        </span>
      </button>
      {open && (
        <div className="grid gap-5 border-t border-ink-700/60 p-4 md:grid-cols-3">
          <div>
            <h4 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-500">
              Macro averages
            </h4>
            {Object.entries(report.macro ?? {}).map(([k, v]) => (
              <MetricRow key={k} name={k} value={v} />
            ))}
          </div>
          <div>
            <h4 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-500">
              Micro averages
            </h4>
            {Object.entries(report.micro ?? {}).map(([k, v]) => (
              <MetricRow key={k} name={k} value={v} />
            ))}
          </div>
          <div>
            <h4 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-500">
              Label space
            </h4>
            <div className="flex flex-wrap gap-1.5">
              {report.labels.map((l) => (
                <span key={l} className="chip border-ink-700 bg-ink-850 text-[11px] text-slate-400">
                  {l}
                </span>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default function EvaluationCenterPage() {
  const metrics = useApiData(api.metrics);
  const [compareIds, setCompareIds] = useState("");
  const [comparison, setComparison] = useState<{ comparison: Record<string, unknown>[]; note: string } | null>(null);
  const [compareError, setCompareError] = useState<string | null>(null);

  const runCompare = async () => {
    setCompareError(null);
    setComparison(null);
    if (!compareIds.trim()) return;
    try {
      const res = await fetch(`/api/v1/metrics/compare?reports=${encodeURIComponent(compareIds)}`);
      const body = await res.json();
      if (!res.ok) throw new Error(body?.error?.message ?? "Comparison failed");
      setComparison(body);
    } catch (e) {
      setCompareError(e instanceof Error ? e.message : String(e));
    }
  };

  return (
    <div className="animate-fade-up space-y-8">
      <section>
        <SectionHeader
          title="Evaluation reports"
          subtitle="Produced exclusively by the training/evaluation CLI on real data splits"
          right={<FileSearch className="h-4 w-4 text-slate-600" />}
        />
        <ErrorAlert error={metrics.error} onRetry={metrics.refresh} />

        {metrics.data && !metrics.data.any_reports && (
          <InfoNote>{metrics.data.message}</InfoNote>
        )}

        <div className="mt-4 space-y-3">
          {metrics.data?.reports.map((report) => (
            <ReportCard key={report.report_id} report={report} />
          ))}
        </div>
      </section>

      <section>
        <SectionHeader
          title="Benchmark comparison"
          subtitle="Only reports from identical dataset/split/preprocessing conditions are comparable"
          right={<BarChart3 className="h-4 w-4 text-slate-600" />}
        />
        <div className="panel space-y-3 p-4">
          <input
            className="input font-mono"
            placeholder="report-id-1, report-id-2, …"
            value={compareIds}
            onChange={(e) => setCompareIds(e.target.value)}
          />
          <button className="btn-primary !py-1.5 text-xs" onClick={() => void runCompare()}>
            Compare reports
          </button>
          {compareError && <p className="text-xs text-signal-danger">{compareError}</p>}
          {comparison && (
            <div className="overflow-x-auto">
              <table className="w-full min-w-[640px]">
                <thead className="border-b border-ink-700/70">
                  <tr>
                    <th className="table-head">Report</th>
                    <th className="table-head">Macro AUC</th>
                    <th className="table-head">Macro PR-AUC</th>
                    <th className="table-head">Macro F1</th>
                    <th className="table-head">Hamming</th>
                    <th className="table-head">N</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-ink-700/50">
                  {comparison.comparison.map((row) => (
                    <tr key={String(row.report_id)}>
                      <td className="table-cell font-mono text-xs">{String(row.report_id)}</td>
                      <td className="table-cell font-mono">{String(row.macro_roc_auc ?? "—")}</td>
                      <td className="table-cell font-mono">{String(row.macro_pr_auc ?? "—")}</td>
                      <td className="table-cell font-mono">{String(row.macro_f1 ?? "—")}</td>
                      <td className="table-cell font-mono">{String(row.hamming_loss ?? "—")}</td>
                      <td className="table-cell font-mono">{String(row.n_samples ?? "—")}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="mt-2 text-[11px] leading-relaxed text-slate-500">{comparison.note}</p>
            </div>
          )}
        </div>
      </section>

      <section className="panel p-4">
        <div className="mb-2 flex items-center gap-2">
          <Activity className="h-4 w-4 text-signal-warn" />
          <h3 className="text-sm font-semibold text-slate-200">Metric limitations</h3>
        </div>
        <ul className="list-inside list-disc space-y-1.5 text-xs leading-relaxed text-slate-400">
          <li>Metrics describe behaviour on one dataset split — they are not clinical validation.</li>
          <li>Per-label thresholds drive precision/recall; the operating point must be reported alongside.</li>
          <li>Undefined metrics (labels without positives/negatives) are excluded from macro averages and shown as null.</li>
          <li>Bootstrap confidence intervals are resample statistics of the same split, not new-data estimates.</li>
          <li>Calibration (ECE) is reported per label in the persisted JSON report files.</li>
        </ul>
      </section>
    </div>
  );
}
