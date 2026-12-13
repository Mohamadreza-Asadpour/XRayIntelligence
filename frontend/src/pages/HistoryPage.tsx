import { History as HistoryIcon, RefreshCw } from "lucide-react";
import { useState } from "react";
import { ErrorAlert, InfoNote, SectionHeader, StatusPill } from "../components/ui";
import { useApiData } from "../hooks/useApi";
import { api } from "../services/api";
import type { HistoryItem } from "../types/api";

const PAGE_SIZE = 25;

export default function HistoryPage() {
  const [offset, setOffset] = useState(0);
  const history = useApiData(() => api.history(PAGE_SIZE, offset));
  const [selected, setSelected] = useState<HistoryItem | null>(null);
  const detail = useApiData(
    () => (selected ? fetch(`/api/v1/analysis/${selected.analysis_id}`).then((r) => r.json()) : Promise.resolve(null)),
    0,
  );

  const total = history.data?.total ?? 0;

  return (
    <div className="animate-fade-up space-y-6">
      <SectionHeader
        title="Analysis history"
        subtitle="Metadata persisted in the local research database — original images are never stored"
        right={
          <button className="btn-ghost !px-3 !py-1.5 text-xs" onClick={history.refresh}>
            <RefreshCw className="h-3.5 w-3.5" /> Refresh
          </button>
        }
      />

      <ErrorAlert error={history.error} onRetry={history.refresh} />

      <div className="panel overflow-hidden">
        {history.data?.items.length ? (
          <>
            <table className="w-full">
              <thead className="border-b border-ink-700/70 bg-ink-850/50">
                <tr>
                  <th className="table-head">Timestamp (UTC)</th>
                  <th className="table-head">File</th>
                  <th className="table-head">Model</th>
                  <th className="table-head">Top prediction</th>
                  <th className="table-head">Confidence</th>
                  <th className="table-head">Duration</th>
                  <th className="table-head">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-ink-700/50">
                {history.data.items.map((item) => (
                  <tr
                    key={item.analysis_id}
                    className="cursor-pointer transition-colors hover:bg-ink-800/40"
                    onClick={() => setSelected(item)}
                  >
                    <td className="table-cell font-mono text-xs text-slate-400">
                      {item.created_at.replace("T", " ").slice(0, 19)}
                    </td>
                    <td className="table-cell max-w-36 truncate font-mono text-xs">{item.filename}</td>
                    <td className="table-cell font-mono text-xs text-slate-400">
                      {item.model_id}
                      <span className="ml-1.5 text-slate-600">v{item.model_version}</span>
                    </td>
                    <td className="table-cell text-sm">
                      {item.top_label ? (
                        <>
                          {item.top_label}{" "}
                          <span className="font-mono text-xs text-accent-300">
                            {item.top_probability != null ? `${(item.top_probability * 100).toFixed(1)}%` : ""}
                          </span>
                        </>
                      ) : (
                        "—"
                      )}
                    </td>
                    <td className="table-cell">
                      {item.confidence_level && <StatusPill status={item.confidence_level} />}
                    </td>
                    <td className="table-cell font-mono text-xs text-slate-400">
                      {item.duration_ms ? `${item.duration_ms.toFixed(0)} ms` : "—"}
                    </td>
                    <td className="table-cell">
                      <StatusPill status={item.status} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            <div className="flex items-center justify-between border-t border-ink-700/60 px-4 py-3 text-xs text-slate-500">
              <span>
                showing {offset + 1}–{Math.min(offset + PAGE_SIZE, total)} of {total}
              </span>
              <div className="flex gap-2">
                <button
                  className="btn-ghost !px-3 !py-1 text-xs"
                  disabled={offset === 0}
                  onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
                >
                  Prev
                </button>
                <button
                  className="btn-ghost !px-3 !py-1 text-xs"
                  disabled={offset + PAGE_SIZE >= total}
                  onClick={() => setOffset(offset + PAGE_SIZE)}
                >
                  Next
                </button>
              </div>
            </div>
          </>
        ) : (
          <div className="flex flex-col items-center gap-3 px-6 py-16 text-center text-slate-500">
            <HistoryIcon className="h-8 w-8 text-ink-600" />
            <p className="text-sm">
              No analyses recorded yet — completed analyses appear here automatically.
            </p>
          </div>
        )}
      </div>

      <InfoNote>
        Privacy by design: rows contain prediction metadata only. Uploaded images are processed in
        memory and discarded; derived Grad-CAM artifacts follow the configurable retention policy.
      </InfoNote>

      {/* Detail drawer */}
      {selected && (
        <div
          className="fixed inset-0 z-40 flex justify-end bg-ink-950/70 backdrop-blur-sm"
          onClick={() => setSelected(null)}
        >
          <div
            className="h-full w-full max-w-lg overflow-y-auto border-l border-ink-700 bg-ink-900 p-6"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="mb-4 flex items-center justify-between">
              <h3 className="text-base font-semibold text-slate-100">Analysis detail</h3>
              <button className="btn-ghost !px-3 !py-1 text-xs" onClick={() => setSelected(null)}>
                Close
              </button>
            </div>
            {detail.data ? (
              <pre className="overflow-x-auto rounded-lg border border-ink-700 bg-ink-950 p-4 font-mono text-[11px] leading-relaxed text-slate-300">
                {JSON.stringify(
                  {
                    analysis_id: detail.data.analysis_id,
                    created_at: detail.data.created_at,
                    status: detail.data.status,
                    model: detail.data.model?.model_id,
                    input: detail.data.input,
                    preprocessing: detail.data.preprocessing,
                    predictions: detail.data.predictions,
                    confidence: detail.data.confidence,
                    timing: detail.data.timing,
                    disclaimer: detail.data.disclaimer,
                  },
                  null,
                  2,
                )}
              </pre>
            ) : (
              <p className="text-sm text-slate-500">Loading persisted metadata…</p>
            )}
            <p className="mt-4 text-[11px] leading-relaxed text-slate-500">
              Historical analyses re-serve stored metadata; full Grad-CAM images are kept as
              artifacts on disk according to the retention policy.
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
