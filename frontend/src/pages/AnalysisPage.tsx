import {
  Brain,
  CheckCircle2,
  Download,
  FileImage,
  Layers,
  Scan,
  Timer,
  UploadCloud,
} from "lucide-react";
import { useCallback, useMemo, useRef, useState } from "react";
import { ErrorAlert, InfoNote, StatusPill } from "../components/ui";
import { useApiData } from "../hooks/useApi";
import { api, dataUrlFromBase64, formatBytes } from "../services/api";
import type { ApiError } from "../services/api";
import type { AnalysisResponse, BatchAnalysisResponse, ModelSummary } from "../types/api";

type ViewState =
  | { kind: "idle" }
  | { kind: "running"; filename: string }
  | { kind: "done"; result: AnalysisResponse }
  | { kind: "batch"; result: BatchAnalysisResponse }
  | { kind: "error"; error: ApiError };

const COLORMAPS = ["turbo", "jet", "inferno", "hot"];

function ProbBars({ result }: { result: AnalysisResponse }) {
  const sorted = useMemo(
    () => [...result.predictions].sort((a, b) => b.probability - a.probability),
    [result],
  );
  const max = sorted[0]?.probability || 1;
  return (
    <div className="space-y-2">
      {sorted.map((p) => (
        <div key={p.label} className="group">
          <div className="mb-1 flex items-center justify-between text-xs">
            <span className={p.predicted ? "font-medium text-slate-100" : "text-slate-400"}>
              {p.label}
              {result.task_type === "multi_label" && p.predicted && (
                <CheckCircle2 className="ml-1.5 inline h-3.5 w-3.5 text-signal-ok" />
              )}
            </span>
            <span className="font-mono text-slate-300">{(p.probability * 100).toFixed(1)}%</span>
          </div>
          <div className="h-2 overflow-hidden rounded-full bg-ink-800">
            <div
              className={`h-full rounded-full transition-all duration-700 ${
                p.predicted
                  ? "bg-gradient-to-r from-accent-600 to-accent-400"
                  : "bg-ink-600 group-hover:bg-slate-600"
              }`}
              style={{ width: `${(p.probability / max) * 100}%` }}
            />
          </div>
          <p className="mt-0.5 text-right font-mono text-[10px] text-slate-600">
            threshold {p.threshold.toFixed(2)}
          </p>
        </div>
      ))}
    </div>
  );
}

export default function AnalysisPage() {
  const models = useApiData(api.listModels);
  const [view, setView] = useState<ViewState>({ kind: "idle" });
  const [modelId, setModelId] = useState<string>("");
  const [colormap, setColormap] = useState("turbo");
  const [alpha, setAlpha] = useState(0.4);
  const [enableGradcam, setEnableGradcam] = useState(true);
  const [thresholdInput, setThresholdInput] = useState("0.5");
  const [camView, setCamView] = useState<"overlay" | "heatmap" | "original">("overlay");
  const [dragOver, setDragOver] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  const availableModels: ModelSummary[] = models.data?.models.filter((m) => m.available) ?? [];
  const selected = availableModels.find((m) => m.model_id === modelId) ?? availableModels[0];

  const run = useCallback(
    async (file: File, batchFiles?: File[]) => {
      if (!selected) return;
      setView({ kind: "running", filename: file.name });
      const thresholds = thresholdInput.includes(",")
        ? thresholdInput.split(",").map((t) => parseFloat(t.trim()))
        : thresholdInput.trim() === ""
          ? null
          : parseFloat(thresholdInput);
      const options = {
        modelId: selected.model_id,
        thresholds,
        enableGradcam: enableGradcam && !batchFiles,
        colormap,
        alpha,
      };
      try {
        if (batchFiles && batchFiles.length > 1) {
          const result = await api.analyzeBatch([file, ...batchFiles], options);
          setView({ kind: "batch", result });
        } else {
          const result = await api.analyze(file, options);
          setView({ kind: "done", result });
        }
      } catch (err) {
        setView({ kind: "error", error: err as ApiError });
      }
    },
    [selected, thresholdInput, enableGradcam, colormap, alpha],
  );

  const onDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      setDragOver(false);
      const files = Array.from(e.dataTransfer.files).filter((f) =>
        /\.(png|jpe?g)$/i.test(f.name),
      );
      if (files.length === 0) {
        setView({
          kind: "error",
          error: { code: "unsupported_image_format", message: "Only PNG and JPEG files are accepted." } as ApiError,
        });
        return;
      }
      void run(files[0], files);
    },
    [run],
  );

  const result = view.kind === "done" ? view.result : null;
  const camImages = result?.gradcam.images ?? {};

  return (
    <div className="animate-fade-up space-y-6">
      {/* Smoke-test warning */}
      {selected?.is_smoke_test && (
        <div className="panel border-signal-info/40 p-3.5 text-sm text-slate-300">
          <strong className="text-signal-info">Smoke-test model selected.</strong> This checkpoint
          was created on synthetic images to verify the platform pipeline. Predictions are
          technically valid pipeline outputs but carry <strong>no medical meaning</strong>.
        </div>
      )}
      {models.data && !models.data.any_available && (
        <div className="panel border-signal-warn/40 p-3.5 text-sm text-slate-300">
          <strong className="text-signal-warn">No weights installed.</strong> Analysis is
          unavailable. Create smoke-test weights (
          <code className="font-mono text-xs text-accent-300">python scripts/create_smoke_checkpoint.py</code>)
          or train a model (docs/TRAINING.md).
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-5">
        {/* Upload + controls */}
        <div className="space-y-5 lg:col-span-2">
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={onDrop}
            onClick={() => inputRef.current?.click()}
            className={`panel flex cursor-pointer flex-col items-center justify-center gap-3 px-6 py-12 text-center transition-all ${
              dragOver ? "border-accent-400 bg-accent-500/5 shadow-glow" : "hover:border-accent-500/40"
            }`}
          >
            <div className="rounded-full border border-ink-600 bg-ink-850 p-3 text-accent-400">
              {view.kind === "running" ? (
                <span className="block h-6 w-6 animate-spin rounded-full border-2 border-accent-500/30 border-t-accent-400" />
              ) : (
                <UploadCloud className="h-6 w-6" />
              )}
            </div>
            {view.kind === "running" ? (
              <p className="text-sm text-accent-300">Analyzing {view.filename}…</p>
            ) : (
              <>
                <p className="text-sm font-medium text-slate-200">
                  Drop a chest X-ray here, or click to browse
                </p>
                <p className="text-xs text-slate-500">PNG / JPEG · processed locally, never stored</p>
              </>
            )}
            <input
              ref={inputRef}
              type="file"
              accept="image/png,image/jpeg"
              multiple
              hidden
              onChange={(e) => {
                const files = Array.from(e.target.files ?? []);
                if (files.length > 0) void run(files[0], files);
                e.target.value = "";
              }}
            />
          </div>

          <div className="panel space-y-4 p-4">
            <div>
              <label className="mb-1.5 block text-xs font-medium uppercase tracking-wider text-slate-500">
                Model
              </label>
              <select
                className="input"
                value={selected?.model_id ?? ""}
                onChange={(e) => setModelId(e.target.value)}
                disabled={availableModels.length === 0}
              >
                {availableModels.length === 0 && <option value="">No models available</option>}
                {availableModels.map((m) => (
                  <option key={m.model_id} value={m.model_id}>
                    {m.display_name} {m.is_smoke_test ? "(smoke test)" : ""}
                  </option>
                ))}
              </select>
              {selected && (
                <p className="mt-1.5 text-[11px] text-slate-500">
                  {selected.architecture_display_name} · {selected.num_labels} labels ·{" "}
                  {selected.task_type.replace("_", "-")} · Grad-CAM{" "}
                  {selected.gradcam_supported ? "supported" : "unavailable"}
                </p>
              )}
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1.5 block text-xs font-medium uppercase tracking-wider text-slate-500">
                  Grad-CAM colormap
                </label>
                <select className="input" value={colormap} onChange={(e) => setColormap(e.target.value)}>
                  {COLORMAPS.map((c) => (
                    <option key={c}>{c}</option>
                  ))}
                </select>
              </div>
              <div>
                <label className="mb-1.5 block text-xs font-medium uppercase tracking-wider text-slate-500">
                  Overlay opacity
                </label>
                <input
                  type="range"
                  min="0.1"
                  max="0.8"
                  step="0.05"
                  value={alpha}
                  onChange={(e) => setAlpha(parseFloat(e.target.value))}
                  className="mt-2 w-full accent-accent-400"
                />
                <p className="text-right font-mono text-[10px] text-slate-500">{alpha.toFixed(2)}</p>
              </div>
            </div>

            <div>
              <label className="mb-1.5 block text-xs font-medium uppercase tracking-wider text-slate-500">
                Decision threshold(s)
              </label>
              <input
                className="input font-mono"
                value={thresholdInput}
                onChange={(e) => setThresholdInput(e.target.value)}
                placeholder="0.5 or comma-separated per label"
              />
            </div>

            <label className="flex cursor-pointer items-center gap-2 text-sm text-slate-300">
              <input
                type="checkbox"
                checked={enableGradcam}
                onChange={(e) => setEnableGradcam(e.target.checked)}
                className="h-4 w-4 rounded border-ink-600 bg-ink-850 accent-accent-500"
              />
              Generate Grad-CAM explanation
            </label>
          </div>

          <InfoNote>
            Uploads are validated (format, size, intensity), analyzed with the selected checkpoint,
            and discarded — only metadata is persisted to the research database.
          </InfoNote>
        </div>

        {/* Results */}
        <div className="space-y-6 lg:col-span-3">
          <ErrorAlert error={view.kind === "error" ? view.error : null} />

          {view.kind === "batch" && (
            <div className="panel overflow-hidden">
              <div className="border-b border-ink-700/60 px-4 py-3 text-sm font-medium text-slate-200">
                Batch complete — {view.result.completed} succeeded, {view.result.failed} failed
              </div>
              <table className="w-full">
                <thead className="bg-ink-850/50 text-left">
                  <tr>
                    <th className="table-head">#</th>
                    <th className="table-head">File</th>
                    <th className="table-head">Top prediction</th>
                    <th className="table-head">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-ink-700/50">
                  {view.result.results.map((r) => (
                    <tr key={r.index}>
                      <td className="table-cell font-mono text-xs">{r.index}</td>
                      <td className="table-cell max-w-40 truncate font-mono text-xs">{r.filename}</td>
                      <td className="table-cell text-sm">
                        {r.top_label ? (
                          <>
                            {r.top_label}{" "}
                            <span className="font-mono text-xs text-accent-300">
                              {r.top_probability != null ? `${(r.top_probability * 100).toFixed(1)}%` : ""}
                            </span>
                          </>
                        ) : (
                          <span className="text-slate-500">—</span>
                        )}
                      </td>
                      <td className="table-cell">
                        {r.status === "completed" ? (
                          <StatusPill status="completed" label="ok" />
                        ) : (
                          <span className="text-xs text-signal-danger">{r.error_code}</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {result && (
            <>
              <div className="panel p-4">
                <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <FileImage className="h-4 w-4 text-accent-400" />
                    <span className="font-mono text-sm text-slate-200">{result.input.filename}</span>
                    <StatusPill status={result.status} />
                  </div>
                  <button
                    className="btn-ghost !px-3 !py-1.5 text-xs"
                    onClick={() => {
                      const report = {
                        ...result,
                        generated_by: "MedVision AI research console",
                        disclaimer: result.disclaimer,
                      };
                      const blob = new Blob([JSON.stringify(report, null, 2)], {
                        type: "application/json",
                      });
                      const url = URL.createObjectURL(blob);
                      const a = document.createElement("a");
                      a.href = url;
                      a.download = `medvision-analysis-${result.analysis_id}.json`;
                      a.click();
                      URL.revokeObjectURL(url);
                    }}
                  >
                    <Download className="h-3.5 w-3.5" /> Report JSON
                  </button>
                </div>

                {camImages.overlay ? (
                  <div>
                    <div className="mb-3 flex gap-1.5">
                      {(["overlay", "heatmap", "original"] as const).map((v) => (
                        <button
                          key={v}
                          onClick={() => setCamView(v)}
                          className={`rounded-md px-3 py-1.5 text-xs font-medium capitalize transition-colors ${
                            camView === v
                              ? "bg-accent-500/15 text-accent-300 ring-1 ring-accent-500/40"
                              : "text-slate-400 hover:text-slate-200"
                          }`}
                        >
                          {v}
                        </button>
                      ))}
                    </div>
                    <div className="overflow-hidden rounded-lg border border-ink-700 bg-ink-950">
                      <img
                        src={dataUrlFromBase64(camImages[camView] ?? camImages.overlay)}
                        alt={`Grad-CAM ${camView}`}
                        className="mx-auto max-h-[420px] w-auto object-contain"
                      />
                    </div>
                    <p className="mt-2 text-[11px] leading-relaxed text-slate-500">
                      {result.gradcam.interpretation_limit}
                    </p>
                  </div>
                ) : (
                  <div className="rounded-lg border border-ink-700 bg-ink-950 px-4 py-10 text-center text-sm text-slate-500">
                    Grad-CAM unavailable{result.gradcam.error ? `: ${result.gradcam.error}` : ""}
                  </div>
                )}
              </div>

              <div className="grid gap-4 md:grid-cols-2">
                <div className="panel p-4">
                  <div className="mb-3 flex items-center gap-2">
                    <Layers className="h-4 w-4 text-accent-400" />
                    <h3 className="text-sm font-semibold text-slate-200">
                      Predicted probabilities
                    </h3>
                    <span className="chip ml-auto border-ink-600 bg-ink-850 text-[10px] text-slate-400">
                      {result.task_type.replace("_", "-")}
                    </span>
                  </div>
                  <ProbBars result={result} />
                </div>

                <div className="space-y-4">
                  <div className="panel p-4">
                    <div className="mb-3 flex items-center gap-2">
                      <Brain className="h-4 w-4 text-accent-400" />
                      <h3 className="text-sm font-semibold text-slate-200">Confidence</h3>
                      <StatusPill status={result.confidence.level} />
                    </div>
                    <p className="font-mono text-3xl font-semibold text-white">
                      {(result.confidence.score * 100).toFixed(1)}%
                    </p>
                    <p className="mt-1 text-xs text-slate-500">
                      method: {result.confidence.method}
                      {result.confidence.margin != null &&
                        ` · margin ${(result.confidence.margin * 100).toFixed(1)}%`}
                    </p>
                    <ul className="mt-3 space-y-1.5">
                      {result.confidence.caveats.slice(0, 2).map((c) => (
                        <li key={c} className="text-[11px] leading-relaxed text-slate-500">
                          • {c}
                        </li>
                      ))}
                    </ul>
                  </div>

                  <div className="panel p-4">
                    <div className="mb-2 flex items-center gap-2">
                      <Timer className="h-4 w-4 text-accent-400" />
                      <h3 className="text-sm font-semibold text-slate-200">Run metadata</h3>
                    </div>
                    <dl className="space-y-1 font-mono text-xs text-slate-400">
                      <div className="flex justify-between">
                        <dt>device</dt>
                        <dd className="text-slate-300">{result.timing.device ?? result.model.architecture}</dd>
                      </div>
                      <div className="flex justify-between">
                        <dt>inference</dt>
                        <dd className="text-slate-300">{result.timing.inference_ms} ms</dd>
                      </div>
                      <div className="flex justify-between">
                        <dt>total</dt>
                        <dd className="text-slate-300">{result.timing.total_ms} ms</dd>
                      </div>
                      <div className="flex justify-between">
                        <dt>input</dt>
                        <dd className="text-slate-300">
                          {result.input.width}×{result.input.height} {result.input.format} ·{" "}
                          {formatBytes(result.input.size_bytes)}
                        </dd>
                      </div>
                      <div className="flex justify-between">
                        <dt>gradcam layer</dt>
                        <dd className="text-slate-300">{result.gradcam.target_layer || "—"}</dd>
                      </div>
                    </dl>
                    {result.input.warnings.length > 0 && (
                      <div className="mt-3 rounded-md border border-signal-warn/30 bg-signal-warn/5 px-2.5 py-2 text-[11px] text-signal-warn">
                        {result.input.warnings.join(" · ")}
                      </div>
                    )}
                  </div>
                </div>
              </div>

              <div className="panel border-signal-warn/30 p-3.5 text-[12px] leading-relaxed text-slate-400">
                <strong className="text-signal-warn">RESEARCH USE ONLY.</strong> {result.disclaimer}
              </div>
            </>
          )}

          {view.kind === "idle" && (
            <div className="panel flex flex-col items-center gap-3 px-6 py-16 text-center text-slate-500">
              <Scan className="h-8 w-8 text-ink-600" />
              <p className="text-sm">
                Results appear here: probabilities, confidence, and Grad-CAM visualizations.
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
