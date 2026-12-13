/**
 * Typed API client for the MedVision AI backend.
 *
 * All requests use relative URLs so the app works identically behind the Vite
 * dev proxy and in production deployments.
 */
import type {
  AnalysisResponse,
  ApiErrorPayload,
  BatchAnalysisResponse,
  HealthResponse,
  HistoryResponse,
  MetricsSummaryResponse,
  ModelListResponse,
  SystemInfo,
} from "../types/api";

const API_BASE = "/api/v1";

export class ApiError extends Error {
  code: string;
  details?: Record<string, unknown>;
  status: number;

  constructor(payload: ApiErrorPayload, status: number) {
    super(payload.message || "Request failed");
    this.code = payload.code || "unknown_error";
    this.details = payload.details;
    this.status = status;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch {
    throw new ApiError(
      { code: "network_error", message: "Cannot reach the MedVision API. Is the backend running?" },
      0,
    );
  }
  if (!response.ok) {
    let payload: ApiErrorPayload = { code: `http_${response.status}`, message: response.statusText };
    try {
      const body = await response.json();
      if (body && body.error) payload = body.error;
    } catch {
      /* keep default payload */
    }
    throw new ApiError(payload, response.status);
  }
  return (await response.json()) as T;
}

export const api = {
  health: () => request<HealthResponse>("/health"),

  listModels: () => request<ModelListResponse>(`${API_BASE}/models`),

  systemInfo: () => request<SystemInfo>(`${API_BASE}/system/info`),

  trainingRuns: () =>
    request<{ runs: { run_name: string; checkpoint_dir: string; epochs: number[]; train_loss: number[]; val_loss: number[]; val_macro_auc: number[] }[] }>(
      `${API_BASE}/system/training-runs`,
    ),

  metrics: () => request<MetricsSummaryResponse>(`${API_BASE}/metrics`),

  history: (limit = 50, offset = 0) =>
    request<HistoryResponse>(`${API_BASE}/analysis/history?limit=${limit}&offset=${offset}`),

  stats: () =>
    request<{ total_analyses: number; completed_analyses: number; failed_analyses: number; last_24h: number; avg_duration_ms: number | null; per_model_counts: Record<string, number> }>(
      `${API_BASE}/analysis/stats`,
    ),

  analyze: (file: File, options: AnalyzeOptions): Promise<AnalysisResponse> => {
    const form = new FormData();
    form.append("file", file);
    if (options.modelId) form.append("model_id", options.modelId);
    if (options.thresholds !== undefined && options.thresholds !== null) {
      form.append("thresholds", JSON.stringify(options.thresholds));
    }
    form.append("enable_gradcam", String(options.enableGradcam));
    form.append("gradcam_colormap", options.colormap);
    form.append("gradcam_alpha", String(options.alpha));
    return request<AnalysisResponse>(`${API_BASE}/analyze`, { method: "POST", body: form });
  },

  analyzeBatch: (files: File[], options: AnalyzeOptions): Promise<BatchAnalysisResponse> => {
    const form = new FormData();
    files.forEach((file) => form.append("files", file));
    if (options.modelId) form.append("model_id", options.modelId);
    form.append("enable_gradcam", String(options.enableGradcam));
    return request<BatchAnalysisResponse>(`${API_BASE}/analyze/batch`, {
      method: "POST",
      body: form,
    });
  },
};

export interface AnalyzeOptions {
  modelId: string | null;
  thresholds?: number | number[] | null;
  enableGradcam: boolean;
  colormap: string;
  alpha: number;
}

export function dataUrlFromBase64(b64: string): string {
  return `data:image/png;base64,${b64}`;
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}
