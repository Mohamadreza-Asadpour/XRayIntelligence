/** TypeScript mirrors of the FastAPI response schemas (app/schemas). */

export interface PredictionItem {
  label: string;
  probability: number;
  threshold: number;
  predicted: boolean;
}

export interface ConfidenceInfo {
  method: string;
  score: number;
  level: "low" | "moderate" | "high";
  entropy: number | null;
  margin: number | null;
  caveats: string[];
}

export interface GradCamRegion {
  bbox_xyxy: [number, number, number, number];
  centroid_xy: [number, number];
  peak_value: number;
  note: string;
}

export interface GradCamInfo {
  available: boolean;
  target_layer: string;
  colormap: string;
  alpha: number | null;
  images: Record<string, string>; // base64 PNGs: heatmap | overlay | original
  max_region: GradCamRegion | null;
  notes: string[];
  interpretation_limit: string;
  error: string | null;
}

export interface ModelSummary {
  model_id: string;
  display_name: string;
  architecture: string;
  architecture_display_name: string;
  architecture_description: string;
  task_type: "multi_label" | "binary";
  labels: string[];
  num_labels: number;
  input_size: number[];
  model_version: string;
  dataset: string;
  status: "available" | "missing_weights" | "invalid";
  available: boolean;
  status_reason: string;
  status_hint: string;
  gradcam_supported: boolean;
  parameter_count_millions: number | null;
  is_smoke_test: boolean;
  training_summary: Record<string, unknown>;
  notes: string;
}

export interface ModelListResponse {
  models: ModelSummary[];
  default_model_id: string | null;
  any_available: boolean;
  disclaimer: string;
}

export interface InputSummary {
  filename: string;
  size_bytes: number;
  width: number;
  height: number;
  format: string;
  sha256: string;
  warnings: string[];
}

export interface AnalysisResponse {
  analysis_id: string;
  status: string;
  created_at: string;
  request_id: string;
  model: ModelSummary;
  input: InputSummary;
  preprocessing: Record<string, unknown>;
  task_type: "multi_label" | "binary";
  predictions: PredictionItem[];
  confidence: ConfidenceInfo;
  gradcam: GradCamInfo;
  timing: Record<string, number>;
  disclaimer: string;
  disclaimer_version: string;
}

export interface BatchAnalysisItem {
  index: number;
  filename: string;
  status: string;
  analysis_id: string | null;
  top_label: string | null;
  top_probability: number | null;
  error_code: string | null;
  error_message: string | null;
}

export interface BatchAnalysisResponse {
  batch_id: string;
  status: string;
  model_id: string;
  completed: number;
  failed: number;
  results: BatchAnalysisItem[];
  disclaimer: string;
}

export interface HistoryItem {
  analysis_id: string;
  created_at: string;
  status: string;
  model_id: string;
  model_version: string;
  model_architecture: string;
  filename: string;
  top_label: string | null;
  top_probability: number | null;
  confidence_level: string | null;
  duration_ms: number;
}

export interface HistoryResponse {
  items: HistoryItem[];
  total: number;
  limit: number;
  offset: number;
}

export interface AnalysisStats {
  total_analyses: number;
  completed_analyses: number;
  failed_analyses: number;
  last_24h: number;
  avg_duration_ms: number | null;
  per_model_counts: Record<string, number>;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  app: string;
  version: string;
  environment: string;
  checks: Record<string, string>;
}

export interface SystemInfo {
  app: string;
  version: string;
  environment: string;
  python_version: string;
  torch_version: string;
  device: { resolved: string; cuda_available: boolean; requested: string; cpu_count: number };
  capabilities: {
    architectures: {
      name: string;
      display_name: string;
      gradcam_supported: boolean;
      gradcam_target_layer: string;
      parameter_count_millions: number;
    }[];
    task_types: string[];
    explainability: string[];
  };
  limits: {
    upload_max_size_mb: number;
    upload_min_image_dim: number;
    upload_max_image_dim: number;
    visualization_retention_days: number;
    keep_uploaded_images: boolean;
  };
  database: { engine: string; stores_images: boolean };
  registry: { path: string; registered_models: number | null };
  supported_formats: string[];
  disclaimer: string;
}

export interface EvaluationReportSummary {
  report_id: string;
  model_id: string | null;
  model_version: string | null;
  dataset: string | null;
  split: string | null;
  generated_at: string | null;
  n_samples: number | null;
  macro: Record<string, number | null>;
  micro: Record<string, number | null>;
  labels: string[];
  file: string;
}

export interface MetricsSummaryResponse {
  reports: EvaluationReportSummary[];
  total_reports: number;
  any_reports: boolean;
  message: string;
  disclaimer: string;
}

export interface TrainingRun {
  run_name: string;
  history_file: string;
  checkpoint_dir: string;
  epochs: number[];
  train_loss: number[];
  val_loss: number[];
  val_macro_auc: number[];
}

export interface ApiErrorPayload {
  code: string;
  message: string;
  details?: Record<string, unknown>;
  request_id?: string;
}
