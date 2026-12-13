"""Pydantic request/response schemas - the API contract."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Disclaimer(BaseModel):
    text: str
    version: str = "1.0"


class PredictionItem(BaseModel):
    label: str
    probability: float
    threshold: float
    predicted: bool


class ConfidenceInfo(BaseModel):
    method: str
    score: float
    level: str
    entropy: float | None = None
    margin: float | None = None
    caveats: list[str] = []


class GradCamRegion(BaseModel):
    bbox_xyxy: list[int]
    centroid_xy: list[int]
    peak_value: float
    note: str


class GradCamInfo(BaseModel):
    available: bool
    target_layer: str = ""
    colormap: str = ""
    alpha: float | None = None
    images: dict[str, str] = Field(default_factory=dict)  # base64 PNGs
    max_region: GradCamRegion | None = None
    notes: list[str] = []
    interpretation_limit: str = ""
    error: str | None = None


class ModelSummary(BaseModel):
    model_id: str
    display_name: str = ""
    architecture: str
    architecture_display_name: str = ""
    architecture_description: str = ""
    task_type: str
    labels: list[str]
    num_labels: int
    input_size: list[int]
    model_version: str
    dataset: str
    status: str
    available: bool
    status_reason: str = ""
    status_hint: str = ""
    gradcam_supported: bool = True
    parameter_count_millions: float | None = None
    is_smoke_test: bool = False
    training_summary: dict = Field(default_factory=dict)
    notes: str = ""


class ModelListResponse(BaseModel):
    models: list[ModelSummary]
    default_model_id: str | None = None
    any_available: bool
    disclaimer: str


class ModelDetailResponse(BaseModel):
    model: ModelSummary
    checkpoint_path: str
    gradcam_target_layer: str = ""
    disclaimer: str


class AnalysisRequest(BaseModel):
    model_id: str | None = Field(
        default=None,
        description="Registered model id. Omit to use the default available model.",
    )
    thresholds: list[float] | float | None = Field(
        default=None,
        description="Per-label thresholds or a single global threshold (0-1).",
    )
    enable_gradcam: bool = True
    gradcam_colormap: str = Field(default="turbo")
    gradcam_alpha: float = Field(default=0.4, ge=0.0, le=1.0)
    gradcam_class_index: int | None = Field(default=None, ge=0)


class BatchAnalysisRequest(BaseModel):
    """Options applied to every image in a batch upload."""

    model_id: str | None = None
    thresholds: list[float] | float | None = None
    enable_gradcam: bool = False
    gradcam_colormap: str = "turbo"
    gradcam_alpha: float = Field(default=0.4, ge=0.0, le=1.0)


class InputSummary(BaseModel):
    filename: str
    size_bytes: int
    width: int
    height: int
    format: str
    sha256: str
    warnings: list[str] = []


class AnalysisResponse(BaseModel):
    analysis_id: str
    status: str
    created_at: str
    request_id: str = ""
    model: ModelSummary
    input: InputSummary
    preprocessing: dict
    task_type: str
    predictions: list[PredictionItem]
    confidence: ConfidenceInfo
    gradcam: GradCamInfo
    timing: dict[str, float]
    disclaimer: str
    disclaimer_version: str


class BatchAnalysisItem(BaseModel):
    index: int
    filename: str
    status: str
    analysis_id: str | None = None
    top_label: str | None = None
    top_probability: float | None = None
    error_code: str | None = None
    error_message: str | None = None


class BatchAnalysisResponse(BaseModel):
    batch_id: str
    status: str
    model_id: str
    completed: int
    failed: int
    results: list[BatchAnalysisItem]
    disclaimer: str


class HistoryItem(BaseModel):
    analysis_id: str
    created_at: str
    status: str
    model_id: str
    model_version: str
    model_architecture: str
    filename: str
    top_label: str | None
    top_probability: float | None
    confidence_level: str | None
    duration_ms: float


class HistoryResponse(BaseModel):
    items: list[HistoryItem]
    total: int
    limit: int
    offset: int


class AnalysisStatsResponse(BaseModel):
    total_analyses: int
    completed_analyses: int
    failed_analyses: int
    last_24h: int
    avg_duration_ms: float | None
    per_model_counts: dict[str, int]


class ErrorResponse(BaseModel):
    error: ErrorResponsePayload


class ErrorResponsePayload(BaseModel):
    code: str
    message: str
    details: dict = Field(default_factory=dict)
    request_id: str = ""
