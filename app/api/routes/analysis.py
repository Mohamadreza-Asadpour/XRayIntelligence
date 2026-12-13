"""Analysis endpoints: single, batch, detail, history."""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile

from app import APP_VERSION, DISCLAIMER
from app.api.dependencies import get_analysis_service, get_history_service
from app.core.exceptions import InvalidRequestError
from app.schemas.analysis import (
    AnalysisResponse,
    BatchAnalysisResponse,
    HistoryResponse,
)
from app.services.analysis_service import AnalysisService
from app.services.history_service import HistoryService

router = APIRouter(tags=["analysis"])

MAX_BATCH_ITEMS = 32


def _parse_thresholds(raw: str | None) -> list[float] | float | None:
    """Parse thresholds from a form field: JSON list, comma list or a number."""
    if raw is None or raw == "":
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        try:
            return float(raw)
        except ValueError as exc:
            raise InvalidRequestError(
                "thresholds must be a JSON array, comma-separated list or number."
            ) from exc
    if isinstance(parsed, (int, float)):
        return float(parsed)
    if isinstance(parsed, list) and all(isinstance(v, (int, float)) for v in parsed):
        return [float(v) for v in parsed]
    raise InvalidRequestError(
        "thresholds must be a number or an array of numbers matching the label count."
    )


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None:
        return default
    return raw.lower() in ("1", "true", "yes", "on")


@router.post("/analyze", response_model=AnalysisResponse)
def analyze_image(
    file: UploadFile = File(..., description="Chest X-ray image (JPG/JPEG/PNG)"),
    model_id: str | None = Form(default=None),
    thresholds: str | None = Form(
        default=None,
        description='JSON array or number, e.g. \'[0.4, 0.5]\' or "0.45"',
    ),
    enable_gradcam: str | None = Form(default=None),
    gradcam_colormap: str = Form(default="turbo"),
    gradcam_alpha: float = Form(default=0.4, ge=0.0, le=1.0),
    gradcam_class_index: int | None = Form(default=None, ge=0),
    analysis_service: AnalysisService = Depends(get_analysis_service),
) -> AnalysisResponse:
    """Analyze one uploaded image.

    The image is validated, preprocessed exactly as during training, run through
    the selected model, and (when supported) explained with Grad-CAM. Original
    images are not stored; only metadata and derived visualization artifacts
    are persisted.
    """
    image_bytes = file.file.read()
    return analysis_service.analyze(
        image_bytes,
        file.filename,
        model_id,
        thresholds=_parse_thresholds(thresholds),
        enable_gradcam=_parse_bool(enable_gradcam, True),
        gradcam_colormap=gradcam_colormap,
        gradcam_alpha=gradcam_alpha,
        gradcam_class_index=gradcam_class_index,
    )


@router.post("/analyze/batch", response_model=BatchAnalysisResponse)
def analyze_batch(
    files: list[UploadFile] = File(..., description="1-32 images"),
    model_id: str | None = Form(default=None),
    thresholds: str | None = Form(default=None),
    enable_gradcam: str | None = Form(default=None),
    gradcam_colormap: str = Form(default="turbo"),
    gradcam_alpha: float = Form(default=0.4, ge=0.0, le=1.0),
    analysis_service: AnalysisService = Depends(get_analysis_service),
) -> BatchAnalysisResponse:
    """Analyze up to 32 images in one request. Per-item failures are isolated."""
    if not files:
        raise InvalidRequestError("Batch upload requires at least one file.")
    if len(files) > MAX_BATCH_ITEMS:
        raise InvalidRequestError(
            f"Batch upload is limited to {MAX_BATCH_ITEMS} images per request."
        )
    images: list[tuple[bytes, str | None]] = []
    for upload in files:
        images.append((upload.file.read(), upload.filename))
    return analysis_service.analyze_batch(
        images,
        model_id,
        thresholds=_parse_thresholds(thresholds),
        enable_gradcam=_parse_bool(enable_gradcam, False),
        gradcam_colormap=gradcam_colormap,
        gradcam_alpha=gradcam_alpha,
    )


@router.get("/analysis/history", response_model=HistoryResponse)
def analysis_history(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    model_id: str | None = Query(default=None),
    status: str | None = Query(default=None),
    history_service: HistoryService = Depends(get_history_service),
) -> HistoryResponse:
    """Paginated analysis history (metadata only - images are not stored)."""
    return history_service.get_history(
        limit=limit, offset=offset, model_id=model_id, status=status
    )


@router.get("/analysis/stats")
def analysis_stats(
    history_service: HistoryService = Depends(get_history_service),
) -> dict:
    """Aggregate analysis statistics for the dashboard."""
    data = history_service.stats().model_dump()
    data["disclaimer"] = DISCLAIMER
    data["app_version"] = APP_VERSION
    return data


@router.get("/analysis/{analysis_id}", response_model=AnalysisResponse)
def get_analysis(
    analysis_id: str,
    history_service: HistoryService = Depends(get_history_service),
    analysis_service: AnalysisService = Depends(get_analysis_service),
) -> AnalysisResponse:
    """Reconstruct a stored analysis response from persisted metadata.

    Grad-CAM images are re-served from persisted artifacts when available.
    """
    record = history_service.get_analysis(analysis_id)
    if record is None:
        from app.core.exceptions import AnalysisNotFoundError

        raise AnalysisNotFoundError(f"Analysis '{analysis_id}' not found.")
    from app.models.registry import RegistryEntry

    entry = RegistryEntry(
        model_id=record.model_id,
        architecture=record.model_architecture or "resnet50",
        labels=list(record.labels or []),
        task_type=record.task_type or "multi_label",
        display_name=record.model_id,
        model_version=record.model_version,
    )
    from app.services.model_service import ModelService

    model_service: ModelService = analysis_service.model_service
    model_summary = model_service.summary(entry)
    predictions = [dict(p) for p in (record.probabilities or [])]
    from app.schemas.analysis import (
        ConfidenceInfo,
        GradCamInfo,
        InputSummary,
        PredictionItem,
    )

    created_at = record.created_at.isoformat(timespec="seconds") + "Z"
    return AnalysisResponse(
        analysis_id=record.id,
        status=record.status,
        created_at=created_at,
        request_id=record.request_id,
        model=model_summary,
        input=InputSummary(
            filename=record.filename or "unknown",
            size_bytes=record.file_size_bytes,
            width=record.image_width,
            height=record.image_height,
            format=record.image_format or "unknown",
            sha256=record.file_hash,
        ),
        preprocessing={
            "note": "Preprocessing parameters recorded with the analysis.",
            "thresholds_used": record.thresholds_used,
        },
        task_type=record.task_type or "multi_label",
        predictions=[PredictionItem(**p) for p in predictions],
        confidence=ConfidenceInfo(
            method="max_probability",
            score=record.confidence_score or 0.0,
            level=record.confidence_level or "unknown",
            caveats=["Confidence values are statistical, not clinical."],
        ),
        gradcam=GradCamInfo(
            available=bool(record.gradcam_available),
            notes=["Images for historical analyses are not re-served in full; "
                   "the combined report image is persisted on disk."],
        ),
        timing={"total_ms": record.duration_ms},
        disclaimer=DISCLAIMER,
        disclaimer_version=record.disclaimer_version,
    )
