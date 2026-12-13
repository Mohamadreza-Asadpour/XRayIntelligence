"""Model registry endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from app import DISCLAIMER
from app.api.dependencies import get_model_service
from app.schemas.analysis import ModelDetailResponse, ModelListResponse
from app.services.model_service import ModelService

router = APIRouter(prefix="/models", tags=["models"])


@router.get("", response_model=ModelListResponse)
def list_models(
    deep_check: bool = Query(
        default=False,
        description="Validate checkpoints by fully loading them (slower).",
    ),
    model_service: ModelService = Depends(get_model_service),
) -> ModelListResponse:
    """List registered models with computed availability.

    Availability reflects the filesystem: a registered model without weights
    reports ``missing_weights`` with setup instructions rather than pretending.
    """
    entries = model_service.registry.list_entries()
    summaries = []
    for entry in entries:
        if deep_check:
            entry_status = model_service.registry.resolve_status(entry, deep=True)
            if entry_status["status"] == "invalid":
                summary = model_service.summary(entry)
                summary.status = "invalid"
                summary.available = False
                summary.status_reason = entry_status["reason"]
                summaries.append(summary)
                continue
        summaries.append(model_service.summary(entry))
    return ModelListResponse(
        models=summaries,
        default_model_id=model_service.registry.get_default_model_id(),
        any_available=any(s.available for s in summaries),
        disclaimer=DISCLAIMER,
    )


@router.get("/{model_id}", response_model=ModelDetailResponse)
def get_model(
    model_id: str,
    model_service: ModelService = Depends(get_model_service),
) -> ModelDetailResponse:
    """Detailed information about one registered model."""
    entry = model_service.registry.get(model_id)
    info = model_service.summary(entry)
    checkpoint = model_service.registry.checkpoint_file(entry)
    from app.models.architectures.registry_info import get_architecture_info

    arch = get_architecture_info(entry.architecture)
    return ModelDetailResponse(
        model=info,
        checkpoint_path=str(checkpoint),
        gradcam_target_layer=arch.gradcam_target_layer if arch.gradcam_supported else "",
        disclaimer=DISCLAIMER,
    )
