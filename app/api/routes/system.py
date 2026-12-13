"""System information endpoint: environment, device, capabilities, limits."""

from __future__ import annotations

import sys

import torch
from fastapi import APIRouter, Depends

from app import APP_VERSION, DISCLAIMER
from app.api.dependencies import get_settings
from app.core.config import Settings
from app.models.architectures.registry_info import ARCHITECTURES
from app.schemas.system import SystemInfoResponse

router = APIRouter(prefix="/system", tags=["system"])


@router.get("/training-runs")
def training_runs(settings: Settings = Depends(get_settings)) -> dict:
    """List locally available training runs and their recorded history.

    Reads ``history.json`` files written by the training CLI. Nothing is
    synthesised: only runs that actually happened appear here.
    """
    import json

    runs: list[dict] = []
    checkpoints_root = settings.checkpoints_dir
    if checkpoints_root.is_dir():
        for history_file in sorted(checkpoints_root.glob("**/history.json")):
            try:
                history = json.loads(history_file.read_text(encoding="utf-8"))
                if not isinstance(history, dict):
                    continue
                runs.append(
                    {
                        "run_name": history_file.parent.name,
                        "history_file": str(history_file),
                        "checkpoint_dir": str(history_file.parent),
                        "epochs": history.get("epoch", []),
                        "train_loss": history.get("train_loss", []),
                        "val_loss": history.get("val_loss", []),
                        "val_macro_auc": history.get("val_macro_auc", []),
                    }
                )
            except (json.JSONDecodeError, OSError):
                continue
    return {
        "runs": runs,
        "total": len(runs),
        "note": "Training history is recorded only for runs executed on this machine.",
        "disclaimer": DISCLAIMER,
    }


@router.get("/info", response_model=SystemInfoResponse)
def system_info(settings: Settings = Depends(get_settings)) -> SystemInfoResponse:
    """Honest, machine-readable description of the current environment."""
    device = settings.resolved_device
    entries = settings.model_registry_path
    registry_summary: dict = {"path": str(entries)}
    try:
        import json

        raw = json.loads(entries.read_text(encoding="utf-8")) if entries.is_file() else {}
        registry_summary["registered_models"] = len(raw.get("models", []))
    except Exception:
        registry_summary["registered_models"] = None

    return SystemInfoResponse(
        app=settings.app_name,
        version=APP_VERSION,
        environment=settings.environment,
        python_version=sys.version.split()[0],
        torch_version=torch.__version__,
        device={
            "resolved": str(device),
            "cuda_available": torch.cuda.is_available(),
            "requested": settings.device,
            "cpu_count": __import__("os").cpu_count(),
        },
        capabilities={
            "architectures": [
                {
                    "name": info.name,
                    "display_name": info.display_name,
                    "gradcam_supported": info.gradcam_supported,
                    "gradcam_target_layer": info.gradcam_target_layer,
                    "parameter_count_millions": info.parameter_count_millions,
                }
                for info in ARCHITECTURES.values()
            ],
            "task_types": ["binary", "multi_label"],
            "explainability": ["grad_cam"],
        },
        limits={
            "upload_max_size_mb": settings.upload_max_size_mb,
            "upload_min_image_dim": settings.upload_min_image_dim,
            "upload_max_image_dim": settings.upload_max_image_dim,
            "visualization_retention_days": settings.visualization_retention_days,
            "keep_uploaded_images": settings.keep_uploaded_images,
        },
        database={
            "engine": settings.database_url.split("://")[0],
            "stores_images": False,
        },
        registry=registry_summary,
        supported_formats=["jpg", "jpeg", "png"],
        disclaimer=DISCLAIMER,
    )
