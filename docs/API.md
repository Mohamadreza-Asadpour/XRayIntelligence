# API Reference

Base URL: `http://localhost:8000` (interactive docs at `/docs`, `/redoc`,
OpenAPI at `/openapi.json`).

All errors share one envelope:

```json
{
  "error": {
    "code": "machine_readable_code",
    "message": "human readable",
    "details": {},
    "request_id": "uuid",
    "disclaimer": "RESEARCH USE ONLY ..."
  }
}
```

Common codes: `image_validation_failed`, `unsupported_image_format`,
`image_too_large`, `corrupted_image`, `model_not_found` (404),
`model_not_available` (409 - weights missing/invalid), `checkpoint_error`,
`invalid_request` (400), `gradcam_unavailable`, `analysis_not_found`,
`evaluation_error`, `internal_error` (500).

Every response carries `X-Request-ID` and `X-Process-Time-Ms` headers.

---

## GET /health

Liveness probe.

```json
{
  "status": "ok",
  "app": "MedVision AI",
  "version": "0.1.0",
  "environment": "development",
  "checks": {
    "database": "ok",
    "model_registry": "4 registered, 1 available",
    "device": "cpu"
  }
}
```

## GET /api/v1/models

List registered models with computed availability. Query: `deep_check=true`
additionally loads each checkpoint (slower, catches corrupt files).

```json
{
  "models": [
    {
      "model_id": "resnet50-chestxray14",
      "display_name": "ResNet-50 · ChestX-ray14",
      "architecture": "resnet50",
      "task_type": "multi_label",
      "labels": ["Atelectasis", "... 14 total"],
      "num_labels": 14,
      "input_size": [224, 224],
      "model_version": "0.0.0",
      "status": "missing_weights",
      "available": false,
      "status_reason": "Checkpoint file not found. Obtain or train weights ...",
      "is_smoke_test": false,
      "gradcam_supported": true
    }
  ],
  "default_model_id": "smoke-efficientnet_b0",
  "any_available": true,
  "disclaimer": "..."
}
```

## GET /api/v1/models/{model_id}

Single model detail; adds `checkpoint_path` and `gradcam_target_layer`.
`404 model_not_found` for unknown ids.

## POST /api/v1/analyze

Multipart form:

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `file` | file | required | JPG/JPEG/PNG |
| `model_id` | string | default model | must be available, else 409 |
| `thresholds` | number or JSON array | 0.5 | per-label for multi-label tasks |
| `enable_gradcam` | bool | `true` | Grad-CAM failure degrades gracefully |
| `gradcam_colormap` | string | `turbo` | turbo/jet/inferno/hot |
| `gradcam_alpha` | float | 0.4 | overlay opacity 0-1 |
| `gradcam_class_index` | int | top class | explain a specific output |

Response (abridged):

```json
{
  "analysis_id": "uuid",
  "status": "completed",
  "created_at": "2026-12-13T08:04:53",
  "request_id": "uuid",
  "model": { "model_id": "smoke-efficientnet_b0", "is_smoke_test": true, "...": "..." },
  "input": {
    "filename": "phantom_study.png",
    "width": 512, "height": 512, "format": "png",
    "size_bytes": 334231,
    "sha256": "…content hash, never identity…",
    "warnings": ["JPEG lossy compression may introduce artefacts."]
  },
  "preprocessing": {
    "resize": [224, 224],
    "normalization_mean": [0.485, 0.456, 0.406],
    "normalization_std": [0.229, 0.224, 0.225],
    "source": "checkpoint metadata"
  },
  "task_type": "multi_label",
  "predictions": [
    {"label": "Atelectasis", "probability": 0.495, "threshold": 0.5, "predicted": false},
    {"label": "Cardiomegaly", "probability": 0.501, "threshold": 0.5, "predicted": true}
  ],
  "confidence": {
    "method": "max_probability", "score": 0.512, "level": "low",
    "entropy": 0.986, "margin": 0.021,
    "caveats": ["Statistical confidence describes output decisiveness, not correctness.", "..."]
  },
  "gradcam": {
    "available": true,
    "target_layer": "backbone.features.8",
    "images": { "heatmap": "<b64 PNG>", "overlay": "<b64 PNG>", "original": "<b64 PNG>" },
    "max_region": { "bbox_xyxy": [58, 41, 166, 132], "centroid_xy": [109, 87], "peak_value": 1.0 },
    "interpretation_limit": "Grad-CAM highlights regions that influenced the model's prediction. It does NOT prove the highlighted regions contain disease."
  },
  "timing": {"preprocess_ms": 9.08, "inference_ms": 36.03, "total_ms": 392.92},
  "disclaimer": "RESEARCH USE ONLY ...",
  "disclaimer_version": "1.0"
}
```

Notes:

- Multi-label probabilities are independent sigmoids; they do **not** sum to 1.
- `gradcam.available=false` carries `gradcam.error` explaining why (never a
  silent gap).
- Original images are not persisted; `sha256` identifies content, not people.

## POST /api/v1/analyze/batch

Same options as `/analyze` (Grad-CAM off by default) with `files` (1-32
images). Per-item failures are isolated:

```json
{
  "batch_id": "uuid",
  "status": "partial_failure",
  "completed": 3,
  "failed": 1,
  "results": [
    {"index": 0, "filename": "a.png", "status": "completed",
     "analysis_id": "uuid", "top_label": "Effusion", "top_probability": 0.61},
    {"index": 3, "filename": "bad.png", "status": "failed",
     "error_code": "unsupported_image_format", "error_message": "..."}
  ]
}
```

## GET /api/v1/analysis/history

Query: `limit` (1-200, default 50), `offset`, `model_id`, `status`. Returns
paginated metadata rows (`items`, `total`, `limit`, `offset`).

## GET /api/v1/analysis/{analysis_id}

Stored analysis re-served from persisted metadata. `404 analysis_not_found`
otherwise.

## GET /api/v1/analysis/stats

```json
{
  "total_analyses": 3,
  "completed_analyses": 3,
  "failed_analyses": 0,
  "last_24h": 3,
  "avg_duration_ms": 388.21,
  "per_model_counts": {"smoke-efficientnet_b0": 3}
}
```

## GET /api/v1/metrics

Lists persisted evaluation reports (produced by `python -m training.evaluate`).
If none exist the message explains how to generate them — metrics are never
invented at serve time.

## GET /api/v1/metrics/compare?reports=id1,id2

Comparison table across reports + an explicit non-comparability warning.

## GET /api/v1/system/info

Environment, torch/python versions, device resolution, capability descriptors
per architecture, upload limits, database summary (engine, `stores_images:
false`).

## GET /api/v1/system/training-runs

Training runs recorded locally by the CLI (`history.json` files under
`artifacts/checkpoints/`), used by the dashboard's loss/AUC curves.
