"""Domain exceptions and structured error responses.

Every error surfaced by the API has a stable machine-readable ``code`` that the
frontend can act on, plus a human-readable message. Internal stack traces are
never leaked to clients in production responses.
"""

from __future__ import annotations

from typing import Any


class MedVisionError(Exception):
    """Base class for all domain errors."""

    status_code: int = 500
    code: str = "internal_error"

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def to_payload(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "details": self.details,
        }


class ImageValidationError(MedVisionError):
    """Uploaded image failed validation (format, size, integrity, dimensions)."""

    status_code = 422
    code = "image_validation_failed"


class UnsupportedImageFormatError(ImageValidationError):
    code = "unsupported_image_format"

    def __init__(self, detected: str | None = None) -> None:
        super().__init__(
            "Unsupported image format. Only JPG, JPEG and PNG are accepted.",
            details={"detected": detected or "unknown"},
        )


class ImageTooLargeError(ImageValidationError):
    code = "image_too_large"

    def __init__(self, size_bytes: int, max_bytes: int) -> None:
        super().__init__(
            "Uploaded file exceeds the configured size limit.",
            details={"size_bytes": size_bytes, "max_bytes": max_bytes},
        )


class CorruptedImageError(ImageValidationError):
    code = "corrupted_image"


class ModelNotFoundError(MedVisionError):
    status_code = 404
    code = "model_not_found"


class ModelNotAvailableError(MedVisionError):
    """Model is registered but its weights are missing or invalid."""

    status_code = 409
    code = "model_not_available"


class CheckpointError(MedVisionError):
    """Checkpoint file is malformed or incompatible with the target model."""

    status_code = 500
    code = "checkpoint_error"


class AnalysisNotFoundError(MedVisionError):
    status_code = 404
    code = "analysis_not_found"


class InvalidRequestError(MedVisionError):
    status_code = 400
    code = "invalid_request"


class GradCAMError(MedVisionError):
    """Grad-CAM could not be generated for the requested model/layer."""

    status_code = 422
    code = "gradcam_unavailable"


class EvaluationError(MedVisionError):
    status_code = 400
    code = "evaluation_error"
