"""Image integrity and quality validation.

Validation runs *before* any tensor conversion so corrupted, truncated or
low-information images are rejected with an explicit, actionable error instead
of silently degrading model output.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageFile

from app.core.exceptions import CorruptedImageError, UnsupportedImageFormatError
from app.core.security import sniff_image_format

# Allow truncated JPEGs to raise instead of producing partial silent reads.
ImageFile.LOAD_TRUNCATED_IMAGES = False

# Guard against decompression bombs (PIL default is ~178 MP; be stricter).
Image.MAX_IMAGE_PIXELS = 89_478_485 // 4  # ~22 MP


@dataclass
class ImageValidationReport:
    """Outcome of validating a single uploaded image."""

    is_valid: bool
    detected_format: str
    width: int
    height: int
    mode: str
    size_bytes: int
    warnings: list[str] = field(default_factory=list)
    error: str | None = None


def validate_image_bytes(
    data: bytes,
    *,
    min_dim: int = 32,
    max_dim: int = 8192,
    low_contrast_std_threshold: float = 8.0,
) -> ImageValidationReport:
    """Validate raw uploaded bytes and return a quality report.

    Checks performed (in order):
      1. Non-empty payload with a JPEG/PNG magic signature.
      2. Full decode via PIL (catches truncated/corrupt streams).
      3. Dimension bounds (both directions) and square-pixel sanity.
      4. Pixel-intensity statistics on the grayscale projection; an image with
         near-zero variance carries no usable signal and is flagged.

    Raises:
        UnsupportedImageFormatError: unknown/unsupported container.
        CorruptedImageError: decode failure or unusable dimensions/intensity.
    """
    if not data:
        raise UnsupportedImageFormatError(detected="empty payload")
    detected = sniff_image_format(data)

    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except Exception as exc:  # PIL raises various exception types
        raise CorruptedImageError(
            "Image failed to decode (truncated or corrupted file)."
        ) from exc

    warnings: list[str] = []
    width, height = image.size
    if width < min_dim or height < min_dim:
        raise CorruptedImageError(
            f"Image too small: {width}x{height}px (minimum {min_dim}x{min_dim}px).",
        )
    if width > max_dim or height > max_dim:
        raise CorruptedImageError(
            f"Image too large: {width}x{height}px (maximum {max_dim}x{max_dim}px).",
        )

    mode = image.mode
    if mode == "CMYK":
        warnings.append("CMYK colour space detected; converted to RGB.")

    # Intensity statistics on grayscale projection.
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    if gray.size == 0:
        raise CorruptedImageError("Image contains no pixels.")
    std = float(gray.std())
    if std < low_contrast_std_threshold:
        raise CorruptedImageError(
            "Image has near-uniform pixel intensity (std "
            f"{std:.2f} < {low_contrast_std_threshold:.2f}); no usable signal."
        )
    if std < 15.0:
        warnings.append(f"Low contrast (std={std:.2f}); results may be unreliable.")
    if abs(width - height) / max(width, height) > 0.9:
        warnings.append("Extreme aspect ratio; verify the crop is intentional.")
    if detected == "jpeg":
        warnings.append("JPEG lossy compression may introduce artefacts.")

    return ImageValidationReport(
        is_valid=True,
        detected_format=detected,
        width=width,
        height=height,
        mode=mode,
        size_bytes=len(data),
        warnings=warnings,
    )
