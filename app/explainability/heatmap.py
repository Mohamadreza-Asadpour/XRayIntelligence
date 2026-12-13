"""Heatmap rendering: colormaps, overlays and base64 PNG transport."""

from __future__ import annotations

import base64
import io

import cv2
import numpy as np
from PIL import Image

#: Supported matplotlib-style colormaps mapped to OpenCV equivalents.
COLORMAPS = {
    "jet": cv2.COLORMAP_JET,
    "turbo": cv2.COLORMAP_TURBO,
    "inferno": cv2.COLORMAP_INFERNO,
    "hot": cv2.COLORMAP_HOT,
}


def apply_colormap(heatmap: np.ndarray, colormap: str = "turbo") -> np.ndarray:
    """Map a [0,1] grayscale heatmap to an RGB uint8 image."""
    if heatmap.ndim != 2:
        raise ValueError(f"Expected 2D heatmap, got shape {heatmap.shape}")
    key = COLORMAPS.get(colormap)
    if key is None:
        raise ValueError(f"Unknown colormap '{colormap}'. Supported: {sorted(COLORMAPS)}")
    gray = (np.clip(heatmap, 0, 1) * 255).astype(np.uint8)
    bgr = cv2.applyColorMap(gray, key)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def overlay_heatmap(
    base_image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.4,
    colormap: str = "turbo",
) -> np.ndarray:
    """Blend a colored heatmap over ``base_image`` (RGB uint8).

    ``alpha`` is the heatmap opacity in [0, 1]; 0.35-0.5 keeps anatomical
    structures legible underneath.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if base_image.ndim != 3 or base_image.shape[2] != 3:
        raise ValueError(f"Expected HWC RGB base image, got shape {base_image.shape}")
    colored = apply_colormap(heatmap, colormap=colormap)
    if colored.shape[:2] != base_image.shape[:2]:
        colored = cv2.resize(
            colored,
            (base_image.shape[1], base_image.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )
    blended = (1.0 - alpha) * base_image.astype(np.float32) + alpha * colored.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def array_to_png_base64(image: np.ndarray, max_dimension: int | None = 1024) -> str:
    """Encode an RGB/gray uint8 array as a base64 PNG (optionally downsampled)."""
    pil_image = Image.fromarray(image)
    if max_dimension and max(pil_image.size) > max_dimension:
        scale = max_dimension / max(pil_image.size)
        new_size = (max(1, int(pil_image.width * scale)), max(1, int(pil_image.height * scale)))
        pil_image = pil_image.resize(new_size, Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    pil_image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def png_base64_to_array(data_url_or_b64: str) -> np.ndarray:
    """Decode a base64 PNG (with or without data-url prefix) to an RGB array."""
    payload = data_url_or_b64.split(",", 1)[-1]
    raw = base64.b64decode(payload)
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    return np.asarray(image, dtype=np.uint8)


def region_of_max_intensity(heatmap: np.ndarray) -> dict:
    """Describe the peak-activated area (bounding box + centroid).

    The region is the set of cells with intensity >= 50% of the peak value.
    This is a geometric description of the heatmap, NOT a localisation of
    pathology.
    """
    if heatmap.size == 0:
        raise ValueError("Empty heatmap")
    peak = float(np.max(heatmap))
    if peak > 0:
        ys, xs = np.nonzero(heatmap >= 0.5 * peak)
    else:  # flat/zero heatmap: degenerate single-cell region
        ys, xs = np.unravel_index([int(np.argmax(heatmap))], heatmap.shape)
    y_min, y_max = int(np.min(ys)), int(np.max(ys))
    x_min, x_max = int(np.min(xs)), int(np.max(xs))
    return {
        "bbox_xyxy": [x_min, y_min, x_max, y_max],
        "centroid_xy": [int(np.mean(xs)), int(np.mean(ys))],
        "peak_value": round(peak, 4),
        "note": "Geometric summary of the Grad-CAM map only; not a pathology localisation.",
    }
