"""Composition of explainability artifacts for an analysis.

Produces the standard triple: original image, raw heatmap, blended overlay -
all base64 PNGs plus an optional combined side-by-side report image persisted
under the artifacts directory.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app.explainability.gradcam import resize_heatmap
from app.explainability.heatmap import (
    apply_colormap,
    array_to_png_base64,
    overlay_heatmap,
    region_of_max_intensity,
)


@dataclass
class VisualizationOutput:
    """Base64-encoded explainability artifacts + geometric summary."""

    heatmap_b64: str = ""
    overlay_b64: str = ""
    original_b64: str = ""
    target_layer: str = ""
    colormap: str = "turbo"
    alpha: float = 0.4
    max_region: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "available": bool(self.heatmap_b64),
            "target_layer": self.target_layer,
            "colormap": self.colormap,
            "alpha": self.alpha,
            "images": {
                "heatmap": self.heatmap_b64,
                "overlay": self.overlay_b64,
                "original": self.original_b64,
            },
            "max_region": self.max_region,
            "notes": self.notes,
            "interpretation_limit": (
                "Grad-CAM highlights regions that influenced the model's prediction. "
                "It does NOT prove the highlighted regions contain disease and does "
                "not establish clinical reasoning."
            ),
        }


def build_visualization_output(
    original_rgb: np.ndarray,
    heatmap: np.ndarray,
    *,
    target_layer: str,
    colormap: str = "turbo",
    alpha: float = 0.4,
    max_dimension: int = 1024,
) -> VisualizationOutput:
    """Assemble the standard visualization triple for one Grad-CAM map."""
    if original_rgb.ndim != 3 or original_rgb.shape[2] != 3:
        raise ValueError(f"Expected HWC RGB original image, got {original_rgb.shape}")
    heatmap = resize_heatmap(heatmap, (original_rgb.shape[1], original_rgb.shape[0]))
    overlay = overlay_heatmap(original_rgb, heatmap, alpha=alpha, colormap=colormap)
    colored = apply_colormap(heatmap, colormap=colormap)
    return VisualizationOutput(
        heatmap_b64=array_to_png_base64(colored, max_dimension=max_dimension),
        overlay_b64=array_to_png_base64(overlay, max_dimension=max_dimension),
        original_b64=array_to_png_base64(original_rgb, max_dimension=max_dimension),
        target_layer=target_layer,
        colormap=colormap,
        alpha=alpha,
        max_region=region_of_max_intensity(heatmap),
        notes=[
            f"Colormap: {colormap}; overlay opacity: {alpha:.2f}.",
            "Heatmap intensity is relative (min-max normalized per image).",
        ],
    )


def save_combined_report_image(
    original_rgb: np.ndarray,
    heatmap: np.ndarray,
    out_path: Path,
    *,
    alpha: float = 0.4,
    colormap: str = "turbo",
) -> Path:
    """Persist original | heatmap | overlay side-by-side as one PNG artifact."""
    import cv2

    heatmap = resize_heatmap(heatmap, (original_rgb.shape[1], original_rgb.shape[0]))
    overlay = overlay_heatmap(original_rgb, heatmap, alpha=alpha, colormap=colormap)
    colored = apply_colormap(heatmap, colormap=colormap)
    gap = np.full((original_rgb.shape[0], 8, 3), 245, dtype=np.uint8)
    combined = np.concatenate(
        [original_rgb, gap, colored, gap, overlay], axis=1
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))
    return out_path


__all__ = [
    "VisualizationOutput",
    "build_visualization_output",
    "save_combined_report_image",
]
