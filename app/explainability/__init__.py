"""MedVision AI explainability package (Grad-CAM)."""

from app.explainability.gradcam import GradCAM, GradCAMResult, resize_heatmap
from app.explainability.heatmap import (
    COLORMAPS,
    apply_colormap,
    array_to_png_base64,
    overlay_heatmap,
    png_base64_to_array,
    region_of_max_intensity,
)
from app.explainability.visualization import (
    VisualizationOutput,
    build_visualization_output,
    save_combined_report_image,
)

__all__ = [
    "COLORMAPS",
    "GradCAM",
    "GradCAMResult",
    "VisualizationOutput",
    "apply_colormap",
    "array_to_png_base64",
    "build_visualization_output",
    "overlay_heatmap",
    "png_base64_to_array",
    "region_of_max_intensity",
    "resize_heatmap",
    "save_combined_report_image",
]
