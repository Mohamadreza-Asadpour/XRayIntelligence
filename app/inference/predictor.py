"""Single-image inference orchestration.

The :class:`Predictor` owns everything between "validated image bytes" and
"structured analysis result": preprocessing, forward pass, Grad-CAM, confidence
and timing. It never touches the database or HTTP concerns - those live in the
service/API layers.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
from PIL import Image

from app.core.exceptions import GradCAMError
from app.explainability.gradcam import GradCAM
from app.explainability.visualization import VisualizationOutput, build_visualization_output
from app.inference.confidence import ConfidenceReport, compute_confidence
from app.inference.postprocessing import LabelPrediction, apply_thresholds, probabilities_from_logits
from app.models.model_loader import ModelBundle
from app.preprocessing.image_loader import load_image_from_bytes
from app.preprocessing.normalization import resolve_normalization
from app.preprocessing.transforms import build_inference_transform

DISCLAIMER = (
    "RESEARCH USE ONLY. This analysis is the output of an experimental research "
    "model. It is not a medical diagnosis, has no clinical validation, and must "
    "never be used for clinical decision making."
)


@dataclass
class AnalysisOptions:
    """Per-request analysis options (all validated upstream)."""

    thresholds: list[float] | float | None = None
    enable_gradcam: bool = True
    gradcam_colormap: str = "turbo"
    gradcam_alpha: float = 0.4
    gradcam_class_index: int | None = None  # None -> top predicted class


@dataclass
class AnalysisResult:
    """Complete, serialisable result of analysing one image."""

    image_rgb: np.ndarray
    predictions: list[LabelPrediction]
    confidence: ConfidenceReport
    gradcam: VisualizationOutput | None
    gradcam_error: str | None
    timing: dict[str, float]
    device: str
    preprocessing_info: dict = field(default_factory=dict)
    validation_warnings: list[str] = field(default_factory=list)
    disclaimer: str = DISCLAIMER


class Predictor:
    """Runs inference with one loaded :class:`ModelBundle`."""

    def __init__(self, bundle: ModelBundle, device: torch.device | str = "cpu") -> None:
        self.bundle = bundle
        self.device = torch.device(device)
        self.model = bundle.model.to(self.device).eval()
        mean, std = resolve_normalization(bundle.metadata.to_dict())
        self.mean: tuple[float, ...] = tuple(float(v) for v in mean)
        self.std: tuple[float, ...] = tuple(float(v) for v in std)
        size = bundle.metadata.input_size or [224, 224]
        self.input_size: tuple[int, int] = (int(size[0]), int(size[1]))
        self._transform = build_inference_transform(self.input_size, self.mean, self.std)

    # ------------------------------------------------------------------ core
    def preprocess(self, image: Image.Image) -> torch.Tensor:
        tensor = self._transform(image)
        return tensor.unsqueeze(0).to(self.device)

    def forward(self, tensor: torch.Tensor) -> np.ndarray:
        with torch.inference_mode():
            logits = self.model(tensor)
        return logits.squeeze(0).cpu().numpy()

    def analyze_bytes(
        self,
        image_bytes: bytes,
        options: AnalysisOptions | None = None,
        validation_warnings: list[str] | None = None,
    ) -> AnalysisResult:
        """Full pipeline: decode -> preprocess -> forward -> postprocess -> Grad-CAM."""
        options = options or AnalysisOptions()
        t_total = time.perf_counter()

        t0 = time.perf_counter()
        image = load_image_from_bytes(image_bytes)
        tensor = self.preprocess(image)
        preprocess_ms = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        logits = self.forward(tensor)
        inference_ms = (time.perf_counter() - t0) * 1000

        probabilities = probabilities_from_logits(
            logits.tolist(), self.bundle.metadata.task_type
        )
        predictions = apply_thresholds(
            probabilities, self.bundle.metadata.labels, options.thresholds
        )
        confidence = compute_confidence(predictions, self.bundle.metadata.task_type)

        gradcam_output: VisualizationOutput | None = None
        gradcam_error: str | None = None
        if options.enable_gradcam:
            try:
                gradcam_output = self._gradcam(tensor, image, options, predictions)
            except GradCAMError as exc:
                gradcam_error = str(exc)
            except Exception as exc:  # never fail the whole analysis on CAM issues
                gradcam_error = f"Grad-CAM generation failed unexpectedly: {exc}"

        return AnalysisResult(
            image_rgb=np.asarray(image, dtype=np.uint8),
            predictions=predictions,
            confidence=confidence,
            gradcam=gradcam_output,
            gradcam_error=gradcam_error,
            timing={
                "preprocess_ms": round(preprocess_ms, 2),
                "inference_ms": round(inference_ms, 2),
                "total_ms": round((time.perf_counter() - t_total) * 1000, 2),
            },
            device=str(self.device),
            preprocessing_info={
                "resize": list(self.input_size),
                "normalization_mean": list(self.mean),
                "normalization_std": list(self.std),
                "augmentation": False,
                "interpolation": "bilinear",
                "source": "checkpoint metadata",
            },
            validation_warnings=validation_warnings or [],
        )

    # --------------------------------------------------------------- gradcam
    def _gradcam(
        self,
        tensor: torch.Tensor,
        image: Image.Image,
        options: AnalysisOptions,
        predictions: list[LabelPrediction],
    ) -> VisualizationOutput:
        target_modules = self.bundle.model.get_gradcam_target_modules()
        cam = GradCAM(self.bundle.model, target_modules)
        class_index = options.gradcam_class_index
        if class_index is None:
            # Explain the highest-probability label by default.
            top_label = max(predictions, key=lambda p: p.probability).label
            class_index = self.bundle.metadata.labels.index(top_label)
        result = cam.generate(tensor, class_index=class_index)
        original_rgb = np.asarray(image, dtype=np.uint8)
        return build_visualization_output(
            original_rgb,
            result.heatmap,
            target_layer=self.bundle.model.gradcam_target_layer_names[0],
            colormap=options.gradcam_colormap,
            alpha=options.gradcam_alpha,
        )
