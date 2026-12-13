"""Grad-CAM implementation (PyTorch, no external CAM dependencies).

Method: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks
via Gradient-based Localization" (ICCV 2017 / IJCV 2020).

IMPORTANT INTERPRETATION LIMIT
------------------------------
Grad-CAM highlights which image regions contributed to the *model's output*. It
is a statement about the model, not about the patient: a highlighted region is
NOT evidence that the region contains disease, and an empty heatmap is NOT
evidence of health. See docs/EXPLAINABILITY.md.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch import nn

from app.core.exceptions import GradCAMError


@dataclass
class GradCAMResult:
    """A single Grad-CAM map for one (class, layer) pair."""

    heatmap: np.ndarray  # float32 in [0, 1], shape (H, W)
    class_index: int
    target_layer_name: str
    raw_activation_shape: tuple[int, int]


class GradCAM:
    """Class-discriminative activation map generator.

    Args:
        model: the classifier (must be an nn.Module with convolutional features).
        target_layers: the nn.Module objects whose output activations are
            weighted by their gradients. Use
            ``model.get_gradcam_target_modules()``.
    """

    def __init__(self, model: nn.Module, target_layers: list[nn.Module]) -> None:
        if not target_layers:
            raise GradCAMError("At least one target layer is required for Grad-CAM.")
        self.model = model
        self.target_layers = target_layers
        self._activations: list[torch.Tensor] = []
        self._gradients: list[torch.Tensor] = []
        self._forward_handles: list[torch.utils.hooks.RemovableHandle] = []
        self._backward_handles: list[torch.utils.hooks.RemovableHandle] = []

    # ------------------------------------------------------------------ hooks
    def _register_hooks(self) -> None:
        def forward_hook(_module, _input, output):
            if isinstance(output, torch.Tensor):
                self._activations.append(output.detach())
            elif isinstance(output, (tuple, list)) and output:
                self._activations.append(output[0].detach())

        def backward_hook(_module, _grad_input, grad_output):
            if grad_output and isinstance(grad_output[0], torch.Tensor):
                self._gradients.append(grad_output[0].detach())

        for layer in self.target_layers:
            self._forward_handles.append(layer.register_forward_hook(forward_hook))
            self._backward_handles.append(layer.register_full_backward_hook(backward_hook))

    def _remove_hooks(self) -> None:
        for handle in self._forward_handles + self._backward_handles:
            handle.remove()
        self._forward_handles.clear()
        self._backward_handles.clear()
        self._activations.clear()
        self._gradients.clear()

    # ------------------------------------------------------------- generation
    def generate(
        self,
        input_tensor: torch.Tensor,
        class_index: int | None = None,
        relu_on_gradients: bool = True,
    ) -> GradCAMResult:
        """Compute a Grad-CAM heatmap for ``class_index`` (defaults to argmax).

        The heatmap is upsampled to the input's spatial resolution and
        min-max normalized to [0, 1].

        Raises:
            GradCAMError: on hook mismatch, zero gradients, or non-CNN targets.
        """
        if input_tensor.ndim != 4:
            raise GradCAMError(
                f"Grad-CAM expects a batched 4D input (N,C,H,W), got shape "
                f"{tuple(input_tensor.shape)}."
            )

        self.model.zero_grad(set_to_none=True)
        self._register_hooks()
        try:
            logits = self.model(input_tensor)
            if logits.ndim != 2:
                raise GradCAMError(
                    "Grad-CAM requires a classifier emitting (N, classes) logits."
                )
            if class_index is None:
                class_index = int(torch.argmax(logits[0]).item())
            if not (0 <= class_index < logits.shape[1]):
                raise GradCAMError(
                    f"class_index {class_index} out of range for "
                    f"{logits.shape[1]} outputs."
                )

            score = logits[0, class_index]
            score.backward()

            if not self._activations or not self._gradients:
                raise GradCAMError(
                    "No activations/gradients captured; the target layer may not "
                    "participate in the forward pass of this architecture."
                )

            maps: list[np.ndarray] = []
            activation_shape: tuple[int, int] = (0, 0)
            for activation, gradient in zip(self._activations, self._gradients, strict=True):
                activation_shape = (int(activation.shape[2]), int(activation.shape[3]))
                weights = gradient.mean(dim=tuple(range(2, gradient.ndim)), keepdim=True)
                if relu_on_gradients:
                    weights = torch.relu(weights)
                cam = (weights * activation).sum(dim=1, keepdim=True)
                cam = torch.relu(cam)
                cam = torch.nn.functional.interpolate(
                    cam,
                    size=(input_tensor.shape[2], input_tensor.shape[3]),
                    mode="bilinear",
                    align_corners=False,
                )
                cam_np = cam[0, 0].cpu().numpy().astype(np.float32)
                if cam_np.max() > 0:
                    cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-12)
                # An all-zero CAM is a valid outcome (no positive contribution for
                # this class); it is returned as-is rather than treated as an error.
                maps.append(cam_np)

            heatmap = np.mean(maps, axis=0).astype(np.float32)
            if heatmap.max() > 0:
                heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-12)
            return GradCAMResult(
                heatmap=heatmap,
                class_index=class_index,
                target_layer_name=",".join(
                    type(layer).__name__ for layer in self.target_layers
                ),
                raw_activation_shape=activation_shape,
            )
        finally:
            self._remove_hooks()


def resize_heatmap(heatmap: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Resize a [0,1] heatmap to ``size`` (w, h) with bicubic interpolation."""
    if heatmap.ndim != 2:
        raise ValueError(f"Expected a 2D heatmap, got shape {heatmap.shape}")
    resized = cv2.resize(
        heatmap, size, interpolation=cv2.INTER_CUBIC
    )
    return np.clip(resized, 0.0, 1.0).astype(np.float32)
