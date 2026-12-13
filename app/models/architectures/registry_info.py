"""Model architecture registry.

Each supported architecture is described by a small descriptor so the API can
report capabilities (Grad-CAM support, typical use cases) without importing
torch weights.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ArchitectureInfo:
    """Static description of a supported model architecture."""

    name: str
    display_name: str
    family: str
    description: str
    gradcam_supported: bool
    gradcam_target_layer: str
    parameter_count_millions: float
    typical_training_time: str


ARCHITECTURES: dict[str, ArchitectureInfo] = {
    "resnet50": ArchitectureInfo(
        name="resnet50",
        display_name="ResNet-50",
        family="resnet",
        description=(
            "Residual network with 50 layers and bottleneck blocks. Strong, well-studied "
            "baseline for transfer learning on chest X-rays; residual connections ease "
            "optimisation of deeper representations."
        ),
        gradcam_supported=True,
        gradcam_target_layer="backbone.layer4",
        parameter_count_millions=25.6,
        typical_training_time="Moderate (reference point)",
    ),
    "densenet121": ArchitectureInfo(
        name="densenet121",
        display_name="DenseNet-121",
        family="densenet",
        description=(
            "Densely connected convolutional network. Feature reuse through concatenation "
            "gives strong performance per parameter; widely used in the medical imaging "
            "literature (e.g. CheXpert baselines)."
        ),
        gradcam_supported=True,
        gradcam_target_layer="backbone.features.denseblock4",
        parameter_count_millions=8.0,
        typical_training_time="Moderate",
    ),
    "efficientnet_b0": ArchitectureInfo(
        name="efficientnet_b0",
        display_name="EfficientNet-B0",
        family="efficientnet",
        description=(
            "Compound-scaled baseline of the EfficientNet family. The most parameter- and "
            "FLOP-efficient of the supported architectures, well suited to CPU-only "
            "research environments and edge deployment studies."
        ),
        gradcam_supported=True,
        gradcam_target_layer="backbone.features.8",
        parameter_count_millions=5.3,
        typical_training_time="Fast",
    ),
}


def get_architecture_info(name: str) -> ArchitectureInfo:
    if name not in ARCHITECTURES:
        raise KeyError(
            f"Unknown architecture '{name}'. Supported: {sorted(ARCHITECTURES)}"
        )
    return ARCHITECTURES[name]
