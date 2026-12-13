"""Model construction helpers.

``create_model`` is the single entry point used by training, evaluation and
inference to instantiate architectures, so a checkpoint can only ever be loaded
into a structurally identical network.
"""

from __future__ import annotations

from collections.abc import Callable

from app.core.exceptions import MedVisionError
from app.models.architectures.base import MedVisionModel
from app.models.architectures.densenet import DenseNet121Classifier
from app.models.architectures.efficientnet import EfficientNetB0Classifier
from app.models.architectures.registry_info import ARCHITECTURES, ArchitectureInfo, get_architecture_info
from app.models.architectures.resnet import ResNet50Classifier

MODEL_CLASSES: dict[str, Callable[..., MedVisionModel]] = {
    "resnet50": ResNet50Classifier,
    "densenet121": DenseNet121Classifier,
    "efficientnet_b0": EfficientNetB0Classifier,
}


def create_model(
    architecture: str,
    num_classes: int,
    pretrained: bool = False,
    dropout: float = 0.2,
    head_hidden_dim: int | None = None,
    freeze_backbone: bool = False,
) -> MedVisionModel:
    """Instantiate a model architecture by name.

    Raises:
        MedVisionError: for unknown architecture names.
    """
    cls = MODEL_CLASSES.get(architecture)
    if cls is None:
        raise MedVisionError(
            f"Unknown architecture '{architecture}'. Supported: {sorted(MODEL_CLASSES)}"
        )
    return cls(
        num_classes=num_classes,
        dropout=dropout,
        pretrained=pretrained,
        head_hidden_dim=head_hidden_dim,
        freeze_backbone=freeze_backbone,
    )


__all__ = [
    "ARCHITECTURES",
    "ArchitectureInfo",
    "DenseNet121Classifier",
    "EfficientNetB0Classifier",
    "MedVisionModel",
    "MODEL_CLASSES",
    "ResNet50Classifier",
    "create_model",
    "get_architecture_info",
]
