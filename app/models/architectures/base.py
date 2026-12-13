"""Model abstraction shared by every supported architecture.

All MedVision classifiers:

* consume 3xHxW normalized tensors and emit raw logits (no sigmoid/softmax
  inside ``forward`` - loss functions and post-processing own that decision);
* expose the modules used as Grad-CAM targets through
  :attr:`gradcam_target_layer_names`;
* keep the backbone separate from the head so explainability hooks are attached
  to convolutional features, not classifier outputs.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import ClassVar

import torch
from torch import nn

logger = logging.getLogger(__name__)


class MedVisionModel(nn.Module, ABC):
    """Base class for all MedVision image classifiers."""

    architecture: ClassVar[str]

    def __init__(self, num_classes: int, dropout: float = 0.2) -> None:
        super().__init__()
        if num_classes < 1:
            raise ValueError(f"num_classes must be >= 1, got {num_classes}")
        self.num_classes = num_classes
        self.dropout = dropout

    @abstractmethod
    def _build_backbone(self, pretrained: bool) -> nn.Module: ...

    @property
    @abstractmethod
    def backbone(self) -> nn.Module: ...

    @property
    @abstractmethod
    def head(self) -> nn.Module: ...

    @property
    @abstractmethod
    def gradcam_target_layer_names(self) -> list[str]:
        """Dotted module paths (relative to the model) used as Grad-CAM targets."""

    @property
    def task_hint(self) -> str:
        """Default interpretation of outputs for this model instance."""
        return "multi_label" if self.num_classes > 1 else "binary"

    def get_gradcam_target_modules(self) -> list[nn.Module]:
        """Resolve Grad-CAM target layer names into module objects.

        Raises:
            GradCAMError: if a configured layer path does not exist.
        """
        from app.core.exceptions import GradCAMError

        modules: list[nn.Module] = []
        for name in self.gradcam_target_layer_names:
            current: nn.Module | None = self
            for part in name.split("."):
                if not hasattr(current, part):
                    raise GradCAMError(
                        f"Grad-CAM target layer '{name}' not found on "
                        f"{type(self).__name__}."
                    )
                current = getattr(current, part)
            if current is None:
                raise GradCAMError(f"Grad-CAM target layer '{name}' resolved to None.")
            modules.append(current)
        return modules

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


def _create_classifier_head(
    in_features: int,
    num_classes: int,
    dropout: float,
    hidden_dim: int | None = None,
) -> nn.Module:
    """Configurable classifier head used by all architectures."""
    if hidden_dim:
        return nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_classes),
        )
    return nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_classes))
